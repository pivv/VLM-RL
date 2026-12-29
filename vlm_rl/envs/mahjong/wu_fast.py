"""Opt-in WU Transformer kernels. Parameters, heads and RL arithmetic stay FP32."""

import os
from collections import Counter
from contextlib import nullcontext
from functools import lru_cache
from inspect import signature
from math import sqrt
from threading import Lock

import torch
from torch.nn import functional as F

_calls = Counter()
TRIM_FIELDS = ("history", "quotes", "options", "draws")
TOTALS = (
    "token_slots",
    "token_capacity",
    "flash_calls",
    "fused_draw_faces",
    "fused_gather_rows",
    "compiled_ffn_calls",
    "observer_rows",
    "public_extra_rows",
    "rollin_ties_skipped",
    "rollin_joint_rows",
    "rollin_limit_rows",
    "rollin_split_rows",
    "rollin_disabled_rows",
    "rollin_unsupported_rows",
    "rollin_no_reader_grad_rows",
    *(
        f"{group}trim_{name}_{unit}"
        for group in ("", "rollin_")
        for name in TRIM_FIELDS
        for unit in ("slots", "capacity")
    ),
)
_dispatch = Lock()


@lru_cache(maxsize=128)
def _constant(device, dtype, values):
    # Capture must never embed a transfer from a short-lived Python list.
    # Keep the same constants usable by autograd after inference warm-up.
    with torch.inference_mode(False):
        return torch.tensor(values, dtype=dtype, device=device)


def constant(like, values, *, dtype=None):
    return _constant(like.device, dtype or like.dtype, tuple(values))


def columns(x, *indices):
    return x.index_select(-1, _constant(x.device, torch.long, indices))


def enabled(name):
    return os.getenv("WU_" + name, os.getenv("WU_FAST", "0")) == "1"


def ddp_options():
    # zero_grad(set_to_none=True) breaks the bucket aliases each step.
    # Newer reducers can fill the buckets in batches, including after no_sync.
    if (
        enabled("BATCHED_GRAD_COPY")
        and "batched_grad_copy"
        in signature(torch.nn.parallel.DistributedDataParallel).parameters
    ):
        return {"batched_grad_copy": True}
    return {}


def settings():
    bf16 = enabled("BF16")
    flash = bf16 and enabled("FLASH")
    return {
        "bf16": bf16,
        "flash": flash,
        "flash_impl": os.getenv("WU_FLASH_IMPL", "native") if flash else None,
        "compile": flash and enabled("COMPILE"),
        "buckets": enabled("BUCKETS"),
        "persist_ddp": enabled("PERSIST_DDP"),
        "skip_ties": enabled("SKIP_TIES"),
        "compact_visibility": enabled("COMPACT_VISIBILITY"),
        "shared_mask": enabled("SHARED_MASK"),
        "packed_qkv": enabled("PACKED_QKV"),
        "trim_batches": enabled("TRIM_BATCHES"),
        "fused_draws": enabled("FUSED_DRAWS"),
        "fused_gather": enabled("FUSED_GATHER"),
        "compact_pairs": enabled("COMPACT_PAIRS"),
    }


def observe(rows, *, extra=False):
    # Tensor shape only. No device reads, including on the visibility branch.
    _calls["public_extra_rows" if extra else "observer_rows"] += rows


@lru_cache(maxsize=1)
def cuda_kernels():
    try:
        from . import wu_fast_kernels
    except ImportError:
        return None
    return wu_fast_kernels


def expand_draws(plans, mass):
    """Optional CUDA path for frozen observation fields only."""
    if (
        not enabled("FUSED_DRAWS")
        or plans.dtype != torch.int16
        or mass.dtype != torch.float32
        or mass.requires_grad
        or plans.shape != (*mass.shape, 4)
        or plans.device != mass.device
        or not plans.is_contiguous()
        or not mass.is_contiguous()
    ):
        return None
    kernels = cuda_kernels()
    if kernels is None or not hasattr(kernels.tl, "div_rn"):
        return None
    result = kernels.expand(plans, mass)
    _calls["fused_draw_faces"] += mass.numel()
    return result


def gathered(rows):
    _calls["fused_gather_rows"] += rows


def skip_rollin_ties(n):
    _calls["rollin_ties_skipped"] += n


def joint_rollin(rows):
    _calls["rollin_joint_rows"] += rows


def separate_rollin(rows, reason, *, frozen_reader):
    _calls[f"rollin_{reason}_rows"] += rows
    if frozen_reader:
        _calls["rollin_no_reader_grad_rows"] += rows


def stats():
    return dict(_calls)


def measurements(before, plan, rollin=None):
    result = {key: value - before.get(key, 0) for key, value in _calls.items()}
    if getattr(plan, "token_capacity", 0):
        result.update(token_slots=plan.token_slots, token_capacity=plan.token_capacity)
    for group, batch in (("", plan), ("rollin_", rollin)):
        if not hasattr(batch, "trim_capacity") or not batch.trim_capacity.any():
            continue
        for i, name in enumerate(TRIM_FIELDS):
            result[f"{group}trim_{name}_capacity"] = int(batch.trim_capacity[i])
            result[f"{group}trim_{name}_slots"] = int(batch.trim_slots[i])
    return result


@lru_cache(maxsize=1)
def _select_flash():
    import torch.nn.attention as attn

    name = os.getenv("WU_FLASH_IMPL", "native")
    if name != "native":
        if name not in ("FA3", "FA4") or not hasattr(
            attn, "activate_flash_attention_impl"
        ):
            raise ValueError(
                "WU_FLASH_IMPL requires native or a PyTorch build with FA3/FA4 registration"
            )
        attn.activate_flash_attention_impl(name)
        if attn.current_flash_attention_impl() != name:
            raise RuntimeError(f"Could not activate WU_FLASH_IMPL={name}")
    print(f"WU SDPA FlashAttention ({name}) BF16", flush=True)


def mixed(x):
    return x.is_cuda and enabled("BF16")


def fused(x):
    return mixed(x) and enabled("FLASH")


def precision(x):
    return (
        torch.autocast(x.device.type, dtype=torch.bfloat16)
        if mixed(x)
        else nullcontext()
    )


class Visibility:
    """Compact distinct public re-evaluations while the observer runs.

    Only the two batch lengths go to the host. Lookups stay in action order,
    including repeated waits and all legal cuts for one pending riichi.
    """

    def __init__(self, choices, rows):
        from . import wu_review
        from . import yaku_distance as yd

        parent = self.parent = (rows[..., yd.PARENT] - 1).clamp_min(0)
        mode = rows[..., yd.MODE]
        quote = (mode == yd.RON) | (mode == yd.TSUMO)
        self.eligible = quote & (choices[..., 0].gather(1, parent) == 1)
        present = torch.zeros_like(choices[..., 0])
        present.scatter_add_(1, parent, self.eligible.to(present.dtype))
        post = (present > 0).flatten()
        pending = (choices[..., 1] == 1).any(1)
        counts = torch.stack((post.sum(), pending.sum()))
        self.packet = (
            wu_review.stage_report(counts) if counts.is_cuda else (None, counts)
        )
        self.keys = (~post).int().argsort(stable=True)
        self.pre = (~pending).int().argsort(stable=True)
        self.inverse = (
            (post.long().cumsum(0) - 1).clamp_min_(0).view_as(present).gather(1, parent)
        )

    def indices(self):
        from . import wu_review

        event, counts = self.packet
        if event is not None:
            wu_review.wait_report(event, "visibility_wait_ns")
        n, m = counts.tolist()
        return self.keys[:n], self.pre[:m]

    def write(self, result, pred, rows, pre, post):
        from . import yaku_distance as yd

        wait = (rows[..., yd.WAIT] - 1) % 34
        result[..., 0] = self.eligible
        result[..., 1] = torch.where(self.eligible, pred[self.inverse, 0], 0)
        result[..., 2] = torch.where(self.eligible, pred[self.inverse, 1 + wait], 0)
        if len(pre):
            prior = result.new_zeros((len(result), 34))
            prior.index_copy_(0, pre, pred[post:, 1:].to(result.dtype))
            result[..., 4] = torch.where(
                self.eligible, prior.gather(1, wait) * result[..., 3], 0
            )
        return result


def owners(events):
    ids = events[..., 5].masked_fill(events[..., 6] == 0, -1)
    fixed = torch.arange(-1, 4, device=events.device).expand(len(events), -1)
    return torch.cat((fixed, ids), 1)


def seat_factors(owner, *, faces=0, hand=0):
    """Low-rank form of seat_history_mask, including the shared public keys.

    A reader blocks every owned key with a different owner. Public readers
    additionally block ALL face keys, including their own seat's queries.
    """
    seats = torch.arange(4, device=owner.device)
    if hand:
        # Hand rows may read each other and common unowned events only.
        owner = F.pad(owner, (0, hand), value=-1)
    if faces:
        prefix = seats.repeat_interleave(faces).expand(len(owner), -1)
        owner = torch.cat((prefix, owner), 1)
    match = owner[..., None] == seats
    q, k = ~match, match
    if faces:
        public = torch.arange(owner.size(1), device=owner.device) >= 4 * faces
        public = public[None, :, None].expand(len(owner), -1, -1)
        q = torch.cat((q, public), -1)
        k = torch.cat((k, ~public), -1)
        if hand:
            pos = torch.arange(owner.size(1), device=owner.device)[None, :, None]
            concealed = (pos >= owner.size(1) - hand).expand(len(owner), -1, 1)
            # Only rival face/summary blocks and the hand see private keys.
            blocked = (pos < faces) | (public & ~concealed)
            q = torch.cat((q, blocked), -1)
            k = torch.cat((k, concealed), -1)
    return q[:, None], k[:, None]


def private_factors(tokens, group):
    positions = torch.arange(3 * group, device=tokens.device) // group
    face = positions[:, None] == torch.arange(3, device=tokens.device)
    return (~face)[None, None], F.pad(face, (0, 0, 0, tokens.size(1) - len(face)))[
        None, None
    ]


def pair_readout(factors):
    """Seven coordinates for the opening public mask or final face read.

    Every non-private query rejects at least three of the four seat bits.
    Marking private keys with all four thus blocks them without a dedicated
    coordinate. Private queries have zero seat bits and keep their own three
    scope coordinates. At final readout there are no history queries left.
    """
    q, k = factors
    seats = k[..., :4] | k[..., -4:-3]
    return torch.cat((q[..., :4], q[..., -3:]), -1), torch.cat((seats, k[..., -3:]), -1)


def pair_history(factors):
    """Six coordinates when each rival pair sees its own faces and river.

    Rival ownership of a public key is identical in the two masks. Only
    private queries use the last three columns. Fold them into seats 1-3
    and retain both one-way restrictions on face and private keys.
    """
    q, k = factors
    return (
        torch.cat((q[..., :1], q[..., 1:4] | q[..., -3:], q[..., 4:6]), -1),
        torch.cat((k[..., :1], k[..., -3:], k[..., 4:6]), -1),
    )


def member_factors(links, heads, length):
    """Factor the symmetric option/hand relation as [U,V] @ [V,U].T."""
    b, k, hand = links.shape
    options = torch.eye(k, device=links.device, dtype=heads.dtype).expand(b, -1, -1)
    u = F.pad(options, (0, 0, hand, length - hand - k))
    v = F.pad(links.transpose(1, 2).to(heads.dtype), (0, 0, 0, length - hand))
    return (
        torch.cat((u, v), -1)[:, None] * heads[None, :, None, None],
        torch.cat((v, u), -1)[:, None],
    )


def _bias(prior, d):
    if prior.dtype == torch.bool:
        return prior.float() * -1e6
    return (prior.float() * sqrt(d)).masked_fill(prior.isneginf(), -1e6)


def _packed(projected, prior, count, suffixes=None, factors=None):
    # Only shared across layers of one forward. The prefix length changes
    # at readout, but K/V and the per-token padding bias cover the full table.
    d = projected.size(-1)
    key = (prior, d, projected.dtype, factors)
    suffix = suffixes.get(key) if suffixes is not None else None
    if suffix is None:
        bias = _bias(prior, d).to(projected.dtype)
        if factors is None:
            extra = torch.stack(
                (torch.ones_like(bias), bias, torch.zeros_like(bias)), 2
            )
            extra = extra[..., None]
        else:
            # Seat isolation is identical for every head. Build these narrow
            # coordinates once before broadcasting, keeping the K/V rows even
            # when the last layer only reads a prefix of Q.
            query, keys = factors
            query = query[:, 0]
            if query.size(1) < prior.size(1):
                query = F.pad(query, (0, 0, 0, prior.size(1) - query.size(1)))
            q = (query * -1e6).to(bias.dtype).expand(len(bias), -1, -1)
            k = keys[:, 0].to(bias.dtype).expand(len(bias), -1, -1)
            q = F.pad(q, (1, 0), value=1)
            k = torch.cat((bias[..., None], k), -1)
            extra = torch.stack((q, k, torch.zeros_like(k)), 2)
        suffix = F.pad(extra.unsqueeze(3), (0, -(d + extra.size(-1)) % 8))
        if suffixes is not None:
            suffixes[key] = suffix
    packed = torch.cat(
        (projected, suffix.expand(-1, -1, -1, projected.size(3), -1)), -1
    )
    q, k, v = packed.unbind(2)
    return q[:, :count].transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


def _augment(q, k, v, prior, factors):
    """Encode the additive logit terms in extra dot-product coordinates.

    Retain the original scale. Use a finite sentinel that underflows masked
    softmax weights to zero in FP32, avoiding 0 * inf in Flash backward.
    WU always has a visible round key. No dense [B,H,T,T] mask is materialized.
    """
    b, h, n, d = q.shape
    m = k.size(2)
    bias = _bias(prior, d)
    qs = [q, q.new_ones(b, h, n, 1)]
    ks = [k, bias[:, None, :, None].to(q.dtype).expand(b, h, m, 1)]
    extra = 1
    if factors is not None:
        query, key = factors
        extra += query.size(-1)
        factor = -1e6 if query.dtype == torch.bool else sqrt(d)
        qs.append((query * factor).to(q.dtype).expand(b, h, n, -1))
        ks.append(key.to(q.dtype).expand(b, h, m, -1))
    pad = -(d + extra) % 8
    if pad:
        qs.append(q.new_zeros(b, h, n, pad))
        ks.append(k.new_zeros(b, h, m, pad))
    return torch.cat(qs, -1), torch.cat(ks, -1), F.pad(v, (0, extra + pad))


def _flash(q, k, v, scale):
    # sdpa_kernel(FLASH_ATTENTION) changes process-wide flags on some builds.
    # During practice, a different replica may be executing OutcomeReader's
    # masked MHA at the same time. Scope Flash to this unmasked op instead.
    # _augment has already aligned the head width and encoded the mask.
    with _dispatch:
        _select_flash()
    result = torch.ops.aten._scaled_dot_product_flash_attention(
        q, k, v, dropout_p=0.0, is_causal=False, scale=scale
    )[0]
    _calls["flash_calls"] += 1
    return result


def attention(module, tokens, prior, count, factors=None, *, suffixes=None):
    # All three projections share their input. Project just once even on
    # prefix readout, keeping the full key/value gradients.
    b, length, width = tokens.shape
    heads = module.num_heads
    d = width // heads
    projected = F.linear(tokens, module.in_proj_weight, module.in_proj_bias)
    # Unbind along the projection's native dimension so backward stacks
    # gradients directly in linear's [batch, length, 3, heads, d] layout.
    projected = projected.view(b, length, 3, heads, d)
    if enabled("PACKED_QKV") and (
        factors is None
        or all(f.dtype == torch.bool and f.size(1) == 1 for f in factors)
    ):
        q, k, v = _packed(projected, prior, count, suffixes, factors)
    else:
        q, k, v = (x.transpose(1, 2) for x in projected.unbind(2))
        if factors is not None:
            factors = factors[0][:, :, :count], factors[1]
        q, k, v = _augment(q[:, :, :count], k, v, prior, factors)
    if tokens.is_cuda:
        result = _flash(q, k, v, 1 / sqrt(d))
    else:
        result = F.scaled_dot_product_attention(q, k, v, scale=1 / sqrt(d))
    result = result[..., :d].transpose(1, 2).reshape(b, count, width)
    return module.out_proj(result)


def outcome_attention(module, query, memory, allowed):
    """OutcomeReader has one legal memory mask shared by its four heads."""
    b, n, width = query.shape
    heads = module.num_heads
    depth = width // heads
    weight, bias = module.in_proj_weight, module.in_proj_bias
    q = F.linear(query, weight[:width], bias[:width]).view(b, n, heads, depth)
    kv = F.linear(memory, weight[width:], bias[width:])
    k, v = kv.view(b, memory.size(1), 2, heads, depth).unbind(2)
    delta = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=allowed[:, None],
    )
    return module.out_proj(delta.transpose(1, 2).reshape(b, n, width))


def _tail(x, update, norm_w, norm_b, eps, w1, b1, w2, b2):
    selected = x + update
    z = F.layer_norm(selected, (norm_w.size(0),), norm_w, norm_b, eps)
    return selected + F.linear(F.gelu(F.linear(z, w1, b1)), w2, b2)


@lru_cache(maxsize=1)
def _compiled_tail():
    # One tensor-only graph shared by all pre-norm blocks. Keep sampling,
    # variable option counts, NCCL and the optimizer outside the graph.
    print("WU torch.compile  FFN·잔차·정규화 첫 그래프 준비", flush=True)
    return torch.compile(_tail, dynamic=True, fullgraph=True)


def block(layer, x, prior, count, factors=None, *, suffixes=None):
    """WU pre-norm, zero dropout, GELU. Residuals stay in FP32."""
    with precision(x):
        update = attention(
            layer.self_attn, layer.norm1(x), prior, count, factors, suffixes=suffixes
        )
        use_compile = x.is_cuda and enabled("COMPILE") and torch.is_grad_enabled()
        tail = _compiled_tail() if use_compile else _tail
        result = tail(
            x[:, :count],
            update,
            layer.norm2.weight,
            layer.norm2.bias,
            layer.norm2.eps,
            layer.linear1.weight,
            layer.linear1.bias,
            layer.linear2.weight,
            layer.linear2.bias,
        )
        if use_compile:
            _calls["compiled_ffn_calls"] += 1
        return result
