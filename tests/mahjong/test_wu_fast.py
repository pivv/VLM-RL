"""Check the actual WU masks, sparse gradients and varying token widths."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments import mahjong_ppo as ppo
from experiments import mahjong_wu_args as options
from experiments.mahjong_mixed import policy_from_config
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import table_context as tc
from vlm_rl.envs.mahjong import vrpo, wu_fast, wu_rollout, wu_table
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.action_tokens import OutcomeReader
from vlm_rl.envs.mahjong.opponent_tiles import seat_history_mask
from vlm_rl.envs.mahjong.policy import _encoder
from vlm_rl.envs.mahjong.wu_minibatch import DeviceBatches

from .test_wu_scale import build, cli


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_flash_does_not_disable_another_replicas_masked_reader(monkeypatch, device):
    cuda = device == "cuda"
    if cuda and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        pytest.skip("needs CUDA BF16")
    other = "cuda:1" if cuda and torch.cuda.device_count() > 1 else device
    reader = OutcomeReader(16).to(other)
    valid = torch.tensor([[True, True, False]], device=other)
    query = torch.randn(1, 3, 16, device=other, requires_grad=True)
    rows = torch.zeros(1, 4, yd.WIDTH, dtype=torch.long, device=other)
    rows[0, :, yd.PARENT] = torch.tensor([1, 2, 2, 0], device=other)
    expected = reader(query, rows, valid).detach()
    entered, resume = Event(), Event()
    op = torch.ops.aten._scaled_dot_product_flash_attention

    def held(q, k, v, **kwargs):
        entered.set()
        assert resume.wait(15)
        if cuda:
            return op(q, k, v, **kwargs)
        # Only substitute the unavailable CUDA operation on CPU CI.
        return (F.scaled_dot_product_attention(q, k, v, **kwargs),)

    backend = torch.backends.cuda
    flags = (backend.math_sdp_enabled, backend.mem_efficient_sdp_enabled)
    original = [f() for f in flags]
    q = torch.randn(
        1,
        4,
        7,
        40,
        device=device,
        dtype=torch.bfloat16 if cuda else torch.float32,
        requires_grad=True,
    )
    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(torch.ops.aten, "_scaled_dot_product_flash_attention", held)
        future = pool.submit(wu_fast._flash, q, q, q, 32**-0.5)
        try:
            assert entered.wait(15)
            assert [f() for f in flags] == original
            actual = reader(query, rows, valid)
            actual.square().sum().backward()
            assert torch.isfinite(query.grad).all()
        finally:
            resume.set()
        future.result().float().square().mean().backward()
        assert torch.isfinite(q.grad).all()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("keep", [6, 23])
def test_masked_block_matches_dense_attention_and_gradients(keep):
    torch.manual_seed(5)
    layer = _encoder(32, 1).layers[0]
    x = torch.randn(3, 23, 32, requires_grad=True)
    prior = -torch.rand(3, 23) * 3
    prior[:, 17:] = -torch.inf
    member = torch.tensor([1.0, -0.25, 0.5, 0.0], requires_grad=True)
    links = torch.rand(3, 4, 9) > 0.5
    edges = F.pad(links, (0, 14, 9, 10))
    mask = (
        (edges | edges.transpose(1, 2))[:, None] * member[None, :, None, None]
    ).flatten(0, 1)
    expected = tc.read_prefix(layer, x, prior, keep, mask=mask[:, :keep])
    q, k = wu_fast.member_factors(links, member, 23)
    got = wu_fast.block(layer, x, prior, keep, (q[:, :, :keep], k))
    torch.testing.assert_close(got, expected, atol=2e-6, rtol=1e-5)
    grad = torch.randn_like(got)
    grad[:, 17:] = 0
    variables = (x, member, *layer.parameters())
    first = torch.autograd.grad(got, variables, grad)
    second = torch.autograd.grad(expected, variables, grad)
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, atol=5e-6, rtol=1e-5)
    assert not first[0][:, 17:].any()
    assert first[1].abs().sum() > 0


def test_public_isolation_includes_shared_keys_and_seat_summary():
    events = torch.zeros(2, 7, 8, dtype=torch.long)
    events[:, :, 5] = torch.tensor([[2, 0, 1, 3, 1, 3, 2], [1, 2, 3, 0, 0, 2, 2]])
    events[:, :5, 6] = 1
    owners = wu_fast.owners(events)
    q, k = wu_fast.seat_factors(owners)
    blocked = seat_history_mask(events, 1)
    assert torch.equal((q.float() @ k.float().transpose(-1, -2))[:, 0] > 0, blocked)
    group = 35
    q, k = wu_fast.seat_factors(owners, faces=group)
    actual = (q.float() @ k.float().transpose(-1, -2))[:, 0] > 0
    n = group * 4
    assert actual[:, n:, :n].all()
    assert torch.equal(actual[:, n:, n:], blocked)
    assert torch.equal(actual[:, :n, n:], blocked[:, 1:5].repeat_interleave(group, 1))
    seat = torch.arange(4).repeat_interleave(group)
    assert torch.equal(actual[0, :n, :n], seat[:, None] != seat[None])
    q, k = wu_fast.private_factors(torch.empty(2, 140, 8), group)
    private = (q.float() @ k.float().transpose(-1, -2))[0, 0] > 0
    assert torch.equal(private[:, :105], actual[0, 35:n, 35:n])
    assert not private[:, 105:].any()


def test_full_vrpo_predictions_and_precision(monkeypatch):
    args = build(
        options.settings(cli("--critic-mode", "vrpo", "--reader-width", "64"), 2)
    )
    model = policy_from_config(ppo.training_config(args)).eval()
    t = Table((), 1222, 169)
    hidden = vrpo.encode_hands(torch.as_tensor(wu_table.Lane.from_table(t)._snap)[None])
    inputs = (*model._inputs([t.observation]), hidden)

    def run(data):
        return model(
            data,
            action_values=True,
            vector_q=True,
            predictions=True,
            public_predictions=True,
        )

    before = wu_fast.stats()
    ref = run(inputs)
    assert wu_fast.measurements(before, None)["observer_rows"] == 1
    monkeypatch.setattr(wu_fast, "fused", lambda _: True)
    torch.testing.assert_close(run(inputs), ref, atol=4e-6, rtol=1e-5)
    monkeypatch.setattr(wu_fast, "mixed", lambda _: True)
    actor, v, *other = run(inputs)
    assert actor.dtype == v.dtype == other[-1].dtype == torch.float32
    torch.testing.assert_close(
        actor, run((*inputs[:-1], hidden.flip(1)))[0], rtol=0, atol=0
    )
    (
        actor.softmax(-1).square().mean()
        + v.square().mean()
        + other[-1].square().mean()
    ).backward()
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )


def test_buckets_preserve_rows_and_labels_without_padding_the_whole_epoch(monkeypatch):
    monkeypatch.setenv("WU_BUCKETS", "1")
    banks = []
    for n in (12, 13):
        widths = np.arange(1, n + 1) * 4
        rows = np.zeros((n, 7), dtype=np.int64)
        rows[:, 0] = np.arange(n) * 65
        rows[:, 2] = widths
        x = torch.zeros(n, 65, dtype=torch.int32)
        x[:, 0] = torch.arange(n) + 100 * n
        for i, w in enumerate(widths):
            x[i, 1 : w + 1] = x[i, 0] + 1
        schema = [(torch.int32, torch.int32, (1,))] * 2
        banks.append(
            wu_rollout.Bank(x.flatten(), rows, np.array([[1, 64]]), schema, x[:, :1])
        )
    steps = [
        SimpleNamespace(obs=wu_rollout.Row(bank, i))
        for bank in banks
        for i in range(len(bank.rows))
    ]
    data = DeviceBatches(steps, torch.device("cpu"), labels=True)
    ids = []
    truth = torch.cat([b.truth for b in banks])
    expected = torch.cat([b.data.view(-1, 65)[:, 1:53] for b in banks])
    for ix, _, _, _, (first, tokens), labels in data.epoch(8, 4):
        ids.extend(ix)
        assert torch.equal(first, labels) and torch.equal(first, truth[ix])
        assert torch.equal(
            F.pad(tokens.squeeze(-1), (0, 52 - tokens.size(1))), expected[ix]
        )
    assert torch.equal(torch.stack(ids).sort().values, torch.arange(len(steps)))
    assert data.token_slots < data.token_capacity


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_flash_backward_cuda(monkeypatch):
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("requires hardware BF16")
    monkeypatch.setenv("WU_FAST", "1")
    before = wu_fast.stats()
    layer = _encoder(128, 1).cuda().layers[0]
    x = torch.randn(8, 83, 128, device="cuda", requires_grad=True)
    prior = torch.zeros(8, 83, device="cuda")
    prior[:, 70:] = -torch.inf
    fast = wu_fast.block(layer, x, prior, 22)
    target = tc.read_prefix(layer, x, prior, 22)
    torch.testing.assert_close(fast, target, atol=0.025, rtol=0.02)
    fast.square().mean().backward()
    assert not x.grad[:, 70:].any()
    assert wu_fast.stats()["flash_calls"] > before.get("flash_calls", 0)


@pytest.mark.parametrize("keep", [5, 19])
@pytest.mark.parametrize("boolean", [False, True])
def test_packed_qkv_keeps_gradients(monkeypatch, keep, boolean):
    torch.manual_seed(113)
    attn = torch.nn.MultiheadAttention(32, 4, batch_first=True)
    x = torch.randn(3, 19, 32, requires_grad=True)
    padding = torch.arange(19)[None] >= torch.tensor([18, 11, 7])[:, None]
    prior = (
        padding if boolean else (-torch.rand(3, 19)).masked_fill(padding, -torch.inf)
    )
    monkeypatch.setenv("WU_PACKED_QKV", "0")
    old = wu_fast.attention(attn, x, prior, keep)
    monkeypatch.setenv("WU_PACKED_QKV", "1")
    new = wu_fast.attention(attn, x, prior, keep)
    torch.testing.assert_close(new, old)
    grad = torch.randn_like(new)
    params = (x, *attn.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(new, params, grad), torch.autograd.grad(old, params, grad)
    )


@pytest.mark.parametrize("broadcast", [False, True])
def test_packed_seat_readout_keeps_full_memory_and_scope(monkeypatch, broadcast):
    torch.manual_seed(112)
    layer = torch.nn.MultiheadAttention(192, 4, batch_first=True)
    x = torch.randn(3, 23, 192, requires_grad=True)
    padding = torch.arange(23)[None] >= torch.tensor([22, 19, 16])[:, None]
    seats = wu_fast.seat_factors(torch.arange(23).expand(3, -1) % 5 - 1)
    private = wu_fast.private_factors(x, 4)
    masks = (seats, private) if broadcast else (seats, (seats[0], seats[1].roll(1, 2)))
    cache = {}
    for q, k in masks:
        count = min(q.size(2), 12)
        monkeypatch.setenv("WU_PACKED_QKV", "0")
        ref = wu_fast.attention(layer, x, padding, count, (q[:, :, :count], k))
        monkeypatch.setenv("WU_PACKED_QKV", "1")
        out = wu_fast.attention(layer, x, padding, count, (q, k), suffixes=cache)
        torch.testing.assert_close(out, ref)
        delta = torch.randn_like(out)
        args = (x, *layer.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(out, args, delta), torch.autograd.grad(ref, args, delta)
        )
    assert len(cache) == 2


def test_packed_layers_share_only_unchanged_bias(monkeypatch):
    monkeypatch.setenv("WU_PACKED_QKV", "1")
    torch.manual_seed(239)
    layers = _encoder(32, 3).layers
    x = torch.randn(3, 19, 32, requires_grad=True)
    prior = torch.randn(3, 19, requires_grad=True)

    def forward(cache):
        result = x
        for layer, count in zip(layers, (19, 19, 5), strict=True):
            result = wu_fast.block(layer, result, prior, count, suffixes=cache)
        return result

    cache = {}
    expected = forward(None)
    actual = forward(cache)
    assert len(cache) == 1
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.randn_like(expected)
    params = (x, prior, *layers.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(actual, params, grad),
        torch.autograd.grad(expected, params, grad),
    )
    different = prior.detach() * 0
    ref = wu_fast.block(layers[0], x, different, 19)
    torch.testing.assert_close(
        wu_fast.block(layers[0], x, different, 19, suffixes=cache), ref
    )
    assert len(cache) == 2


def test_outcome_attention_shares_action_mask_across_heads():
    torch.manual_seed(152)
    attn = torch.nn.MultiheadAttention(32, 4, batch_first=True)
    x = torch.randn(4, 6, 32, requires_grad=True)
    memory = torch.randn(4, 11, 32, requires_grad=True)
    allowed = torch.rand(4, 6, 11) > 0.7
    allowed[:, :, 0] = True
    old = attn(
        x,
        memory,
        memory,
        attn_mask=(~allowed).repeat_interleave(4, 0),
        need_weights=False,
    )[0]
    new = wu_fast.outcome_attention(attn, x, memory, allowed)
    grad = torch.randn_like(old)
    params = (x, memory, *attn.parameters())
    torch.testing.assert_close(new, old)
    torch.testing.assert_close(
        torch.autograd.grad(new, params, grad), torch.autograd.grad(old, params, grad)
    )
