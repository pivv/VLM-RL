"""Check live and roll-in padding against the original WU learner."""

import os

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments import mahjong_mixed as mixed
from experiments import mahjong_ppo as ppo
from vlm_rl.envs.mahjong import draw_recovery, wu_fast, wu_rollout
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.wu_minibatch import DeviceBatches

from .test_full_hand import called
from .test_riichi_kan import READY, deal
from .test_wu_ftt import setup
from .test_wu_scale import build


def _bank(groups):
    capture = wu_rollout.Capture()
    data, rows = [], []
    offset = 0
    for fields in groups:
        packet, layout = capture.pack(fields)
        sizes = [fields[i].size(1) for i in (1, 2, 7, 16, 17)]
        for _ in packet:
            rows.append((offset, layout, *sizes))
            offset += packet.size(1)
        data.append(packet.flatten())
    return wu_rollout.Bank(
        torch.cat(data), np.array(rows), np.array(capture.layouts), capture.schema
    )


def _batches(bank, nonzero=None):
    plan = DeviceBatches([], bank.data.device, labels=False, banks=[bank])
    torch.manual_seed(298)
    return list(plan.batches([1, 2, 2], nonzero=nonzero))


@pytest.fixture(scope="module")
def policy():
    torch.manual_seed(868)
    config = ppo.training_config(build(setup("--ftt-model")))
    return mixed.policy_from_config(config).eval()


@pytest.fixture(scope="module")
def inputs(policy):
    views = [called(k).observation for k in ("chi", "pon", "chakan", "daiminkan")]
    views.append(deal(READY, [23]).observation)
    return [policy._inputs([v]) for v in views]


def test_minibatch_trimming_keeps_shuffled_decisions(policy, inputs, monkeypatch):
    bank = _bank(inputs)
    # Exercise the same packed attention path on CPU.
    monkeypatch.setenv("WU_PACKED_QKV", "1")
    monkeypatch.setenv("WU_BUCKETS", "1")
    monkeypatch.setattr(wu_fast, "fused", lambda x: True)
    monkeypatch.setenv("WU_TRIM_BATCHES", "0")
    before = _batches(bank)
    monkeypatch.setenv("WU_TRIM_BATCHES", "1")
    after = _batches(bank)
    reduced = set()

    def evaluate(x, compact):
        monkeypatch.setenv("WU_COMPACT_PAIRS", str(int(compact)))
        policy.zero_grad(set_to_none=True)
        result = list(policy(x, action_values=True))
        prediction = policy(x, observer_only=True)[-1].logits
        result.append(prediction)
        sum(y[torch.isfinite(y)].square().mean() for y in result).backward()
        return [y.detach() for y in result], {
            k: p.grad for k, p in policy.named_parameters() if p.grad is not None
        }

    for (ids, ref, _), (ix, actual, _) in zip(before, after, strict=True):
        assert torch.equal(ids, ix)
        for i, (expected, value) in enumerate(zip(ref, actual, strict=True)):
            if value.shape != expected.shape:
                assert wu_rollout.WIDTH[i] != 1
                reduced.add(i)
                value = F.pad(
                    value,
                    (0, 0) * (value.ndim - 2) + (0, expected.size(1) - value.size(1)),
                )
            torch.testing.assert_close(value, expected, atol=0, rtol=0)
        expected, grads = evaluate(ref, False)
        output, actual_grads = evaluate(actual, True)
        torch.testing.assert_close(output, expected, atol=5e-6, rtol=1e-5)
        torch.testing.assert_close(actual_grads, grads, atol=5e-6, rtol=1e-5)
    assert {7, 16, 17} <= reduced


@pytest.mark.parametrize("keep", [[], [0, 3], [1, 3, 4]])
def test_compaction_keeps_optimizer_boundaries(inputs, keep, monkeypatch):
    bank = _bank(inputs)
    monkeypatch.setenv("WU_BUCKETS", "1")
    nonzero = torch.zeros(5, dtype=torch.bool)
    nonzero[keep] = True
    monkeypatch.setenv("WU_TRIM_BATCHES", "0")
    before = _batches(bank, nonzero)
    monkeypatch.setenv("WU_TRIM_BATCHES", "1")
    after = _batches(bank, nonzero)
    for ref, new in zip(before, after, strict=True):
        if ref is None:
            assert new is None
        else:
            assert torch.equal(ref[0], new[0])
            assert torch.equal(ref[1][2], new[1][2])
            for i, axis in wu_rollout.WIDTH.items():
                if axis != 1:
                    assert (
                        new[1][i].size(1) >= bank.rows[new[0].numpy(), 2 + axis].max()
                    )


@pytest.fixture
def kernels():
    if os.getenv("TRITON_INTERPRET") == "1":
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    pytest.importorskip("triton")
    return wu_fast.cuda_kernels(), device


def test_fused_draw_fields(kernels, monkeypatch):
    kernel, device = kernels
    monkeypatch.setenv("WU_FUSED_DRAWS", "1")
    torch.manual_seed(43)
    plans = torch.randint(-32768, 32768, (5, 9, 34, 4), dtype=torch.int16)
    plans[0] = 0
    plans[1, :, :, 3] = draw_recovery.RINSHAN | 33
    mass = torch.randint(0, 5, plans.shape[:-1]).float() / 4
    expected = draw_recovery.draw_features(plans, mass)
    x, y = plans.to(device), mass.to(device)
    actual = wu_fast.expand_draws(x, y)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-6, atol=0)
    assert wu_fast.expand_draws(x, y.requires_grad_()) is None
    assert wu_fast.expand_draws(x.transpose(0, 1), y.detach().transpose(0, 1)) is None
    assert kernel.expand(x[:0], y[:0]).shape == expected[:0].shape


def test_fused_gather_keeps_offsets_and_padding(inputs, kernels, monkeypatch):
    kernel, device = kernels
    from experiments.mahjong_wu_joint import combine

    # First and last dispatch contain unequal actual lengths.
    bank = _bank([combine(inputs[:2]), inputs[2], combine(inputs[3:])])
    bank.data = bank.data.to(device)
    monkeypatch.setenv("WU_FUSED_GATHER", "0")
    plan = DeviceBatches([], device, labels=False, banks=[bank])
    (shard,) = plan.shards
    selection = torch.tensor([4, 2, 1, 0, 3], device=device)
    expected = shard.take(selection, False)[1]
    actual = kernel.gather(
        bank.data,
        shard.rows.index_select(0, selection),
        shard.offset,
        shard.sizes,
        shard.column,
        shard.local,
    )
    assert torch.equal(actual, expected)
    dims = kernel.lengths(bank.data, shard.rows, shard.offset, shard.sizes, PAD_HAND)
    for sizes, x in zip(dims.tolist(), inputs, strict=True):
        for i, n in zip((1, 7, 16, 18), sizes, strict=True):
            assert not x[i][:, n:].any()
            assert n <= x[i].size(1)


@pytest.mark.parametrize("hand", [14, 18])
def test_compact_pair_attention_keeps_privacy_and_gradients(hand):
    from vlm_rl.envs.mahjong.opponent_tiles import TileReader

    torch.manual_seed(180)
    events = torch.randint(0, 4, (2, 35, 12))
    events[:, ::4, 6] = 0
    owner = wu_fast.owners(events)
    group = 35
    n, length = 4 * group, 3 * (hand + 1)
    opening = TileReader._personal_factors(
        wu_fast.seat_factors(owner), 0, length, TileReader.seat_limits(events, 0, hand)
    )
    complete = TileReader._personal_factors(
        wu_fast.seat_factors(owner, faces=group),
        n,
        length,
        TileReader._pair_limits(events, group, hand),
    )
    q, k = complete
    river = F.pad(events[..., 0] == 2, (n + length + 5, 0))[:, None, :, None]
    last = q, torch.cat((k[..., :-3] & ~river, k[..., -3:]), -1)
    attn = torch.nn.MultiheadAttention(32, 4, batch_first=True)
    for original, packed, prefix in (
        (opening, wu_fast.pair_readout(opening), opening[0].size(2)),
        (complete, wu_fast.pair_history(complete), q.size(2)),
        (last, wu_fast.pair_readout(last), n + 3),
    ):

        def blocked(pair, prefix=prefix):
            a, b = pair
            return (a[:, :, :prefix].float() @ b.float().transpose(-1, -2)) > 0

        assert torch.equal(blocked(original), blocked(packed))
        assert packed[0].size(-1) <= 7
        x = torch.randn(2, original[0].size(2), 32, requires_grad=True)
        pad = torch.rand(x.shape[:2]) < 0.1
        pad[:, -40] = False
        ref = wu_fast.attention(attn, x, pad, prefix, original)
        actual = wu_fast.attention(attn, x, pad, prefix, packed)
        torch.testing.assert_close(actual, ref, atol=2e-6, rtol=1e-5)
        grad = torch.randn_like(ref)
        args = (x, *attn.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(actual, args, grad),
            torch.autograd.grad(ref, args, grad),
            atol=2e-5,
            rtol=2e-5,
        )


@pytest.mark.parametrize("preview", [False, True])
def test_group_ready_jobs_only_if_all_padding_costs_improve(monkeypatch, preview):
    from types import SimpleNamespace

    from experiments import mahjong_wu_joint as joint

    monkeypatch.setenv("WU_COLLECT_SHAPE_PACK", "1")
    monkeypatch.setenv("WU_COLLECT_GRAPH", "0")
    monkeypatch.setenv("WU_PRISM_OVERLAP", "1")

    def request(length, plans, live=False):
        routing = ([0] * 5 + [12, 18, 3, plans, length],)
        tensors = [None] * 21
        for i, n in zip((1, 2, 7, 16, 17), (length, 12, 18, 3, plans), strict=True):
            tensors[i] = torch.zeros(2, n)
        return joint.Request(
            None,
            SimpleNamespace(routing=routing),
            None,
            live=live,
            obs=SimpleNamespace(linked_inputs=tensors),
        )

    def arrange(jobs):
        groups = joint.bounded(jobs, lambda j: 2, cap=4, preview=preview)
        return [
            [next(i for i, original in enumerate(jobs) if original is j) for j in group]
            for group in groups
        ]

    a, b, c, d = request(70, 17, True), request(25, 3), request(68, 16), request(24, 2)
    assert arrange([a, b, c, d]) == [[0, 2], [1, 3]]
    # Trading history slots for additional 34-face plans is disallowed.
    assert arrange([a, request(25, 17), request(68, 2), d]) == [[0, 1], [2, 3]]
    monkeypatch.setenv("WU_PRISM_OVERLAP", "0")
    assert arrange([a, b, c, d]) == [[0, 1], [2, 3]]


def test_ppo_component_times_are_nested(monkeypatch):
    from experiments.mahjong_wu_profile import learner_detail, trim_text
    from vlm_rl.envs.mahjong import latency

    clock = iter(range(20))
    monkeypatch.setattr(latency, "perf_counter", lambda: next(clock))
    x = torch.zeros(1)

    @latency.component("draw_encoder")
    def work(module, value):
        return value

    timer = latency.LearnerTimer(x, 32)
    timer.mark()
    with timer.forward_detail():
        timer.detail.mark(x)
        assert work(None, x) is x
        timer.detail.mark(x, "actor")
    timer.mark("forward")
    timer.mark("step")
    data = timer.report(32)
    assert data["detail_ms_per_step"] == {"actor": 3000, "draw_encoder": 1000}
    assert data["ms_per_step"]["forward"] == 5000
    assert "쯔모 전망 1000.0ms" in learner_detail(data)
    assert trim_text({}) == ""
    text = trim_text(
        {
            "trim_draws_capacity": 100,
            "trim_draws_slots": 81,
            "rollin_trim_history_capacity": 100,
            "rollin_trim_history_slots": 50,
        }
    )
    assert "19.0%" in text and "롤인" in text and "50.0%" in text
