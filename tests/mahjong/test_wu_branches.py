"""End-to-end comparisons for the joint PRISM scheduler and sparse PPO actor."""

from collections import Counter
from functools import partial

import numpy as np
import pytest
import torch

from experiments import mahjong_counterfactual as cf
from experiments.mahjong_wu_graph_probe import fixture, flags
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import (
    latency,
    wt_batch,
    wu_fast,
    wu_rollin,
    wu_rollout,
    wu_table,
)
from vlm_rl.envs.mahjong.wu_minibatch import DeviceBatches

from .test_t_inputs import policy


def _roots():
    for seed, remaining, width in [
        (710, 11, 3),
        (811, 4, 4),
        (912, 7, 2),
        (1013, 5, 3),
        (1114, 6, 7),
    ]:
        t = Table((), seed, 169)
        while (
            t.observation.remaining > remaining
            or len(t.choices) < width
            or t.choices[0].kind != "discard"
        ):
            t.play(0)
        yield cf.Root(
            seed,
            seed,
            "discard",
            tuple(range(width)),
            wu_table.Lane.from_table(t),
            seed + 19,
        )


@torch.inference_mode()
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_joined_prism_preserves_settlements_and_rollins(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    for flag in (
        "WU_ROLLING_PREVIEW",
        "WU_DEVICE_RNG",
        "WU_LAYOUT_AHEAD",
        "WU_DEVICE_INPUTS",
        "WU_COMPACT_VISIBILITY",
    ):
        monkeypatch.setenv(flag, "1")
    model = policy("WU").to(device)
    roots = list(_roots())

    def run(joined):
        labels, counts = {}, Counter()
        archive = wu_rollin.Archive()
        play = partial(
            cf.trial_batches,
            repeats=2,
            model_for=lambda *_: model,
            predict=cf.infer,
            labels=labels,
            counts=counts,
            paired_walls=True,
            pipeline=True,
            coalesce=True,
            joined=joined,
            rollin=archive,
            rank_labels=True,
            response_labels=True,
        )
        queue = cf.PairedPipeline(
            4, play, repeats=2, sources=len(roots), arm_budget=16, joined=joined
        )
        with wt_batch.feature_backend(device), latency.collect() as timer:
            timer.start("prism")
            for root in roots:
                queue.publish([[root]])
                for _ in range(2):
                    queue.tick()
                    queue.flush()
            for _ in range(256):
                if queue.tick(drain=True) is None:
                    break
                queue.flush()
            else:
                pytest.fail("joined PRISM did not drain")
            assert queue.completed == len(roots) and queue.pending_steps == 0
            assert counts["prism_kind.discard.steps"] == counts["branch_steps"]
            assert counts["prism_kind.discard.trials"] == counts["branch_rollouts"]
            if joined:
                assert timer.native["prism_device_steps"] == counts["branch_steps"]
                assert (
                    timer.native["prism_joined_waves"]
                    > timer.native["prism_joined_ticks"]
                )
                assert timer.native["prism_regroups"] >= 2
            bank = archive.finish()
            assert bank is not None
            return labels, counts, bank

    labels, counts, baseline = run(False)
    assert counts["branch_rollouts"] == 2 * sum(len(r.actions) for r in roots)
    assert len(labels["branch", 1114].contrasts()) == 6
    assert counts["prism_response_trials"] == counts["branch_rollouts"]
    trials = np.frombuffer(labels["branch", 1114].response_trials, np.int16).reshape(
        2, 7, 47
    )
    np.testing.assert_array_equal(trials[..., 17], np.tile(np.arange(1, 8), (2, 1)))

    def reject_fork(table):
        pytest.fail("device-only waves must not mirror each PRISM arm in Python")

    monkeypatch.setattr(cf, "fork_table", reject_fork)
    joined, metrics, actual = run(True)
    assert labels == joined
    assert metrics == counts
    # The CPU reference commits the imposed opening immediately. The joined
    # scheduler, like CUDA, issues it in its own tick. Compare by observation,
    # including every actor input, chosen action, log probability and credit.
    n = len(baseline.rows)
    assert len(actual.rows) == n
    rows = [wu_rollout.Row(b, i) for b in (baseline, actual) for i in range(n)]
    fields = wu_rollout.gather(rows, torch.device(device))
    # Preview risk values can differ in the last bit with a different batch
    # size. Match by exact discrete observation, then compare all 21 fields.
    frozen = torch.cat((baseline.frozen, actual.frozen))
    keys = [
        tuple(t.cpu().numpy().tobytes() for t in values)
        for values in zip(
            fields[0], fields[1], fields[2], frozen[:, 0], frozen[:, 2], strict=True
        )
    ]
    first = sorted(range(n), key=keys.__getitem__)
    second = sorted(range(n, 2 * n), key=keys.__getitem__)
    for x in (*fields, frozen):
        torch.testing.assert_close(x[first], x[second], atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_live_prefix_and_visibility(monkeypatch):
    model, batch = fixture()
    prefix = 7
    live = (*batch[:-1], batch[-1][:prefix])
    for kind in ("normal", "practice"):
        monkeypatch.setenv("WU_COMPACT_VISIBILITY", "0")
        expected = model(batch, **flags(kind))
        monkeypatch.setenv("WU_COMPACT_VISIBILITY", "1")
        actual = model(live, _wu_critic_rows=prefix, **flags(kind))
        torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
        torch.testing.assert_close(actual[1], expected[1][:prefix])
        if kind == "normal":
            torch.testing.assert_close(actual[-1], expected[-1][:prefix])
            torch.testing.assert_close(actual[2:-1], expected[2:-1], atol=0, rtol=0)
    with pytest.raises(ValueError, match="prefix"):
        model(batch, _wu_critic_rows=prefix, **flags("normal"))


def test_join_fallback_preserves_order_and_optimizer_boundaries():
    a = (torch.arange(2), (None,) * 21)
    b = (torch.arange(3), (None,) * 21)
    stream = iter([None, a, b, None, b, None, a, None])
    assert wu_rollin.take_joint(stream, 2) == (None, (), None)
    for expected, cause in (([a, b], "split"), ([b], "limit")):
        joint, separate, reason = wu_rollin.take_joint(stream, 2)
        assert reason == cause
        assert joint is None
        assert [next(separate) for _ in expected] == expected
        assert next(separate) is None
    assert wu_rollin.take_joint(stream, 2) == (a, (), None)
    assert list(stream) == []


@pytest.mark.parametrize("ties", [False, True])
def test_rollin_skips_only_zero_loss_rows(monkeypatch, ties):
    n = 37
    monkeypatch.setenv("WU_BUCKETS", "1")
    rows = np.zeros((n, 7), dtype=np.int64)
    rows[:, 0] = np.arange(n) * 33
    rows[:, 2] = np.arange(n) % 32 + 1
    data = torch.zeros(n, 33, dtype=torch.int32)
    data[:, 0] = torch.arange(n)
    bank = wu_rollout.Bank(
        data.flatten(),
        rows,
        np.array([[1, 32]]),
        [(torch.int32, torch.int32, (1,))] * 2,
    )
    plan = DeviceBatches([], torch.device("cpu"), labels=False, banks=[bank])
    ids = torch.arange(n)
    delta = torch.zeros(n) if ties else (ids % 3 - 1).float()
    source = plan, ids % 2, torch.full((n,), -0.8), delta

    def run(compact):
        torch.manual_seed(889)
        monkeypatch.setenv("WU_SKIP_TIES", str(int(compact)))
        w = torch.nn.Parameter(torch.linspace(-0.5, 0.5, n))
        before = wu_fast.stats()

        def actor(batch, actor_only):
            x = w[batch[0][:, 0].long()]
            return (torch.stack([x, -x], 1),)

        stream = wu_rollin.updates(source, 53, 11, 3)
        out = []
        for _ in range(5):
            w.grad = torch.zeros_like(w)
            loss = wu_rollin.accumulate(stream, source, actor, 0.2, 0.03)
            out.append((loss, w.grad))
        if compact:
            assert (
                wu_fast.measurements(before, None)["rollin_ties_skipped"]
                == (delta == 0).sum().item()
            )
        return out

    torch.testing.assert_close(run(True), run(False))
