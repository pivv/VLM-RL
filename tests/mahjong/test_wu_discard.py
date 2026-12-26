"""Physical WU inputs, transient GPU buffers and independent return traces."""

from dataclasses import replace
from random import Random

import numpy as np
import pytest
import torch

from experiments.mahjong_aux_replay import narrow
from play.mahjong.table import Table
from vlm_rl import ppo
from vlm_rl.envs.mahjong import latency, wt_batch
from vlm_rl.rollout import PolicyStep, Rollout

from .test_t_inputs import policy
from .test_wt_batch import examples


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_fused_batch_preserves_all_inputs_and_after_narrow(backend):
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    m = policy("WU").to(backend).eval()
    rng = Random(1222)
    views = [Table((), 103 + i, 169).observation for i in range(7)]
    t = Table((), 714, 169)
    while t.phase == "play":
        views.append(t.observation)
        t.play(rng.randrange(len(t.choices)))
    views.extend(examples())
    with (
        torch.no_grad(),
        wt_batch.feature_backend(backend, check=True),
        latency.collect() as timer,
    ):
        timer.start("normal")
        rows = wt_batch.encode_batch(m, views)
        assert len(rows.packed_discard.lanes) >= 7
        assert len(rows.packed_discard.lanes) < len(views)
        rows[:] = [narrow(row) for row in rows]
        a = m._inputs(rows)
        assert rows.packed_discard is None
        b = m._inputs(rows)
        assert len(a) == len(b) == 21
        for x, y in zip(a, b, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        # Compare the same full forward on both. Preview reuse is one-shot
        # and otherwise changes the batch size seen by the observer GEMMs.
        for x, y in zip(
            m(tuple(a), action_values=True),
            m(tuple(b), action_values=True),
            strict=True,
        ):
            torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_batch_order_and_replay_cannot_reuse_device_lanes():
    m = policy("WU").eval()
    views = [Table((), i, 169).observation for i in range(4)]
    with torch.no_grad(), wt_batch.feature_backend("cpu", check=True):
        rows = wt_batch.encode_batch(m, views)
        assert rows.packed_discard is not None
        rows.reverse()
        assert rows.packed_discard.take(m, rows) is None
        import pickle

        restored = pickle.loads(pickle.dumps(rows))
        assert not hasattr(restored, "packed_discard")
        for a, b in zip(m._inputs(rows), m._inputs(restored), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("lam", [0.0, 0.95, 1.0])
def test_segmented_advantages_reset_on_every_seat_branch_and_window(device, lam):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    rng = np.random.default_rng(434)
    paths = []
    for i, n in enumerate([3, 0, 1, 12, 256, 2, 71, 12, 29, 16, 45]):
        steps = tuple(
            PolicyStep(None, 0, float(rng.normal()), 0, float(rng.normal()))
            for _ in range(n)
        )
        paths.append(Rollout(steps, float(rng.normal()), i % 2 == 0, i % 2 != 0))
    flat = [s for path in paths for s in path.steps]
    cfg = ppo.PPO(gamma=1, gae_lambda=lam)
    vcfg = replace(cfg, gae_lambda=0.82)
    actual = ppo.rollout_targets(paths, flat, cfg, 0.82, device=device)
    adv = torch.tensor([a for p in paths for a in ppo.gae(p, cfg)])
    returns = torch.tensor([a for p in paths for a in ppo.gae(p, vcfg)])
    expected = (adv, returns, returns + torch.tensor([s.value for s in flat]))
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.cpu(), b, rtol=0, atol=0)


def test_sparse_cuda_archive_layout_without_device(monkeypatch):
    """Use host tensors to check exception remapping on machines without CUDA."""
    from vlm_rl.envs.mahjong import wt_kernels

    original = wt_kernels.run

    def compact(rows, n, device, history, discard):
        result, quotes, (extra, tokens, safety) = original(
            rows, n, device, history, discard
        )
        source = tuple(
            torch.from_numpy(t) for t in (result, quotes, tokens, extra, safety)
        )
        discard.device = torch.from_numpy(discard.raw.ravel())
        valid = discard.archive()
        buf, sizes = discard.compact(rows, n, source, valid)
        data, cost, packed, more, safe = (
            v.numpy() for v in wt_kernels._output_views(buf, *sizes)
        )
        return data, cost, (more, packed, safe)

    monkeypatch.setattr(wt_kernels, "run", compact)
    m = policy("WU").eval()
    starts = [Table((), 1222 + i, 169).observation for i in range(10)]
    with torch.no_grad(), wt_batch.feature_backend("cpu", check=True):
        for views in (starts, starts[:4] + examples() + starts[4:]):
            batch = wt_batch.encode_batch(m, views)
            assert batch.packed_discard is not None
            m._inputs(batch)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_physical_engine_replay_and_riichi(device):
    from vlm_rl.envs.mahjong import wu_turn

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    rng = Random(7005)

    def games():
        return [
            Table((), 786 + i, 169, rules="majsoul" if i % 2 else "tenhou")
            for i in range(6)
        ]

    baseline, actual = games(), games()
    with wt_batch.feature_backend(device, check=True):
        for _ in range(118):
            pairs = []
            for t, u in zip(baseline, actual, strict=True):
                assert (t.phase, t.scores(), t.result) == (
                    u.phase,
                    u.scores(),
                    u.result,
                )
                if t.phase == "end":
                    continue
                if t.phase == "round":
                    t.deal()
                    u.deal()
                assert t.observation == u.observation
                action = next(
                    (
                        i
                        for i, c in enumerate(t.choices)
                        if c.kind
                        in ("ron", "tsumo", "riichi", "ankan", "daiminkan", "chakan")
                    ),
                    rng.randrange(len(t.choices)),
                )
                t.play(action)
                pairs.append((u, action))
            wu_turn.play_batch(pairs)
    for t, u in zip(baseline, actual, strict=True):
        assert t.observation == u.observation
        assert t.result == u.result


def test_private_transition_orphans_pairs_and_call_order():
    from vlm_rl.envs.mahjong import wu_turn
    from vlm_rl.envs.mahjong.hands import ORPHANS

    from .test_riichi_kan import READY, deal

    for faces in (ORPHANS, READY, [1, 1, 2, 2, 8, 8, 12, 12, 16, 16, 21, 21, 23]):
        table = deal(list(faces), [15])
        while table.choices[0].kind == "pass":
            table.play(0)
        for i, c in enumerate(table.choices):
            before = table.observation
            prepared = wu_turn.prepare([table], [i], backend=("cpu", True))
            assert table.observation is before
            assert prepared[id(table)].tile == c.tiles[0]
            if c.kind == "riichi":
                assert prepared[id(table)].waiting


def test_wu_main_training_does_not_request_external_simulator():
    from experiments import mahjong_wu_args

    from .test_wu_scale import cli

    config = mahjong_wu_args.settings(cli(), 2)
    assert not config.get("jax_tables")
    assert "--jax-tables" not in mahjong_wu_args.flags(config)
    with pytest.raises(ValueError, match="original revision"):
        mahjong_wu_args.settings(cli(), 2, {**config, "jax_tables": "gpu"})
