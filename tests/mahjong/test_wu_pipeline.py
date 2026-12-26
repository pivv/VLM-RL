"""Device-only supervision and CPU practice starts are disjoint from replay."""

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments import mahjong_fleet as fleet
from experiments import mahjong_ppo as ppo
from experiments import mahjong_replay_pages as pages
from experiments.mahjong_aux_replay import AuxiliaryReplay
from experiments.mahjong_curriculum import pao_table
from experiments.mahjong_wu_args import settings
from vlm_rl.envs.mahjong import wt_batch, wu_link
from vlm_rl.envs.mahjong import wu_rollout as w
from vlm_rl.rollout import PolicyStep, Rollout

from .test_natural_practice import BOUNDARIES
from .test_riichi_kan import READY, deal
from .test_t_inputs import policy
from .test_wu_scale import build, cli


def test_default_fresh_still_learns_and_old_replay_remains():
    cfg = settings(cli(), 8)
    args = build(cfg)
    assert not args.aux_replay and args.opponent_aux and args.defense_prism_from
    assert args.normal_only_predictors and args.q_weight
    assert "aux_replay" not in ppo.training_config(args)
    legacy = cfg.copy()
    legacy.pop("replay_capacity")
    legacy.pop("replay_half_life")
    assert build(settings(cli(), 8, legacy)).aux_replay == 32768
    enabled = build(settings(cli("--replay-capacity", "524288"), 8))
    assert enabled.aux_replay == 524288 and enabled.replay_half_life == 4
    assert ppo.next_practice(args, 1, []) is None
    first = ppo.next_practice(args, 2, [{"boundaries": BOUNDARIES}])
    assert first[1]["start"] != "normal"
    assert first == ppo.next_practice(args, 2, [{"boundaries": BOUNDARIES}])


def test_prism_admission_recency_and_paged_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(pages, "PAGE_SIZE", 8)
    o = policy("WU").encode(deal(READY, [33]).observation)
    ring = AuxiliaryReplay(32, 77, compact=True)
    ring.admissions = 16
    steps = tuple(PolicyStep(replace(o), 0, 0.0, 0.0, 0.0) for _ in range(100))
    sup = {("open", id(s.obs)): np.zeros((4, 3), np.int8) for s in steps}
    for s in steps[:2]:
        sup["branch", id(s.obs)] = object()
    paths = [Rollout(steps, 0.0, True, False)]
    ring.collect(paths, sup)
    assert ring.inserted == 16 and ring.prism.sum() == 2
    old = ring.state_dict(tmp_path)
    ring.collect(paths, sup)
    new = ring.state_dict(tmp_path)
    assert new["pages"][:2] == old["pages"]
    proposal, static, future = ring.sampling(False, 1)
    assert proposal.sum() == pytest.approx(1)
    assert static[ring.prism].sum() == pytest.approx(0.02)
    assert future[:16].sum() == pytest.approx(1 / 3)
    restored = AuxiliaryReplay.restore(new, tmp_path)
    ring.collect(paths, sup)
    restored.collect(paths, sup)
    assert restored.rows == ring.rows
    np.testing.assert_array_equal(restored.prism, ring.prism)
    assert len(AuxiliaryReplay.restore(old, tmp_path).rows) == 16
    next(pages.files(old, tmp_path)).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        AuxiliaryReplay.restore(old, tmp_path)


def test_prepared_and_fresh_match():
    m = policy("WU")
    seeds = [1279, 1280]
    opts = {
        "start": "tenpai",
        "game_type": 169,
        "round_rewards": True,
        "shuffle_opening": True,
        "suit_swap": True,
        "drill_block": 1279,
        "call_offset": None,
        "coverage": None,
        "single_round": True,
        "focus_only": True,
        "contexts": dict(zip(seeds, BOUNDARIES[:2], strict=True)),
    }
    with wt_batch.feature_backend("cpu"):
        data = {"policy": m, "config": {"batch_features": "cpu"}}
        fleet.prepare(data, (seeds, opts, True))
        prepared = data["prepared"][1]
        for seed in seeds:
            assert (seed, None) in prepared[0]
        other = ppo.play(m, seeds, rival=m, prepare_only=True, **opts)
        assert prepared[5:] == other[5:]
        for k, t in other[0].items():
            cached = prepared[0][k]
            assert t.observation == cached.observation
            assert t.log == cached.log
            np.testing.assert_array_equal(
                t._state.game.mahjong_tiles, cached._state.game.mahjong_tiles
            )
    assert pao_table(220264, 169, winds=False, control=True)[0].turn == 0


def test_bank_repad_and_sparse_shard_labels():
    m = policy("WU")
    a = m.encode(deal(READY, [33]).observation)
    b = m.encode(deal(READY, [32]).observation)
    c = w.Capture()
    c.append([a], m._inputs([a]), [0])
    c.append([b, a], m._inputs([b, a]), [0])
    path = Rollout(
        tuple(PolicyStep(o, 0, 0.0, -1.0, 0.0) for o in (b, a)), 0.0, True, False
    )
    bank = c.finish([path])
    payload = fleet.pack(
        "test", [1], [path], {}, {("rank", id(a)): 2}, columns=True, device_rows=True
    )
    labels = {}
    rows, _ = fleet.unpack(payload, "test", [1], labels, bank=bank)
    obs = [s.obs for s in rows[0].steps]
    assert labels["rank", id(obs[1])] == 2
    for x, y in zip(m._inputs([b, a]), m._inputs(obs), strict=True):
        assert torch.equal(x, y) and x.dtype == y.dtype
    with pytest.raises(ValueError, match="codec"):
        fleet.unpack(payload, "test", [1], {})


def test_native_training_rows_and_grads():
    m = policy("WU")
    sup = {}
    c = w.Capture(check=True)
    with wt_batch.feature_backend("cpu"):
        paths, _ = ppo.play(
            m,
            [1279],
            game_type=169,
            supervision=sup,
            rollout_cache=c,
            round_rewards=True,
            window=256,
            compact=True,
            async_review=True,
        )
    bank = c.finish(paths)
    wu_link.validate(bank.truth, paths, sup)
    data = fleet.pack(
        "test", [1279], paths, {}, sup, columns=True, device_rows=True, linked=True
    )
    new = {}
    loaded, _ = fleet.unpack(data, "test", [1279], new, bank=bank)
    assert not new
    ref = copy.deepcopy(m)

    def fit(model, rows, labels):
        torch.manual_seed(44)
        sample = [replace(p, steps=p.steps[:6]) for p in rows]
        return ppo.minibatch_update(
            model,
            torch.optim.Adam(model.parameters(), lr=0.0001),
            sample,
            1,
            64,
            0.95,
            supervision=labels,
            aux_weight=0.1,
            call_weight=0.1,
            q_weight=0.1,
        )

    assert fit(ref, paths, sup) == fit(m, loaded, new)
    for x, y in zip(ref.parameters(), m.parameters(), strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_decline_ankan_then_discard_draw(monkeypatch):
    from vlm_rl.envs.mahjong.call_preview import RISK_WIDTH, requests

    obs = deal([1, 2, 3, 4, 7, 9, 11, 19, 23, 31, 31, 31, 31], [21]).observation
    assert [c.kind for c in obs.choices] == ["pass", "ankan"]
    post = dict(requests(obs))[0]
    choice = next(i for i, c in enumerate(post.choices) if c.tiles == (obs.hand[-1],))
    m = policy("WU")
    monkeypatch.setattr(
        m, "greedy_previews", lambda rows: [(choice, 0, [0.0] * (RISK_WIDTH - 1))]
    )
    with wt_batch.feature_backend("cpu", True):
        (row,) = wt_batch.encode_batch(m, [obs])
    np.testing.assert_array_equal(
        row.draw_faces, m.encode(post, followups={}).draw_faces
    )


def test_parallel_practice_preserves_seed_order_and_catalogue(monkeypatch):
    from experiments import mahjong_wu_practice as prep
    from vlm_rl.envs.mahjong import wu_table

    monkeypatch.setenv("WU_PREP_CPUS", "2")
    assert prep.cpu_count(8) == 2
    monkeypatch.setenv("WU_PREP_CPUS", "0")
    with pytest.raises(ValueError, match="WU_PREP_CPUS"):
        prep.cpu_count(8)
    m = policy("WU")
    first = 220224
    seeds = list(range(first, first + 32 * 8, 8))
    opts = {
        "start": "yaku",
        "game_type": 169,
        "round_rewards": True,
        "suit_swap": True,
        "drill_block": first,
        "focus_only": True,
        "single_round": True,
        "shuffle_opening": True,
        "contexts": {s: BOUNDARIES[s % 3] for s in seeds[:20]},
        "coverage": (seeds[20], 0, 1222),
    }
    data = {"policy": m, "config": {"batch_features": "cpu"}}
    request = (seeds, opts, True)
    fleet.prepare(data, request)
    serial = data["prepared"][1]
    with prep.executor(2) as pool:
        data.update(practice_pool=pool, practice_cpus=2)
        fleet.prepare(data, request)
    prepared = data["prepared"][1]
    assert list(serial[0]) == list(prepared[0])
    assert serial[3:] == prepared[3:]
    for key, original in serial[0].items():
        expected = wu_table.Lane.from_table(original)
        got = prepared[0][key]
        assert expected.observation == got.observation
        assert expected.log == got.log
        np.testing.assert_array_equal(expected._snap, got._snap)
        np.testing.assert_array_equal(
            expected._state.game.mahjong_tiles, got._state.game.mahjong_tiles
        )


def test_paired_pipeline_two_live_waves_and_short_tail():
    from experiments.mahjong_counterfactual import PairedPipeline

    events = []

    def run(roots):
        events.append(("start", roots))
        yield len(roots) * 4
        events.append(("done", roots))

    paired = PairedPipeline(4, run)
    paired.publish(([1], [], []))
    assert paired.advance() is None
    paired.publish(([2, 3], [], [4, 5]))
    assert paired.advance() == paired.advance() == 8
    assert events == [("start", [1, 2]), ("start", [3, 4])]
    assert paired.pending_steps == 16
    assert paired.live_steps == 16
    while paired.advance(drain=True) is not None:
        pass
    assert paired.pending_steps == 0 and paired.completed == 5
    assert [row for key, group in events if key == "done" for row in group] == list(
        range(1, 6)
    )
