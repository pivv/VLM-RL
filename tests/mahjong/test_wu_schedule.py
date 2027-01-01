"""Check the WU device path against the scalar objectives without needing CUDA."""

from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_grp as grp
from experiments.mahjong_curriculum import transform_wall
from experiments.mahjong_wu_scale import WU_UTILITY
from experiments.mahjong_wu_schedule import Progress, TrialSchedule, check_history
from vlm_rl import ppo
from vlm_rl.envs.mahjong import wt_batch, wu_table, wu_wall
from vlm_rl.envs.mahjong import wu_rollout as wr
from vlm_rl.rollout import PolicyStep, Rollout


def test_deals_keep_rng_per_table_and_mirror_only_once():
    lanes = [
        wu_table.Lane(130 + i, 169, wall_transform=transform_wall(None, i % 2))
        for i in range(4)
    ]
    pool = wu_wall.WallPool()
    with wt_batch.feature_backend("cpu", True):
        pool.reset(lanes)
        pool.persist([0, 1, 0, 1])
        engine = wu_table.Engine(lanes, pool)
        engine.deal(lanes)
        for ids in ([2, 0, 1], [3, 2], [2], [1, 0, 2, 3]):
            values = pool.advance(torch.tensor(ids))
            for i, row in zip(ids, values, strict=True):
                game = lanes[i]._state.game
                game.rng.shuffle(game.mahjong_tiles)
                if game.wall_transform:
                    game.wall_transform(game.mahjong_tiles, game.rng)
                np.testing.assert_array_equal(game.mahjong_tiles, row[:136])
                np.testing.assert_array_equal(
                    game.rng.get_state()[1], row[136:760].numpy().view(np.uint32)
                )
                assert game.rng.get_state()[2] == row[760].item()


def setup_rows(n):
    tables = {(seed, None): wu_table.Lane(seed, 169) for seed in range(n)}
    for i, t in enumerate(tables.values()):
        t.slot = 2 * i
        t._row = t._snap.tolist()
        t.start_scores = [25000] * 4
        t.turn = 0
    states = torch.zeros((2 * n, 800), dtype=torch.int32)
    states[:, 4:8] = 250
    states[:, 25] = 169
    states[:, 19] = 2
    engine = SimpleNamespace(
        states=states,
        walls=SimpleNamespace(
            slot={t._state.game: i for i, t in enumerate(tables.values())}
        ),
    )
    return engine, tables


@pytest.mark.parametrize("utility", [grp.BONUS, WU_UTILITY])
def test_routing_redeal_no_decision_and_terminal_residual(utility):
    e, tables = setup_rows(2)
    flow = Progress(
        e,
        tables,
        [[1, 0, 0, 0], [0, 1, 0, 0]],
        [[False, True, True, True], [True, False, True, True]],
        grp=grp.PROGRESS,
        utility=utility,
        rank_only=True,
        scale=50,
        single_round=False,
        record=True,
    )
    assert flow.read()[0] == [(1, [(0, None)]), (0, [(1, None)])]
    r = e.states
    r[1, 23:25] = 1
    r[3, 23] = 1
    r[3, 0] = 1
    r[3, 1] = 1
    r[3, 4:8] = torch.tensor([280, 220, 250, 250])
    flow.advance()
    groups, deals, finished = flow.read()
    assert groups == [(1, [(1, None)])] and finished == [(0, None)]
    assert deals == [tables[1, None]]
    delta = flow.settle()
    assert delta[0, 0] > 0 and flow.paid[0].sum() == 0
    assert flow.jobs().tolist() == [[3, 2, 1, -1]]
    assert flow.routes(1).tolist() == [[2, 1]]
    # Another hand finishes on the historical opponent. Seat zero must
    # receive its final residual on its last decision of the preceding hand.
    r[2, 17] = 1
    r[3, 23:25] = 1
    r[3, 4:8] = torch.tensor([220, 280, 250, 250])
    flow.advance()
    assert flow.read() == ([], [], [(1, None)])
    flow.settle()
    cache = wr.Capture()
    cache.lookup[1] = None
    flow.finish({}, cache)
    assert cache.rewards.tolist() == pytest.approx([utility[-1] / 50000])
    records = flow.history(cache)
    assert [row["seed"] for row in records] == [1]
    torch.testing.assert_close(grp.device_examples(cache.grp), grp.examples(records))


def test_settlement_history_allows_only_final_point_roundoff():
    # A native signed score in tenths can be divided by 10 or multiplied
    # by its reciprocal before adding the placement bonus.
    # Pipeline seed 1222. Seat 2 gives -31.7 vs -31.700000000000003.
    scores, uma = (217, -50, -117, -50), (20, 10, -20, -10)
    game = {
        "seed": 1222,
        "length": 8,
        "boundaries": [[1, 0, 25000, 25000, 25000, 25000]],
        "ranks": [1, 2, 4, 3],
        "points": [s / 10 + bonus for s, bonus in zip(scores, uma, strict=True)],
    }
    alt = dict(
        game, points=[s * 0.1 + bonus for s, bonus in zip(scores, uma, strict=True)]
    )
    assert alt != game
    second = dict(game, seed=1223)
    check_history([second, alt], [game, second])
    for field, changed in [
        ("seed", 1234),
        ("length", 4),
        ("ranks", [1, 2, 3, 4]),
        ("boundaries", []),
        ("boundaries", [[1, 0, 24900, 25100, 25000, 25000]]),
        ("points", [game["points"][0] + 0.1, *game["points"][1:]]),
        ("points", [game["points"][0] + 1e-8, *game["points"][1:]]),
        ("points", [float("nan"), *game["points"][1:]]),
    ]:
        with pytest.raises(ValueError, match=f"seed=1222 {field}"):
            check_history([{**game, field: changed}], [game])
    with pytest.raises(ValueError, match="matches"):
        check_history([], [game])


def test_placement_ipc_grades_and_window_resume(tmp_path):
    def rows(i):
        board = [8, 1, 0, 25000, 25000, 25000, 25000]
        return [i, *board, 2, 1, 3, 4, 5.0, 35.0, -15.0, -25.0]

    def game(i):
        return {
            "seed": i,
            "length": 8,
            "boundaries": [rows(i)[2:8]],
            "ranks": rows(i)[8:12],
            "points": rows(i)[12:],
        }

    def path(i):
        bank = wr.Bank(
            torch.empty(0),
            np.empty(0),
            np.empty(0),
            [],
            grp=torch.tensor([rows(i)], dtype=torch.float64),
        )
        return Rollout((PolicyStep(wr.Row(bank, 0), 0, 0, 0, 0),), 0, True, False)

    cfg = dict(grp.SELF_GRP, window=3, held=1, interval=3, epochs=1)
    online = grp.SelfGRP(tmp_path, cfg)
    online.observe({"start": "normal", "grp": [game(1), game(2)]})
    resumed = grp.SelfGRP(tmp_path, cfg, online.state)
    resumed.observe(
        {"start": "normal", "grp": [game(3), game(4)]}, paths=[path(4), path(3)]
    )
    assert resumed.rows[:, 0].tolist() == [2, 3, 4]
    torch.testing.assert_close(
        grp.device_examples(resumed.rows), grp.examples(resumed.state["games"])
    )
    assert resumed.refresh(1)["held_boards"] == 1
    assert "rows" not in resumed.state


def test_gae_uses_device_payments_even_after_path_slicing():
    bank = wr.Bank(
        torch.empty(0),
        np.empty(0),
        np.empty(0),
        [],
        rewards=torch.tensor([0.5, 2.0, -1.0], dtype=torch.float64),
    )
    steps = [PolicyStep(wr.Row(bank, i), 0, 0.0, 0.0, 0.0) for i in (2, 0, 1)]
    paths = [
        Rollout(tuple(steps[:2]), 3, False, True),
        Rollout(tuple(steps[2:]), 0, True, False),
    ]
    payments = wr.payments(steps, "cpu")
    adv, _, td = ppo.rollout_targets(
        paths,
        steps,
        ppo.PPO(gamma=1, gae_lambda=0.5),
        1,
        device="cpu",
        rewards=payments,
    )
    assert adv.tolist() == [0.75, 3.5, 2.0]
    assert td.tolist() == [2.5, 3.5, 2.0]


@pytest.mark.parametrize("utility", [grp.BONUS, WU_UTILITY])
def test_branch_arms_final_and_continuation(utility):
    engine, tables = setup_rows(2)
    root = SimpleNamespace(seed=9, table=tables[0, None])
    active = [(0, 0, i, t, None) for i, t in enumerate(tables.values())]
    flow = TrialSchedule(engine, active, [root], lambda seed, seat: None)
    state = engine.states
    state[1, 23:25] = 1
    state[3, 23] = 1
    state[3, 0] = 4
    state[3, 4:8] = torch.tensor([220, 280, 250, 250])
    flow.advance()
    assert flow.batches() == ({}, [], 0)
    counts = {"branch_grp_terminal": 0, "branch_grp_predicted": 0}
    sums, gaps = flow.outcomes(grp.PROGRESS, True, utility, 1, counts)
    assert sums == [[0, -3000]]
    assert gaps == [[utility[-1] / 2 - utility[0]]]
    assert list(counts.values()) == [1, 1]
    _, report = flow.outcomes(
        grp.PROGRESS,
        True,
        utility,
        1,
        counts,
        deferred=True,
        with_cost=True,
        rank_labels=True,
    )
    assert report[0, 4] == 3  # fourth after the hand, match still unfinished
    state[3, 24] = 1
    state[3, 4:8] = 250
    state[3, 1] = 1
    _, report = flow.outcomes(
        None,
        False,
        grp.BONUS,
        1,
        counts,
        deferred=True,
        with_cost=True,
        rank_labels=True,
    )
    assert report[0, 4] == 7  # tie resolved by initial dealer order
    from vlm_rl.envs.mahjong import placement

    _, full = flow.outcomes(
        None,
        False,
        grp.BONUS,
        1,
        counts,
        deferred=True,
        with_cost=True,
        rank_labels=True,
        all_seat_ranks=True,
    )
    assert full[0, 4] == placement.trial_code([250] * 4, 0, 1, True, True)
    assert int(full[0, 4]) & 7 == 7


def test_trial_routes_keep_wall_indices_when_forced_and_sampled_arms_mix():
    engine, tables = setup_rows(4)
    root = SimpleNamespace(seed=3, table=tables[0, None], actions=(2, 1))
    lanes = [
        (0, i // 2, i % 2, t, [Random(i)] * 4) for i, t in enumerate(tables.values())
    ]
    for i, t in enumerate(tables.values()):
        engine.walls.slot[t._state.game] = i // 2
    schedule = TrialSchedule(engine, lanes, [root], lambda seed, seat: seat)
    assert schedule.arm_jobs([root]).tolist() == [
        [0, 1, 0, 2],
        [2, 3, 0, 1],
        [4, 5, 1, 2],
        [6, 7, 1, 1],
    ]
    engine.states[3, 19] = 1
    engine.states[5, 23] = 1
    engine.states[7, 17] = 1
    schedule.advance()
    _, _, n = schedule.batches()
    assert n == 3
    assert schedule.routes[0].tolist() == [[1, 0]]
    assert schedule.routes[1].tolist() == [[7, 1]]
    assert schedule.forced.tolist() == [[3, 2, 0, 0]]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_device_redeal_preserves_inactive_walls_and_delays_host_commit(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")

    def new():
        lanes = [
            wu_table.Lane(747 + i, 169, wall_transform=transform_wall(None, i % 2))
            for i in range(4)
        ]
        walls = wu_wall.WallPool()
        walls.reset(lanes)
        walls.persist([0, 1, 0, 1])
        return lanes, wu_table.Engine(lanes, walls)

    with wt_batch.feature_backend(device, True):
        expected, original = new()
        original.deal(expected)
        lanes, engine = new()
        ids = torch.arange(4, device=device)
        slots = 2 * ids
        for selected in ([1, 3], [], [2], [0]):
            indexes = torch.tensor(selected, dtype=torch.long, device=device)
            mask = torch.zeros(4, dtype=torch.bool, device=device)
            mask[indexes] = True
            prior = engine.walls.streams.clone()
            engine.auto_deal(slots, ids, mask)
            assert torch.equal(prior[~mask], engine.walls.streams[~mask])
            if not selected:
                continue
            group = [lanes[i] for i in selected]
            mirror = engine.mirror_deals(group, slots[indexes] ^ 1, indexes)
            assert all(t.slot % 2 == 0 for t in group)
            mirror()
        assert torch.equal(engine.walls.streams, original.walls.streams)
        assert torch.equal(
            torch.as_tensor(engine.walls.data), torch.as_tensor(original.walls.data)
        )
        for actual, ref in zip(lanes, expected, strict=True):
            assert actual.slot == ref.slot
            assert actual._row == ref._row
            assert actual.choices == ref.choices


def test_practice_refill_does_not_consume_rng_or_credit_in_queue(monkeypatch):
    monkeypatch.setenv("WU_DEVICE_RNG", "1")
    e, tables = setup_rows(5)
    flow = Progress(
        e,
        tables,
        [[0] * 4] * 5,
        [[True] * 4] * 5,
        grp=None,
        utility=grp.BONUS,
        rank_only=False,
        scale=50,
        single_round=True,
        record=False,
        practice_limit=2,
    )
    rngs = [Random(seed * 4) for seed in range(5)]
    groups, _, _ = flow.read()
    for running, ended in [([0, 1], [1]), ([0, 2], [0, 2]), ([3, 4], [3]), ([4], [4])]:
        assert groups == [(0, [(j, None) for j in running])]
        assert flow.uniforms[running].tolist() == [rngs[j].random() for j in running]
        for j in ended:
            out = int(flow.slots[j]) ^ 1
            e.states[out, 23] = 1
            e.states[out, 4] += 10
        flow.advance()
        groups, deals, done = flow.read()
        assert not deals and done == [(j, None) for j in ended]
        flow.settle()
    assert not groups
    assert flow.count == 7
    assert flow.last[:, 0].tolist() == [3, 2, 4, 5, 7]
    assert flow.paid[:, 0].tolist() == pytest.approx([0.02] * 5)
