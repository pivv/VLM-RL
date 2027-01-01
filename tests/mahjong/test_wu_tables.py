"""Replay the web engine's physical moves through the resident WU state machine."""

from collections import Counter
from random import Random

import pytest
import torch

from experiments.mahjong_curriculum import defense_table, endgame_table, pao_table
from experiments.mahjong_wu_compat import _compare, fixtures, paired_turns, probe_tables
from experiments.mahjong_yaku_drills import CATALOGUE, exercise
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import wt_batch, wu_table, wu_turn, wu_wall

from .test_riichi_kan import READY, added_kan, after_riichi, deal


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ]
)
def device(request):
    with wt_batch.feature_backend(request.param, check=True):
        yield request.param


def imported(tables):
    lanes = [wu_table.Lane.from_table(a) for a in tables]
    walls = wu_wall.WallPool()
    walls.reset(lanes)
    wu_table.Engine(lanes, walls)
    return lanes


def step(pairs, actions):
    wu_turn.play_batch([(b, i) for (_, b), i in zip(pairs, actions, strict=True)])
    for (a, b), i in zip(pairs, actions, strict=True):
        a.play(i)
        _compare(a, b, (a.round, i))
        assert a.previous == b.previous


def test_resident_preflight_and_paired_trials(device):
    probe_tables(device, 1222)
    paired_turns(device, resident=True)


def test_resident_match_and_stale_bank_protection(device):
    refs = [Table((), s, 169, rules=r) for s, r in enumerate(("majsoul", "tenhou"))]
    lanes = [
        wu_table.Lane(s, 169, rules=t.board.rules.name) for s, t in enumerate(refs)
    ]
    wu_wall.deal(lanes)
    walls = wu_wall.WallPool()
    walls.reset(lanes)
    engine = wu_table.Engine(lanes, walls)
    engine.deal(lanes)
    if device == "cuda":
        assert engine.states.is_cuda and walls.data.is_cuda
    rng = Random(17)
    snapshot = lanes[0].fork()
    for _ in range(3000):
        pairs = [(a, b) for a, b in zip(refs, lanes, strict=True) if a.phase != "end"]
        if not pairs:
            break
        starts = []
        for a, b in pairs:
            if a.phase == "round":
                a.deal()
                starts.append(b)
        if starts:
            wu_wall.deal(starts)
            walls.refresh(starts)
            engine.deal(starts)
        for a, b in pairs:
            _compare(a, b, "start")
        step(pairs, [rng.randrange(len(a.choices)) for a, _ in pairs])
    assert all(t.phase == "end" for t in lanes)
    replacement = engine.restart(lanes[0], 12345)
    wu_wall.deal([replacement])
    walls.refresh([replacement])
    engine.deal([replacement])
    _compare(Table((), 12345, 169, rules="majsoul"), replacement, "restart")
    _compare(refs[1], lanes[1], "unrelated table")
    # A PRISM root must survive both bank reuse and subsequent deals.
    branch = snapshot.fork()
    pool = wu_wall.WallPool()
    pool.reset([branch])
    wu_table.Engine([branch], pool)
    step([(Table((), 0, 169, rules="majsoul"), branch)], [0])
    with pytest.raises(ValueError, match="twice"):
        branch.pool.prepare([branch, branch], [0, 0])


def test_scripted_starts_and_async_lane_retirement(device):
    refs = list(fixtures())
    refs.extend(defense_table(i, 169)[0] for i in range(6))
    refs.extend(endgame_table(i, 169, False, i % 3)[0] for i in range(6))
    refs.extend(
        pao_table(1800 + i, 169, winds=bool(i % 2), control=i >= 2)[0] for i in range(4)
    )
    refs.extend(
        exercise(8600 + i, 169, k, early, rules=rules)[0]
        for rules in ("majsoul", "tenhou")
        for early in (False, True)
        for i, k in enumerate(CATALOGUE)
    )
    pairs = list(zip(refs, imported(refs), strict=True))
    rng = Random(123)
    for _ in range(300):
        actions = []
        for a, _ in pairs:
            priorities = [
                j
                for j, c in enumerate(a.choices)
                if c.kind in ("tsumo", "ron", "ankan", "daiminkan", "chakan", "riichi")
            ]
            actions.append(
                rng.choice(priorities) if priorities else rng.randrange(len(a.choices))
            )
        step(pairs, actions)
        pairs = [p for p in pairs if p[0].phase == "play"]
        if not pairs:
            break
    assert not pairs


def test_kan_robbery_and_rinshan(device):
    south = [0, 8, 9, 17, 18, 26, 28, 29, 30, 31, 32, 33, 33]
    refs = [
        after_riichi(27),
        added_kan(),
        after_riichi(27, south=south, rules="majsoul"),
    ]
    pairs = list(zip(refs, imported(refs), strict=True))
    step(pairs, [1] * 3)
    assert [b.choices[1].kind for _, b in pairs] == ["tsumo", "ron", "ron"]
    step(pairs, [1] * 3)


@pytest.mark.parametrize("rules,last", [("tenhou", "ron3"), ("majsoul", None)])
def test_multi_ron_preserves_response_queue(device, rules, last):
    others = []
    for start in (0, 6, 12):
        others.extend([f for f in range(start, start + 6) for _ in range(2)] + [31])
    a = deal([0, 2, 3, 5, 6, 7, 9, 11, 13, 15, 17, 21, 23], [31], others, rules=rules)
    b = imported([a])[0]
    step([(a, b)], [len(a.choices) - 1])
    for seat in (1, 2, 3):
        assert b.turn == seat and b.result is None
        step([(a, b)], [1])
    assert b.result["draw"] == last


def test_initial_draw_selects_highest_fu_for_equal_yakuman(device, monkeypatch):
    # Exercise starts at chihou. Check the transition *into* the offer too.
    play = Table.play

    def advance(a, i):
        b = imported([a])[0]
        play(a, i)
        wu_turn.play_batch([(b, i)])
        _compare(a, b, "first draw")

    monkeypatch.setattr(Table, "play", advance)
    a, _, _ = exercise(8621 + CATALOGUE.index(38), 169, 38)
    assert a.observation.win.fu == 30


@pytest.mark.parametrize(
    "second,change,kan", [(21, False, True), (21, True, False), (20, True, True)]
)
def test_selfplay_hold_and_post_riichi_ankan(monkeypatch, second, change, kan):
    from experiments import mahjong_ppo as ppo

    from .test_t_inputs import policy

    # Hold on red dragon, hold again on the next turn, then declare.
    # Changing 12s to 24s preserves the 3s wait. Changing to 23s does not.
    # South can kan 9s before riichi and must not enter the post-riichi counts.
    draws = [33, 26, 30, 29, second, 32, 30, 29, 33 if change else 28, 32, 30, 29, 27]
    south = [26, 26, 26, 0, 3, 6, 8, 9, 12, 15, 18, 22, 24]
    opening = deal(READY, draws, south)._state.game.mahjong_tiles
    walls = [opening]

    def rig(wall, rng):
        if walls:
            wall[:] = walls.pop()

    def choose(v):
        me = v.seats[v.seat]
        if v.choices[0].kind == "pass":
            return int(kan and me.reached and v.choices[1].kind == "ankan")
        kind, tile = "discard", v.hand[-1]
        if v.seat == v.round_index == v.honba == 0:
            if len(me.discards) == 1 and change:
                tile = next(t for t in v.hand if t // 4 == 18)
            if len(me.discards) == 2:
                kind = "riichi"
        return next(
            i for i, c in enumerate(v.choices) if c.kind == kind and c.tiles == (tile,)
        )

    def predict(model, obs, *args):
        return [(choose(v), 0.0, 0.0, None) for v in obs]

    monkeypatch.setattr(ppo, "transform_wall", lambda *args: rig)
    monkeypatch.setattr(ppo, "encode_batch", lambda model, obs, **kw: list(obs))
    with wt_batch.feature_backend("cpu"):
        _, stats = ppo.play(policy("WU"), [1279], predict=predict)
    assert stats["riichi.choice.closed.hold.redeclaration"] == 1
    assert stats["riichi.hold.same_wait"] == int(second == 21)
    assert stats["riichi.hold.same_hand"] == int(not change)
    assert stats["riichi.hold.same_discard"] == int(change)
    assert stats["offers.ankan"] > stats["riichi.ankan.offers"] == 1
    assert stats["riichi.ankan.taken"] == int(kan)


def test_yao9_counts_distinct_terminals_and_honors_at_offer(monkeypatch):
    from experiments import mahjong_ppo as ppo
    from vlm_rl.envs.mahjong.hands import ORPHANS

    from .test_t_inputs import policy

    # East has a pair of 1m and draws a new orphan for the ninth or tenth kind.
    walls = [
        deal([*ORPHANS[:8], 0, 2, 3, 4, 5], [ORPHANS[8]])._state.game.mahjong_tiles,
        deal([*ORPHANS[:9], 0, 2, 3, 4], [ORPHANS[9]])._state.game.mahjong_tiles,
    ]
    expected = Counter()

    def rig(wall, rng):
        if walls:
            wall[:] = walls.pop(0)

    def choose(v):
        if v.choices[0].kind == "pass":
            if v.choices[1].kind != "yao9":
                return 0
            kinds = sum(any(t // 4 == f for t in v.hand) for f in ORPHANS)
            expected[kinds] += 1
            return int(kinds == 9)
        return next(i for i, c in enumerate(v.choices) if c.kind == "discard")

    def predict(model, obs, *args):
        return [(choose(v), 0.0, 0.0, None) for v in obs]

    monkeypatch.setattr(ppo, "transform_wall", lambda *args: rig)
    monkeypatch.setattr(ppo, "encode_batch", lambda model, obs, **kw: list(obs))
    with wt_batch.feature_backend("cpu"):
        _, stats = ppo.play(policy("WU"), [1279, 1280], predict=predict)
    assert expected[9] and expected[10]
    assert stats["offers.yao9"] == sum(expected.values())
    assert stats["actions.yao9"] == expected[9]
    for n in range(9, 14):
        assert stats[f"offers.yao9.{n}"] == expected[n]
        assert stats[f"actions.yao9.{n}"] == (expected[n] if n == 9 else 0)


@pytest.mark.parametrize("kan", [False, True])
def test_riichi_ankan_prism_compares_both_arms(monkeypatch, kan):
    from experiments import mahjong_ppo as ppo
    from vlm_rl.envs.mahjong.policy import KINDS

    from .test_t_inputs import policy

    # East can kan on the draw following its declaration. Rig only the live
    # opening. Both branch actions must still use the real paired trial code.
    walls = [deal(READY, [33, 32, 30, 29, 27, 15, 20])._state.game.mahjong_tiles]
    labels = {}

    def rig(wall, rng):
        if walls:
            wall[:] = walls.pop()

    def choose(o):
        kind = KINDS[o.offer]
        if kind != "discard":
            return int(kind == "tsumo" or (kan and kind == "ankan"))
        # Cut the drawn tile and declare if possible.
        return max(
            o.choices[:, 0].nonzero()[0],
            key=lambda i: (o.choices[i, 2], o.choices[i, 1]),
        )

    def predict(model, obs, *args, actor_only=False):
        return [(int(choose(o)), 0.0, 0.0, None) for o in obs]

    monkeypatch.setattr(ppo, "transform_wall", lambda *args: rig)
    with wt_batch.feature_backend("cpu"):
        _, stats = ppo.play(
            policy("WU"),
            [1279],
            predict=predict,
            supervision=labels,
            branches_per_match=1,
            prism_selection=True,
            paired_walls=True,
            branch_repeats=2,
        )
    assert stats["riichi.ankan.matches"] == stats["riichi.ankan.eligible"] == 1
    assert (
        stats["prism_selected.riichi_ankan"] == stats["branch_kind.riichi_ankan"] == 1
    )
    assert stats["prism_kind.riichi_ankan.trials"] == 4
    assert stats["prism_kind.riichi_ankan.steps"] > 0
    (pair,) = [p for p in labels.values() if getattr(p, "kind", "") == "riichi_ankan"]
    assert (pair.played, pair.alternative) == (int(kan), int(not kan))
    assert len(pair.trial_gaps) == 2 and not pair.additional
    delta = -pair.gap if kan else pair.gap
    assert stats["riichi.ankan.gap"] == delta > 0
    assert stats["riichi.ankan.better.kan"] == 1


def test_wu_ppo_and_prism_use_resident_transitions(monkeypatch):
    from experiments import mahjong_ppo
    from vlm_rl.envs.mahjong import latency

    from .test_t_inputs import policy

    m = policy("WU")

    def collect(backend):
        with wt_batch.feature_backend(backend), latency.collect() as timer:
            paths, stats = mahjong_ppo.play(
                m,
                [1279, 1280],
                game_type=169,
                start="tenpai",
                single_round=True,
                round_rewards=True,
                supervision={},
                branches_per_match=1,
                prism_selection=True,
                paired_walls=True,
                timer=timer,
                compact=True,
            )
        return (
            [(s.action, s.reward, s.log_prob, s.value) for p in paths for s in p.steps],
            stats,
            timer,
        )

    reference, old, _ = collect(None)

    def forbidden(*args, **kwargs):
        pytest.fail("WU collector or PRISM fell back to scalar table")

    monkeypatch.setattr(Table, "__init__", forbidden)
    monkeypatch.setattr(Table, "play", forbidden)
    monkeypatch.setattr(wu_turn, "prepare", forbidden)
    actual, new, timer = collect("cpu")
    assert actual == reference
    for key in ("env_steps", "branch_pairs", "branch_steps"):
        assert old[key] == new[key] > 0
    assert (
        sum(v["native"]["table_steps"] for v in timer.completed.values())
        == new["env_steps"] + new["branch_steps"] + 2
    )


def test_prism_interleaved_initial_action_waits_for_its_own_report(device):
    from collections import Counter
    from functools import partial

    from experiments import mahjong_counterfactual as cf

    # Both branches win immediately. The initial asynchronous table action
    # must still be committed exactly once, with the right wall's ura.
    table = after_riichi(31, north_draw=20)
    source = wu_table.Lane.from_table(table)
    roots = [cf.Root(i, i, "win", (1, 1), source, 1222 + i) for i in range(3)]
    expected, baseline = {}, Counter()
    cf.evaluate(roots, 2, None, None, expected, baseline, paired_walls=True)
    labels, stats = {}, Counter()
    run = partial(
        cf.trial_batches,
        repeats=2,
        model_for=None,
        predict=None,
        labels=labels,
        counts=stats,
        paired_walls=True,
        pipeline=True,
    )
    pipeline = cf.PairedPipeline(2, run)
    pipeline.publish((roots,))
    assert pipeline.advance() == pipeline.advance() == 4
    assert not labels
    while pipeline.advance(drain=True) is not None:
        pass
    assert labels == expected and stats == baseline
    assert pipeline.completed == 3 and pipeline.pending_steps == 0
    assert table.phase == source.phase == "play"
