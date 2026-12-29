"""Legality, information boundaries and counts for the focused riichi starts."""

from collections import Counter
from types import SimpleNamespace

import pytest

from experiments import mahjong_fleet as fleet
from experiments import mahjong_ppo as ppo
from experiments import mahjong_wu_display as display
from experiments import mahjong_wu_practice as practice
from experiments import mahjong_wu_scale as scale
from experiments.mahjong_curriculum import shanten
from experiments.mahjong_decision_drills import decision_table
from experiments.mahjong_riichi_drills import wait_table
from vlm_rl.envs.mahjong.safety import reserve_faces
from vlm_rl.envs.mahjong.wu_table import Lane

from .test_wu_ftt import setup
from .test_wu_scale import build


def test_matched_openings_use_legal_rivers_and_keep_wait_changes():
    counts = Counter()
    reserves = Counter()
    for group in range(12):
        first = 74950 + group * 8
        starts = {}
        for case in range(8):
            seed = first + case
            t, name, pair = wait_table(seed, 169, first, group * 8 + case)
            o = t.observation
            counts[name] += 1
            if case % 2 or name in ("riichi_3", "riichi_5"):
                original, label, indices = decision_table(
                    seed, 169, "wait_drill", first
                )
                assert (o, name, pair) == (original.observation, label, indices)
                continue
            assert sorted(t._state.game.mahjong_tiles) == list(range(136))
            assert Lane.from_table(t).observation == o
            hold, declare = [t.choices[i] for i in pair]
            assert (hold.kind, declare.kind) == ("discard", "riichi")
            assert hold.tiles == declare.tiles
            assert 3 <= sum(m.seat == o.seat for m in o.history) <= 6
            starts[name] = t

        gap = group % 3 + 1
        control = starts[f"riichi_noten_{gap}"]
        dama = starts["riichi_dama"]
        chase = starts["riichi_chase"]
        o = chase.observation
        (rival,) = [i for i, s in enumerate(o.seats) if s.reached]
        assert rival != o.seat
        assert not any(s.reached for s in dama.observation.seats)
        assert control.observation == dama.observation
        assert dama.observation.hand == o.hand
        assert dama.observation.sticks + 1 == o.sticks
        assert list(dama._state.game.mahjong_tiles) == list(
            chase._state.game.mahjong_tiles
        )
        assert shanten([x // 4 for x in control.board.players[rival].hand]) == gap
        for s, player in enumerate(dama.board.players):
            if s != o.seat:
                assert (shanten([x // 4 for x in player.hand]) == 0) == (s == rival)
        safe = any(reserve_faces(o)[3, x // 4] for x in o.hand)
        reserves[gap, safe] += 1
    assert counts == {
        "riichi_3": 6,
        "riichi_5": 6,
        "wait_change_3": 24,
        "wait_change_5": 24,
        "riichi_dama": 12,
        "riichi_chase": 12,
        "riichi_noten_1": 4,
        "riichi_noten_2": 4,
        "riichi_noten_3": 4,
    }
    assert reserves == {(gap, safe): 2 for gap in (1, 2, 3) for safe in (False, True)}


@pytest.mark.parametrize("task", ["wait_drill", "riichi_drill"])
def test_prefetched_mixed_wait_groups_match_serial_across_worker_splits(task):
    args = build(setup("--ftt-model"))
    jobs = scale.from_config(vars(args))
    index, job = next(
        (i, j) for i, j in enumerate(jobs, 1) if j.task == task and j.offset
    )
    seeds, kw, league = ppo.next_practice(args, index, [])
    assert kw["riichi_offset"] == job.offset
    assert scale.riichi_offset(args, jobs[0]) is None
    flags = {"decision_tokens": True, "action_payments": True}
    policy = SimpleNamespace(rank_utility=(), **flags)
    serial = ppo.play(policy, seeds[:16], prepare_only=True, **kw)
    for group in (seeds[:5], seeds[5:13], seeds[13:16]):
        subset = practice._part(group, fleet.practice_options(kw, group), league, flags)
        for seed in group:
            key = seed, None
            assert subset[0][key].observation == serial[0][key].observation
            assert subset[4][key] == serial[4][key]
            assert subset[7][seed] == serial[7][seed]


def test_opening_declaration_cohort_excludes_later_redeclarations(capsys):
    counts = Counter()
    for first, move in [
        (True, "riichi"),
        (True, "discard"),
        (False, "discard"),
        (True, None),
    ]:
        ppo._riichi_settlement(
            counts,
            {0: (first, True)},
            [{"seat": 0, "kind": move}],
            [{"from": 0}] if move else [],
            exercise="riichi_chase",
        )
    assert counts["riichi.later"] == 2
    display.show_practice_riichi(
        [dict(counts, start="riichi_drill", iteration=1, practice_rounds=4)]
    )
    output = " ".join(capsys.readouterr().out.split())
    assert (
        "상대 선제 리치 첫 선언 3/4 (75.0%) 선언패 방총 33.3% 통과 후 방총 50.0%"
        in output
    )


@pytest.mark.parametrize(
    ("mode", "extra"), [("mixed", 0), ("1.5x", 24000), ("2x", 48000)]
)
def test_riichi_budget_and_elastic_seed_groups(mode, extra):
    def plan(packing):
        return scale.plan(8192, packing=packing, curriculum="spiral", riichi_drill=mode)

    def groups(jobs):
        return [
            (job.offset + i, job.clock, job.seed_offset + i)
            for job in jobs
            if job.task == "riichi_drill"
            for i in range(0, job.size, 3)
        ]

    full = plan("0x4x8")
    resized = plan("0x4x8,10x4x2")
    assert (
        scale.totals(full)
        == scale.totals(resized)
        == {
            "matches": 204800,
            "practice_rounds": 912000 + extra,
        }
    )
    assert groups(full) == groups(resized)
    for phase in range(5):
        tasks = Counter()
        for job in resized:
            if job.phase == phase:
                tasks[job.task] += job.size
                if job.task == "riichi_drill":
                    assert job.offset % 3 == job.size % 3 == 0
        assert tasks["wait_drill"] == 19200
        assert tasks["riichi_drill"] == extra // 5
