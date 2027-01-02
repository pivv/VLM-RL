"""Ordinary WU hand settlements and exposure at executed PRISM decisions."""

from types import SimpleNamespace

from experiments import mahjong_wu_kan as kan
from experiments import mahjong_wu_monitor as monitor
from vlm_rl.envs.mahjong import wt_batch, wu_turn

from .test_riichi_kan import added_kan, after_riichi
from .test_wu_tables import imported


def lane(indicators, *, honba=0, reached=(), wins=(), delayed=False):
    row = [0] * 306
    row[10] = len(indicators) - 1 + int(delayed)
    row[11] = len(indicators)
    row[12 : 12 + len(indicators)] = indicators
    for s in reached:
        row[57 + 28 * s] = 4
    return SimpleNamespace(
        _row=row,
        turn=0,
        round=3,
        honba=honba,
        log=[],
        result={"wins": wins, "draw": None if wins else "exhaustive"},
    )


def root(table):
    return SimpleNamespace(seed=1, table=table)


def test_coverage_by_public_state_and_final_kan_count():
    study = kan.Study()
    early = lane([12, 48])
    me = lane([12, 48, 13], reached=[0])
    other = lane([12, 48, 13], reached=[2])
    late = lane([12, 48, 13, 20], reached=[2])
    for table in (early, me, other, late):
        study.decision(1, table)
    study.settle(1, late, range(4))
    # Same round, different honba. An earlier decision must not count.
    first = lane([12, 48], honba=1)
    second = lane([12, 48, 84], honba=1)
    study.decision(1, first)
    study.decision(1, second)
    study.settle(1, second, range(4))
    c = study.report([root(early), root(me), root(other), root(first)])
    assert c["kan.hands"] == 2
    assert c["kan.3.eligible"] == 1 and c["kan.3.covered"] == 0
    assert c["kan.2.eligible"] == 1 and c["kan.2.covered"] == 0
    assert c["kan.multi.choices"] == 4 and c["kan.multi.eligible"] == 2
    assert c["kan.multi.roots"] == 2 and c["kan.multi.covered"] == 1
    assert c["kan.riichi.choices"] == 2 and c["kan.riichi.roots"] == 1
    assert c["kan.stacked.hands"] == c["kan.stacked.covered"] == 1
    assert c["kan.stacked.roots"] == 2


def test_robbed_kan_and_rinshan_on_resident_tables():
    study = kan.Study()
    with wt_batch.feature_backend("cpu", check=True):
        tables = imported([added_kan(), after_riichi(27)])
        for _ in range(2):
            for seed, t in enumerate(tables):
                study.decision(seed, t)
            wu_turn.play_batch([(t, 1) for t in tables])
        for seed, t in enumerate(tables):
            study.settle(seed, t, range(4))
    c = study.report([])
    assert c["kan.0.hands"] == c["kan.open.0"] == 1
    assert c["kan.0.paid"] == c["kan.0.points"] == 1300
    assert c["kan.1.hands"] == c["kan.open.1"] == 1
    assert c["kan.1.wins"] == 1 and c["kan.1.points"] > 0
    assert c["kan.1.eligible"] == 1 and c["kan.1.covered"] == 0


def test_amounts_and_pooled_reports_ignore_legacy_and_practice(capsys, monkeypatch):
    wins = [
        {"seat": s, "from": 0, "hand_points": p, "payments": [p + h, 0, 0, 0]}
        for s, p, h in [(1, 2000, 300), (2, 8000, 0)]
    ]
    study = kan.Study()
    t = lane([12, 48, 13], wins=wins)
    study.decision(1, t)
    study.settle(1, t, [0, 1])
    c = study.report([root(t)])
    assert c["kan.2.wins"] == 1 and c["kan.2.points"] == 2000
    assert c["kan.2.dealt"] == 1 and c["kan.2.paid"] == 10300
    other = kan.Study()
    other.settle(
        2, lane([12, 48], wins=[{"seat": 2, "hand_points": 4000}], delayed=True), [2]
    )
    other.settle(3, lane([12, 48, 49], honba=2), [0])
    d = other.report([])
    assert d["kan.2.hands"] == 2 and d["kan.2.eligible"] == 0
    assert d["kan.open.1"] == 1 and d["kan.open.2"] == 1
    rows = [
        {"start": "normal", "iteration": 1, "rounds": 999},
        {"start": "normal", "iteration": 2, **c},
        {"start": "normal", "iteration": 3, **d},
        {"start": "normal", "iteration": 4, "metrics_incomplete": True, **c},
        {"start": "tenpai", "iteration": 5, **c},
    ]
    monkeypatch.setenv("COLUMNS", "160")
    monitor.training(rows, {}, "kan", True, 10)
    output = " ".join(capsys.readouterr().out.split())
    assert "2~3회 3국 기록 2/3갱신" in output
    assert "2회 | 3 100.000% 3,000 10,300 1/1 100.0%" in output
    assert "깡도라 공개" in output
    monitor.training(rows, {}, "prism", True, 2)
    assert "깡도라 공개" in capsys.readouterr().out
    monitor.training(rows[:1], {}, "kan", False, 10)
    assert "미기록" in capsys.readouterr().out
