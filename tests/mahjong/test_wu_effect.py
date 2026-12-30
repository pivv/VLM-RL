"""Separate measured alternatives from greedy switches and riichi offers."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_wu_effect as effect
from experiments import mahjong_wu_prism as prism
from experiments.mahjong_wu_diagnostics import ReviewBatch, q_outcomes
from experiments.mahjong_wu_riichi import RiichiAudit
from experiments.mahjong_wu_standings import Commitment
from vlm_rl.envs.mahjong import safety, wt_batch


def test_every_arm_is_compared_to_the_same_baseline_and_wall():
    def arm(i, x, y):
        return cf.Comparison(0, i, (x + y) / 2, "belief", (x, y))

    pair = cf.Comparison(
        0,
        1,
        0,
        "belief",
        (0, 0),
        additional=(
            arm(2, 500, 700),
            arm(3, 2500, 700),
            arm(4, 1499, 1699),
            arm(5, 3000, 300),
            arm(6, 1400, 1800),
        ),
    )
    stats = Counter()
    # Relative to #2, #3 ties one wall, #4 gains 999, #5 reverses, #6 wins.
    for after in [3, 4, 5, 6, 7]:
        effect.account(stats, pair, 0, 2, after)
    assert stats["effect.belief.sample_gain"] == stats["effect.belief.gain"] == 5
    assert stats["effect.belief.adopt"] == stats["effect.belief.unknown"] == 1
    effect.account(stats, pair, 7, 6, 2)
    assert stats["effect.belief.worse"] == 1 and stats["effect.belief.sample"] == 5
    effect.account(stats, pair, 7, 7, 1)
    assert stats["effect.belief.actor"] == 6
    effect.account(stats, cf.Comparison(0, 1, 2000, "belief", (2000,)), 0, 0, 1)
    assert stats["effect.belief.repeated"] == 7


def _update(i, *groups):
    # Each event represents one review of two actions on two walls.
    actions = {"gain": (0, 0), "adopt": (0, 1), "miss": (0, 2), "worse": (1, 0)}
    stats = Counter()
    for kind, steps, decisions in groups:
        stats["branch_kind." + kind] += len(decisions)
        stats["branch_steps"] += steps
        stats[f"prism_kind.{kind}.steps"] += steps
        pair = cf.Comparison(0, 1, 1500, kind, (1200, 1800))
        for event in decisions:
            effect.account(stats, pair, 0, *actions[event])
    return dict(
        stats,
        start="normal",
        iteration=i,
        matches=10,
        env_steps=1_000_000,
        ppo_steps=90,
        ppo_prism_pairs=sum(len(g[2]) for g in groups),
        prism_rollin_rows=10,
        prism_effect_version=effect.VERSION,
        prism_effect_declare_first=True,
    )


def test_slot_comparison_uses_complete_updates_and_separate_controls(capsys):
    row = _update(
        2,
        ("belief", 200_000, ["gain", "miss"]),
        ("discard", 300_000, ["adopt", "worse"]),
        ("vrpo_policy_gap", 100_000, ["adopt"]),
        ("vrpo_other_down", 100_000, ["gain"]),
        ("prediction_ron_low", 200_000, ["adopt", "gain"]),
        ("control_ron_low", 100_000, ["worse"]),
    )
    previous = dict(row, iteration=1, prism_effect_declare_first=False)
    practice = dict(row, iteration=3, start="riichi_drill")
    prism.show([previous, row, practice], 10, effect="compare")
    log = capsys.readouterr().out
    assert "2~2회" in log and "실행 9지점" in log
    assert "분기 1,000,000 (50.0%)" in log and "PPO 비교·롤인 19.0%" in log
    lines = [" ".join(line.split()) for line in log.splitlines()]
    # The unknown switch is neither an adoption nor a non-adoption.
    assert "기본 4 50.0 75.0 75.0 1/2 1 6.0 0.0" in lines
    assert "Q대조 2 20.0 100.0 100.0 1/2 0 10.0 5.0" in lines
    assert "Q대조 기본 2 4 +4.0 +5.0 1/0/0" in lines
    assert "vrpo_policy_gap 기본 1 4 +4.0 +10.0 1/0/0" in lines
    assert "예측오판 2 20.0 100.0 100.0 1/2 0 10.0 5.0" in lines
    assert "예측적중 1 10.0 100.0 0.0 - 1 0.0 -10.0" in lines
    assert "ron_low 동일항목적중 2 1 +10.0 +15.0 1/0/0" in lines


def test_compare_preserves_pairing_and_does_not_fill_missing_data(capsys):
    base = ("belief", 100_000, ["gain"])
    rows = [
        _update(1, base, ("vrpo_other_up", 200_000, ["adopt"])),
        _update(2, base, ("vrpo_other_up", 100_000, ["worse"])),
        _update(3, base, ("vrpo_other_up", 100_000, ["gain"])),
        _update(4, ("vrpo_other_up", 100_000, ["adopt"])),
        _update(5, base, ("prediction_ready_low", 500, ["miss"])),
        _update(6, base, ("control_ready_low", 500, ["gain"])),
        _update(7, base, ("rare_dora", 500, ["worse"])),
    ]
    del rows[-1]["prism_kind.rare_dora.steps"]
    prism.show(rows, 10, effect="compare")
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert "Q대조 기본 4 6 -5.0 +0.0 1/1/1" in lines
    assert "ready_low 동일항목적중 1 1 - - -" in lines
    assert "희귀 1 - 100.0 0.0 - 1 - -" in lines
    assert "예측오판 기본 1 6 +1,990.0 - -" in lines
    del rows[-1]["prism_effect_version"]
    prism.show(rows, 10, effect="compare")
    assert "전체 후보의 갱신 전후 기록 없음" in capsys.readouterr().out


def test_oracle_advantage_is_not_counted_as_actor_adoption(capsys):
    row = _update(1, ("vrpo_policy_gap", 100_000, ["gain"] * 5))
    stats = Counter()
    # One agreement, one untested Q choice, a narrow Q win, a loss and a tie.
    for q, gap in [(0, 900), (2, 900), (1, 600), (1, -300), (1, 0)]:
        pair = cf.Comparison(0, 1, gap, "vrpo_policy_gap", audit={"q_top": q})
        q_outcomes(stats, {"before": 0}, pair)
    row.update(stats)
    prism.show([row], 1, effect="compare")
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert "Q대조 5/5 80.0 3/4 1/1/1 +100" in lines
    assert "Q대조 5 100.0 100.0 100.0 0/5 0 50.0 0.0" in lines


def test_grouped_gate_and_joint_argmax_move_in_opposite_directions(capsys):
    before = torch.tensor([[0.40, 0.05, 0.30, 0.25]])
    after = torch.tensor([[0.30, 0.25, 0.40, 0.05]])
    choices = torch.zeros((1, 4, 11), dtype=torch.long)
    choices[:, :, 0] = 1
    choices[:, 2:, 1] = 1
    batch = ReviewBatch(
        (torch.zeros(1, 20), torch.zeros(1, 14, 9), choices),
        before,
        torch.zeros(1, 4, 4),
    )
    assert batch.arena_before.item() == 2
    assert batch.arena_pick(after).item() == 0
    assert batch.arena_pick(torch.full_like(before, 0.25)).item() == 0
    root = cf.Root(
        132,
        10,
        "tactics_riichi",
        (2, 0, 1),
        None,
        7,
        commitment=Commitment(1, 1 | (1 << 4), 0),
    )
    pair = cf.Comparison(
        2,
        0,
        1200,
        root.kind,
        (1100, 1300),
        additional=(cf.Comparison(2, 1, 2000, root.kind, (1800, 2200)),),
        effect_tags=effect.tags(root),
    )
    review = ([(SimpleNamespace(action=2, obs=object()), pair)], [0], [0.2], [4])
    report = cf.review_after(
        SimpleNamespace(action_logits=lambda rows: after.log()),
        review,
        audit_batches=[batch],
    )
    assert report["prism_effect_declare_first"]
    assert report["branch_reviews"][0]["after"] == 2
    assert "review.tactics_riichi.misses" not in report
    assert report["effect.reach_open.adopt"] == report["effect.reach_direct.gain"] == 1
    assert report["effect.tactics_riichi.reach_other"] == 1
    assert report["effect.tactics_riichi.reach_same_adopt"] == 1
    legacy = dict(
        start="normal",
        iteration=1,
        matches=5,
        branch_steps=50,
        **{
            "branch_kind.tactics_riichi": 1,
            "prism_kind.tactics_riichi.steps": 50,
            "prism_kind.tactics_riichi.repeated": 1,
            "prism_kind.tactics_riichi.consistent": 1,
        },
    )
    prism.show([legacy], 4, effect="slots")
    log = capsys.readouterr().out
    assert "전체 행동 채택 기록 없음" in log and "20,000.0" in log
    current = dict(
        legacy, iteration=2, **report, **{"prism_selected.tactics_riichi": 3}
    )
    prism.show(
        [legacy, current, dict(current, iteration=3, start="practice")],
        4,
        effect="리치",
    )
    log = capsys.readouterr().out
    assert "2~2회" in log and "상대 부로" in log and "리치→보류 1/1" in log
    assert "리치→다른 타패 0/1" in log and "리치·보류를 먼저" in log
    assert any(
        line.split()[1:3] == ["3", "1"]
        for line in log.splitlines()
        if line.startswith("tactics_riichi")
    )


def test_gate_includes_other_cuts_and_held_counterfactual(monkeypatch, capsys):
    def move(kind, tile):
        return {"seat": 0, "deal": 0, "forced": False, "action": [kind, tile]}

    other, hold, reach = move("discard", 12), move("discard", 4), move("riichi", 8)
    data = {
        "moves": [other, hold, reach],
        "match": {"rounds": [{"wins": [{"seat": 1, "from": 0}]}]},
    }
    seats = [SimpleNamespace(reached=False, melds=[]) for _ in range(4)]
    seats[1].melds = [("pon",)]
    player = SimpleNamespace(is_furiten=False, is_temp_furiten=False)
    board = SimpleNamespace(
        players=[player] * 4,
        check_player_is_tenpai=lambda s: s == 1,
        compute_agari_availables=lambda other, s, tile, kind: other == 1 and tile == 8,
    )
    view = SimpleNamespace(
        seat=0,
        seats=seats,
        hand=[4, 8, 12],
        dealer=3,
        round_index=7,
        scores=[28000, 25000, 25000, 22000],
        choices=[
            SimpleNamespace(kind=k, tiles=[t])
            for k, t in (
                ("discard", 4),
                ("discard", 8),
                ("discard", 12),
                ("riichi", 4),
                ("riichi", 8),
            )
        ],
    )
    audit = RiichiAudit()
    inspect = audit.observer(data, lambda i: "WU" if i in (0, 3) else "rival")
    for row in data["moves"]:
        inspect(SimpleNamespace(observation=view, board=board), row)

    class Dummy:
        decision_tokens = True

        def _inputs(self, rows):
            return rows

        def __call__(self, rows, **kw):
            # The two declaration actions jointly beat the best single cut in row 3.
            logits = torch.tensor(
                [
                    [0.2, 0.1, 0.3, 0.15, 0.25],
                    [0.4, 0.1, 0.15, 0.15, 0.2],
                    [0.35, 0.05, 0.05, 0.25, 0.3],
                ]
            ).log()
            pred = torch.full((3, 3, 49), -10.0)
            pred[:, 0, 0] = torch.logit(torch.tensor([0.2, 0.8, 0.9]))
            pred[:, 0, 36] = torch.logit(torch.tensor(0.1))
            pred[:, 2, 36] = pred[:, 2, 0] = 8.0
            return logits, None, pred

    monkeypatch.setattr(wt_batch, "encode_batch", lambda m, vs: vs)
    safe = torch.zeros(4, 34, dtype=torch.bool)
    safe[3, 2] = True
    monkeypatch.setattr(safety, "face_safety", lambda v: safe)
    audit.flush(Dummy())
    assert audit.offers["WU"] == Counter(n=3, first=1, declare=1, different=1, hold=1)
    assert audit.decisions["WU"]["open.n"] == 2
    assert audit.forecasts["hold"]["legal"] == 0
    assert audit.gate["국별 첫 기회"]["n"] == 1
    assert audit.gate["부로 텐파이"]["n"] == audit.gate["남4국 1위"]["n"] == 3
    total = audit.gate["전체"]
    assert total["n"] == total["matched"] == total["ron"] == 3
    assert total["p"] == pytest.approx(1.3)
    assert total["paid"] == total["close"] == 1
    assert total["ready"] == 0  # highest forecast is the other WU seat
    assert total["ron_pred"] == pytest.approx(0.19)  # safety excludes that seat for ron
    assert audit.gate["선언패 론 ≥5%"]["n"] == 2
    report = audit.show("rival", 1)
    json.dumps(report, allow_nan=False)
    rivals = report["rival_scores"]
    assert rivals["open.ready"]["mean"] == pytest.approx(0.2)
    assert rivals["open.ron"]["mean"] == pytest.approx(0.02)
    assert rivals["open.ron"]["positive"] == 1
    assert rivals["closed.ready"]["candidates"] == 1  # excludes the other WU
    assert "auc" not in rivals["open.ron"]
    assert "선언 여부 재현 3/3" in capsys.readouterr().out
