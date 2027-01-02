import json
from collections import Counter, defaultdict
from types import SimpleNamespace

import pytest

from experiments import mahjong_wu_defense as defense
from experiments import mahjong_wu_prism as prism


def game():
    moves, rounds = [], []
    for i, (before, kind, winners) in enumerate(
        [
            ([(1, "riichi")], "discard", [2]),
            ([(1, "pon"), (0, "riichi")], "discard", [1]),
            ([(1, "riichi")], "riichi", [1]),
            ([(0, "pon")], "chakan", [1, 2]),
        ]
    ):
        rounds.append(
            {
                "wins": [
                    {"from": 0, "seat": w, "payments": [2000, 0, 0, 0]} for w in winners
                ]
            }
        )
        for seat, action in [*before, (0, kind), *((s, "ron") for s in winners)]:
            moves.append(
                {"deal": i, "seat": seat, "action": [action, 1], "forced": False}
            )
    return {"moves": moves, "match": {"focal": 0, "seed": 10, "rounds": rounds}}


def test_ron_threat_is_not_necessarily_the_winner(tmp_path):
    c = defaultdict(Counter)
    selected = defense.scan(game(), lambda seat: "other" if seat else "WU", c)
    assert c["WU"]["dama.choice"] == c["WU"]["other_winner"] == 1
    assert c["WU"]["open.locked"] == c["WU"]["riichi.declare"] == 1
    assert c["WU"]["multiple.kan"] == 1
    assert c["WU"]["paid.multiple"] == 4000
    assert {v[1] for v in selected.values()} == {"dama", "riichi", None}
    raw = {
        "config": {"opponent": "past"},
        "paired": {"pairs": 1, "seeds": [{"focal": 0, "seed": 10}]},
        "10-ppo": game(),
        "10-past": game(),
        "comparison": {k: {"hands": 16, "deal_in": 4} for k in "AB"},
    }
    for name, data in raw.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    report = defense.analyze(tmp_path, "wh")
    assert report["counts"]["WU"]["paid"] == 10000
    json.dumps(report, allow_nan=False)


def test_duel_folder_counts_every_winner_without_inference(
    tmp_path, monkeypatch, capsys
):
    data = game()
    data["match"]["rounds"].append({"wins": [{"seat": 0, "hand_points": 8000}]})
    files = {
        "config": {"opponent": "web", "checkpoint": "wu"},
        "paired": {"pairs": 1, "seeds": [{"focal": 0, "seed": 10}]},
        "10-ppo": data,
        "10-web": data,
        "comparison": {k: {"hands": 20, "deal_in": 4, "agari": 6} for k in "AB"},
    }
    for name, value in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(value))
    report = tmp_path / "result.json"
    monkeypatch.setattr(
        "sys.argv", ["arena-defense", "--out", str(tmp_path), "--report", str(report)]
    )
    defense.main()
    counts = json.loads(report.read_text())["web"]["counts"]
    for totals in counts.values():
        assert totals["wins"] == 6 and totals["dealt"] == 4
        assert totals["wins.ron"] == 5 and totals["wins.tsumo"] == 1
        assert totals["wins.open"] == totals["wins.riichi"] == 1
        assert totals["wins.dama"] == 4
    text = capsys.readouterr().out
    assert "화료율 차이 WU−web  +0.00%p" in text and "평균 화료 8,000점" in text


def test_wrong_minimum_is_measured_even_if_policy_avoids_it():
    c = Counter()
    danger = {1: 0.02, 2: 0.1, 3: 0.3}
    legal = {1: True, 2: True, 3: False}
    distance = {1: 2, 2: 3, 3: 2}
    defense.record_rank(c, danger, legal, distance, 1, True)
    defense.record_rank(c, danger, legal, distance, 3, False)
    assert c["wrong_n"] == c["same_wrong_n"] == 2
    assert c["wrong_picked_min"] == c["wrong_hit_min"] == c["same_avoidable_hits"] == 1
    assert c["same_wrong_uniform_ron_sum"] == 1
    defense.record_rank(c, {1: 0.01, 2: 0.12, 3: 0.01}, legal, distance, 1, False)
    assert c["mixed_n"] == 1 and c["wrong_n"] == 2
    defense.record_rank(c, {1: 0.11, 2: 0.12, 3: 0.01}, legal, distance, 3, False)
    assert c["right_n"] == c["same_right_n"] == 1


def test_retention_persists_and_protects_final_wins(monkeypatch):
    monkeypatch.delenv("WU_PAO_PRISM_RATE", raising=False)
    for name in ("WU_PRISM_KEEP", "WU_PREDICTION_PRISM", "WU_PREDICTION_PRISM_RATE"):
        monkeypatch.delenv(name, raising=False)
    args = SimpleNamespace()
    default = prism.settings(args, {})
    assert default == {
        "prism_keep": {},
        "prediction_prism_rate": 0.5,
        "pao_prism_rate": 1.0,
        "rare_prism_version": 2,
    }
    ftt = SimpleNamespace(ftt_model=True)
    assert prism.settings(ftt, {})["prism_keep"] == {"wait_switch": 0.5}
    assert prism.settings(ftt, default) == default
    ftt.prism_keep = "wait_switch=0"
    assert prism.settings(ftt, {})["prism_keep"] == {"wait_switch": 0}
    for rate in (-1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            prism.settings(SimpleNamespace(prediction_prism_rate=rate), default)
    rates = "discard=0.5,prediction_ron_low=0"
    saved = prism.settings(
        SimpleNamespace(prism_keep=rates, prediction_prism_rate=0), default
    )
    assert prism.settings(args, saved) == saved
    assert (
        prism.settings(
            SimpleNamespace(prism_keep="default", prediction_prism_rate=0.5), saved
        )
        == default
    )
    groups = [
        [
            SimpleNamespace(kind=kind, seed=17, nonce=i)
            for i, kind in enumerate(
                ["final_ron", "prediction_ron_low", "control_ron_low", "chi"]
                + ["discard"] * 100
            )
        ]
    ]
    c = Counter()
    kept = prism.retain(groups, saved["prism_keep"], c)
    assert kept == prism.retain(groups, saved["prism_keep"], Counter())
    assert 30 < c["prism_filtered.discard"] < 70
    assert [r.kind for r in kept[0][:2]] == ["final_ron", "chi"]
    for value in (
        "nope=1",
        "discard=-1",
        "discard=nan",
        "discard=0,discard=1",
        "final_ron=0",
        "discard=1.1",
    ):
        with pytest.raises(ValueError):
            prism.parse_keep(value)


def test_status_groups_by_prism_settings(capsys):
    def metric(i, keep, kind="chi", start="normal"):
        return {
            "iteration": i,
            "start": start,
            "learner_session": {"prism_keep": keep},
            "branch_steps": 52,
            "branch_kind." + kind: 4,
            "prism_kind." + kind + ".steps": 52,
        }

    prism.show(
        [
            metric(1, {}, "discard"),
            metric(2, {"discard": 0}),
            metric(3, {}, "test", "yaku"),
            metric(4, {"discard": 0}),
        ],
        10,
    )
    text = capsys.readouterr().out
    assert "2~4회 중 2회" in text and "104" in text
    assert "test" not in text
    first, second = metric(4, {}), metric(5, {})
    second["learner_session"]["rank_utility"] = [30000, 15000, 0, -45000]
    prism.show([first, second], 10)
    text = capsys.readouterr().out
    assert "5~5회 중 1회" in text and "+30/+15/0/-45천점" in text


def test_old_defense_counts_do_not_imply_no_prediction_errors(capsys):
    row = {
        "iteration": 115,
        "start": "normal",
        "branch_kind.defense": 2,
        "branch_kind.defense_sacrifice": 5,
        "branch_kind.defense_ron_error": 3,
        "branch_kind.chi": 10,
    }
    prism.show([row], 1)
    msg = capsys.readouterr().out
    assert "위험도 역전 3 포함" in msg and "수비 혼합 기록 없음" in msg
    assert "기본 수비 포함  10/20지점 (50.0%)" in msg
    assert "별도 예측 검토 슬롯  기록 없음" in msg
    row.update({"prediction_prism.matches": 4, "defense.mix_matches": 4})
    prism.show([row], 1)
    msg = capsys.readouterr().out
    assert "별도 예측 검토 슬롯  론 오판 0" in msg and "수비 혼합 0" in msg


def test_deal_in_gap_uses_each_models_own_seat_rounds(capsys):
    c = defaultdict(Counter)
    defense.scan(game(), lambda seat: "other" if seat else "WU", c)
    defense.show("other", c, {})
    msg = capsys.readouterr().out
    assert "선언패·리치 후 방총 2/2회" in msg
    assert "선언패 +25.00  리치 후 +25.00" in msg


def test_free_rates_resample_paired_seeds():
    pairs = [[[100, 1, 8000], [200, 4, 16000]], [[200, 2, 16000], [100, 2, 8000]]]
    assert not defense.free_comparison("rival", pairs[:1])
    result = defense.free_comparison("rival", pairs)
    assert result["rate_pp"]["ci"] == [-1.0, -1.0]
    assert result["points"]["ci"] == [0.0, 0.0]


def test_riichi_separates_early_and_late_threats(monkeypatch):
    import torch

    from experiments.mahjong_wu_riichi import RiichiAudit
    from vlm_rl.envs.mahjong import safety, wt_batch

    def move(kind, tile):
        return {"action": [kind, tile], "seat": 0, "deal": 0, "forced": False}

    hold, declare, locked = move("discard", 4), move("riichi", 4), move("discard", 8)
    data = {
        "moves": [hold, declare, locked],
        "match": {
            "rounds": [{"wins": [{"seat": 1, "from": 0}], "delta": [-2000, 2000, 0, 0]}]
        },
    }
    # One open opponent becomes ready later, the other is closed in tenpai.
    seats = [SimpleNamespace(reached=False, melds=[]) for _ in range(4)]
    seats[1].melds = [("pon",)]
    t = SimpleNamespace(
        observation=SimpleNamespace(
            seat=0,
            seats=seats,
            hand=[4, 8],
            choices=[SimpleNamespace(kind="riichi", tiles=[4])],
        )
    )
    ready = {2}
    player = SimpleNamespace(is_furiten=False, is_temp_furiten=False)
    t.board = SimpleNamespace(
        players=[player] * 4,
        check_player_is_tenpai=ready.__contains__,
        compute_agari_availables=lambda other, s, tile, kind: [1] if other == 1 else [],
    )
    audit = RiichiAudit()
    inspect = audit.observer(data, lambda s: "WU" if s in (0, 3) else "rival")
    inspect(t, hold)
    inspect(t, declare)
    seats[0].reached = True
    ready.add(1)
    inspect(t, locked)
    monkeypatch.setattr(
        safety, "face_safety", lambda v: torch.zeros(4, 34, dtype=torch.bool)
    )
    monkeypatch.setattr(wt_batch, "encode_batch", lambda m, vs: vs)

    class Dummy:
        def _inputs(self, rows):
            return rows

        def __call__(self, rows, **kwargs):
            return None, None, torch.zeros(len(rows), 3, 49)

    audit.flush(Dummy())
    c = audit.forecasts["declare"]
    assert c["n"] == c["later"] == 1 and not c["later_ready"] and not c["legal"]
    assert (
        c["ron"] == 0.25
        and c["predicted"] == 0.5
        and not audit.forecasts["hold"]["later"]
    )
    locked = audit.exposure["WU.locked"]
    assert (
        locked["total"] == 2 and locked["closed.ready"] == 1 and locked["open.hit"] == 1
    )
    assert locked["open.legal"] == 1 and not locked["closed.legal"]
    assert audit.continuations["WU.open.hold"]["later"] == 1
    assert audit.continuations["WU.open.hold"]["delta"] == -2000
    assert not audit.continuations["WU.open.hold"]["direct"]
    assert "WU.open.declare" not in audit.continuations  # Only the first offer.
    assert (
        audit.decisions["WU"]["open.declare"] == 1
        and audit.decisions["WU"]["open.n"] == 2
    )
    json.dumps(audit.show("rival", 1), allow_nan=False)
