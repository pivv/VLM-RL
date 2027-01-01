import json
from types import SimpleNamespace

import pytest
import torch

from experiments import mahjong_wu_analysis as analysis
from experiments import mahjong_wu_backfill as backfill
from experiments import mahjong_wu_grp_audit as audit
from experiments import mahjong_wu_trio as trio
from experiments.run_storage import write_json


def game(seed=5, scores=(30000, 29000, 21000, 20000), index=5):
    return {
        "seed": seed,
        "focal": 1,
        "ranks": [2, 1, 3, 4],
        "rounds": [
            {"round": index - 1, "honba": 0, "scores": scores},
            {"round": index, "honba": 1, "scores": [0, 100000, 0, 0]},
        ],
    }


class Judge:
    def __init__(self):
        self.inputs = []

    def __call__(self, x):
        self.inputs.extend(x.tolist())
        # P(seat 1 beats seat 0) = .6, with correlated positions.
        weights = torch.zeros(len(x), 24)
        weights[:, audit.ORDERS.index((1, 2, 3, 4))] = 0.4
        weights[:, audit.ORDERS.index((2, 1, 3, 4))] = 0.6
        # Artificial non-monotonicity exactly when seat 1 receives 1000.
        weights[x[:, 4] == 30000] = torch.eye(24)[0]
        orders = torch.nn.functional.one_hot(torch.tensor(audit.ORDERS) - 1, 4).float()
        return SimpleNamespace(
            ranks=torch.einsum("bk,ksr->bsr", weights, orders),
            order_logits=weights.log(),
        )


def test_nonterminal_scores_pairs_and_transfer(capsys):
    judge = Judge()
    owners = [False, True, False, False]
    r = audit.evaluate([(game(1), owners), (game(2), owners)], judge)
    assert r["before"]["n"] == r["after"]["n"] == 2
    assert r["after"]["current"] == 0
    assert r["after"]["mode"] == r["after"]["sorted"] == 1
    assert r["after"]["sorted_ci"] == [1, 1]
    assert r["after"]["mode_wins"] == 2
    pairs = r["pairs"]
    assert pairs["gaps"]["전체"]["n"] == 12
    close = pairs["gaps"]["1~1,000"]
    assert close["expected_reversals"] == 2
    assert close["actual"] == 0.5
    assert close["p"] == pytest.approx(0.3)
    assert pairs["dealer"]["n"] == 6
    assert pairs["dealer"]["with"] == pytest.approx((1.4 + 3 + 4) / 3)
    # Swapping the first two scores also triggers the artificial drop.
    assert pairs["dealer"]["without"] == pytest.approx((1 + 1.6 + 1.6) / 3)
    groups = r["transfers"]["1000"]["groups"]
    assert groups["전체"]["rises"] == 2
    for amount in ("4000", "12000"):
        assert r["transfers"][amount]["groups"]["전체"]["drops"] == 0
    assert groups["전체"]["n"] == groups["전체"]["drops"] == 6
    assert groups["전체"]["mean"] == pytest.approx(-9000)
    assert groups["본인 순위 상승"]["worse_rank"] == 2
    assert groups["순서 유지"]["n"] == 4
    assert all(sum(x[3:]) == 100000 and 100000 not in x for x in judge.inputs)
    assert [8, 5, 1, 29000, 30000, 21000, 20000] in judge.inputs
    row = {"opponent": "epsilon", "step": 389, "grp_audit": r, "grp": []}
    analysis.render([row], "grp", detail=True)
    output = capsys.readouterr().out
    assert "epsilon@389 국 후" in output and "본인 순위 상승" in output
    assert "최대 하락 사례" in output and "1~1,000" in output
    assert "12,000점" in output and "양쪽 위반률" in output
    legacy = dict(row, grp_source="grp.pt", grp_audit=dict(r))
    legacy["grp_audit"]["transfer"] = legacy["grp_audit"].pop("transfers")["1000"]
    assert analysis.needs_grp_audit(legacy)
    analysis.render([legacy], "grp", detail=True)
    assert "1,000점" in capsys.readouterr().out


def test_ties_west_and_terminal_exclusions():
    owner = [True, False, False, False]
    g = game(scores=(29500, 23500, 23500, 23500), index=8)
    r = audit.evaluate([(g, owner)], Judge())
    assert r["after"]["current"] == 0
    assert r["pairs"]["ties"] == 3
    assert r["pairs"]["gaps"]["전체"]["n"] == 3
    assert not r["pairs"]["dealer"] and not any(r["transfers"].values())
    g["rounds"].pop()
    assert audit.evaluate([(g, owner)], Judge()) == {}
    g = game(scores=(25000,) * 4)
    r = audit.evaluate([(g, owner)], Judge())
    assert r["pairs"]["ties"] == 6
    assert not r["pairs"]["gaps"]
    assert r["transfers"]["1000"]["groups"]["순서 유지"]["n"] == 1


def test_upgrade_uses_saved_scores_only(tmp_path, monkeypatch):
    args = SimpleNamespace(out=tmp_path, refresh=False)
    spec = {"step": 389, "opponent": "epsilon", "forecast_key": "key"}
    dest = backfill.report.forecast_folder(tmp_path, spec)
    dest.mkdir(parents=True)
    row = dict(
        spec,
        version=analysis.VERSION,
        source="key",
        missing=[],
        grp_source="grp.pt",
        grp=[],
    )
    assert not analysis.needs_grp_audit(dict(row, grp_source="progress"))
    assert not analysis.needs_grp_audit(dict(row, missing=["grp.pt"]))
    write_json(dest / "analysis.json", row)
    write_json(tmp_path / "run.json", {})
    assert not trio.ready(tmp_path, spec, False)
    path = tmp_path / "board.json"
    write_json(path, {"match": game()})
    jobs = [(path, None, {"side": "ppo", "seed": 5, "focal": 1}, None)]
    monkeypatch.setattr(backfill, "paired_jobs", lambda *a: (None, jobs, None, None))
    ckpt = SimpleNamespace(grps={389: (None, "missing")})
    assert not backfill.rebuild(args, spec, {}, ckpt)
    assert not trio.ready(tmp_path, spec, False)
    ckpt.grps[389] = (Judge(), "grp.pt")
    assert backfill.rebuild(args, spec, {}, ckpt)
    assert trio.ready(tmp_path, spec, False)
    data = json.loads((dest / "analysis.json").read_bytes())
    assert data["grp_audit"]["after"]["n"] == 1
    assert data["grp"] == []
    path.unlink()
    assert backfill.rebuild(args, spec, {}, ckpt)
