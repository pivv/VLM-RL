from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import mahjong_wu_web_audit as audit
from experiments.mahjong_opponent_probe import auc

from .test_riichi_kan import READY, deal, discard_draw


def test_only_external_targets_for_each_rotation_and_lineup():
    for focal in range(4):
        for seat in range(4):
            for solo in (True, False):
                wu = {focal} if solo else set(range(4)) - {focal}
                js = audit.rival_offsets(seat, focal, solo)
                expected = set(range(4)) - wu if seat in wu else set()
                assert {(seat + j) % 4 for j in js} == expected
                assert set(js) <= {1, 2, 3}


def test_wait_and_legal_ron_are_separate_and_hand_rank_uses_unknown_only():
    south = [3, 3, 4, 4, 6, 8, 10, 13, 15, 18, 20, 22, 24]
    table = deal(READY, [33, 32], south)
    discard_draw(table, 0, "riichi")
    while table.choices[0].kind == "pass":
        table.play(0)
    v = table.observation
    hit = next(t for t in v.hand if t // 4 == 20)
    idx = v.hand.index(hit)
    first = audit.labels(table, hit, [3])
    table.board.players[0].is_temp_furiten = True
    second = audit.labels(table, hit, [3])
    x = {k: np.concatenate((first[k], second[k])) for k in first}
    x["wu"] = np.zeros((2, 49))
    x["wu"][:, 0] = 1
    x["wu"][0, 35 + idx] = 1
    x["web"] = np.zeros((2, 35))
    x["web"][:, 0] = 1
    x["web"][:, 21] = 1
    x["safe"][:, 3] = True
    m = audit.summarize(x, np.array([31, 32]))
    assert "tenpai" not in m and "ron_quiet" not in m
    assert m["ron_riichi"]["positive"] == 1
    assert m["ron_riichi"]["n"] == 2 * ((x["truth"][0, 35:] >= 0).sum() - 1)
    assert m["wait"]["positive"] >= 2
    assert m["cut"]["wu"]["auc"] == 1 and m["cut"]["web"]["auc"] == 0.5
    assert m["hand_ron"]["n"] == 1
    assert m["hand_ron"]["web"]["auc"] == 1
    assert "brier" not in m["ron_riichi"]["web"]


def test_pair_blocks_equal_explicit_seed_resampling_including_ties():
    seeds = np.array([0, 0, 1, 1, 1, 2, 2])
    draws = np.array([[2, 1, 0], [1, 1, 1], [1, 0, 2], [0, 3, 0]])
    y = np.array([1, 0, 0, 0, 0, 1, 0])
    a = np.array([0.5, 0.5, 0.3, 0.6, 0.4, 0.4, 0.2])
    b = np.array([0.3, 0.4, 0.4, 0.2, 0.1, 0.4, 0.4])
    stats = audit.binary(y, a, b, seeds, draws)
    expected, errors = [], []
    for weights in draws:
        ids = np.repeat(np.arange(len(y)), weights[seeds])
        if y[ids].any():
            expected.append(auc(y[ids], a[ids]) - auc(y[ids], b[ids]))
        errors.append(np.mean((b[ids] - y[ids]) ** 2 - (a[ids] - y[ids]) ** 2))
    assert stats["wu"]["auc"] == pytest.approx(auc(y, a))
    assert stats["auc_ci"] == pytest.approx(np.quantile(expected, [0.025, 0.975]))
    assert stats["brier_ci"] == pytest.approx(np.quantile(errors, [0.025, 0.975]))
    assert audit.binary(y * 0, a, b, seeds, draws)["wu"]["auc"] is None


def test_web_preserves_order_and_individual_last_events_in_mixed_batches():
    def net(x):
        return None, None, x, x[..., None].expand(-1, -1, 34)

    web = audit.Web.__new__(audit.Web)
    web.bot = SimpleNamespace(netThrown0=net)
    web.device = "cpu"
    web.batch = 2
    items = []
    for n, width in [(1, 2), (3, 3), (3, 2), (1, 2)]:
        data = torch.arange(n * width, dtype=torch.float32).reshape(n, width)
        last = torch.arange(width)[None, :] == (torch.arange(n) % width)[:, None]
        items.append((data, last))
    expected = torch.cat([x[mask] for x, mask in items]).sigmoid().numpy()
    np.testing.assert_allclose(web.predict(items)[:, 0], expected)


def test_common_step_excludes_incomplete_and_rejects_mismatched_weights():
    sources = {
        (step, op): {"result": {"A": {"sha256": "a"}}}
        for step in (155, 181)
        for op in audit.EXTERNAL
    }
    del sources[181, "epsilon"]
    assert audit.common_step(sources, audit.EXTERNAL, None) == 155
    with pytest.raises(ValueError, match="공통"):
        audit.common_step(sources, audit.EXTERNAL, 181)
    sources[155, "mahjax"]["result"]["A"]["sha256"] = "b"
    with pytest.raises(ValueError, match="불일치"):
        audit.common_step(sources, audit.EXTERNAL, 155)


def test_cache_requires_game_and_both_models(tmp_path, monkeypatch):
    game = tmp_path / "game.json"
    game.write_text("one")
    web = SimpleNamespace(digest="web")
    record = SimpleNamespace(path=game, item={"focal": 0}, solo=True)

    def measure(*args):
        return {"wu": np.zeros(1), "web": np.ones(1)}, 2, 1

    monkeypatch.setattr(audit, "measure", measure)

    def reused(digest):
        return audit.cached_game(record, web, None, digest, 32, tmp_path, False)[-1]

    assert not reused("a") and reused("a")
    assert not reused("b")
    web.digest = "web2"
    assert not reused("b")
    game.write_text("two")
    assert not reused("b")


def test_saved_report_without_models(tmp_path, capsys):
    from experiments.run_storage import write_json

    y = np.array([1, 0, 1, 0])
    s = np.array([0, 0, 1, 1])
    result = audit.binary(y, y.astype(float), 1.0 - y, s, np.ones((2, 2), int))
    path = tmp_path / "comparison.json"
    info = {"pairs": 2, "cuts": 4, "observations": 4, "metrics": {"tenpai": result}}
    write_json(path, {"step": 155, "opponents": {"mahjax": info}})
    audit.main(["--from-report", str(path), "--brief"])
    brief = capsys.readouterr().out
    assert "mahjax" in brief and "1.000/0.000 WU" in brief
    assert "0.0000/1.0000 WU" in brief
    audit.main(["--from-report", str(path)])
    assert "4반장" in capsys.readouterr().out
