"""Astra receives one player's public view per request."""

import json
from dataclasses import replace

import pytest

from experiments.mahjong_astra import build, item, tile
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.env import Choice, decision_view

from .test_riichi_kan import after_riichi


def test_prompt_has_only_one_seat_and_no_copy_ids():
    t = Table((), 9)
    entry, legal = item(t.observation)
    req = build("play", [entry])
    assert req["store"] is False and req["model"] == "gpt-6.3-astra"
    (obs,) = json.loads(req["input"])["observations"]
    assert obs["legal"] == list(legal)
    assert obs["drawn"] == tile(t.observation.hand[-1])
    assert obs["history"] == "" and obs["wind"] == "E"
    with pytest.raises(ValueError, match="isolated"):
        build("play", [entry, entry])
    for p in t.board.players[1:]:
        p.hand = []
    t._state.game.mahjong_tiles[54:] = 0
    visible = decision_view(t.board, t.turn, t._state.offer)[0]
    assert item(visible) == (entry, legal)


def test_called_tiles_and_tsumogiri_encoded():
    t = Table((), 0)
    t.play(8)
    t.play(0)
    t.play(1)
    state = item(t.observation)[0]["state"]
    assert "0:d" in state["history"] and "daiminkan" in state["history"]
    assert "pass" not in state["history"]
    obs = replace(
        t.observation,
        hand=(16, 17, 18, 19),
        drawn=True,
        choices=tuple(Choice("discard", (i,)) for i in range(16, 20))
        + (Choice("riichi", (19,)),),
    )
    assert item(obs)[1] == {
        "discard 0m": 0,
        "discard 5m": 1,
        "discard 5m draw": 3,
        "riichi 5m draw": 4,
    }
    assert [tile(t) for t in (16, 52, 88, 108, 135)] == ["0m", "0p", "0s", "1z", "7z"]


def test_astra_turn_after_riichi_keeps_kan_and_win_decisions():
    for draw, kind in ((27, "ankan"), (20, "tsumo")):
        t = after_riichi(draw)
        choices = item(t.observation)[1]
        assert list(choices.values()) == [0, 1]
        assert list(choices)[1].startswith(kind)


def test_replay_checks_hidden_passes_actions_and_settlement_without_api():
    import hashlib

    from experiments.mahjong_replay import match_frames

    from .test_web import MOVES

    table = Table((), 77, 169)
    wall = bytes(map(int, table._state.game.mahjong_tiles))
    for idx in MOVES["77"]:
        table.play(idx)
        if table.phase != "play":
            break
    row = {
        "actions": table.log,
        "round": 0,
        "honba": 0,
        "scores": table.scores(),
        "astra_seats": [0, 2],
        **table.result,
    }
    rows = json.loads(json.dumps([row]))
    frames, stats = match_frames(77, rows)
    assert frames[0]["wall"] == hashlib.sha256(wall).hexdigest()
    assert len(frames[0]["frames"]) == len(table.log) + 1
    assert sum(s["pass"] for s in stats) > 0
    with pytest.raises(ValueError, match="Astra"):
        match_frames(77, rows, cache={})
    rows[0]["scores"][0] += 100
    with pytest.raises(ValueError, match="settlement"):
        match_frames(77, rows)
