"""Exercise the actual table and room routes without requiring a network or GPU."""

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from play.mahjong.model import CHECKPOINTS, load_models, model_dir
from play.mahjong.server import Tables
from play.mahjong.table import Table
from play.room import Room
from vlm_rl.envs.mahjong import MahjongEnv
from vlm_rl.envs.mahjong.env import decision_view


def test_same_face_different_physical_copy():
    for tile, drawn in [(84, False), (85, True)]:
        t = Table((), 0)
        p = t.board.players[0]
        assert p.hand[-1] == 85 and 84 in p.hand[:-1] and 84 // 4 == 85 // 4
        t.play(next(i for i, c in enumerate(t.choices) if c.tiles == (tile,)))
        assert bool(p.is_tsumo_giri) is drawn
        for seat in range(4):
            view = t.describe(seat)
            assert view["log"][-1]["tsumogiri"] is drawn
            assert view["players"][0]["discards"] == (tile,)
            assert ("hand" in view["players"][0]) == (seat == 0)


def test_open_kan_after_declining_pon():
    t = Table((), 0)
    assert t.describe(0)["dora"] == [26]
    t.play(8)
    assert t.choices[1].kind == "pon"
    t.play(0)
    assert t.choices[1].kind == "daiminkan"
    caller = t.turn
    t.play(1)
    view = t.describe(caller)
    assert view["dora"] == [26, 86]
    assert view["turn"] == caller
    assert view["players"][caller]["drawn"]
    assert view["players"][0]["called"] == (True,)
    assert view["players"][caller]["melds"] == (("daiminkan", 0, 1, (60, 61, 62, 63)),)


def test_pon_restricts_discard_and_has_no_draw():
    t = Table((), 0)
    t.play(8)
    t.play(1)
    assert 60 in t.board.players[t.turn].hand
    assert all(c.tiles[0] // 4 != 15 for c in t.choices)
    assert not t.describe(t.turn)["players"][t.turn]["drawn"]
    t.play(len(t.choices) - 1)
    assert t.log[-1]["tsumogiri"] is False


def test_local_and_hidden_board_share_the_same_view():
    t = Table((), 12)
    obs = MahjongEnv(game_type=161).reset(12)
    blind = deepcopy(t.board)
    blind.blind_board(0)
    view, events = decision_view(blind, 0, t._state.offer)
    assert view == obs and view.choices == t.choices
    assert events == t._events
    with pytest.raises(ValueError):
        decision_view(blind, 1, t._state.offer)


def test_room_authority_privacy_and_turn_version():
    api = Tables(())
    host = api.dispatch({"cmd": "new", "name": "East", "mode": "friends"})
    code = host["code"]
    assert "players" not in host

    def cmd(who, op, **data):
        return api.dispatch(dict(cmd=op, code=code, token=who["token"], **data))

    guests = [api.dispatch({"cmd": "join", "name": n, "code": code}) for n in "SWN"]
    with pytest.raises(ValueError):
        api.dispatch({"cmd": "join", "code": code})
    with pytest.raises(ValueError):
        cmd(guests[0], "start")
    with pytest.raises(ValueError):
        cmd({"token": "fake"}, "view")
    start = cmd(host, "start")
    for seat, user in enumerate([host, *guests]):
        view = cmd(user, "view")
        assert [i for i, p in enumerate(view["players"]) if "hand" in p] == [seat]
        assert bool(view["choices"]) == (seat == 0)
    for who, op, index, ver in [
        (guests[0], "play", 0, start["version"]),
        (host, "hint", 0, start["version"]),
        (host, "play", 0, 0),
        (host, "play", False, start["version"]),
        (host, "play", -1, start["version"]),
    ]:
        with pytest.raises(ValueError):
            cmd(who, op, index=index, version=ver)
    cmd(host, "play", index=0, version=start["version"])
    with pytest.raises(ValueError):
        cmd(host, "play", index=0, version=start["version"])
    with pytest.raises(ValueError):
        cmd(host, "ai", index=1)
    api.rooms[code].seen[host["token"]] -= 46
    assert cmd(guests[1], "view")["host"]
    # Starting the game locks all human seats, including disconnected ones.
    with pytest.raises(ValueError):
        cmd(guests[1], "ai", index=0)
    assert cmd(host, "view")["names"][0] == "East"


def test_watch_pause_step_and_ai_replacement():
    t = Table((), 12)
    t.suggest = lambda: 0
    r = Room(t, "watch", "")
    r.command(r.host, "pause", {})
    r.due = 0
    r.command(r.host, "view", {})
    assert not t.log
    r.command(r.host, "step", {})
    view = r.view(r.host)
    assert view["paused"] and len(view["log"]) == 1
    assert all("hand" in x for x in view["players"])
    assert not view["choices"]
    with pytest.raises(ValueError):
        r.join("friend")
    with pytest.raises(ValueError):
        r.command(r.host, "play", {"index": 0, "version": r.version})


# Recorded greedy checkpoint decisions. Replaying the indices checks legal choices,
# public views and settlement without loading 644 MiB of weights on every test.
MOVES = json.loads((Path(__file__).parent / "data/web_moves.json").read_text())


def test_exhaustive_draw_reveals_only_tenpai_until_next_deal():
    table = Table((), 12)
    for move in MOVES["12"][:231]:
        if table.phase == "round":
            table.deal()
        table.play(move)
    assert table.phase == "round"
    assert table.result["draw"] == "exhaustive"
    assert table.result["tenpai"] == [1, 2]
    assert table.result["delta"] == [-1500, 1500, 1500, -1500]
    for viewer in range(4):
        players = table.describe(viewer)["players"]
        assert {s for s, p in enumerate(players) if "hand" in p} == {viewer, 1, 2}
        assert len(players[1]["hand"]) == 13
        assert len(players[2]["hand"]) == 10 and len(players[2]["melds"]) == 1
    table.deal()
    assert table.result is None
    assert [i for i, p in enumerate(table.describe(0)["players"]) if "hand" in p] == [0]


def test_abortive_draw_does_not_reveal_opponents():
    t = Table((), 33)
    assert t.choices[1].kind == "yao9"
    t.play(1)
    assert t.result["draw"] == "yao9"
    assert t.result["tenpai"] == [] and t.result["nagashi"] == []
    assert "hand" not in t.describe(1)["players"][0]


@pytest.mark.parametrize(
    ("seed", "winner", "delta"),
    [(13, 0, [12000, -4000, -4000, -4000]), (82, 1, [-4000, 8000, -2000, -2000])],
)
def test_nagashi_mangan_full_round(seed, winner, delta):
    # These deals let one seat discard only terminals and honors to exhaustion.
    # Other seats take their first legal discard and all decline calls and wins.
    t = Table((), seed)
    while t.phase == "play":
        index = 0
        if t.turn == winner and t.choices[0].kind == "discard":
            index = next(
                i
                for i, c in enumerate(t.choices)
                if c.kind == "discard"
                and (c.tiles[0] // 4 >= 27 or c.tiles[0] // 4 % 9 in (0, 8))
            )
        t.play(index)
    assert t.board.remain_tile_num == 0
    assert t.result["draw"] == "nm"
    assert t.result["nagashi"] == [winner]
    assert t.result["delta"] == delta
    assert t.result["tenpai"] == []
    assert "hand" not in t.describe(3)["players"][winner]


def test_nagashi_disqualified_by_called_discard_or_simple_tile():
    t = Table((), 0)
    p = t.board.players[0]
    p.thrown = [0, 32, 108, 132]
    assert t.board.check_nm(0)
    p.is_called_by_other = True
    assert not t.board.check_nm(0)
    p.is_called_by_other = False
    p.thrown.append(4)
    assert not t.board.check_nm(0)


@pytest.mark.parametrize(
    ("seed", "scores", "wins"),
    [
        (12, [10300, 29100, 38800, 21800], (5, 0)),
        (2026, [21100, 19900, 27700, 31300], (1, 4)),
        (77, [23500, 21600, 17200, 37700], (4, 0)),
    ],
)
def test_checkpoint_match_replay(seed, scores, wins):
    table = Table((), seed)
    room = Room(table, "friends", "0")
    tokens = [room.host, *[room.join(str(i)) for i in (1, 2, 3)]]
    room.command(room.host, "start", {})
    kinds = Counter()
    for index in MOVES[str(seed)]:
        if table.phase == "round":
            room.command(room.host, "next", {})
            assert not table.log
        seat = table.turn
        token = tokens[seat]
        state = room.view(token)
        assert state["result"] is None and "ura" not in state
        choice = state["choices"][index]
        k = choice["kind"]
        kinds[k] += 1
        before = table.board.players[seat]
        room.command(token, "play", {"version": state["version"], "index": index})
        view = room.view(token)
        if k in ("discard", "riichi"):
            assert view["log"][-1]["tsumogiri"] == bool(before.is_tsumo_giri)
            assert view["players"][seat]["reach_discards"][-1] == (k == "riichi")
            if before.is_reached and k == "discard":
                assert view["log"][-1]["tsumogiri"]
        elif k in ("chi", "pon", "daiminkan"):
            meld, src, called, tiles = view["players"][seat]["melds"][-1]
            assert meld == k
            assert view["players"][src]["called"][-1]
            assert view["players"][src]["discards"][-1] == tiles[called]
            assert view["turn"] == seat
            if k == "chi":
                assert (seat - src) % 4 == 1
        elif k in ("ankan", "chakan"):
            assert len(view["dora"]) == len(state["dora"]) + 1
        elif k in ("ron", "tsumo"):
            assert view["result"]["wins"][0]["seat"] == seat
            assert view["result"]["delta"][seat] > 0
            if k == "ron":
                src = view["result"]["wins"][0]["from"]
                assert view["result"]["delta"][src] < 0
            assert bool(view["result"]["ura"]) == before.is_reached
    assert table.phase == "end" and table.scores() == scores
    assert sum(table.result["points"]) == pytest.approx(0)
    assert (kinds["ron"], kinds["tsumo"]) == wins
    assert all(kinds[k] for k in ("riichi", "ankan", "chi", "pon", "pass", "discard"))
    assert kinds["chakan"] == (seed == 77)


@pytest.mark.skipif(
    not all((model_dir() / f).is_file() for f in CHECKPOINTS),
    reason="local Mahjong checkpoints missing",
)
def test_model_inference():
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        models = load_models(check_rank=True)
        assert torch.isfinite(models[-1](torch.zeros(1, 9))).all()
        t = Table(models, 12)
        assert t.choices[t.suggest()].tiles == (113,)
    finally:
        torch.set_num_threads(old)


def test_guest_can_update_own_profile_without_consuming_turn():
    api = Tables(())
    host = api.dispatch({"cmd": "new", "mode": "friends", "name": "host", "avatar": 1})
    code = host["code"]
    guest = api.dispatch({"cmd": "join", "name": "guest", "code": code})
    args = {
        "code": code,
        "token": guest["token"],
        "cmd": "profile",
        "name": "토끼",
        "seat": 0,
    }
    for invalid in (-1, 5, True, "4"):
        with pytest.raises(ValueError):
            api.dispatch(dict(args, avatar=invalid))
    updated = api.dispatch(dict(args, avatar=4))
    assert updated["version"] == guest["version"]
    assert updated["names"][:2] == ["host", "토끼"]
    start = api.dispatch({"cmd": "start", "token": host["token"], "code": code})
    assert start["avatars"][:2] == [1, 4]
    changed = api.dispatch(dict(args, avatar=2))
    assert changed["version"] == start["version"]
    assert changed["avatars"][:2] == [1, 2]
    assert "hand" not in changed["players"][0]
    api.dispatch({"cmd": "leave", "token": guest["token"], "code": code})
    view = api.dispatch({"cmd": "view", "token": host["token"], "code": code})
    assert view["avatars"][1] == 1 and view["names"][1] is None


def test_room_cleanup_only_on_new_room_after_two_idle_hours(monkeypatch):
    clock = [10000]
    monkeypatch.setattr("play.server.monotonic", lambda: clock[0])
    monkeypatch.setattr("play.room.monotonic", lambda: clock[0])
    api = Tables(())
    create = {"cmd": "new", "mode": "friends"}
    host = api.dispatch(create)
    code = host["code"]
    guest = api.dispatch({"cmd": "join", "code": code})
    view = {"cmd": "view", "code": code, "token": guest["token"]}
    clock[0] += 7199
    api.dispatch(create)
    assert api.dispatch(view)["seat"] == 1
    clock[0] += 10
    api.dispatch(create)
    assert code in api.rooms  # guest refreshed the room even while the host was away
    clock[0] += 7190
    assert code in api.rooms
    api.dispatch(create)
    with pytest.raises(ValueError, match="대국실을 찾을 수 없습니다"):
        api.dispatch(view)


def test_leave_expires_one_seat_then_deletes_empty_room():
    api = Tables(())
    host = api.dispatch({"cmd": "new", "mode": "friends"})
    code = host["code"]
    guest = api.dispatch({"cmd": "join", "code": code})
    api.dispatch({"cmd": "start", "code": code, "token": host["token"]})
    api.dispatch({"cmd": "leave", "code": code, "token": guest["token"]})
    with pytest.raises(ValueError, match="입장 정보가 만료되었습니다"):
        api.dispatch({"cmd": "view", "code": code, "token": guest["token"]})
    assert code in api.rooms
    api.dispatch({"cmd": "leave", "code": code, "token": host["token"]})
    assert code not in api.rooms


def test_disconnect_ai_substitution_and_return_without_rollback():
    table = Table((), 12)
    table.suggest = lambda: 0
    r = Room(table, "friends", "동", 4)
    first = r.host
    other = r.join("남")
    r.command(first, "start", {})
    r.due = 0
    r.seen[first] -= 40
    r.command(other, "view", {})
    assert not table.log
    r.seen[first] -= 6
    r.command(other, "view", {})
    assert table.log and table.log[0]["seat"] == 0
    assert r.view(other)["offline"] == [0] and r.host == other
    version = r.version
    r.command(first, "view", {})
    restored = r.view(first)
    assert restored["seat"] == 0 and restored["avatars"][0] == 4
    assert restored["offline"] == [] and restored["version"] == version
    assert restored["log"] and restored["names"][0] == "동"
    assert not restored["host"]
    # Reconnecting on the player's own turn wins the race with the bot.
    r.seen[first] -= 46
    while table.turn != 0:
        table.play(0)
    r.due = 0
    r.command(first, "view", {})
    assert r.view(first)["choices"] and table.turn == 0


@pytest.mark.parametrize("seat", range(4))
def test_solo_start_position_and_reconnect(monkeypatch, seat):
    calls = []

    def draw(n):
        calls.append(n)
        return seat

    monkeypatch.setattr("play.room.randbelow", draw)
    api = Tables(())
    r = api.dispatch(
        {"cmd": "new", "mode": "solo", "rules": "majsoul", "name": "나", "avatar": 4}
    )
    room = api.rooms[r["code"]]
    room.paused = True
    assert r["seat"] == seat and r["dealer"] == 0
    assert r["names"][seat] == "나" and r["avatars"][seat] == 4
    assert [i for i, p in enumerate(r["players"]) if "hand" in p] == [seat]
    assert bool(r["choices"]) == (seat == 0)
    auth = {"token": r["token"], "code": r["code"]}
    updated = api.dispatch({**auth, "cmd": "profile", "avatar": 1, "name": "복귀"})
    assert updated["avatars"][seat] == 1
    restored = api.dispatch({**auth, "cmd": "view"})
    assert restored["seat"] == seat and restored["names"][seat] == "복귀"
    assert restored["rules"] == "majsoul"
    other = api.dispatch({"cmd": "new", "mode": "friends"})
    assert other["seat"] == 0
    assert api.dispatch({"cmd": "new", "mode": "watch"})["seat"] is None
    assert calls == [4]
