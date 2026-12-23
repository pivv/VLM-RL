"""Scripted physical draws through the same offers used by the web table."""

import json
import os
import subprocess
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from play.mahjong.server import Handler, Tables
from play.mahjong.table import Table
from play.room import Room

from .test_rules import physical


def deal(east, draws, south=(), *, rules="tenhou"):
    table = Table((), 0, rules=rules)
    game = table._state.game
    # Reserve the initial indicator, chosen hands and draws. Deal the other
    # seats from the remaining shuffled tiles, without duplicating any ID.
    indicator, *reserved = physical([28, *east, *south, *draws])
    used = {indicator, *reserved}
    rest = [int(t) for t in game.mahjong_tiles if t not in used]
    n = 13 + len(south)
    start = reserved[:n] + rest[: 52 - n]
    hands = [start[i : i + 13] for i in range(0, 52, 13)]
    game.mahjong_tiles[:] = [indicator, *start, *reserved[n:], *rest[52 - n :]]
    game.tile_index = 53
    game.events.clear()
    table.advance(
        table.board.process_init(("init", False, [indicator], hands, *(None,) * 7))
    )
    return table


def kinds(t):
    return [c.kind for c in t.choices]


def discard_draw(t, seat, kind="discard"):
    while t.choices[0].kind == "pass":
        t.play(0)
    assert t.turn == seat
    tile = t.board.players[seat].hand[-1]
    t.play(
        next(
            i for i, c in enumerate(t.choices) if c.kind == kind and c.tiles == (tile,)
        )
    )


# East triplet, 123m 123p 12s and a pair of white dragons. Only 3s wins.
READY = [27, 27, 27, 0, 1, 2, 9, 10, 11, 18, 19, 31, 31]


def after_riichi(draw, east=READY, north_draw=29, south=(), *, rules="tenhou"):
    t = deal(east, [33, 32, 30, north_draw, draw, 15, 20], south, rules=rules)
    discard_draw(t, 0, "riichi")
    for seat in (1, 2, 3):
        discard_draw(t, seat)
    while t.turn != 0:
        assert t.choices[0].kind == "pass"
        t.play(0)
    assert t.board.players[0].is_reached
    return t


def test_riichi_only_discards_the_drawn_copy():
    t = after_riichi(31)
    p = t.describe(0)["players"][0]
    assert p["drawn"] and p["hand"][-1] == 126 and 125 in p["hand"][:-1]
    assert t.describe(0)["choices"] == [{"kind": "discard", "tiles": (126,)}]
    t.play(0)
    assert t.log[-1]["tsumogiri"] and t.log[-1]["tiles"] == (126,)


def test_riichi_tsumo_precedes_discard():
    t = after_riichi(20)
    assert kinds(t) == ["pass", "tsumo"]
    t.play(1)
    assert t.result["wins"][0]["kind"] == "tsumo"


def test_riichi_ron_precedes_next_draw():
    t = after_riichi(31, north_draw=20)
    assert kinds(t) == ["pass", "ron"]
    assert not t.describe(0)["players"][0]["drawn"]
    t.play(1)
    assert t.result["wins"][0]["from"] == 3


def test_pass_riichi_ron_keeps_furiten_after_tsumogiri():
    t = after_riichi(31, north_draw=20)
    assert kinds(t) == ["pass", "ron"]
    t.play(0)
    assert kinds(t) == ["discard"]
    t.play(0)
    assert t.board.players[0].is_furiten


def test_riichi_ankan_is_optional_and_can_win_on_rinshan():
    t = after_riichi(27)
    assert kinds(t) == ["pass", "ankan"]
    assert t.board.players[0].waiting_type == [20]
    t.play(1)
    assert len(t.describe(0)["dora"]) == 2
    assert t.board.players[0].waiting_type == [20]
    assert kinds(t) == ["pass", "tsumo"]
    assert 4 in t._state.offer[2][4]  # Rinshan kaihou
    t.play(1)
    assert t.result["delta"][0] > 0
    assert len(t.result["ura"]) == 2


def test_pass_riichi_ankan_returns_to_forced_discard():
    t = after_riichi(27)
    assert kinds(t) == ["pass", "ankan"]
    t.play(0)
    assert kinds(t) == ["discard"] and t.choices[0].tiles == (111,)
    assert len(t.board.dora_indicators) == 1


def test_legacy_rules_do_not_rob_ankan_even_for_kokushi():
    south = [0, 8, 9, 17, 18, 26, 28, 29, 30, 31, 32, 33, 33]
    t = after_riichi(27, south=south)
    assert t.board.players[1].waiting_type == [27]
    assert not t.board.players[1].is_furiten
    assert kinds(t) == ["pass", "ankan"]
    t.play(1)
    assert t.turn == 0 and kinds(t) == ["pass", "tsumo"]


def test_riichi_kan_that_would_lose_waits_is_not_offered():
    t = after_riichi(0, [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8])
    assert t.board.players[0].waiting_type == list(range(9))
    assert kinds(t) == ["pass", "tsumo"]
    t.play(0)
    assert kinds(t) == ["discard"]


def added_kan():
    # South waits on 3m with no other yaku. North discards it, East calls
    # pon, and one turn later East draws the fourth copy and adds it.
    east = [2, 2, 0, 4, 6, 8, 9, 11, 14, 16, 19, 24, 26]
    south = [0, 1, 10, 11, 12, 19, 20, 21, 23, 24, 25, 27, 27]
    t = deal(east, [31, 32, 33, 2, 30, 29, 28, 2, 16, 15], south)
    for seat in range(4):
        discard_draw(t, seat)
    assert t.turn == 0 and kinds(t) == ["pass", "pon"]
    t.play(1)
    t.play(0)
    for seat in (1, 2, 3):
        discard_draw(t, seat)
    while t.turn != 0:
        assert t.choices[0].kind == "pass"
        t.play(0)
    assert kinds(t) == ["pass", "chakan"]
    return t


def test_rob_added_kan_scores_before_rinshan_and_kan_dora():
    t = added_kan()
    before = t._state.game.tile_index
    t.play(1)
    assert t.turn == 1 and kinds(t) == ["pass", "ron"]
    assert t.choices[1].tiles == (11,)
    assert t._state.offer[2][4:] == ([3], [1])  # Chankan is the only yaku.
    t.play(1)
    assert t.result["wins"][0]["from"] == 0
    assert t.result["delta"] == [-1300, 1300, 0, 0]
    assert len(t.board.dora_indicators) == 1
    assert t._state.game.tile_index == before


@pytest.mark.parametrize("furiten", [None, "is_furiten", "is_temp_furiten"])
def test_passing_chankan_or_already_furiten_allows_kan_to_continue(furiten):
    t = added_kan()
    p = t.board.players[1]
    if furiten:
        setattr(p, furiten, True)
    t.play(1)
    if not furiten:
        assert t.turn == 1 and kinds(t) == ["pass", "ron"]
        t.play(0)
        assert p.is_temp_furiten
    assert t.turn == 0 and t.board.players[0].last_rinshan
    assert len(t.board.dora_indicators) == 2


def multiple_ron(rules, winners):
    # Three seven-pairs hands wait on the same last white dragon.
    others = []
    for start in (0, 6, 12):
        others.extend([f for f in range(start, start + 6) for _ in range(2)] + [31])
    east = [0, 2, 3, 5, 6, 7, 9, 11, 13, 15, 17, 21, 23]
    t = deal(east, [31], others, rules=rules)
    t.honba = t.board.combo = 2
    t.board.reach_stick = 3
    t.board.player_scores[0] -= 30
    t.start_scores = t.scores()
    discard_draw(t, 0)
    for seat in (1, 2, 3):
        assert t.turn == seat and kinds(t) == ["pass", "ron"]
        assert t.result is None and not t._state.game.settlements
        t.play(int(seat in winners))
    return t


def matching_faces():
    # East holds red and normal 5m. South calls chi on East's discard,
    # then West and North each discard a normal 5m.
    t = deal(
        [4, 4, 0, 1, 3, 6, 8, 12, 13, 21, 24, 26, 28],
        [2, 4, 4, 15],
        [0, 1, 3, 5, 6, 8, 10, 14, 15, 22, 23, 24, 27],
    )
    discard_draw(t, 0)
    assert t.choices[1].kind == "chi"
    t.play(1)
    t.play(len(t.choices) - 1)
    for seat in (2, 3):
        discard_draw(t, seat)
    while t.choices[0].kind == "pass":
        t.play(0)
    assert t.turn == 0 and t.choices[4].tiles == (17,)
    return t


def three_riichi():
    south = [k for k in range(3, 9) for _ in range(2)] + [21]
    west = [k for k in range(12, 18) for _ in range(2)] + [22]
    t = deal(READY, [33, 32, 30, 29], south + west)
    for seat in (0, 1, 2):
        discard_draw(t, seat, "riichi")
    while t.choices[0].kind == "pass":
        t.play(0)
    assert t.turn == 3 and t.board.reach_stick == 3
    return t


@pytest.mark.skipif(
    not os.getenv("CHROME_PATH"), reason="requires a browser and built web client"
)
def test_browser_after_riichi():
    # Local friend rooms with every seat occupied. No bot or mock API can
    # advance the game on behalf of the player exercising the web client.
    api = Tables(())
    chankan = added_kan()
    chankan.play(1)
    repeat = after_riichi(20)
    repeat.honba = repeat.board.combo = 2
    seats = {}
    for code, table in {
        "STICKS": three_riichi(),
        "REPEAT": repeat,
        "MATCH": matching_faces(),
        "TOUCH": matching_faces(),
        "DRAW": after_riichi(31),
        "PASS": after_riichi(27),
        "DECLINE": after_riichi(20),
        "KAN": after_riichi(27),
        "RON": after_riichi(31, north_draw=20),
        "ROB": chankan,
        "DOUBLE": multiple_ron("tenhou", (1, 2)),
        "TRIPLE": multiple_ron("majsoul", (1, 2, 3)),
        "ABORT": multiple_ron("tenhou", (1, 2, 3)),
    }.items():
        room = api.rooms[code] = Room(table, "friends", "동")
        tokens = [room.host, *(room.join(n) for n in "남서북")]
        room.command(room.host, "start", {})
        seats[code] = tokens[table.turn or 0]

    # Exercise the UI with real legal choices and deterministic hint indices.
    # In particular, the last pon is a different physical copy of the same
    # visible meld, whereas the three chi options must remain distinct.
    chi = deal(READY, [2], [0, 1, 3, 4, 5, 6, 8, 10, 14, 15, 22, 23, 24])
    discard_draw(chi, 0)
    assert kinds(chi) == ["pass", "chi", "chi", "chi"]
    pon, kan = Table((), 0), Table((), 0)
    pon.play(8)
    kan.play(8)
    kan.play(0)
    for code, (table, index) in {
        "HCHI": (chi, 2),
        "HPON": (pon, 3),
        "HOPEN": (kan, 1),
        "HCLOSED": (after_riichi(27), 1),
        "HADD": (added_kan(), 1),
        "HPASS": (added_kan(), 0),
        "HWIN": (after_riichi(20), 1),
        "HRON": (after_riichi(31, north_draw=20), 1),
        "HREADY": (deal(READY, [33]), 14),
        "HNINE": (deal([0, 8, 9, 17, 18, 26, 27, 28, 29, 4, 5, 6, 7], [12]), 1),
    }.items():
        room = api.rooms[code] = Room(table, "solo", "테스트")
        room.members[room.host] = table.turn
        room.names = ["테스트" if i == table.turn else None for i in range(4)]
        table.suggest = lambda index=index: index
        seats[code] = room.host

    script = Path(__file__).resolve().parents[2] / "web/mahjong/riichi.mjs"
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.tables = api
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            subprocess.run(
                ["node", str(script), str(server.server_port)],
                input=json.dumps(seats),
                text=True,
                check=True,
                timeout=45,
            )
        finally:
            server.shutdown()
            thread.join()
    assert api.rooms["DRAW"].game.log[-1]["tiles"] == (126,)
    assert api.rooms["PASS"].game.log[-1]["tiles"] == (111,)
    assert api.rooms["DECLINE"].game.board.players[0].is_furiten
    assert api.rooms["ROB"].game.result["delta"] == [-1300, 1300, 0, 0]
    for code in ("MATCH", "TOUCH"):
        assert api.rooms[code].game.log[-1]["tiles"] == (17,)


def test_declined_riichi_tsumo_blocks_later_ron():
    t = after_riichi(20)
    assert kinds(t) == ["pass", "tsumo"]
    t.play(0)
    t.play(0)
    assert t.board.players[0].is_furiten
    # The next two scripted draws are 7p and the same winning 3s.
    discard_draw(t, 1)
    discard_draw(t, 2)
    assert t.log[-1]["tiles"][0] // 4 == 20
    assert not (t.turn == 0 and "ron" in kinds(t))


def test_furiten_covers_other_wait_but_allows_self_draw():
    # 23s waits on 1s and 4s. Decline the 1s and discard it. The next
    # player's 4s must not offer ron, but drawing a 4s still wins.
    east = [27, 27, 27, 0, 1, 2, 9, 10, 11, 19, 20, 31, 31]
    t = deal(east, [33, 32, 30, 29, 18, 21, 28, 25, 21])
    discard_draw(t, 0, "riichi")
    for seat in (1, 2, 3):
        discard_draw(t, seat)
    while t.turn != 0:
        assert t.choices[0].kind == "pass"
        t.play(0)
    assert t.board.players[0].waiting_type == [18, 21]
    assert kinds(t) == ["pass", "tsumo"]
    t.play(0)
    t.play(0)
    for seat in (1, 2, 3):
        while t.choices[0].kind == "pass":
            assert t.turn != 0
            t.play(0)
        discard_draw(t, seat)
    while t.turn != 0:
        assert t.choices[0].kind == "pass"
        t.play(0)
    assert t.board.players[0].is_furiten
    assert kinds(t) == ["pass", "tsumo"]
    assert t.choices[1].tiles[0] // 4 == 21
    t.play(1)
    assert t.result["wins"][0]["kind"] == "tsumo"
