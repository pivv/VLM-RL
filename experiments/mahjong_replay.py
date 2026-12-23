"""Verify saved public actions against the seeded wall and export an offline viewer.

Only for fully recorded AI tables. This contains all four players' hands.
There is no network client or model inference in this path.
"""

import argparse
import base64
import hashlib
import json
from collections import Counter
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from experiments.astra_options import Advisor, digest
from experiments.mahjong_astra import build, item, replay_index
from play.mahjong.table import Table

WEB = Path(__file__).resolve().parents[1] / "web" / "mahjong"


def check_choice(table, index, cache, astra, totals):
    seat = table.turn
    if seat in astra and len(table.choices) > 1 and cache is not None:
        entry, legal = item(table.observation)
        if len(legal) > 1:
            answer = cache.get(digest(entry))
            if not answer or legal[answer["action"]] != index:
                raise ValueError("saved Astra decision does not match the replay")
            totals[seat]["verified_decisions"] += 1
    choice = table.choices[index]
    totals[seat][choice.kind] += 1
    if choice.kind in ("discard", "riichi"):
        # A reached player usually has no choice of tile.
        if table.board.players[seat].is_reached:
            return
        hand = table.observation.hand
        good = {
            c.tiles[0]
            for c in table.choices
            if table.board.compute_hand_is_tenpai([x for x in hand if x != c.tiles[0]])
        }
        if good:
            totals[seat]["can_finish_tenpai"] += 1
            totals[seat]["chose_tenpai"] += choice.tiles[0] in good


def match_frames(seed, records, *, cache=None):
    table = Table((), seed, 169)
    rounds = []
    totals = [Counter() for _ in range(4)]
    for i, expected in enumerate(records):
        if i:
            table.deal()
        # Compare the full physical order at deal time. Renchan can change
        # the round label even if the shuffled walls are still identical.
        wall = bytes(map(int, table._state.game.mahjong_tiles))
        if sorted(wall) != list(range(136)):
            raise ValueError("invalid physical wall")
        wall_id = hashlib.sha256(wall).hexdigest()
        actions = expected["actions"]
        pos = 0
        frames = []
        while table.phase == "play":
            index = replay_index(table, actions)
            check_choice(table, index, cache, expected["astra_seats"], totals)
            if table.choices[index].kind == "pass":
                table.play(index)
                continue
            frame = table.describe(None)
            del frame["log"]
            frames.append(frame)
            table.play(index)
            pos += 1
        frame = table.describe(None)
        actual = {
            "actions": frame.pop("log"),
            "scores": frame["scores"],
            "round": frame["round"],
            "honba": frame["honba"],
            **table.result,
        }
        if pos != len(actions) or json.loads(json.dumps(actual)) != {
            k: expected[k] for k in actual
        }:
            raise ValueError(f"settlement or action mismatch in round {i}")
        for payer in {w["from"] for w in table.result["wins"] if "from" in w}:
            totals[payer]["deal_in"] += 1
        frames.append(frame)
        rounds.append({"actions": actions, "frames": frames, "wall": wall_id})
    return rounds, totals


def export(path, output):
    config = json.loads((path / "config.json").read_text())
    if (config["game_type"], config["rules"]) != (169, "tenhou"):
        raise ValueError("expected Tenhou hanchan")
    matches = []
    for i, seats in enumerate(config["astra_seats"]):
        records = json.loads((path / f"rounds-{i}.json").read_text())
        if not records or any(
            row["astra_seats"] != seats or row["table"] != i for row in records
        ):
            raise ValueError("seat assignment mismatch")
        cache = Advisor(path / f"calls-{i}.jsonl", 0, build=build).cache
        frames, stats = match_frames(config["seed"], records, cache=cache)
        matches.append({"astra": seats, "rounds": frames, "stats": stats})
        print(
            "table",
            i,
            "checked",
            sum(s["verified_decisions"] for s in stats),
            "Astra decisions",
        )
    tiles = {
        tile.stem: "data:image/png;base64,"
        + base64.b64encode(tile.read_bytes()).decode()
        for tile in (WEB / "public/tiles").glob("*.png")
    }
    data = json.dumps(
        {"matches": matches, "tiles": tiles}, separators=(",", ":")
    ).replace("<", r"\u003c")
    with TemporaryDirectory() as d:
        js = Path(d) / "replay.js"
        run(
            [
                str(WEB / "node_modules/.bin/esbuild"),
                "src/replay.jsx",
                "--bundle",
                "--minify",
                f"--outfile={js}",
            ],
            cwd=WEB,
            check=True,
        )
        html = f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:">
<title>월하마작 · Astra 대국 복기</title><style>{js.with_suffix(".css").read_text()}</style>
<div id="viewer"></div><script>window.mahjongReplay={data}</script><script>{js.read_text()}</script></html>"""
    output.write_text(html)
    print(output, [sum(len(r["actions"]) for r in m["rounds"]) for m in matches])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.path, args.output)
