"""Two opposite Astra seats versus two web AI seats. No shared private context."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from experiments.astra_cost import cost
from experiments.astra_options import Advisor, digest, payload
from experiments.astra_selected import read_log
from play.mahjong.model import load_models
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.constants import AKADORAS

INSTRUCTIONS = """Play Japanese riichi mahjong. Maximize your own final placement points independently. Choose one legal action verbatim for id 0. Passing declines only this offer."""
RULES = """Tenhou four-player hanchan (East+South, West extension below 30000, bust below zero). Final points=(score-30000)/1000+[40,10,-10,-20] by rank. Red fives, open tanyao, furiten, triple ron abort.
Standard m/p/s/z notation, 0 red five. Seat order 0..3. Public history seat:action tiles, d=discard, r=riichi discard, *=tsumogiri. Draw is in hand, suffix draw discards that copy. Meld lists all tiles."""


def tile(t):
    if t >= 108:
        return f"{t // 4 - 26}z"
    rank = 0 if t in AKADORAS else t // 4 % 9 + 1
    return f"{rank}{'mps'[t // 36]}"


def tiles(ids):
    return "".join(tile(t) for t in ids)


def move(c, drawn):
    suffix = " draw" if c.kind in ("discard", "riichi") and c.tiles[0] == drawn else ""
    return (c.kind + " " + tiles(c.tiles)).rstrip() + suffix


SHORT = {"discard": "d", "riichi": "r"}


def item(obs):
    # No table handle, wall, other hands, model scores, seed or other Astra
    # seat's private decisions are accessible through this observation.
    drawn = obs.hand[-1] if obs.drawn else None
    legal = {}
    for i, c in enumerate(obs.choices):
        legal.setdefault(move(c, drawn), i)
    state = {
        "round": "ESWN"[obs.round_index // 4] + str(obs.round_index % 4 + 1),
        "you": obs.seat,
        "dealer": obs.dealer,
        "wind": "ESWN"[(obs.seat - obs.dealer) % 4],
        "scores": [100 * x for x in obs.scores],
        "honba": obs.honba,
        "riichi_sticks": obs.sticks,
        "remaining": obs.remaining,
        "indicators": tiles(obs.indicators),
        "hand": tiles(obs.hand),
        "drawn": tile(drawn) if drawn is not None else None,
        "history": " ".join(
            f"{m.seat}:{SHORT.get(m.kind, m.kind)}{tiles(m.tiles)}"
            + ("*" if m.drawn else "")
            for m in obs.history
        ),
        "legal": list(legal),
    }
    return {"plan": {}, "state": state}, legal


def build(kind, items):
    if kind != "play" or len(items) != 1:
        raise ValueError("one isolated view per request")
    body = payload(
        kind,
        items,
        rules=RULES,
        instructions=INSTRUCTIONS,
        fields={"action": {"type": "string", "enum": items[0]["state"]["legal"]}},
    )
    body["max_output_tokens"] = 640
    return body


def replay_index(table, actions):
    """Match an exact physical action. Unlogged optional offers were declined."""
    pos = len(table.log)
    if pos < len(actions) and actions[pos]["seat"] == table.turn:
        action = actions[pos]
        for j, c in enumerate(table.choices):
            if c.kind == action["kind"] and list(c.tiles) == action["tiles"]:
                return j
    if table.choices[0].kind != "pass":
        raise ValueError(f"unmatched public action {pos}")
    return 0


def play_table(i, seed, out, budget, limit, models):
    path = out / f"calls-{i}.jsonl"
    advisor = Advisor(path, budget, build=build)
    recorded = set(advisor.cache)
    report = out / f"rounds-{i}.json"
    previous = json.loads(report.read_text()) if report.exists() else []
    t = Table(models, seed, 169)
    rows = []
    while True:
        prior = previous[len(rows)]["actions"] if len(rows) < len(previous) else None
        while t.phase == "play":
            if len(t.choices) == 1:
                a = 0
            elif t.turn % 2 == i:
                entry, legal = item(t.observation)
                if len(legal) == 1:
                    a = next(iter(legal.values()))
                else:
                    key = digest(entry)
                    if recorded and key not in advisor.cache:
                        raise ValueError(
                            "replay diverged before last recorded decision"
                        )
                    recorded.discard(key)
                    (answer,) = advisor.get("play", [entry], 1)
                    a = legal[answer["action"]]
            elif prior is not None:
                a = replay_index(t, prior)
            else:
                a = t.suggest()
            t.play(a)
        row = {
            "table": i,
            "astra_seats": [i, i + 2],
            "round": int(t.round),
            "honba": int(t.honba),
            "scores": t.scores(),
            "actions": t.log,
            "cumulative_calls": advisor.calls,
            **t.result,
        }
        if len(rows) < len(previous):
            old = previous[len(rows)]
            row["cumulative_calls"] = old["cumulative_calls"]
            if json.loads(json.dumps(row)) != old:
                raise ValueError("recorded round no longer matches")
        rows.append(row)
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in (
                        "table",
                        "round",
                        "honba",
                        "scores",
                        "draw",
                        "delta",
                        "points",
                    )
                }
            ),
            flush=True,
        )
        if len(rows) > len(previous):
            tmp = report.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, indent=2))
            tmp.replace(report)
        if t.phase == "end" or (limit and len(rows) >= limit):
            return rows
        t.deal()


def run(seed, out, budget, limit):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    config = out / "config.json"
    settings = {
        "seed": seed,
        "game_type": 169,
        "rules": "tenhou",
        "astra_seats": [[0, 2], [1, 3]],
    }
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError("different match in output directory")
    config.write_text(json.dumps(settings))
    models = load_models()
    # No shared messages between seats or between mirror tables. Replay
    # uses only hash-matching actions and restarts at the same initial wall.
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(play_table, i, seed, out, budget, limit, models)
            for i in range(2)
        ]
        results = [job.result() for job in jobs]
    (out / "rounds.json").write_text(json.dumps(results, indent=2))
    print(cost([r for i in range(2) for r in read_log(out / f"calls-{i}.jsonl")]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1000020000)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--calls", type=int, default=0, help="cumulative paid request limit per table"
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=0,
        help="optional cap per table, zero plays full matches",
    )
    args = parser.parse_args()
    if min(args.calls, args.rounds) < 0:
        parser.error("negative cap")
    run(args.seed, args.out, args.calls, args.rounds)
