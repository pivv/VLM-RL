"""Greedy one-vs-three, both lineups. Each pair shares a seed and focal seat."""

import argparse
import hashlib
import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_pairs import play_match
from experiments.mahjong_vs_sl import choose_greedy
from play.mahjong.model import CHECKPOINTS, load_models
from play.mahjong.table import Table

DAN = (90, 45, 0, -135)


@dataclass
class Summary:
    """Keep counters rather than thousands of complete hanchan in RAM."""

    ranks: list[int] = field(default_factory=lambda: [0] * 4)
    points: int = 0
    hands: int = 0
    agari: int = 0
    deal_in: int = 0

    def add(self, game):
        seat = game["focal"]
        self.ranks[game["ranks"][seat] - 1] += 1
        self.points += round(game["points"][seat] * 1000)
        for hand in game["rounds"]:
            self.hands += 1
            self.agari += any(w["seat"] == seat for w in hand["wins"])
            self.deal_in += any(w.get("from") == seat for w in hand["wins"])

    def report(self, single=False):
        n = sum(self.ranks)
        avg = sum(i * c for i, c in enumerate(self.ranks, 1)) / n
        ss = sum(c * (i - avg) ** 2 for i, c in enumerate(self.ranks, 1))
        result = {
            "games": n,
            "ranks": list(self.ranks),
            "avg_rank": avg,
            "rank_se": math.sqrt(ss / (n * (n - 1))) if n > 1 else None,
            "points": self.points / n,
            "hands": self.hands,
            "agari": self.agari,
            "deal_in": self.deal_in,
        }
        if not single:
            result["dan"] = sum(d * c for d, c in zip(DAN, self.ranks, strict=True)) / n
        return result


def simulate(models, seed, seat, record, action, table_type=Table, *, single=False):
    table = table_type(models, seed, 171 if single else 169)
    moves = [] if record is None else record["moves"]
    match = play_match(
        table,
        seed,
        0,
        moves if record else [],
        action,
        moves.append if record is None else None,
        single_round=single,
    )
    if single:
        # Use a one-hand score delta, with initial seat as the tiebreak.
        # Neither hanchan placement bonuses nor ladder points apply.
        match["points"] = [(s - 25000) / 1000 for s in match["scores"]]
    del match["mcts"]
    match["focal"] = seat
    data = json.loads(
        json.dumps({"match": match, "moves": moves}, default=int, allow_nan=False)
    )
    if record is not None and data != record:
        raise ValueError("game replay mismatch")
    return data


def dump(file, obj):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            default=int,
            allow_nan=False,
            indent=2 if file.name in ("config.json", "summary.json") else None,
        )
    )
    tmp.replace(file)


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opponent", choices=("mahjax", "mortal", "epsilon", "web", "past"))
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="PPO candidate, default is the supervised web AI",
    )
    p.add_argument("--previous", type=Path, help="frozen reference for opponent=past")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=1000190000)
    p.add_argument(
        "--games",
        type=int,
        default=4,
        help="hanchan per lineup, use a multiple of four",
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument(
        "--single-no-red",
        action="store_true",
        help="one hand against three fixed local seats, one direction",
    )
    a = p.parse_args()
    if min(a.games, a.workers) < 1:
        p.error("games and workers must be positive")
    if (a.opponent == "past") != (a.previous is not None):
        p.error("--previous is required exclusively for past")
    candidate = "ppo" if a.checkpoint else "web"
    if a.single_no_red and a.opponent not in ("web", "past"):
        p.error("the external adapters require red hanchan")
    if candidate == a.opponent:
        p.error("select --checkpoint when evaluating against web")
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "opponent": a.opponent,
        "start": a.start,
        "web": list(CHECKPOINTS[:3]),
        "rules": "tenhou",
        "game_type": 171 if a.single_no_red else 169,
    }
    if "web" not in (candidate, a.opponent):
        del cfg["web"]
    if a.checkpoint:
        cfg["checkpoint"] = fingerprint(a.checkpoint)
    if a.previous:
        cfg["previous"] = fingerprint(a.previous)
    config = a.out / "config.json"
    if config.exists():
        if json.loads(config.read_text()) != cfg:
            raise ValueError("incompatible arena settings")
    elif a.verify_only:
        raise ValueError("missing config")
    else:
        dump(config, cfg)
    bridge = None
    if not a.verify_only:
        models = load_models() if "web" in cfg else ()
        policies = {
            name: load(file)
            for name, file in (("ppo", a.checkpoint), ("past", a.previous))
            if file
        }
        if a.opponent == "mahjax":
            from experiments.mahjong_mahjax import choose, official, public_inputs

            infer = official(Path("runs/mahjax-weights"))
            infer(
                public_inputs(Table((), 0, 169).observation, False)
            ).block_until_ready()
        elif a.opponent in ("mortal", "epsilon"):
            from experiments.mahjong_external import ArenaTable, External

            bridge = External(a.opponent)
    else:
        models = ()
    lock = threading.Lock()
    lineups = (candidate,) if a.single_no_red else (candidate, a.opponent)
    results = {}
    totals = {name: Summary() for name in lineups}

    @torch.inference_mode()
    def one(job):
        i, focus = job
        seat = i % 4
        seed = a.start + i
        path = a.out / f"{seed}-{focus}.json"
        if not path.exists():
            if a.verify_only:
                raise ValueError(f"missing {path}")

            def decide(t, _, step):
                name = (
                    candidate
                    if (t.turn == seat) == (focus == candidate)
                    else a.opponent
                )
                if name in policies:
                    logits = policies[name].action_logits([t.observation])[0]
                    return choose_greedy(t.choices, logits), []
                if name == "web":
                    return t.suggest(), []
                if a.opponent == "mahjax":
                    return choose(t, infer), []
                return bridge.choose(t), []

            data = simulate(
                models,
                seed,
                seat,
                None,
                decide,
                Table if bridge is None else ArenaTable,
                single=a.single_no_red,
            )
            dump(path, data)
        verified = simulate(
            (), seed, seat, json.loads(path.read_text()), None, single=a.single_no_red
        )["match"]
        with lock:
            results[job] = verified
            if all((i, name) in results for name in lineups):
                for name in lineups:
                    totals[name].add(results.pop((i, name)))
                dump(
                    a.out / "summary.json",
                    {name: t.report(a.single_no_red) for name, t in totals.items()},
                )
            count = sum(totals[candidate].ranks) * len(lineups) + len(results)
            print(seed, focus, verified["ranks"][seat], count, flush=True)

    try:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            list(
                pool.map(
                    one,
                    ((i, name) for i in range(a.games) for name in lineups),
                )
            )
    finally:
        if bridge is not None:
            bridge.close()
    print((a.out / "summary.json").read_text())


if __name__ == "__main__":
    main()
