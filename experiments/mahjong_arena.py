"""Greedy one-vs-three, both lineups. Each pair shares a seed and focal seat."""

import argparse
import hashlib
import json
import math
import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from queue import SimpleQueue

import numpy as np
import torch

from experiments import mahjong_arena_forecast
from experiments.mahjong_arena_stats import Behavior
from experiments.mahjong_mixed import load
from experiments.mahjong_pairs import play_match
from experiments.mahjong_vs_sl import choose_greedy
from experiments.mahjong_wu_arena_report import DAN
from play.mahjong.model import CHECKPOINTS, load_models
from play.mahjong.table import Table

MIAI = ("miai", "miai-a", "miai-c", "miai-h")


@dataclass
class Summary:
    """Keep counters rather than thousands of complete hanchan in RAM."""

    ranks: list[int] = field(default_factory=lambda: [0] * 4)
    points: int = 0
    net_score: int | None = 0
    hands: int = 0
    agari: int = 0
    deal_in: int = 0

    def add(self, game, seat=None):
        if seat is None:
            seat = game["focal"]
        self.ranks[game["ranks"][seat] - 1] += 1
        self.points += round(game["points"][seat] * 1000)
        if "scores" not in game:
            self.net_score = None
        elif self.net_score is not None:
            self.net_score += game["scores"][seat] - 25000
        for hand in game["rounds"]:
            self.hands += 1
            self.agari += any(w["seat"] == seat for w in hand["wins"])
            self.deal_in += any(w.get("from") == seat for w in hand["wins"])

    def seat_rates(self):
        n = sum(self.ranks)
        return {
            "seats": n,
            "ranks": self.ranks.copy(),
            "rank_rates": [count / n for count in self.ranks],
            "avg_rank": sum(i * count for i, count in enumerate(self.ranks, 1)) / n,
            "dan": sum(d * c for d, c in zip(DAN, self.ranks, strict=True)) / n,
            "net_score": self.net_score / n if self.net_score is not None else None,
            "hands": self.hands,
            "agari": self.agari,
            "agari_rate": self.agari / self.hands,
            "deal_in": self.deal_in,
            "deal_in_rate": self.deal_in / self.hands,
        }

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
            result["net_score"] = (
                self.net_score / n if self.net_score is not None else None
            )
        return result


def count_lineup(totals, game, focal_model, other_model):
    """Count every seat. A double ron is two wins and one deal-in."""
    for seat in range(4):
        name = focal_model if seat == game["focal"] else other_model
        totals[name].add(game, seat)


def pair_row(candidate, opponent):
    """Record the same focal seat once for each lineup."""
    if (
        candidate["seed"] != opponent["seed"]
        or candidate["focal"] != opponent["focal"]
        or candidate["rounds"][0]["wall"] != opponent["rounds"][0]["wall"]
    ):
        raise ValueError("lineups require a common seed, opening wall and focal seat")
    i = candidate["focal"]
    return {
        "seed": candidate["seed"],
        "focal": i,
        "ranks": [g["ranks"][i] for g in (candidate, opponent)],
        "points": [round(g["points"][i] * 1000) for g in (candidate, opponent)],
    }


def paired_summary(rows):
    """Resample paired starting seeds. Keep all four seats of a table together."""
    rows = sorted(rows, key=lambda row: row["seed"])
    if not rows or len({row["seed"] for row in rows}) != len(rows):
        raise ValueError("one pair per distinct seed required")
    rank = np.array([row["ranks"] for row in rows])
    points = np.array([row["points"] for row in rows])
    # The other three seats in B are the candidate copies, and vice versa.
    # Seat ranks sum to 10 in each game. Each model plays four seats per seed.
    gap = (rank[:, 0] - rank[:, 1]) / 2
    result = {
        "pairs": len(rows),
        "focal_seats": np.bincount([r["focal"] for r in rows], minlength=4).tolist(),
        "candidate_mean_rank": 2.5 + float(gap.mean()) / 2,
        "opponent_mean_rank": 2.5 - float(gap.mean()) / 2,
        "rank_gap": float(gap.mean()),
        "candidate_first_rate": float(
            ((rank[:, 0] == 1).sum() + (rank[:, 1] != 1).sum()) / (4 * len(rows))
        ),
        "candidate_last_rate": float(
            ((rank[:, 0] == 4).sum() + (rank[:, 1] != 4).sum()) / (4 * len(rows))
        ),
        "seeds": rows,
    }
    # Accumulate in small batches even for the full 20,000-seed benchmark.
    rng = np.random.default_rng(1222)
    # The four rank rewards sum to zero. On the reverse table the three
    # candidate seats earn the negative of the opponent's solo reward.
    solo_pt = np.asarray(DAN)[rank - 1]
    pt = (solo_pt[:, 0] - solo_pt[:, 1]) / 4
    values = np.stack((gap, points[:, 0], points[:, 1], pt), axis=1)
    if len(rows) > 1:
        samples = np.concatenate(
            [
                values[rng.integers(len(rows), size=(100, len(rows)))].mean(axis=1)
                for _ in range(50)
            ]
        )
        result["bootstrap_95"] = dict(
            zip(
                (
                    "rank_gap",
                    "candidate_focal_points",
                    "opponent_focal_points",
                    "candidate_dan",
                ),
                np.quantile(samples, [0.025, 0.975], axis=0).T.tolist(),
                strict=True,
            )
        )
    return result


def simulate(
    models,
    seed,
    seat,
    record,
    action,
    table_type=Table,
    *,
    single=False,
    inspect_move=None,
):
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
        inspect_move=inspect_move,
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


def external_player(name, workers, bridges):
    from experiments.mahjong_external import External

    # One PrismBridge process has a single request/response stream. MJAI
    # sessions of the other adapters can share one loaded inference engine.
    if name != "epsilon" or workers == 1:
        bridge = External(name)
        bridges.append(bridge)
        return bridge.choose
    available = SimpleQueue()
    for _ in range(workers):
        bridge = External(name)
        bridges.append(bridge)
        available.put(bridge)

    def choose(table):
        bridge = available.get()
        try:
            return bridge.choose(table)
        finally:
            available.put(bridge)

    return choose


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "opponent", choices=("mahjax", "mortal", "epsilon", *MIAI, "web", "past")
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="PPO candidate, default is the supervised web AI",
    )
    p.add_argument("--candidate", choices=("mahjax", "mortal", "epsilon", *MIAI, "web"))
    p.add_argument("--arena-tables", type=int, default=0)
    p.add_argument("--arena-device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--previous", type=Path, help="frozen reference for opponent=past")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--check-only",
        action="store_true",
        help="run one move with a prepared external player",
    )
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
        "--skip-failed-pairs",
        action="store_true",
        help="Exclude both lineups if an individual record fails verification",
    )
    p.add_argument(
        "--single-no-red",
        action="store_true",
        help="one hand against three fixed local seats, one direction",
    )
    a = p.parse_args(argv)
    if a.check_only:
        if a.opponent == "mahjax":
            from experiments.mahjong_mahjax import choose, official

            t = Table((), 1000570000, 169)
            t.play(choose(t, official(Path("runs/mahjax-weights"))))
        elif a.opponent in ("epsilon", *MIAI, "mortal"):
            from contextlib import closing

            from experiments.mahjong_external import ArenaTable, External

            t = ArenaTable((), 1000570000, 169)
            with closing(External(a.opponent)) as player:
                t.play(player.choose(t))
        else:
            p.error("--check-only requires an external opponent")
        print(f"{a.opponent}  추론 통과")
        return
    if a.out is None:
        p.error("--out is required for games")
    if min(a.games, a.workers) < 1:
        p.error("games and workers must be positive")
    if (a.opponent == "past") != (a.previous is not None):
        p.error("--previous is required exclusively for past")
    if a.candidate and a.checkpoint:
        p.error("select a candidate or a checkpoint")
    if a.arena_tables < 0:
        p.error("--arena-tables must be nonnegative")
    if a.skip_failed_pairs and (a.verify_only or a.single_no_red):
        p.error("--skip-failed-pairs requires a live paired arena")
    candidate = "ppo" if a.checkpoint else a.candidate or "web"
    players = (candidate, a.opponent)
    native = a.arena_tables > 0 and not a.single_no_red and "web" not in players
    if a.arena_device == "cuda" and not native and not a.verify_only:
        p.error("CUDA arena needs batched four-seat matches without the web AI")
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
    if a.candidate:
        cfg["candidate"] = candidate
    if any(n in MIAI for n in players):
        from experiments.mahjong_external import MIAI_BOT, MIAI_VERSION

        for n in players:
            if n in MIAI:
                cfg[n] = {
                    "version": MIAI_VERSION,
                    "bot": MIAI_BOT if n == "miai" else n[-1].upper(),
                }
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
    external, bridges = {}, []
    table_type = Table
    if not a.verify_only:
        models = load_models() if "web" in cfg else ()
        policies = {
            name: load(file).to(a.arena_device)
            for name, file in (("ppo", a.checkpoint), ("past", a.previous))
            if file
        }
        if "mahjax" in players:
            from experiments.mahjong_mahjax import choose, official, public_inputs

            infer = official(Path("runs/mahjax-weights"))
            infer(
                public_inputs(Table((), 0, 169).observation, False)
            ).block_until_ready()
            external["mahjax"] = lambda table: choose(table, infer)
        try:
            for name in players:
                if name in ("mortal", "epsilon", *MIAI):
                    from experiments.mahjong_external import ArenaTable

                    table_type = ArenaTable
                    workers = min(
                        a.workers, a.games * 2, a.arena_tables if native else a.workers
                    )
                    external[name] = external_player(name, workers, bridges)
        except BaseException:
            for bridge in bridges:
                bridge.close()
            raise
    else:
        models = ()
    lock = threading.RLock()
    lineups = (candidate,) if a.single_no_red else (candidate, a.opponent)
    results = {}
    pairs = []
    totals = {name: Summary() for name in lineups}
    behavior = {name: Counter() for name in players}
    all_seats = {name: Summary() for name in (candidate, a.opponent)}

    excluded = {}

    def failed(job, exc):
        i, focus = job
        seed = a.start + i
        reason = f"{type(exc).__name__}: {exc}"[:512]
        with lock:
            excluded.setdefault(seed, {})[focus] = reason
            for name in lineups:
                results.pop((i, name), None)
            dump(a.out / "excluded.json", excluded)
        print(f"[{a.out.name}] 제외  seed {seed}  {focus}  {reason}", flush=True)

    def run_one(job):
        try:
            one(job)
        except (ValueError, TypeError, IndexError, KeyError, AssertionError) as exc:
            if not a.skip_failed_pairs:
                raise
            failed(job, exc)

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
                    return choose_greedy(t.choices, logits, policies[name]), []
                if name == "web":
                    return t.suggest(), []
                return external[name](t), []

            data = simulate(
                models,
                seed,
                seat,
                None,
                decide,
                table_type,
                single=a.single_no_red,
            )
            dump(path, data)
        data = json.loads(path.read_text())
        readings = {}
        if (
            candidate == "ppo"
            and (path.parent / "decisions" / (path.stem + ".npz")).is_file()
        ):
            from experiments.mahjong_wu_scores import load as load_scores

            saved = load_scores(path, data, cfg["checkpoint"])
            readings = {
                idx: saved[id(row)]
                for idx, row in enumerate(data["moves"])
                if id(row) in saved
            }
        observer = Behavior(seat, readings)
        verified = simulate(
            (),
            seed,
            seat,
            data,
            None,
            single=a.single_no_red,
            inspect_move=observer.inspect,
        )["match"]
        count_result(job, verified, observer.finish(verified))

    def count_result(job, verified, observed):
        i, focus = job
        seed, seat = a.start + i, i % 4
        with lock:
            if seed in excluded:
                return
            # Only publish statistics for whole, verified pairs. Never count
            # the surviving half of a failed seed, even for behavior metrics.
            results[job] = verified, observed
            if all((i, name) in results for name in lineups):
                if len(lineups) == 2:
                    try:
                        pair = pair_row(*(results[i, name][0] for name in lineups))
                    except ValueError as exc:
                        if not a.skip_failed_pairs:
                            raise
                        failed(job, exc)
                        return
                    pairs.append(pair)
                    count_lineup(
                        all_seats, results[i, candidate][0], candidate, a.opponent
                    )
                    count_lineup(
                        all_seats, results[i, a.opponent][0], a.opponent, candidate
                    )
                    dump(
                        a.out / "all_seats.json",
                        {name: t.seat_rates() for name, t in all_seats.items()},
                    )
                for name in lineups:
                    game, seats = results.pop((i, name))
                    totals[name].add(game)
                    for i_seat, stats in enumerate(seats):
                        side = (
                            candidate
                            if (i_seat == seat) == (name == candidate)
                            else a.opponent
                        )
                        behavior[side].update(stats)
                dump(
                    a.out / "summary.json",
                    {name: t.report(a.single_no_red) for name, t in totals.items()},
                )
            count = sum(totals[candidate].ranks) * len(lineups) + len(results)
            print(
                f"[{a.out.name}] {seed} {focus} {verified['ranks'][seat]}  {count}/{len(jobs)}반장",
                flush=True,
            )

    jobs = [(i, name) for i in range(a.games) for name in lineups]
    try:
        if native and not a.verify_only:
            from experiments.mahjong_arena_batch import play

            def file(job):
                return a.out / f"{a.start + job[0]}-{job[1]}.json"

            def publish(job, data):
                observed = data.pop("behavior")
                entries = data.pop("wu_scores", None)
                # Supplemental trio cycles only need verified totals and per-seed ranks.
                if os.getenv("WU_ARENA_SUMMARY_ONLY") != "1":
                    dump(file(job), data)
                if entries:
                    from experiments.mahjong_wu_scores import save

                    try:
                        save(file(job), cfg["checkpoint"], entries)
                    except OSError as exc:
                        print(f"아레나 예측 저장 실패  {file(job)}  {exc}", flush=True)
                count_result(job, data["match"], observed)

            pending = []
            for job in jobs:
                if file(job).exists():
                    run_one(job)
                else:
                    pending.append(job)
            if pending:
                timing = play(
                    pending,
                    candidate,
                    a.opponent,
                    policies,
                    external,
                    start=a.start,
                    device=a.arena_device,
                    tables=a.arena_tables,
                    workers=a.workers,
                    publish=publish,
                    failed=failed if a.skip_failed_pairs else None,
                    events=bool(bridges),
                    record_scores=bool(
                        candidate == "ppo"
                        and getattr(policies[candidate], "decision_tokens", False)
                        and getattr(policies[candidate], "opponents", None) is not None
                        and os.getenv("WU_ARENA_SCORES", "1") != "0"
                    ),
                )
                dump(a.out / "timing.json", timing)
                if timing["games"]:
                    print(
                        f"[{a.out.name}] {timing['steps_s']:,.1f}스텝/s  {timing['games']}반장 {timing['elapsed']:.1f}초  "
                        f"같은 처리량 기준 256반장 {timing['estimated_256_seconds'] / 60:.1f}분",
                        flush=True,
                    )
        else:
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                list(pool.map(run_one, jobs))
    finally:
        for bridge in bridges:
            bridge.close()
    if a.skip_failed_pairs:
        dump(a.out / "excluded.json", excluded)
        if not pairs:
            raise ValueError(f"유효 대결 쌍이 없습니다. {a.out / 'excluded.json'} 확인")
        if len(pairs) + len(excluded) != a.games:
            raise RuntimeError("arena pair accounting mismatch")
    for stats in behavior.values():
        mahjong_arena_forecast.finalize(stats)
    dump(a.out / "behavior.json", behavior)
    if pairs:
        report = paired_summary(pairs)
        if a.skip_failed_pairs:
            report.update(requested_pairs=a.games, excluded_pairs=len(excluded))
        dump(a.out / "paired.json", report)
    print((a.out / "summary.json").read_text())


if __name__ == "__main__":
    main()
