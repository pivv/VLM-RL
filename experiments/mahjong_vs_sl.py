"""Seat-swapped hanchan against the frozen supervised web player."""

import argparse
import hashlib
import json
import multiprocessing as mp
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.mahjong_call_probe import bootstrap_models, choose_call
from experiments.mahjong_mixed import load
from experiments.mahjong_pair_report import pair_results
from experiments.mahjong_pairs import play_match
from play.mahjong.model import CHECKPOINTS, load_models
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.policy import encode


def choose_greedy(choices, logits, policy=None):
    """Marginalize over the second decision in the checkpoint's own order."""
    if choices[0].kind != "discard":
        return int(logits.argmax())
    groups = defaultdict(list)
    declare_first = getattr(policy, "decision_tokens", False)
    for i, choice in enumerate(choices):
        key = choice.kind if declare_first else choice.tiles[0]
        groups[key].append(i)
    probabilities = logits[: len(choices)].softmax(-1).tolist()
    group = max(
        groups.values(), key=lambda indices: sum(probabilities[i] for i in indices)
    )
    return max(group, key=probabilities.__getitem__)


def _init(policy, legacy, call_models=None):
    global _policy, _legacy, _call_models
    _policy, _legacy, _call_models = policy, legacy, call_models


@torch.inference_mode()
def _match(job):
    seed, side, path, sample = job
    np.random.seed(seed)
    table = Table(_legacy, seed, 169, rules="tenhou")
    streams = [torch.Generator().manual_seed(seed * 4 + i) for i in range(4)]

    def choose(t, ppo_seat, step):
        if not ppo_seat:
            return t.suggest(), []
        logits = _policy.action_logits([t.observation])
        if sample:
            return torch.multinomial(
                logits[0].softmax(-1), 1, generator=streams[t.turn]
            ).item(), []
        original = choose_greedy(t.choices, logits[0], _policy)
        if _call_models is not None:
            chosen = choose_call(t, logits[0], original, _call_models)
            if chosen != original:
                return chosen, [{"original": original, "changed_by": "call_probe"}]
        return original, []

    moves = []
    match = play_match(table, seed, side, [], choose, moves.append, candidate="ppo")
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps({"match": match, "moves": moves}, default=int, allow_nan=False)
    )
    temp.replace(path)
    return path.name, match["ranks"]


def verify(match, moves, stats=None):
    """Replay every legal choice without model inference."""

    def missing(*_):
        raise ValueError("incomplete record")

    # Diagnostics only. Neither policy is queried during the replay.
    ready = set()

    def inspect(t, row):
        who = "ppo" if t.turn in match["ppo"] else "sl"
        counts = stats[who]
        if t.choices[0].kind == "pass":
            kind = t.choices[1].kind
            counts["offered_" + kind] += 1
            counts["took_" + kind] += int(row["index"] > 0)
            return
        if row["forced"]:
            return
        obs = t.observation
        features = encode(obs, hand_shape=True).shape
        tile = t.choices[row["index"]].tiles[0]
        f = features[obs.hand.index(tile)]
        shanten, extra = round(float(f[0]) * 3), int(f[1])
        if shanten == 0:
            key = row["deal"], t.turn
            if key not in ready:
                counts["hands_reached_tenpai"] += 1
                ready.add(key)
        # A higher shanten may be intentional, e.g. when defending.
        best = shanten - extra
        bucket = "tenpai" if best == 0 else "one_away" if best == 1 else "farther"
        counts[bucket + "_opportunities"] += 1
        counts[bucket + "_kept"] += int(extra == 0)
        counts["discards"] += 1
        counts["tsumogiri"] += int(obs.drawn and tile == obs.hand[-1])
        if any(s.reached for i, s in enumerate(obs.seats) if i != t.turn):
            counts["vs_riichi"] += 1
            counts["vs_riichi_shanten_increase_over_min"] += int(extra > 0)

    seed = match["seed"]
    replay = play_match(
        Table((), seed, 169, rules="tenhou"),
        seed,
        match["ppo"][0],
        moves,
        missing,
        missing,
        inspect_move=inspect if stats is not None else None,
        candidate="ppo",
    )
    if json.loads(json.dumps(replay, default=int)) != match:
        raise ValueError("replay mismatch")


def summarize(out, *, verify_moves=True):
    config = json.loads((out / "config.json").read_text())
    pairs = []
    diagnostics = {"sl": Counter(), "ppo": Counter()}
    count = 0
    for seed in range(config["start"], config["start"] + config["pairs"]):
        pair = []
        for side in (0, 1):
            record = json.loads((out / f"{seed}-{side}.json").read_text())
            match, moves = record["match"], record["moves"]
            if match["seed"] != seed:
                raise ValueError("wrong wall seed")
            if verify_moves:
                verify(match, moves, diagnostics)
            pair.append(match)
            count += len(moves)
        pairs.append(pair)
    stats = pair_results(pairs, candidate="ppo", baseline="sl")
    return {
        "pairs": len(pairs),
        "moves": count,
        "verified": verify_moves,
        "decisions": diagnostics if verify_moves else None,
        **stats,
    }


def training_counts(saved):
    """Return matches seen and the exclusive end of the reserved training seeds."""
    train = saved["config"]
    updates = saved["iteration"]
    stride = max(
        train["batch"], train.get("drill_batch", 0) + train.get("yaku_extra", 0)
    )
    matches = saved.get("self_grp", {}).get("seen", updates * train["batch"])
    return matches, train["seed"] + updates * stride


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=int, default=1000060000)
    ap.add_argument("--pairs", type=int, default=50)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--call-branches",
        type=Path,
        help="fresh self-play branch scores for the optional checked call readout",
    )
    ap.add_argument(
        "--sample", action="store_true", help="sample PPO instead of greedy play"
    )
    args = ap.parse_args()
    if min(args.pairs, args.workers) < 1:
        ap.error("positive pair and worker counts required")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    train = saved["config"]
    training_games, end = training_counts(saved)
    if max(train["seed"], args.start) < min(end, args.start + args.pairs):
        ap.error("evaluation and training wall seeds must be disjoint")
    cfg = {
        "checkpoint": str(args.checkpoint),
        "sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "training_games": training_games,
        "web": list(CHECKPOINTS[:3]),
        "start": args.start,
        "pairs": args.pairs,
        "sample": args.sample,
        "rules": "tenhou",
        "game_type": 169,
    }
    call_models = None
    if args.call_branches:
        if args.sample:
            ap.error("the call probe requires greedy play")
        raw = args.call_branches.read_bytes()
        source = json.loads(raw)
        start = source.get("start")
        if start is None or not source.get("rounds"):
            ap.error("supply fresh rounds from mahjong_call_comparison")
        if max(start, args.start) < min(
            start + source["rounds"], args.start + args.pairs
        ):
            ap.error("call training and evaluation seeds must be disjoint")
        rows = [r for r in source["rows"] if r["single"]]
        if not rows or not all(
            start <= r["seed"] < start + source["rounds"] for r in rows
        ):
            ap.error("no valid call training set")
        call_models = bootstrap_models(rows, "checker")
        cfg["call_branches"] = {
            "start": start,
            "rounds": source["rounds"],
            "train": len(rows),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    args.out.mkdir(exist_ok=True, parents=True)
    header = args.out / "config.json"
    if header.exists() and json.loads(header.read_text()) != cfg:
        ap.error("refusing to mix evaluation configurations")
    header.write_text(json.dumps(cfg, indent=2))
    jobs = []
    for seed in range(args.start, args.start + args.pairs):
        for side in (0, 1):
            path = args.out / f"{seed}-{side}.json"
            if not path.exists():
                jobs.append((seed, side, path, args.sample))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if jobs:
        policy = load(args.checkpoint)
        legacy = load_models()
        start = perf_counter()
        with mp.get_context("fork").Pool(
            min(len(jobs), args.workers),
            initializer=_init,
            initargs=(policy, legacy, call_models),
        ) as pool:
            for i, (name, ranks) in enumerate(pool.imap_unordered(_match, jobs), 1):
                print(
                    f"{i}/{len(jobs)} {round(perf_counter() - start, 1)}s {name} {ranks}",
                    flush=True,
                )
    summary = json.dumps(summarize(args.out), indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
