"""Replay a single call versus pass from the same physical board to round end."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_pairs import play_match, wall_id
from experiments.mahjong_vs_sl import choose_greedy
from experiments.mahjong_wait_comparison import finish_rounds
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import open_yaku
from vlm_rl.envs.mahjong.policy import encode


def fork_offer(t, policy):
    """One pair per offer. Prefer a checkable yaku line if any exists.

    Within the selected label, break ties by policy scores. Only the
    diagnostic third arm constrains the discard after a yaku-capable call.
    """
    if t.choices[0].kind != "pass" or t.choices[1].kind not in ("chi", "pon"):
        return
    ob = t.observation
    encoded = encode(ob)
    labels = open_yaku.targets(t.board, ob, encoded)[:, 1]
    best = int(labels.max())
    if best < 0:
        return
    logits, _, pred = policy(policy._inputs([ob]), call_predictions=True)
    logits = logits[0]
    index = max(np.flatnonzero(labels == best), key=lambda j: logits[j].item())
    ready, yaku = pred[0, index, :2].sigmoid().tolist()
    arms = {"pass": deepcopy(t), "call": deepcopy(t)}
    assert wall_id(arms["call"]) == wall_id(arms["pass"])
    arms["pass"].play(0)
    call = arms["call"]
    call.play(int(index))
    assert call.turn == t.turn and call.choices[0].kind == "discard"
    post = call.observation
    valid = open_yaku.targets(call.board, post, encode(post))[:, 1]
    assert valid.max() == best
    scores = policy(policy._inputs([post]))[0][0]
    chosen = choose_greedy(post.choices, scores, policy)
    if best == 1 and valid[chosen] != 1:
        arms["keep"] = deepcopy(call)
        drop = max(np.flatnonzero(valid == 1), key=lambda j: scores[j].item())
        arms["keep"].play(int(drop))
    call.play(chosen)
    return {
        "seat": t.turn,
        "kind": t.choices[1].kind,
        "yaku": best,
        "policy_called": bool(logits.argmax()),
        "single": bool(np.count_nonzero(encoded.choices[1:, 0]) == 1),
        "log_odds": float(logits[index] - logits[0]),
        "p_ready": ready,
        "p_yaku": yaku,
        "post_yaku": int(valid[chosen]),
    }, arms


def settle(policy, pending, rows):
    finish_rounds(policy, [t for _, arms in pending for t in arms.values()])
    for row, arms in pending:
        seat = row["seat"]
        for key, t in arms.items():
            wins = t.result["wins"]
            row[key] = {
                "points": int(t.result["delta"][seat]),
                "win": int(any(w["seat"] == seat for w in wins)),
                "deal_in": int(any(w.get("from") == seat for w in wins)),
            }
        if row["yaku"]:
            row.setdefault("keep", row["call"])
        rows.append(row)
    pending.clear()


def summarize(group):
    # Resample seed clusters, retaining both seats, both games and all their
    # calls together. The estimand weights each eligible decision equally.
    seeds = sorted({r["seed"] for r in group})
    result = {"offers": len(group), "seeds": len(seeds)}
    if not group:
        return result
    result["chosen"] = sum(r["policy_called"] for r in group)
    result["kept_yaku"] = sum(r["post_yaku"] == 1 for r in group)
    rng = np.random.default_rng(123)
    ix = rng.integers(len(seeds), size=(10000, len(seeds)))
    for arm in ("pass", "call", "keep"):
        if arm not in group[0]:
            continue
        out = {k: sum(r[arm][k] for r in group) for k in group[0][arm]}
        out["mean_points"] = out["points"] / len(group)
        if arm != "pass":
            by_seed = np.array(
                [[r["seed"], r[arm]["points"] - r["pass"]["points"]] for r in group]
            )
            inverse = np.searchsorted(seeds, by_seed[:, 0])
            total = np.bincount(inverse, weights=by_seed[:, 1])
            samples = total[ix].sum(1) / np.bincount(inverse)[ix].sum(1)
            out["mean_vs_pass"] = float(by_seed[:, 1].mean())
            out["ci95"] = np.quantile(samples, [0.025, 0.975]).tolist()
        result[arm] = out
    return result


@torch.inference_mode()
def compare(policy, folder):
    cfg = json.loads((folder / "config.json").read_bytes())
    pending, rows = [], []
    for seed in range(cfg["start"], cfg["start"] + cfg["pairs"]):
        for side in (0, 1):
            data = json.loads((folder / f"{seed}-{side}.json").read_bytes())

            def inspect(t, row, side=side, seed=seed):
                if row["forced"] or t.turn % 2 != side:
                    return
                pair = fork_offer(t, policy)
                if pair:
                    record, arms = pair
                    record.update(seed=seed, side=side, deal=row["deal"])
                    pending.append((record, arms))

            replay = play_match(
                Table((), seed, 169),
                seed,
                side,
                data["moves"],
                None,
                None,
                inspect_move=inspect,
                candidate="ppo",
            )
            if json.loads(json.dumps(replay, default=int)) != data["match"]:
                raise ValueError("replay mismatch")
            if len(pending) >= 16:
                settle(policy, pending, rows)
    settle(policy, pending, rows)
    return report(rows)


@torch.inference_mode()
def fresh_rounds(policy, start, count):
    """Repeat on fresh natural East-1 rounds, independent of the SL replays."""
    rows = []
    for base in range(start, start + count, 16):
        seeds = {
            Table((), s, 169): s for s in range(base, min(base + 16, start + count))
        }
        pending = []

        def inspect(t, pending=pending, seeds=seeds):
            pair = fork_offer(t, policy)
            if pair:
                record, arms = pair
                record.update(seed=seeds[t])
                pending.append((record, arms))

        finish_rounds(policy, seeds, inspect=inspect)
        settle(policy, pending, rows)
    return {"start": start, "rounds": count, **report(rows)}


def report(rows):
    results = {
        kind + "." + label: summarize(
            [r for r in rows if r["kind"] == kind and r["yaku"] == value]
        )
        for kind in ("chi", "pon")
        for value, label in enumerate(("no_yaku", "with_yaku"))
    }
    return {"summary": results, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--replay", type=Path)
    source.add_argument("--rounds", type=int)
    parser.add_argument("--start", type=int, default=1000110000)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.rounds is not None and args.rounds < 1:
        parser.error("positive number of rounds required")
    policy = load(args.checkpoint)
    results = (
        compare(policy, args.replay)
        if args.replay
        else fresh_rounds(policy, args.start, args.rounds)
    )
    print(json.dumps(results, indent=2))
