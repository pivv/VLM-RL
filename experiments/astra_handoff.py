"""Compare fixed, model-terminated and terminal control using paired draws."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from vlm_rl.envs.blackjack import ACTIONS, NAMES, SPLIT, Blackjack, score

from .astra_options import Advisor, digest
from .astra_selected import read_log
from .blackjack_plateau import load
from .option_paths import view
from .option_window import diagnostics, local, local_plans
from .selector_audit import write


def decision(plan, obs, proposal):
    # IID blackjack: active total, softness, pair rank and legal set suffice for play.
    hand = obs.hands[obs.active]
    total, soft = score(hand)
    return {
        "plan": plan,
        "state": {
            "dealer": obs.upcard,
            "total": total,
            "soft": soft,
            "pair_rank": hand[0] if SPLIT in obs.legal else None,
            "hand_number": obs.active + 1,
            "hands": len(obs.hands),
            "insured": obs.insured,
            "legal": [NAMES[a] for a in obs.legal],
            "ppo": NAMES[proposal],
        },
    }


class Simulation:
    def __init__(self, root, paths, plans, repeats):
        self.paths = paths
        self.repeats = repeats
        self.plans = plans
        self.seeds = [p["seed"] for p in paths]
        self.models = {s: load(root / f"plateau-{s}", 800) for s in set(self.seeds)}
        self.start = [
            view(p["trajectory"][z["b"]]["state"])
            for p, z in zip(paths, plans, strict=True)
        ]
        self.n = len(paths) * repeats
        self.prob = {}
        self.uniform = np.random.default_rng(342109).random((96, self.n))

    def reset(self):
        envs = [Blackjack() for _ in range(self.n)]
        for i, e in enumerate(envs):
            obs = self.start[i // self.repeats]
            if (
                len(obs.legal) < 2
                or e.restore((obs, False, None), seed=5500000000 + i) != obs
            ):
                raise ValueError("not a playable snapshot")
        return envs

    @torch.no_grad()
    def proposals(self, envs, ids, depth):
        states = [(self.seeds[i // self.repeats], envs[i].observation()) for i in ids]
        missing = defaultdict(list)
        for key in dict.fromkeys(states):
            if key not in self.prob:
                missing[key[0]].append(key[1])
        for seed, obs in missing.items():
            model = self.models[seed]
            logits, _ = model(model._inputs(obs))
            for o, row in zip(obs, logits.double().softmax(-1), strict=True):
                self.prob[seed, o] = row[list(o.legal)].cumsum(0).numpy()
        return [
            obs.legal[
                int(
                    np.searchsorted(
                        self.prob[s, obs][:-1], self.uniform[depth, i], side="right"
                    )
                )
            ]
            for i, (s, obs) in zip(ids, states, strict=True)
        ]

    def guided(self, advisor, *, compare_full=False):
        # One full-control path also supplies every shorter arm's identical prefix.
        envs = self.reset()
        moves = [[] for _ in envs]
        release = np.zeros(self.n, dtype=int)
        done = np.full(self.n, np.nan)
        ids = list(range(self.n))
        for depth in range(96):
            if not ids:
                return moves, release, done
            if depth == 0:
                answers = [
                    {"action": self.plans[i // self.repeats]["first"], "release": False}
                    for i in ids
                ]
            else:
                proposals = self.proposals(envs, ids, depth)
                items = [
                    decision(self.plans[i // self.repeats], envs[i].observation(), a)
                    for i, a in zip(ids, proposals, strict=True)
                ]
                print("depth", depth, "pending", len(items), flush=True)
                answers = advisor.get("execute", items, 24)
            next_ids = []
            for i, x in zip(ids, answers, strict=True):
                if x["release"] and not release[i]:
                    release[i] = depth
                    if not compare_full:
                        continue
                action = ACTIONS[x["action"]]
                moves[i].append(action)
                result = envs[i].step(action)
                if result.terminated:
                    done[i] = result.reward
                else:
                    next_ids.append(i)
            ids = next_ids
        raise RuntimeError("horizon exceeded")

    def arm(self, moves, limits, *, redraw=False):
        # Replay with the same draws and PPO proposals. Never consult the model
        # after the first return to PPO, even if a subsequent move looks poor.
        envs = self.reset()
        values = np.zeros(self.n)
        fresh = np.random.default_rng(83172) if redraw else None
        lengths = np.zeros(self.n, dtype=int)
        ids = list(range(self.n))
        for depth in range(96):
            if not ids:
                return values, lengths
            nxt = []
            for i, proposal in zip(ids, self.proposals(envs, ids, depth), strict=True):
                if fresh is not None and depth == limits[i]:
                    # Keep only a fresh action for PPO data if release was based on its proposal.
                    obs = envs[i].observation()
                    cdf = self.prob[self.seeds[i // self.repeats], obs]
                    proposal = obs.legal[
                        np.searchsorted(cdf[:-1], fresh.random(), side="right")
                    ]
                a = moves[i][depth] if depth < limits[i] else proposal
                result = envs[i].step(a)
                if result.terminated:
                    values[i] = result.reward
                    lengths[i] = depth + 1
                else:
                    nxt.append(i)
            ids = nxt
        raise RuntimeError("horizon exceeded")


def trace(sim, advisor, idx, limit):
    """Replay one realized dynamic prefix and PPO suffix without a network call."""
    plan = sim.plans[idx // sim.repeats]
    env = Blackjack()
    env.restore((sim.start[idx // sim.repeats], False, None), seed=5500000000 + idx)
    rows = []
    for depth in range(96):
        obs = env.observation()
        proposed = sim.proposals({idx: env}, [idx], depth)[0]
        row = {"hands": obs.hands, "active": obs.active, "ppo": NAMES[proposed]}
        if depth == 0:
            action = plan["first"]
        elif depth <= limit:
            reply = advisor.cache[digest(decision(plan, obs, proposed))]
            if reply["release"] != (depth == limit):
                raise ValueError("unexpected control transfer")
            row["release"] = reply["release"]
            action = NAMES[proposed] if reply["release"] else reply["action"]
        else:
            action = NAMES[proposed]
        row.update(actor="astra" if depth < limit else "ppo", action=action)
        rows.append(row)
        result = env.step(ACTIONS[action])
        if result.terminated:
            return {"plan": plan, "actions": rows, "profit": result.reward}
    raise RuntimeError("replay exceeded horizon")


def run(sim, advisor, out, *, compare_full=False):
    moves, release, full = sim.guided(advisor, compare_full=compare_full)
    length = np.array(list(map(len, moves)))
    dynamic = np.where(release > 0, release, length)
    records = {"full": full} if compare_full else {}
    arms = [("ppo", 0), ("one", 1), ("dynamic", dynamic)]
    if compare_full:
        arms.extend([("two", 2), ("three", 3)])
    for name, k in arms:
        records[name], n = sim.arm(moves, np.minimum(k, length))
        if name == "dynamic":
            suffix = n - dynamic
    records["redraw"], _ = sim.arm(moves, dynamic, redraw=True)
    if not np.array_equal(suffix > 0, release > 0):
        raise RuntimeError("handoff and PPO suffix disagree")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "draws.npz", **records, k=dynamic, suffix=suffix, length=length)
    rows = []
    samples = []
    signals = dict(diagnostics())
    for i, (path, plan) in enumerate(zip(sim.paths, sim.plans, strict=True)):
        sl = slice(i * sim.repeats, (i + 1) * sim.repeats)
        obs = sim.start[i]
        flags = signals[path["seed"], path["batch"]]
        window, context = local(path, flags)
        row = {
            "seed": path["seed"],
            "batch": path["batch"],
            "candidate": path["candidate"],
            "window_start": window.start,
            "visible_steps": window.stop - window.start,
            "untried": " ".join(flags["never_taken_nearby"]),
            "relative_entropy": flags["relative_entropy"],
            "value_span": flags["value_span_5_updates_sampled"],
            "b": plan["b"],
            "hand": "+".join(map(str, obs.hands[0])),
            "dealer": obs.upcard,
            "first": plan["first"],
            "draws": sim.repeats,
            "k": float(dynamic[sl].mean()),
            "suffix": float(suffix[sl].mean()),
            "handoffs": int((release[sl] > 0).sum()),
            "full_k": float(length[sl].mean()) if compare_full else None,
        }
        for name, ret in records.items():
            row[name] = float(ret[sl].mean())
            row[name + "_win"] = float((ret[sl] > 0).mean())
        row["gain_vs_one"] = row["dynamic"] - row["one"]
        if compare_full:
            row["gap_to_full"] = row["full"] - row["dynamic"]
        rows.append(row)
        returned = np.flatnonzero(suffix[sl])
        draw = int(returned[0]) if returned.size else 0
        index = sl.start + draw
        trial = trace(sim, advisor, index, dynamic[index])
        if trial["profit"] != records["dynamic"][index]:
            raise RuntimeError("inconsistent trace")
        samples.append(
            {
                "seed": path["seed"],
                "batch": path["batch"],
                "draw": draw,
                "window": context,
                **trial,
            }
        )
    with (out / "examples.jsonl").open("w") as f:
        for sample in samples:
            print(json.dumps(sample), file=f)
    write(out / "results.csv", rows)
    print(Counter(dynamic.tolist()), int((release > 0).sum()), len(dynamic))
    for mode, y in records.items():
        print(mode, y.mean(), (y > 0).mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--log", type=Path, default=Path("runs/handoff.jsonl"))
    p.add_argument("--paths", type=Path, default=Path("runs/paths.jsonl"))
    p.add_argument("--output", type=Path, default=Path("runs/handoff"))
    p.add_argument("--calls", type=int, default=0)
    p.add_argument("--repeats", type=int, default=128)
    p.add_argument(
        "--compare-full",
        action="store_true",
        help="Also run a separate Astra-through-terminal control",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    advisor = Advisor(args.log, args.calls)
    paths = read_log(args.paths)
    run(
        Simulation(args.root, paths, local_plans(advisor, paths), args.repeats),
        advisor,
        args.output,
        compare_full=args.compare_full,
    )
