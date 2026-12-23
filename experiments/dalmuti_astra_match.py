"""Play all non-forced moves of a six-player deal with Astra against five frozen PPO seats."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from experiments.astra_cost import report
from experiments.astra_options import MODEL, STR, Advisor, payload
from experiments.dalmuti_goal_eval import Sampler, load, probabilities
from experiments.dalmuti_match import matches
from experiments.dalmuti_prompt import CONTEXT, RULES, name
from vlm_rl.envs.dalmuti import JESTER, PASS

INSTRUCTIONS = """You play one seat at each independent six-player Dalmuti table, for the entire deal.
All five opponents play independently from the same frozen reinforcement learning policy.
Maximize expected placement score under the rules. For each id use ONLY its own public
information and your own cards. No cross-table inference. You never see later moves.
Select your best move now. Copy action exactly from this id's legal list.
intent: one short Korean sentence summarizing your tactical objective to remember at the next turn.
Your previous intent may be changed. When choosing tax, choose cards to GIVE AWAY.
Forced moves are automatic. Return one result per id."""


def build(kind, items):
    if kind != "play":
        raise ValueError("expected full-game decisions")
    legal = sorted({a for item in items for a in item["state"]["legal"]})
    return payload(
        kind,
        items,
        rules=RULES,
        instructions=INSTRUCTIONS,
        fields={"action": {"type": "string", "enum": legal}, "intent": STR},
    )


class Player:
    def __init__(self, advisor, size):
        self.advisor = advisor
        self.size = size
        self.history = {}
        self.decisions = []

    def __call__(self, indices, observations):
        items = []
        for i, obs in zip(indices, observations, strict=True):
            past = self.history.setdefault(i, [])
            view = CONTEXT.handoff(obs, [d["action"] for d in past])
            view["own_moves"] = view.pop("guided_moves")
            items.append(
                {
                    "plan": {"previous_intent": past[-1]["intent"] if past else None},
                    "state": view,
                }
            )
        results = self.advisor.get("play", items, self.size)
        choices = []
        for i, obs, answer in zip(indices, observations, results, strict=True):
            choices.append([name(a) for a in obs.choices].index(answer["action"]))
            self.decisions.append((obs, choices[-1]))
            self.history[i].append(answer)
        return choices


def deals(seed, games):
    if games < 6 or games % 6:
        raise ValueError("use complete six-position blocks")
    return [(seed + j, 6, j % 6) for j in range(games)]


def play(model, lineup, player):
    # matches advances every non-focal seat with the same frozen PPO weights.
    # Same per-table opponent RNG streams as in the all-PPO counterfactual.
    tables = matches(None, model, lineup, 1, decide=player)
    return [t.places[1] for t in tables]


def controls(model, lineup, repeats):
    """Keep deals and opponents' RNGs fixed. Only vary the focal PPO seat's RNG."""
    rows = []
    for j in range(repeats):
        sampler = Sampler(model, "policy", [s + j * 2**24 for s, _, _ in lineup])
        rows.append(play(model, lineup, sampler))
    return list(zip(*rows, strict=True))


@torch.inference_mode()
def preferences(model, decisions):
    """Compare choices at Astra's actual observations after the games have finished."""
    groups = {"pass": [], "play_three_or_more": [], "add_jester": []}
    for start in range(0, len(decisions), 64):
        chunk = decisions[start : start + 64]
        probs = probabilities(model, [o for o, _ in chunk])
        for (o, a), p in zip(chunk, probs, strict=True):
            for label, mask in (
                ("pass", [c == PASS for c in o.choices]),
                (
                    "play_three_or_more",
                    [c.kind == "play" and len(c.cards) >= 3 for c in o.choices],
                ),
                (
                    "add_jester",
                    [
                        c.kind == "play" and c.cards[0] != JESTER and JESTER in c.cards
                        for c in o.choices
                    ],
                ),
            ):
                if any(mask) and not all(mask):
                    groups[label].append(
                        (mask[a], sum(v for v, yes in zip(p.tolist(), mask) if yes))
                    )
    return {
        label: {
            "opportunities": len(rows),
            "astra": sum(v for v, _ in rows),
            "ppo_expected": sum(v for _, v in rows),
        }
        for label, rows in groups.items()
    }


def run(args):
    torch.set_num_threads(1)
    lineup = deals(args.seed, args.games)
    args.out.mkdir(exist_ok=True, parents=True)
    model = load(args.checkpoint)
    advisor = Advisor(args.out / "api.jsonl", args.calls, build=build)
    player = Player(advisor, args.batch)
    control = controls(model, lineup, args.controls)
    guided = play(model, lineup, player)
    games = [
        {
            "seed": seed,
            "start": position + 1,
            "astra": a,
            "ppo": p[0],
            "ppo_ranks": p,
            "moves": player.history.get(i, []),
        }
        for i, ((seed, _, position), a, p) in enumerate(
            zip(lineup, guided, control, strict=True)
        )
    ]
    (args.out / "games.json").write_text(
        json.dumps(games, ensure_ascii=False, indent=2)
    )
    summary = {
        "model": MODEL,
        "checkpoint": str(args.checkpoint),
        "games": len(games),
        "decisions": sum(len(row["moves"]) for row in games),
        "preferences": preferences(model, player.decisions),
        "cost": report(args.out / "api.jsonl", len(games))["total"],
    }
    summary.update(analyze(games))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


def paired(games):
    """One sample per deal, not per repeated PPO control. Balance starting ranks."""
    rng = np.random.default_rng(712)
    strata = []
    for pos in range(1, 7):
        group = [g for g in games if g["start"] == pos]
        if not group:
            raise ValueError("missing starting position")
        diff = np.array(
            [
                [
                    fmean(g["ppo_ranks"]) - g["astra"],
                    (g["astra"] == 1) - fmean(p == 1 for p in g["ppo_ranks"]),
                ]
                for g in group
            ]
        )
        strata.append(diff[rng.integers(len(group), size=(10000, len(group)))])
    draws = np.concatenate(strata, axis=1).mean(1)
    return {
        key: np.quantile(draws[:, i], [0.025, 0.975]).tolist()
        for i, key in enumerate(("places_gained_ci", "first_rate_delta_ci"))
    }


def analyze(games):
    result = {}
    for actor in ("astra", "ppo", "ppo_repeated"):
        ranks = (
            [v for g in games for v in g["ppo_ranks"]]
            if actor == "ppo_repeated"
            else [g[actor] for g in games]
        )
        result[actor] = {
            "first": ranks.count(1),
            "first_rate": ranks.count(1) / len(ranks),
            "mean_rank": fmean(ranks),
            "mean_score": (6 - fmean(ranks)) / 5,
            "histogram": [ranks.count(i) for i in range(1, 7)],
        }
    result["better_same_worse_vs_first_control"] = [
        sum(np.sign(g["ppo"] - g["astra"]).item() == sign for g in games)
        for sign in (1, 0, -1)
    ]
    result["by_start"] = {
        pos: {
            "astra": fmean(g["astra"] for g in games if g["start"] == pos),
            "ppo": fmean(p for g in games if g["start"] == pos for p in g["ppo_ranks"]),
        }
        for pos in range(1, 7)
    }
    result.update(paired(games))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2**53)
    p.add_argument("--games", type=int, default=36)
    p.add_argument("--batch", type=int, default=9)
    p.add_argument("--controls", type=int, default=1)
    p.add_argument("--calls", type=int, default=0, help="cumulative API request cap")
    args = p.parse_args()
    if args.calls < 0 or min(args.batch, args.controls) < 1:
        p.error("invalid budget or batch size")
    run(args)
