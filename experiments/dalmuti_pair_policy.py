"""Learn within-rank preferences from paired placement differences after frozen PPO.

Experimental auxiliary policy improvement. This does not use the comparisons as
on-policy PPO data, change the game's reward, or assume a particular move is good.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import torch

from experiments.dalmuti_attention import TableAttention
from experiments.dalmuti_counterfactual import predict
from experiments.dalmuti_goal_eval import load, load_league, paired
from experiments.dalmuti_joker_pairs import contrast, leads
from experiments.dalmuti_pair_learning import families
from experiments.dalmuti_pair_report import read_shards
from experiments.dalmuti_review_eval import SharedOpponent, play
from vlm_rl.envs.dalmuti import JESTER
from vlm_rl.transformer import DiscreteActorCritic


def move_features(action):
    n = len(action.cards)
    j = action.cards.count(JESTER)
    return [n, j, n * j, n * n / 4]


def context(obs, rank):
    return [
        len(obs.hand),
        len(obs.order),
        rank,
        obs.hand.count(rank),
        obs.hand.count(JESTER),
    ]


def shift(logits, estimate, temperature=0.1):
    """Each row is one legal family. Conserve its total mass for any logits."""
    delta = estimate / temperature
    delta = 2 * torch.tanh((delta - delta.mean(-1, keepdim=True)) / 2)
    proposal = logits + delta
    return proposal + (
        logits.logsumexp(-1, keepdim=True) - proposal.logsumexp(-1, keepdim=True)
    )


def concentrate(logits, scores):
    """Evaluation only. Do not use this policy as a PPO density for replay."""
    selected = torch.full_like(logits, -torch.inf)
    selected[scores.argmax()] = logits.logsumexp(0)
    return selected


class PairPolicy(DiscreteActorCritic):
    def __init__(self, base, coef, center, scale, *, greedy=False):
        super().__init__()
        self.greedy = greedy
        self.base = base
        self.register_buffer("coef", coef)
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)

    def _inputs(self, obs):
        return self.base._inputs(obs), obs

    def forward(self, inputs):
        batch, obs = inputs
        logits, values = self.base(batch)
        groups = [(i, g) for i, o in enumerate(obs) for g in families(o)]
        if not groups:
            return logits, values
        out = logits.clone()
        h = self.base.encode(batch) if self.center.numel() else None
        for i, g in groups:
            choices = obs[i].choices
            x = logits.new_tensor([move_features(choices[a]) for a in g])
            w = self.coef[0]
            if h is not None:
                state = torch.cat(
                    (h[i], logits.new_tensor(context(obs[i], choices[g[0]].cards[0])))
                )
                w = w + ((state - self.center) / self.scale) @ self.coef[1:]
            select = concentrate if self.greedy else shift
            out[i, g] = select(logits[i, g], x @ w)
        return out, values


class LeadControl(DiscreteActorCritic):
    """Diagnostic only. Within a rank use either the largest set or the PPO mode."""

    def __init__(self, base, *, largest):
        super().__init__()
        self.base = base
        self.largest = largest

    def _inputs(self, obs):
        return self.base._inputs(obs), obs

    def forward(self, inputs):
        batch, obs = inputs
        logits, values = self.base(batch)
        out = logits.clone()
        for i, o in enumerate(obs):
            for group in families(o):
                scores = (
                    logits.new_tensor([len(o.choices[j].cards) for j in group])
                    if self.largest
                    else logits[i, group]
                )
                out[i, group] = concentrate(logits[i, group], scores)
        return out, values


@torch.no_grad()
def fit(base, rows, contextual):
    """Ridge regression on Q(a)-Q(b), one unit of total weight per deal."""
    counts = Counter(r[0] for r in rows)
    weights = torch.tensor([1 / counts[r[0]] for r in rows])
    x, y, ctx = [], [], []
    for _, o, a, b, ra, rb in rows:
        if (
            not any(a in g and b in g for g in families(o))
            or a == b
            or len(ra) != len(rb)
        ):
            raise ValueError("invalid action pair")
        x.append([move_features(o.choices[k]) for k in (a, b)])
        y.append((fmean(rb) - fmean(ra)) / (len(o.order) - 1))
        ctx.append(context(o, o.choices[a].cards[0]))
    x = torch.tensor(x, dtype=torch.float32)
    dx = x[:, 0] - x[:, 1]
    center = scale = torch.empty(0)
    state = torch.ones(len(x), 1)
    if contextual:
        obs = [r[1] for r in rows]
        latent = torch.cat(
            [base.encode(base._inputs(obs[i : i + 64])) for i in range(0, len(obs), 64)]
        )
        z = torch.cat([latent, torch.tensor(ctx)], dim=1)
        center = z.mean(0)
        scale = z.std(0, unbiased=False).clamp_min(0.05)
        state = torch.cat([state, (z - center) / scale], dim=1)
    features = (state.unsqueeze(-1) * dx.unsqueeze(1)).flatten(1)
    # Pilot regularization is fixed before league evaluation. Use stronger
    # shrinkage for all state-dependent adjustments than for the four main effects.
    penalty = torch.full((features.size(1),), 300.0)
    penalty[:4] = 5.0
    xt = features.T * weights
    coef = torch.linalg.solve(xt @ features + penalty.diag(), xt @ torch.tensor(y))
    return PairPolicy(base, coef.view(-1, 4), center, scale).eval()


def load_pair(path, *, greedy=False):
    record = torch.load(path, map_location="cpu", weights_only=True)
    base = TableAttention(**record["attention"])
    state = record["model"]
    policy = PairPolicy(
        base, state["coef"], state["center"], state["scale"], greedy=greedy
    )
    policy.load_state_dict(state)
    return policy.eval()


def train(args):
    base = load(args.checkpoint)
    rows = [
        r
        for i in range(0, 1200, 200)
        for r in torch.load(
            args.out / f"train-{i}.pt", map_location="cpu", weights_only=False
        )
    ]
    log = {
        "pairs": len(rows),
        "deals_with_pairs": len({r[0] for r in rows}),
        "branches": sum(len(r[4]) + len(r[5]) for r in rows),
    }
    (args.out / "training.json").write_text(json.dumps(log, indent=2))
    print(log)
    for k in ("size", "context"):
        model = fit(base, rows, k == "context")
        print(k, model.coef[0])
        torch.save(
            {"attention": base.config, "model": model.state_dict()},
            args.out / f"{k}.pt",
        )


def audit(args):
    """Compare preferences on the earlier held-out Joker opening experiment."""
    rows = read_shards(args.openings, "hidden-")
    base = load(args.checkpoint)
    games = dict(leads(base, [r["seed"] for r in rows]))
    obs = [games[r["seed"]].observe(games[r["seed"]].turn) for r in rows]
    if any(list(o.hand) != r["hand"] for o, r in zip(obs, rows, strict=True)):
        raise ValueError("opening changed")
    data = [
        {
            "seed": r["seed"],
            "mean_keep": fmean(r["keep"]),
            "mean_spend": fmean(r["spend"]),
        }
        for r in rows
    ]
    for label in ("ppo", "size", "context"):
        policy = base if label == "ppo" else load_pair(args.out / f"{label}.pt")
        for record, o, (probs, _) in zip(data, obs, predict(policy, obs), strict=True):
            i, k = contrast(o)
            record[label] = {
                "keep": probs[i],
                "spend": probs[k],
                "conditional_spend": probs[k] / (probs[k] + probs[i]),
            }
    (args.out / "diagnostics.json").write_text(json.dumps(data, indent=2))


def evaluate(args):
    models = (
        {"largest": LeadControl(load(args.checkpoint), largest=True)}
        if args.control
        else {
            "ppo": load(args.checkpoint),
            **{
                k: load_pair(args.out / f"{k}.pt", greedy=args.greedy)
                for k in ("size", "context")
            },
        }
    )
    if args.greedy:
        models["mode"] = LeadControl(load(args.checkpoint), largest=False)
    opponents = load_league(args.league)
    opponents.models = {k: SharedOpponent(m) for k, m in opponents.models.items()}
    start = (2**54 if args.greedy else 2**53) + args.shard * 200
    outcomes = play(models, opponents, start, 200, 50)
    prefix = "control" if args.control else ("greedy" if args.greedy else "league")
    (args.out / f"{prefix}-{args.shard}.json").write_text(json.dumps(outcomes))


def summarize(out, shards, control=False, greedy=False):
    prefix = "greedy" if greedy else "league"
    data = [json.loads((out / f"{prefix}-{i}.json").read_text()) for i in range(shards)]
    if control:
        for i, part in enumerate(data):
            part.update(json.loads((out / f"control-{i}.json").read_text()))
    rows = {
        k: {"outcomes": [x for part in data for x in part[k]["outcomes"]]}
        for k in data[0]
    }
    report = {
        "games": shards * 200,
        "score_first": {
            k: torch.tensor(v["outcomes"], dtype=torch.float64).mean(0).tolist()
            for k, v in rows.items()
        },
        "vs_ppo": {k: paired(rows[k], rows["ppo"]) for k in rows if k != "ppo"},
        "context_vs_size": paired(rows["context"], rows["size"]),
        "by_players": {
            n: {
                k: torch.tensor(v["outcomes"], dtype=torch.float64)[n - 4 :: 5]
                .mean(0)
                .tolist()
                for k, v in rows.items()
            }
            for n in range(4, 9)
        },
    }
    if control:
        report["context_vs_largest"] = paired(rows["context"], rows["largest"])
    print(report)
    (out / f"{prefix}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--league", type=Path)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--summary", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--control", action="store_true")
    mode.add_argument("--greedy", action="store_true")
    mode.add_argument("--openings", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.openings:
        audit(args)
    elif args.summary:
        summarize(args.out, args.summary, args.control, args.greedy)
    elif args.shard is not None:
        evaluate(args)
    else:
        train(args)
