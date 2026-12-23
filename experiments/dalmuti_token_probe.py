"""Measure the actor's dependence on tokens separately from the legal action tree."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

from experiments.dalmuti_dual import MAX_PLAYERS
from experiments.dalmuti_goal_eval import load, load_league, paired
from experiments.dalmuti_hand_dependency import held_out
from experiments.dalmuti_review_eval import SharedOpponent, play_deals
from vlm_rl.envs.dalmuti import Action, Event, Observation

ARCHIVE = Path("runs/dalmuti-hand-pool-scratch/growth")
REFERENCE = Path("runs/dalmuti-sampling/paired-00000600")
MODELS = {
    "ste": "dalmuti-ste/t1/ste",
    "sample": "dalmuti-sampling/sample",
    "split": "dalmuti-dual/split",
}


def checkpoint(name, replica):
    path = Path("runs") / f"{MODELS[name]}-{replica}/update-00000600.pt"
    model = load(path)
    if model.config["context"] != name or (model.ste and model.towers.gate.ready):
        raise ValueError("expected autonomous policy")
    return model


def calibration(archive):
    # One independent set of inputs for all nine checkpoints. No target labels.
    with torch.serialization.safe_globals([Observation, Action, Event]):
        _, obs = torch.load(archive / "probe-both-1-fit.pt", weights_only=True)
    return [
        o for o in obs if len(o.choices) > 1 and o.choices[0].kind in ("pass", "play")
    ]


def readout(model, x, tokens=None, pad=None):
    """Return pre-head features and their probabilities [slots, batch, width/1]."""
    if not model.ste:
        actor = model.representations(x)[0]
        return model.actor(actor)[None], actor.new_ones(1, len(actor), 1)
    if tokens is None:
        tokens, pad = model.state_tokens(x)
    t = model.towers
    state = t.first(tokens, src_key_padding_mask=pad)
    selected, _, scores, candidates = t.route(state, pad)
    if model.config["context"] == "ste":
        actor = t.actor_state(state, pad, selected)
        return model.actor(actor)[None], actor.new_ones(1, len(actor), 1)
    # Marginalize the eight autonomous routes. Sampling noise would swamp small effects.
    weights = (scores[:, 1:] / t.gate.temperature).softmax(-1).T.unsqueeze(-1)
    features = torch.stack(
        [
            model.actor(t.actor_state(state, pad, g[:, None]))
            for g in candidates[:, 1:].unbind(1)
        ]
    )
    return features, weights


@torch.inference_mode()
def mean_features(model, obs):
    values = []
    for i in range(0, len(obs), 64):
        x = model._inputs(obs[i : i + 64])
        features, weights = readout(model, x)
        values.append((features * weights).sum(0))
    return torch.cat(values).mean(0, keepdim=True)


class FixedActor:
    """Only the legal choices change. Both component heads are linear in the cached feature."""

    def __init__(self, model, features):
        self.features = features
        self.head = deepcopy(model)
        self.head.actor = torch.nn.Identity()

    def _inputs(self, observations):
        return self.head._inputs(observations)

    def __call__(self, x):
        h = self.features.expand(len(x.ids), -1)
        return self.head.action_scores(h, x), None


@torch.inference_mode()
def games(replica, dest):
    reference = json.loads((REFERENCE / "summary.json").read_text())
    league = load_league(reference["league"])
    league.models = {k: SharedOpponent(m) for k, m in league.models.items()}
    samples = calibration(ARCHIVE)
    fixed = {}
    for name in MODELS:
        model = checkpoint(name, replica)
        fixed[name] = FixedActor(model, mean_features(model, samples))
    for shard in range(3):
        filename = f"eval-{replica}-{shard}.json"
        rows = json.loads((REFERENCE / filename).read_text())
        schedule = [(r["seed"], r["players"], r["start"] - 1) for r in rows]
        results = play_deals(fixed, league, schedule, 50)
        for name, result in results.items():
            for r, (score, _) in zip(rows, result["outcomes"], strict=True):
                n = r["players"]
                r["arms"][name + "_fixed"] = {"place": n - round(score * (n - 1))}
        (dest / filename).write_text(json.dumps(rows))


def summarize_games(dest):
    from scripts.dalmuti_standings import paired_rows, standings

    rows = paired_rows(dest)
    if len(rows) != 2700:
        raise ValueError("need all three replicas")

    def results(key):
        return {
            "outcomes": [
                [
                    (r["players"] - r["arms"][key]["place"]) / (r["players"] - 1),
                    int(r["arms"][key]["place"] == 1),
                ]
                for r in rows
            ]
        }

    report = {
        "all": standings(rows),
        "by_seed": {200 + i: standings(paired_rows(dest, (i,))) for i in (1, 2, 3)},
    }
    report["fixed_minus_full"] = {
        name: {
            **paired(results(name + "_fixed"), results(name)),
            "rank_changes": sum(
                r["arms"][name + "_fixed"]["place"] != r["arms"][name]["place"]
                for r in rows
            ),
        }
        for name in MODELS
    }
    (dest / "games.json").write_text(json.dumps(report, indent=2))


# Board, counts, up to eight relative seats, then one token per card.
GROUPS = {
    "global": slice(0, 1),
    "count": slice(1, 2),
    "players": slice(2, 2 + MAX_PLAYERS),
    "hand": slice(2 + MAX_PLAYERS, None),
}


def mask_group(tokens, pad, key):
    # Exclude these keys at every layer including the gate's cross-attention.
    mask = pad.clone()
    mask[:, GROUPS[key]] = True
    return tokens.masked_fill(mask[:, :, None], 0), mask


def decode(head, x, features, weights):
    # Expected distribution, not the softmax of the average logits.
    return sum(
        w * head.action_scores(h, x).softmax(-1)
        for h, w in zip(features, weights, strict=True)
    )


def score_stats(raw):
    # Columns are pass/play, rank, size and joker count. A common logit shift
    # within a component cancels when its legal children are normalized.
    result = {}
    raw = raw.double()
    for name, values in zip(
        ("type", "rank", "size", "joker"), raw.split((2, 13, 14, 3), 1), strict=True
    ):
        adjusted = values - values.mean(1, keepdim=True)
        result[name] = {
            "mean": values.mean(0).tolist(),
            "std": values.std(0, correction=0).tolist(),
            "centered_std": adjusted.std(0, correction=0).tolist(),
            "max_range": float((adjusted.amax(0) - adjusted.amin(0)).max()),
        }
    return result


def difference(p, q):
    tv = (p - q).abs().sum(1) * 0.5
    return torch.stack([tv, (p.argmax(1) != q.argmax(1)).float()], 1)


def metrics(chunks):
    tv, flip = torch.cat(chunks).double().T
    return {
        "n": len(tv),
        "top_changes": int(flip.sum()),
        "mean_tv": float(tv.mean()),
        "p95_tv": float(tv.quantile(0.95)),
        "max_tv": float(tv.max()),
        "over_1pct": int((tv > 0.01).sum()),
    }


@torch.inference_mode()
def diagnose(model, groups, fit):
    baseline = FixedActor(model, mean_features(model, fit))
    head = baseline.head
    results = {}
    all_raw = []
    # Each donor supplies a different real observation, without changing the
    # recipient's legal-action tree. Include phase and player-count changes.
    pool = groups["lead"] + groups["response"]
    order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(77))
    donors = torch.empty_like(order)
    donors[order] = order.roll(1)
    offset = 0
    for phase, obs in groups.items():
        records = {"fixed": [], "other_state": []}
        if model.ste:
            records.update({k: [] for k in GROUPS})
        raw = []
        for start in range(0, len(obs), 64):
            batch = obs[start : start + 64]
            x = model._inputs(batch)
            features, weights = readout(model, x)
            raw.append((weights * model.conditional.heads(features)).sum(0))
            p = decode(head, x, features, weights)
            if not start:
                torch.testing.assert_close(
                    p, model(x)[0].softmax(-1), atol=1e-6, rtol=1e-5
                )
            fixed = baseline(x)[0].softmax(-1)
            records["fixed"].append(difference(p, fixed))
            other = model._inputs(
                [pool[int(j)] for j in donors[offset : offset + len(batch)]]
            )
            records["other_state"].append(
                difference(p, decode(head, x, *readout(model, other)))
            )
            if model.ste:
                tokens, pad = model.state_tokens(x)
                for key in GROUPS:
                    h, w = readout(model, x, *mask_group(tokens, pad, key))
                    records[key].append(difference(p, decode(head, x, h, w)))
            offset += len(batch)
        results[phase] = {k: metrics(v) for k, v in records.items()}
        all_raw.extend(raw)
    results["components"] = score_stats(torch.cat(all_raw))
    results["calibration_n"] = len(fit)
    return results


def summarize_probes(dest):
    results = {}
    for name in MODELS:
        seed_results = [
            json.loads((dest / f"{name}-{r}.json").read_text()) for r in (1, 2, 3)
        ]
        summary = {}
        for phase in ("lead", "response", "all"):
            phases = ("lead", "response") if phase == "all" else (phase,)
            summary[phase] = {}
            for key in seed_results[0]["lead"]:
                items = [s[p][key] for s in seed_results for p in phases]
                total = sum(x["n"] for x in items)
                summary[phase][key] = {
                    "n": total,
                    "top_changes": sum(x["top_changes"] for x in items),
                    "mean_tv": sum(x["mean_tv"] * x["n"] for x in items) / total,
                    "max_tv": max(x["max_tv"] for x in items),
                    "over_1pct": sum(x["over_1pct"] for x in items),
                }
        summary["mean_std"] = {}
        for label in ("std", "centered_std"):
            vals = [v[label] for s in seed_results for v in s["components"].values()]
            summary["mean_std"][label] = sum(map(sum, vals)) / sum(map(len, vals))
        results[name] = summary
    (dest / "tokens.json").write_text(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("games", "summarize", "probe", "collect"))
    parser.add_argument("--replica", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--out", type=Path, default=Path("runs/dalmuti-token-probe"))
    parser.add_argument("--policy", choices=tuple(MODELS), default="ste")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.mode == "games":
        games(args.replica, args.out)
    elif args.mode == "probe":
        model = checkpoint(args.policy, args.replica)
        result = diagnose(model, held_out(ARCHIVE), calibration(ARCHIVE))
        (args.out / f"{args.policy}-{args.replica}.json").write_text(
            json.dumps(result, indent=2)
        )
    elif args.mode == "collect":
        summarize_probes(args.out)
    else:
        summarize_games(args.out)


if __name__ == "__main__":
    main()
