"""Inspect frozen submission queries without changing rollout or training code."""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch

from experiments.dalmuti_count_probe import readout
from experiments.dalmuti_decoder_review import collect
from experiments.dalmuti_dual import OUTPUT
from experiments.dalmuti_goal_eval import load
from experiments.dalmuti_prompt import name
from scripts.dalmuti_gate_eval import save
from vlm_rl.envs.dalmuti import PASS, Action, Event, Observation


@torch.inference_mode()
def replay(folder, dest):
    screen = json.loads((folder / "screen.json").read_text())
    cfg = screen["config"]
    policy = load(cfg["checkpoint"])
    result = {}
    for split, n, seed in [
        ("reference", cfg["reference"], cfg["seed"]),
        ("query", cfg["games"], cfg["seed"] + cfg["reference"]),
    ]:
        # Cache public observations only. Original snapshot and simulator RNG stay private.
        games = collect(policy, seed, n)
        states = {(r.deal, r.turn): r.obs for game in games for r in game}
        if split == "query":
            for row in screen["rows"]:
                r = games[row["deal"]][row["turn"]]
                if (
                    r.action != row["played"]
                    or [name(a) for a in r.obs.choices] != row["actions"]
                ):
                    raise ValueError("changed autonomous replay")
        result[split] = states
        print(folder, split, len(states), flush=True)
        del games
    torch.save(result, dest)


@torch.inference_mode()
def inspect_batch(model, observations):
    """Trace the real Decoder. No synthetic queries and no modification of its outputs."""
    decoder = model.decoder
    if not decoder or model.towers.gate.ready or decoder.film is not None:
        raise ValueError("expected the autonomous non-FiLM Decoder")
    if any(a.kind not in ("pass", "play") for o in observations for a in o.choices):
        raise ValueError("setup actions do not use the submission head")
    x = model._inputs(observations)
    routes = model._routes(x)
    gate = routes[3].probs
    if gate[:, 0].any():
        raise ValueError("unexpected teacher mass")
    # Padding and pass entries are not legal submissions to retrieve.
    valid = (x.ids >= 0) & (x.ids != OUTPUT[PASS])
    rows = valid.nonzero()[:, 0]
    pair = x.proposals.pairs[valid]
    traces, pooled = {}, {}
    probs = torch.zeros_like(x.ids, dtype=torch.float)

    def before(key):
        def hook(module, args):
            traces[key] = args[0]

        return hook

    def after(key, cross=False):
        def hook(module, args, result):
            traces[key] = result[0] if cross else result

        return hook

    # Each route is nonlinear. Average probabilities after softmax, and use
    # gate-weighted features only as a deterministic diagnostic representation.
    with ExitStack() as stack:
        stack.enter_context(
            decoder.blocks[0].register_forward_pre_hook(before("query"))
        )
        for i, block in enumerate(decoder.blocks, 1):
            stack.enter_context(
                block.cross.register_forward_hook(after(f"delta{i}", True))
            )
            stack.enter_context(
                block.compare.register_forward_pre_hook(before(f"residual{i}"))
            )
            if i < len(decoder.blocks):
                stack.enter_context(block.register_forward_hook(after(f"block{i}")))
        stack.enter_context(decoder.norm.register_forward_hook(after("final")))
        for g in range(1, gate.size(1)):
            actor = model._conditional(routes, [g] * len(observations))
            logits = model.action_scores(actor, x)
            probs += logits.softmax(-1) * gate[:, g, None]
            for key, q in traces.items():
                z = q[rows[:, None], pair].flatten(1)
                if key == "query":
                    pooled[key] = z
                else:
                    pooled[key] = pooled.get(key, 0) + gate[rows, g, None] * z
    return pooled, probs


def extract(model, obs):
    features = defaultdict(list)
    probs = []
    for i in range(0, len(obs), 64):
        batch = obs[i : i + 64]
        z, p = inspect_batch(model, batch)
        for k, v in z.items():
            features[k].append(v)
        probs.extend(
            p[j, a]
            for j, o in enumerate(batch)
            for a, c in enumerate(o.choices)
            if c.kind == "play"
        )
    return {k: torch.cat(v) for k, v in features.items()}, torch.stack(probs)


def radius(bank, query, deals, k=8):
    """Distance to k nearest distinct prior deals with any legal play."""
    ids = torch.unique(torch.as_tensor(deals), return_inverse=True)[1]
    n = int(ids.max()) + 1
    if n < k:
        raise ValueError("too few reference deals")
    rows = []
    bank = bank.double()
    for z in query.split(256):
        d = torch.cdist(z.double(), bank)
        nearest = d.new_full((len(z), n), float("inf"))
        nearest.scatter_reduce_(1, ids.expand(len(z), -1), d, "amin")
        rows.append(nearest.topk(k, largest=False).values.mean(1))
    return torch.cat(rows)


def flatten(states):
    return {
        (d, t, i): a
        for (d, t), o in states.items()
        for i, a in enumerate(o.choices)
        if a.kind == "play"
    }


def labels(states, actions):
    # Only natural 12 submissions while leading. Vary requested and held counts independently where possible.
    indices, targets = [], []
    for i, ((d, t, _), a) in enumerate(actions.items()):
        o = states[d, t]
        if not o.table and set(a.cards) == {12}:
            n = len(a.cards)
            held = o.hand.count(12)
            indices.append(i)
            targets.append(
                [
                    n,
                    held,
                    held - n,
                    min(v for j, v in enumerate(o.sizes) if j != o.seat and v),
                ]
            )
    return indices, torch.tensor(targets, dtype=torch.float64)


def probe(x, y, fit, test):
    i, a = fit
    j, b = test
    estimates = readout(x[i], a, y[j])
    err = estimates - b
    return {
        "n": len(b),
        "correct": (estimates.round() == b).sum(0).tolist(),
        "sse": err.square().sum(0).tolist(),
        "sst": (b - b.mean(0)).square().sum(0).tolist(),
    }


def ranked(rows, scores, limit):
    # The original lost-action rule is fixed across all representations.
    # Use the same deterministic replay order for exact ties.
    order = sorted(scores, key=scores.get, reverse=True)
    chosen = {}
    for d, t, i in order:
        if d not in chosen:
            chosen[d] = (t, i)
            if len(chosen) >= limit:
                break
    return [
        {
            "deal": d,
            "turn": t,
            "action": rows[d, t]["actions"][i],
            "radius": scores[d, t, i],
        }
        for d, (t, i) in chosen.items()
    ]


@torch.inference_mode()
def audit(args, source, out, tag, states):
    screen = json.loads((source / "screen.json").read_text())
    rows = {(r["deal"], r["turn"]): r for r in screen["rows"]}
    ref = states["reference"]
    test = {k: states["query"][k] for k in rows}
    model = load(args.root / f"decoder-{args.replica}" / f"update-{args.step:08d}.pt")
    a, b = flatten(ref), flatten(test)
    indices = {key: i for i, key in enumerate(b)}
    lost = {(d, t, x["index"]): x for (d, t), r in rows.items() for x in r["lost"]}
    pick = [indices[k] for k in lost]
    base, _ = extract(model, list(ref.values()))
    query, probs = extract(model, list(test.values()))
    fit = labels(ref, a)
    evaluate = labels(test, b)
    deals = [k[0] for k in a]
    result = {
        "states": len(test),
        "plays": len(b),
        "lost": len(lost),
        "probe": {},
        "top": {},
        "fives": [],
    }
    for key, z in query.items():
        width = z.size(1) // 2
        result["probe"][key] = probe(base[key][:, :width], z[:, :width], fit, evaluate)
        # The pair representation is a diagnostic concatenation. The policy
        # scores the two tokens via separate projections and their interaction.
        dist = radius(base[key], z[pick], deals)
        result["top"][key] = ranked(
            rows, dict(zip(lost, dist.tolist(), strict=True)), 8
        )
    result["top"]["rare_closed"] = ranked(
        rows, {k: 1 / (1 + x["offered"]) for k, x in lost.items()}, 8
    )
    for row in json.loads((source / "fives.json").read_text()):
        d, t = row["deal"], row["turn"]
        o = test[d, t]
        i, j = [
            indices[d, t, o.choices.index(Action("play", (12,) * n))] for n in (4, 5)
        ]
        result["fives"].append(
            {
                "deal": d,
                "turn": t,
                "played": rows[d, t]["actions"][row["played"]],
                "p4": float(probs[i]),
                "p5": float(probs[j]),
                "gain_24k": row["gain"],
                "layouts": row["layouts"],
            }
        )
    save(out / f"{tag}-{args.replica}-{args.step}.json", result)
    print(
        tag, args.step, len(test), len(b), len(lost), len(result["fives"]), flush=True
    )


def paired_geometry(vectors, pair_indices):
    """Compare two actions at a fixed state with the same action across states."""
    selected = vectors[pair_indices, : vectors.size(1) // 2].double()
    four, five = selected.unbind(1)
    # Project the same paired sample together. Distances below always use all coordinates.
    matrix = selected.flatten(0, 1)
    matrix = matrix - matrix.mean(0)
    u, s, _ = torch.linalg.svd(matrix, full_matrices=False)
    xy = (u[:, :2] * s[:2]).reshape(-1, 2, 2)

    def rms(x):
        return float(x.square().mean().sqrt())

    return {
        "same_state_gap": rms((five - four).norm(dim=1)),
        "same_action_gap": rms(torch.pdist(five)) if len(five) > 1 else None,
        "cosine": float(torch.nn.functional.cosine_similarity(four, five).mean()),
        "xy": xy.tolist(),
        "explained": float(s[:2].square().sum() / s.square().sum().clamp_min(1e-20)),
    }


@torch.inference_mode()
def focus(model, obs):
    """Inspect the natural 12x4 and 12x5 tokens in exactly the same real openings or leads."""
    choices = [
        [o.choices.index(Action("play", (12,) * k)) for k in (4, 5)] for o in obs
    ]
    rows = torch.arange(len(obs))[:, None]
    pairs = torch.tensor(choices)
    # Both actions use J0, so only the natural component changes.
    ordinary = model._inputs(obs).proposals.pairs[rows, pairs, 0]
    z, p = inspect_batch(model, obs)
    positions = torch.tensor(
        [
            [sum(a.kind == "play" for a in o.choices[:i]) for i in group]
            for o, group in zip(obs, choices, strict=True)
        ]
    )
    offsets = torch.tensor(
        [sum(a.kind == "play" for a in o.choices) for o in obs]
    ).cumsum(0)
    positions[1:] += offsets[:-1, None]
    geometry = {k: paired_geometry(q, positions) for k, q in z.items()}

    def equalize(module, args, output):
        delta, weights = output
        changed = delta.clone()
        changed[rows, ordinary] = delta[rows, ordinary].mean(1, keepdim=True)
        return changed, weights

    # Inference-only intervention. Keep the residuals, other queries and self-attention.
    with ExitStack() as stack:
        for block in model.decoder.blocks:
            stack.enter_context(block.cross.register_forward_hook(equalize))
        _, shared = inspect_batch(model, obs)

    def log_odds(probs):
        return (
            probs[rows, pairs]
            .double()
            .clamp_min(1e-300)
            .log()
            .diff(dim=1)
            .flatten()
            .tolist()
        )

    return {
        "n": len(obs),
        "hands": [o.hand for o in obs],
        "geometry": geometry,
        "p4_p5": p[rows, pairs].tolist(),
        "log_odds": log_odds(p),
        "shared_log_odds": log_odds(shared),
    }


def panel(root, out):
    # Run every model on exactly the same public decisions, independent of which policy
    # originally visited the state. No rank or counterfactual result enters this comparison.
    result = {}
    for tag, sub in [
        ("base", "review-00002400"),
        ("follow", "review-extensions-00002400"),
    ]:
        for i in (1, 2, 3):
            with torch.serialization.safe_globals([Action, Event, Observation]):
                game = torch.load(out / f"{tag}-{i}.pt", weights_only=True)["query"]
            for r in json.loads((root / sub / str(i) / "fives.json").read_text()):
                d, t = r["deal"], r["turn"]
                result[f"{tag}-{i}-{d}-{t}"] = game[d, t]
    return result


def render(out):
    """Combine the per-model results without pooling incompatible latent spaces."""
    panels = {}
    for step in (2400, 3000):
        for i in (1, 2, 3):
            row = json.loads((out / f"focus-{i}-{step}.json").read_text())
            data = [
                json.loads((out / f"{tag}-{i}-{step}.json").read_text())
                for tag in ("base", "follow")
            ]
            row["accuracy"] = {
                k: [
                    sum(counts) / sum(d["probe"][k]["n"] for d in data)
                    for counts in zip(
                        *(d["probe"][k]["correct"] for d in data), strict=True
                    )
                ]
                for k in row["geometry"]
            }
            panels[f"{step * 10}-{i + 200}"] = row
    html = Path(__file__).parents[1] / "scripts" / "dalmuti_action_latent.html"
    payload = json.dumps(panels, allow_nan=False).replace("<", r"\u003c")
    (out / "index.html").write_text(html.read_text().replace("LATENT_DATA", payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/dalmuti-decoder"))
    parser.add_argument("--replica", type=int, choices=(1, 2, 3))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--focus", action="store_true")
    mode.add_argument("--report", action="store_true")
    parser.add_argument("--step", type=int, default=3000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.root / "action-latent"
    out.mkdir(exist_ok=True, parents=True)
    if args.report:
        return render(out)
    if not args.replica:
        parser.error("--replica required for checkpoint measurements")
    if args.focus:
        model = load(
            args.root / f"decoder-{args.replica}" / f"update-{args.step:08d}.pt"
        )
        obs = panel(args.root, out)
        report = focus(model, list(obs.values()))
        save(
            out / f"focus-{args.replica}-{args.step}.json", {"ids": list(obs), **report}
        )
        return
    for tag, sub in [
        ("base", "review-00002400"),
        ("follow", "review-extensions-00002400"),
    ]:
        source = args.root / sub / str(args.replica)
        cache = out / f"{tag}-{args.replica}.pt"
        if args.collect:
            replay(source, cache)
        else:
            with torch.serialization.safe_globals([Action, Event, Observation]):
                states = torch.load(cache, weights_only=True)
            audit(args, source, out, tag, states)


if __name__ == "__main__":
    main()
