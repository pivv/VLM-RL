"""Screen fresh autonomous Decoder games for public Astra review, entirely offline."""

import argparse
import json
from collections import Counter, defaultdict
from copy import deepcopy
from math import log
from pathlib import Path
from random import Random
from statistics import fmean

import torch

from experiments.dalmuti_astra_match import deals
from experiments.dalmuti_counterfactual import Continuation, Root, predict
from experiments.dalmuti_counterfactual_selector import windows
from experiments.dalmuti_dual import MAX_PLAYERS
from experiments.dalmuti_goal_eval import Sampler, load
from experiments.dalmuti_match import matches
from experiments.dalmuti_opportunity import near_ties
from experiments.dalmuti_opportunity_features import distances, nearest_by_deal
from experiments.dalmuti_prompt import name, review
from vlm_rl.envs.dalmuti import JESTER

MATCH_GROUPS = ("rare_closed", "neglected", "combined", "extension")


def collect(model, seed, count, *, indices=None):
    """Generate fresh non-forced public decisions and keep snapshots in memory only."""
    lineup = deals(seed, count)
    if indices is not None:
        lineup = [lineup[i] for i in indices]
    sampler = Sampler(model, "policy", [s for s, _, _ in lineup])
    history = [[] for _ in lineup]
    pending = {}

    def capture(i, game):
        pending[i] = deepcopy(game)

    def decide(indices, observations):
        actions = sampler(indices, observations)
        for i, a in zip(indices, actions, strict=True):
            history[i].append(Root(i, len(history[i]), pending.pop(i), a))
        return actions

    matches(None, model, lineup, 1, decide=decide, on_decision=capture)
    # A value window must never cross the tax exchange or a deal boundary.
    for i, game in enumerate(history):
        plays = (r for r in game if r.obs.choices[0].kind in ("play", "pass"))
        history[i] = [Root(i, t, r.game, r.action) for t, r in enumerate(plays)]
    return history


def encode(model, observations):
    """Pool the four sources of H before any strategy or submission is selected."""
    features, entropy = [], []
    for i in range(0, len(observations), 96):
        inputs = model._inputs(observations[i : i + 96])
        _, pad, h, gate, _ = model._routes(inputs)
        h = h.masked_fill(pad[..., None], 0)
        k = 2 + MAX_PLAYERS
        features.append(
            torch.cat([h[:, 0], h[:, 1], h[:, 2:k].sum(1), h[:, k:].sum(1)], -1)
        )
        entropy.extend((gate.entropy() / log(gate.probs.size(1) - 1)).tolist())
    return torch.cat(features), entropy


def missed(obs, action, following, neighbors):
    """Distinguish a scarce opportunity from a frequently offered, neglected move.

    A move disappearing by the next decision is only a replay proxy. It can
    reappear later and its disappearance does not establish a mistake.
    """
    result = []
    if following is None:
        return result
    for i, a in enumerate(obs.choices):
        if a.kind != "play" or i == action or a in following.choices:
            continue
        offered = [taken for choices, taken in neighbors if a in choices]
        n, used = len(offered), offered.count(a)
        result.append({"index": i, "offered": n, "used": used})
    return result


def extensions(obs, played, lost, probs):
    """Exploratory Dalmuti-only screen. Permit a larger set, never prescribe it."""
    current = obs.choices[played]
    if current.kind != "play":
        return []
    return [
        a["index"]
        for a in lost
        if a["offered"] <= 1
        and a["used"] == 0
        and probs[a["index"]] < 0.01
        and Counter(current.cards) < Counter(obs.choices[a["index"]].cards)
    ]


def describe(model, reference, games):
    refs = [r for game in reference for r in game]
    ids = [r.deal for r in refs]
    past = [r.obs for r in refs]
    seen = [(o.choices, o.choices[r.action]) for o, r in zip(past, refs, strict=True)]
    bank, _ = encode(model, past)
    roots = [r for game in games for r in game]
    obs = [r.obs for r in roots]
    z, gates = encode(model, obs)
    dz = distances(bank, z)
    preds = list(predict(model, obs))
    _, segments = windows(roots, preds, 0)
    plateaus = defaultdict(dict)
    for s in segments:
        plateaus[s.episode, s.b][s.t - s.b] = s.score
    rows = []
    for j, (r, o, (p, v)) in enumerate(zip(roots, obs, preds, strict=True)):
        if any(a.kind == "play" and a.cards == o.hand for a in o.choices):
            continue
        near = nearest_by_deal(dz[j], ids)
        after = games[r.deal][r.turn + 1 : r.turn + 2]
        lost = missed(
            o, r.action, after[0].obs if after else None, [seen[i] for i in near]
        )
        h = -sum(x * log(x) for x in p if x)
        rows.append(
            {
                "deal": r.deal,
                "turn": r.turn,
                "hand": list(o.hand),
                "table": list(o.table),
                "actions": [name(a) for a in o.choices],
                "played": r.action,
                "p": p,
                "value": v,
                "plateaus": plateaus[r.deal, r.turn],
                "gate_entropy": gates[j],
                "entropy": h,
                "normalized_entropy": h / log(len(p)),
                "ties": len(near_ties(p)),
                "radius": dz[j, near[:8]].mean().item(),
                "neighbors": len(near),
                "lost": lost,
                "extensions": extensions(o, r.action, lost, p),
                "groups": [],
            }
        )
    return rows, len(refs), len(roots)


def select(rows, budget, seed, *, extension_only=False):
    """Rank before simulation. Groups can overlap, each uses one window per deal."""

    def plateau(r):
        return max(r["plateaus"].values(), default=0)

    def rare(r):
        return max(
            (log((r["neighbors"] + 1) / (a["offered"] + 1)) for a in r["lost"]),
            default=0,
        )

    def neglected(r):
        return max(
            (
                log((a["offered"] + 2) / (a["used"] + 1))
                for a in r["lost"]
                if a["offered"] >= 4
            ),
            default=0,
        )

    def choose(label, score):
        used = set()
        for r in sorted(rows, key=score, reverse=True):
            if len(used) == budget:
                break
            if r["deal"] not in used and score(r) > 0:
                r["groups"].append(label)
                used.add(r["deal"])

    rng = Random(seed)
    for r in rows:
        r["groups"] = []
        r["random"] = rng.random()
    if extension_only:
        choose("extension", lambda r: r["random"] if r["extensions"] else 0)
        return [r for r in rows if r["groups"]]
    choose("random", lambda r: r["random"])
    choose("plateau", plateau)
    choose("gate_plateau", lambda r: r["gate_entropy"] if plateau(r) else 0)
    choose("ties", lambda r: r["entropy"] if r["ties"] >= 3 else 0)
    choose("state", lambda r: r["radius"])
    choose("rare_closed", rare)
    choose("neglected", neglected)
    # Exploratory joint score. Never use a rank, rollout result or teacher answer.
    choose("combined", lambda r: plateau(r) * r["radius"] * max(rare(r), neglected(r)))
    return [r for r in rows if r["groups"]]


def finish_sampled(model, paths):
    """One fresh gate and action draw per seat decision, paired across arms."""
    active = paths
    while active:
        batch = [(p, o) for p in active if (o := p.next_obs()) is not None]
        active = []
        for i in range(0, len(batch), 96):
            group = batch[i : i + 96]
            logits = model.sampled_logits(
                [o for _, o in group], [p.random[p.game.turn] for p, _ in group]
            )
            for (path, o), probs in zip(
                group, logits.softmax(-1).tolist(), strict=True
            ):
                path.step(probs[: len(o.choices)], None)
                active.append(path)


def compare(model, root, probs, seed, pilot, draws):
    # Equal pilot draws for every legal move. Break ties by policy probability.
    paths = [
        Continuation(root.game, a, seed + j)
        for a in range(len(probs))
        for j in range(pilot)
    ]
    finish_sampled(model, paths)
    means = [
        fmean(p.rank() for p in paths[i : i + pilot])
        for i in range(0, len(paths), pilot)
    ]
    best = min(range(len(probs)), key=lambda a: (means[a], -probs[a]))
    return {
        "pilot_ranks": means,
        "best": best,
        **confirm(model, [root.game] * draws, probs, best, seed + pilot),
    }


def confirm(model, games, probs, best, seed):
    # Never reuse a pilot trajectory or the original rollout as a control.
    pairs = []
    for j, game in enumerate(games):
        control = Random((seed + j) ^ 2**60).choices(range(len(probs)), probs)[0]
        paths = {a: Continuation(game, a, seed + j) for a in {best, control}}
        pairs.append((paths, control))
    finish_sampled(model, [p for paths, _ in pairs for p in paths.values()])
    ranks = [(paths[c].rank(), paths[best].rank()) for paths, c in pairs]
    return {"ranks": ranks, "gain": fmean(c - b for c, b in ranks)}


def remix(game, rng):
    """Stress test, not a posterior over deals given the observed PPO play.

    Fix all public plays, exchanged cards and Jesters. Redistribute only
    remaining natural opponent cards, preserving mandatory tax order. Earlier
    plays are still feasible because passes are voluntary. The simulator uses
    private tax constraints, which are never supplied to the selector or guide.
    """
    trial = deepcopy(game)
    pool, slots = [], []
    for i, hand in enumerate(game.hands):
        if i == game.turn:
            continue
        free = Counter(hand) - Counter(game.received[i])
        free.pop(JESTER, None)
        trial.hands[i] = tuple((Counter(hand) - free).elements())
        floor = max(game.given[i], default=0) if i in game.order[-2:] else 0
        slots.extend([(floor, i)] * free.total())
        pool.extend(free.elements())
    # Nested lower bounds allow a draw without rejection, tightest seats first.
    for floor, i in sorted(slots, reverse=True):
        j = rng.choice([j for j, rank in enumerate(pool) if rank >= floor])
        trial.hands[i] += (pool.pop(j),)
    trial.hands = [tuple(sorted(hand)) for hand in trial.hands]
    if trial.observe(game.turn) != game.observe(game.turn):
        raise ValueError("redistribution changed public information")
    return trial


def recheck(model, games, result, folder, draws):
    """Keep the first action locked before any new hidden layouts are drawn."""
    rows = [json.loads(s) for s in (folder / "branches.jsonl").read_text().splitlines()]
    if len(rows) != sum(bool(r["groups"]) for r in result["rows"]):
        raise ValueError("incomplete first pass")
    config = result["config"]
    # Previously discussed diagnostic only. These ranks cannot affect selection.
    five = "play 12 12 12 12 12"
    four = "play 12 12 12 12"
    examples = []
    for row in result["rows"]:
        if not {four, five}.issubset(row["actions"]):
            continue
        d, t = row["deal"], row["turn"]
        root = games[d][t]
        offset = branch_seed(config, d, t) + 2**19
        rng = Random(offset ^ 2**59)
        variants = [remix(root.game, rng) for _ in range(2 * draws)]
        fixed = [float(a == four) for a in row["actions"]]
        check = confirm(model, variants, fixed, row["actions"].index(five), offset)
        examples.append(
            {**row, **check, "layouts": len({tuple(g.hands) for g in variants})}
        )
    save(folder / "fives.json", examples)
    with (folder / "remixed.jsonl").open("w") as out:
        for j, row in enumerate(rows):
            d, t = row["deal"], row["turn"]
            root = games[d][t]
            if json.loads(json.dumps(review(games[d], t)[1])) != row["view"]:
                raise ValueError("changed replay")
            offset = branch_seed(config, d, t) + 2**18
            rng = Random(offset ^ 2**59)
            variants = [remix(root.game, rng) for _ in range(draws)]
            check = confirm(model, variants, row["p"], row["best"], offset)
            layouts = len({tuple(g.hands) for g in variants})
            record = {"deal": d, "turn": t, "layouts": layouts, **check}
            print(json.dumps(record), file=out, flush=True)
            print(j + 1, d, t, layouts, check["gain"], flush=True)


def branch_seed(config, deal, turn):
    return ((config["seed"] + config["reference"] + deal) * 1024 + turn) * 2**20


def matched_controls(rows, seed):
    """Random tie break among similar choices. Never inspect branch outcomes."""
    rng = Random(seed ^ 0x5342)
    used = set()
    for group in MATCH_GROUPS:
        cases = [r for r in rows if group in r["groups"]]
        # Give the largest masks first choice of the scarce comparable controls.
        for case in sorted(cases, key=lambda r: -len(r["actions"])):
            others = [
                r
                for r in rows
                if not r["groups"]
                and r["deal"] != case["deal"]
                and r["deal"] not in used
                and bool(r["table"]) == bool(case["table"])
            ]
            if not others:
                continue

            def distance(r, case=case):
                return (
                    abs(len(r["actions"]) - len(case["actions"])),
                    abs(len(r["hand"]) - len(case["hand"])),
                    rng.random(),
                )

            other = min(others, key=distance)
            used.add(other["deal"])
            yield {
                **other,
                "groups": [group + "_matched"],
                "match": [case["deal"], case["turn"]],
            }


def match_check(model, games, result, folder, draws):
    config = result["config"]
    controls = matched_controls(result["rows"], config["seed"])
    with (folder / "matched.jsonl").open("w") as out:
        for j, r in enumerate(controls):
            d, t = r["deal"], r["turn"]
            root = games[d][t]
            if (
                root.action != r["played"]
                or [name(a) for a in root.obs.choices] != r["actions"]
            ):
                raise ValueError("changed control replay")
            seed = branch_seed(config, d, t)
            fixed = compare(model, root, r["p"], seed, config["pilot"], config["draws"])
            offset = seed + 2**18
            rng = Random(offset ^ 2**59)
            variants = [remix(root.game, rng) for _ in range(draws)]
            changed = confirm(model, variants, r["p"], fixed["best"], offset)
            record = {**r, **fixed, "remixed": changed}
            print(json.dumps(record), file=out, flush=True)
            print(j + 1, d, t, fixed["gain"], changed["gain"], flush=True)


def validate(args, model, result, games):
    selected = select(
        result["rows"], args.budget, args.seed, extension_only=args.extensions
    )
    save(args.out / "screen.json", result)
    print("selected", len(selected), flush=True)
    with (args.out / "branches.jsonl").open("w") as out:
        for i, r in enumerate(selected):
            d, t = r["deal"], r["turn"]
            offset = branch_seed(result["config"], d, t)
            check = compare(model, games[d][t], r["p"], offset, args.pilot, args.draws)
            _, view = review(games[d], t)
            # Use the same public trajectory schema as the real Astra planner.
            print(
                json.dumps(dict(**r, **check, view=view), ensure_ascii=False),
                file=out,
                flush=True,
            )
            print(i + 1, d, t, check["gain"], flush=True)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    model = load(args.checkpoint)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.recheck or args.matched:
        result = json.loads((args.out / "screen.json").read_text())
        config = result["config"]
        if config["checkpoint"] != str(args.checkpoint) or config["seed"] != args.seed:
            raise ValueError("different policy or replay seed")
        games = collect(model, args.seed + config["reference"], config["games"])
        check = recheck if args.recheck else match_check
        return check(model, games, result, args.out, args.draws)
    reference = collect(model, args.seed, args.reference)
    print("reference", sum(map(len, reference)), flush=True)
    games = collect(model, args.seed + args.reference, args.games)
    print("search", sum(map(len, games)), flush=True)
    rows, nref, nplay = describe(model, reference, games)
    result = {
        "config": vars(args)
        | {"out": str(args.out), "checkpoint": str(args.checkpoint)},
        "reference": nref,
        "decisions": nplay,
        "rows": rows,
    }
    print("eligible", len(rows), flush=True)
    validate(args, model, result, games)
    if args.remix_draws:
        recheck(model, games, result, args.out, args.remix_draws)
        match_check(model, games, result, args.out, args.remix_draws)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--reference", type=int, default=180)
    parser.add_argument("--games", type=int, default=120)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--pilot", type=int, default=4)
    parser.add_argument("--draws", type=int, default=24)
    parser.add_argument("--remix-draws", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extensions", action="store_true")
    mode.add_argument("--recheck", action="store_true")
    mode.add_argument("--matched", action="store_true")
    args = parser.parse_args()
    if min(args.pilot, args.draws, args.budget) < 1 or args.pilot + args.draws >= 2**18:
        parser.error("positive sampling budgets with fewer than 2^18 draws required")
    if not 0 <= args.remix_draws < 2**18:
        parser.error("expected 0 to 2^18-1 remix draws")
    run(args)
