"""Does the hand forecast rank discards within one decision?

Replay measures structural alignment, not counterfactual wins. The second
test follows both actions through the engine on matched synthetic deals.
Neither source updates a model or a replay buffer.
"""

import argparse
import json
from functools import partial
from pathlib import Path
from random import Random

import numpy as np
import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_parallel import infer
from experiments.mahjong_route_probe import fresh_examples
from experiments.mahjong_yaku_drills import yakuman_choice
from experiments.mahjong_yaku_starts import YakuStart
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import extra_routes
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.constants import AKADORAS

GOALS = ("tanyao", "yakuhai", "toitoi", "chiitoitsu", "honitsu", "chinitsu")


def discard_distances(o, goals=GOALS):
    """One row per plain discard, even if the hand has many scoring waits."""
    ids = np.flatnonzero((o.choices[:, 0] == 1) & (o.choices[:, 1] != 1))
    parent, unique = np.unique(o.outcomes[:, yd.PARENT], return_index=True)
    ids, _, lookup = np.intersect1d(ids, parent - 1, return_indices=True)
    rows = o.outcomes[unique[lookup]]
    distances = []
    for name in goals:
        if name in yd.YAKU:
            k = yd.YAKU.index(name)
            d = np.where(rows[:, yd.POSSIBLE + k], rows[:, yd.DIST + k], yd.INF)
        else:
            suits = rows[:, yd.WIDTH : yd.IMPROVING].reshape(
                len(rows), 3, len(yd.ROUTES), 2
            )
            options = suits[:, :, yd.ROUTES.index(name)]
            d = np.where(options[:, :, 1], options[:, :, 0], yd.INF).min(1)
        distances.append(d)
    return ids, rows[:, yd.SHANTEN], np.stack(distances, 1)


def comparisons(o):
    ids, shanten, dist = discard_distances(o)
    # Limit to early/mid decisions where neither discard is already tenpai.
    near, far, goal = np.nonzero(
        (shanten[:, None, None] == shanten[None, :, None])
        & (shanten[:, None, None] > 0)
        & (dist[:, None, :] <= 3)
        & (dist[:, None, :] + 1 == dist[None, :, :])
    )
    return ids[near], ids[far], goal


@torch.inference_mode()
def alignment(earlier, later):
    model = load(earlier)
    cols = [hf.GOALS.index(g) + hf.YAKU.start for g in GOALS]
    matches = {g: [] for g in GOALS}
    samples = []
    for r in fresh_examples(earlier, later):
        o = r.obs
        if len(o.choices) < 2 or o.choices[0, 0] != 1:
            continue
        pairs = comparisons(o)
        if len(pairs[0]):
            samples.append((o, pairs))
    for i in range(0, len(samples), 32):
        batch = samples[i : i + 32]
        prediction = model(
            model._inputs([o for o, _ in batch]),
            actor_only=True,
            forecast_predictions=True,
        )[-1]
        p = prediction.features[..., cols].cpu().numpy()
        q = prediction.logits[..., cols].sigmoid().cpu().numpy()
        for j, (_, (a, b, k)) in enumerate(batch):
            for col in np.unique(k):
                x, y = a[k == col], b[k == col]
                delta = p[j, x, col] - p[j, y, col]
                cond = q[j, x, col] - q[j, y, col]

                def concordance(d):
                    return ((d > 0) + 0.5 * (d == 0)).mean()

                matches[GOALS[col]].append(
                    [
                        len(x),
                        concordance(delta),
                        concordance(cond),
                        delta.mean(),
                        np.abs(delta).mean(),
                    ]
                )
    return {
        goal: dict(
            decisions=len(results),
            pairs=int(np.sum(np.array(results)[:, 0])),
            **dict(
                zip(
                    ("joint_closer", "conditional_closer", "delta", "abs_delta"),
                    np.mean(results, axis=0)[1:],
                    strict=True,
                )
            ),
        )
        for goal, results in matches.items()
        if results
    }


def matched_wait(seed, goal):
    """Vary suits and draw origin. Both options keep a legal one-face wait."""
    rng = Random(f"two-waits:{seed}")
    m, p, s = rng.sample((0, 9, 18), 3)
    if goal == "tanyao_equal":
        # 234234m 678m 66s 135p. Iipeiko with or without tanyao.
        hand = (
            [m + i - 1 for i in (2, 3, 4, 2, 3, 4, 6, 7, 8)]
            + [s + 5] * 2
            + [p, p + 2, p + 4]
        )
        discards = (p, p + 4)
    elif goal == "honitsu_equal":
        # 111m 345m 678m 555z 2p1z. White dragon with or without honitsu.
        hand = [m + i - 1 for i in (1, 1, 1, 3, 4, 5, 6, 7, 8)] + [31] * 3 + [p + 1, 27]
        discards = (p + 1, 27)
    else:
        raise ValueError(goal)
    draw = rng.choice(discards)
    hand.remove(draw)
    rng.shuffle(hand)

    def arrange(wall, _):
        rest = list(wall)

        def take(face):
            return rest.pop(
                next(
                    i
                    for i, t in enumerate(rest)
                    if t // 4 == face and t not in AKADORAS
                )
            )

        prefix = [take(32), *(take(f) for f in hand)]
        drawn = take(draw)
        wall[:] = prefix + rest[:39] + [drawn] + rest[39:]

    table = Table((), seed, 169, wall_transform=arrange)
    pair = tuple(
        next(
            i
            for i, c in enumerate(table.choices)
            if c.kind == "discard" and c.tiles[0] // 4 == face
        )
        for face in discards
    )
    return table, pair


def make_table(seed, goal):
    if goal.endswith("_equal"):
        return matched_wait(seed, goal)[0]
    if goal == "yakuman":
        return yakuman_choice(seed)[0]

    setup = YakuStart(learners=(0,))
    setup.shapes = (goal,)
    return Table((), seed, 169, wall_transform=setup)


def candidates(model, seed, goal):
    if goal.endswith("_equal"):
        t, pair = matched_wait(seed, goal)
        return model.encode(t.observation), pair
    if goal == "yakuman":
        t, pair, _ = yakuman_choice(seed)
        return model.encode(t.observation), pair[::-1]
    t = make_table(seed, goal)
    if t.turn != 0 or t.choices[0].kind != "discard":
        return None
    obs = model.encode(t.observation)
    ids, _, dist = discard_distances(obs, (goal,))
    rng = Random(f"pair:{seed}")
    groups = [ids[dist[:, 0] == d].tolist() for d in (0, 1)]
    if not all(groups):
        return None
    return obs, tuple(rng.choice(g) for g in groups)


def targets(goal, t):
    seat = 3 if goal == "yakuman" else 0
    win = next((w for w in t.result["wins"] if w["seat"] == seat), None)
    hit = bool(
        win
        and (
            win["yakuman"]
            if goal == "yakuman"
            else hf.goals(win)[hf.GOALS.index(goal.removesuffix("_equal"))]
        )
    )
    return [
        bool(win),
        hit,
        t.scores()[seat] > max(s for j, s in enumerate(t.scores()) if j != seat),
        win["hand_points"] if win else 0,
    ]


@torch.inference_mode()
def paired(model, goal, cases=32, start=1000913000, *, forecasts_only=False):
    """First action only, then sampled self-play to single-round settlement.

    Ordinary drills use a random plain discard at target-distance 0 vs 1.
    The special case compares a specific yakuman tanki vs sanankou ryanmen.
    Shared uniform draws may act on different players once the paths diverge.
    """
    if cases < 1:
        raise ValueError("expected at least one matched hand")
    selected = []
    for seed in range(start, start + 20 * cases):
        sample = candidates(model, seed, goal)
        if sample is not None:
            selected.append((seed, *sample))
        if len(selected) == cases:
            break
    if len(selected) != cases:
        raise ValueError("not enough comparable hands")
    outcomes = []
    first = []
    for i in range(0, len(selected), 16):
        batch = selected[i : i + 16]
        out = model(
            model._inputs([o for _, o, _ in batch]),
            actor_only=True,
            forecast_predictions=True,
        )
        f = out[-1]
        win = f.features[:, :, hf.WIN]
        if goal == "yakuman":
            joint = win * f.details.finish[:, :, hf.FINISH.index(goal)].sigmoid()
        else:
            joint = f.features[
                :, :, hf.YAKU.start + hf.GOALS.index(goal.removesuffix("_equal"))
            ]
        forecasts = (
            torch.stack(
                (win, joint, f.features[:, :, hf.POINTS], out[0].softmax(-1)), -1
            )
            .cpu()
            .numpy()
        )
        branches = []
        for j, (seed, obs, pair) in enumerate(batch):
            ids, shanten, _ = discard_distances(obs)
            steps = shanten[np.searchsorted(ids, pair)]
            a, b = forecasts[j, list(pair)]
            # Separate ability to preserve tenpai from recognizing the yaku.
            first.append(
                (
                    steps[0] == steps[1],
                    a[0] > b[0],
                    a[1] * b[0] > b[1] * a[0],
                    a[1] > b[1],
                    a[3] > b[3],
                )
            )
            if forecasts_only:
                continue
            for action in pair:
                t = make_table(seed, goal)
                t.play(action)
                branches.append((t, Random(f"suffix:{seed}"), forecasts[j, action]))
        while active := [(t, rng) for t, rng, _ in branches if t.phase == "play"]:
            actions = infer(
                model,
                [t.observation for t, rng in active],
                [rng.random() for t, rng in active],
                False,
                actor_only=True,
            )
            for (t, _), (a,) in zip(active, actions, strict=True):
                t.play(a)
        for t, _, forecast in branches:
            outcomes.append([*forecast, *targets(goal, t)])
    diagnostic = dict(
        zip(
            (
                "same_shanten",
                "win_prefers_near",
                "conditional_prefers_near",
                "forecast_prefers_near",
                "action_prefers_near",
            ),
            np.sum(first, axis=0).tolist(),
            strict=True,
        )
    )
    if forecasts_only:
        return {"start": start, "cases": cases, **diagnostic}
    data = np.array(outcomes, dtype=float).reshape(cases, 2, -1)
    delta = data[:, 0, 1] - data[:, 1, 1]
    idx = np.flatnonzero(delta != 0)  # Neither side wins a tied forecast.
    return {
        "start": start,
        "cases": cases,
        "columns": [
            "forecast_win",
            "forecast_goal",
            "forecast_points_if_win",
            "actor_action_probability",
            "win",
            "goal",
            "leader_after_hand",
            "gross_hand_points",
        ],
        "actual_points_if_win": [
            float(values[values[:, 4] > 0, 7].mean()) if values[:, 4].any() else None
            for values in (data[:, 0], data[:, 1])
        ],
        "near": data[:, 0].mean(0).tolist(),
        "far": data[:, 1].mean(0).tolist(),
        **diagnostic,
        "ties": int((delta == 0).sum()),
        "higher_hits": int(data[idx, (delta[idx] < 0).astype(int), 5].sum()),
        "lower_hits": int(data[idx, (delta[idx] > 0).astype(int), 5].sum()),
    }


@torch.inference_mode()
def quote_sensitivity(model, cases=64, start=1000913000):
    """Edit only the tanki quote seen by HandObserver, never the table or actor.

    Deliberately inconsistent quotes are a local sensitivity test. These
    inputs cannot be used as a counterfactual change to legal payouts.
    """
    if cases < 1:
        raise ValueError("expected at least one deal")
    probes = (
        "actual",
        "8000",
        "0",
        "plus_one_shanten",
        "no_tanki_id",
        "no_scoring_fields",
    )
    distance = yd.MORE_YAKU + extra_routes.FAMILIES.index("yakuman")
    results = {name: [] for name in probes}
    counts = []
    reader = model.hand_observer.actions.outcomes
    for i in range(0, cases, 16):
        batch = [
            candidates(model, seed, "yakuman")
            for seed in range(start + i, start + min(cases, i + 16))
        ]
        ids = torch.tensor([pair[0] for _, pair in batch])
        ix = torch.arange(len(batch))
        inputs = model._inputs([o for o, _ in batch])

        other = torch.tensor([pair[1] for _, pair in batch])

        def edit(mod, args, *, variant, ids=ids, other=other):
            query, rows, *rest = args
            mask = rows[..., yd.PARENT] == ids[:, None] + 1
            if variant == "actual":
                actual = rows[mask]
                assert (mask.sum(1) == 2).all()
                assert (actual[:, yd.POINTS] == 480).all() and (
                    actual[:, yd.HAN] == 13
                ).all()
                assert (actual[:, yd.TYPES + 41] == 1).all()
                wide = rows[rows[..., yd.PARENT] == other[:, None] + 1]
                assert len(wide) == 4 * len(ids)
                assert (wide[:, distance] == 1).all() and (
                    actual[:, distance] == 0
                ).all()
                counts.append(len(actual))
                return
            rows = rows.clone()
            if variant == "plus_one_shanten":
                rows[..., distance].masked_fill_(mask, 1)
            elif variant == "no_tanki_id":
                rows[..., yd.TYPES + 41].masked_fill_(mask, 0)
            elif variant == "no_scoring_fields":
                rows[..., yd.POINTS : yd.WIDTH].masked_fill_(mask[..., None], 0)
            else:
                rows[..., yd.POINTS].masked_fill_(mask, int(variant) // 100)
            return (query, rows, *rest)

        for variant in probes:
            handle = reader.register_forward_pre_hook(partial(edit, variant=variant))
            try:
                out = model(inputs, actor_only=True, forecast_predictions=True)
            finally:
                handle.remove()
            f = out[-1]
            win = f.features[ix, ids, hf.WIN]
            yakuman = f.details.finish[ix, ids, hf.FINISH.index("yakuman")].sigmoid()
            results[variant].append(
                torch.stack(
                    (
                        f.features[ix, ids, hf.POINTS],
                        win,
                        win * yakuman,
                        out[0].softmax(-1)[ix, ids],
                    ),
                    -1,
                )
            )
    return {
        "start": start,
        "cases": cases,
        "verified_quote_rows": sum(counts),
        "normalized_points": 480 / float(reader.scale[yd.POINTS - yd.DIST]),
        "columns": [
            "points_if_win",
            "win_probability",
            "yakuman_probability",
            "actor_action_probability",
        ],
        "mean": {k: torch.cat(v).double().mean(0).tolist() for k, v in results.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--quote-sensitivity", action="store_true")
    source.add_argument("--replay", type=Path, help="later checkpoint from same run")
    source.add_argument(
        "--paired",
        choices=(
            "chiitoitsu",
            "honitsu",
            "chinitsu",
            "toitoi",
            "yakuman",
            "tanyao_equal",
            "honitsu_equal",
        ),
    )
    parser.add_argument("--cases", type=int, default=32)
    parser.add_argument(
        "--forecasts-only", action="store_true", help="skip paired suffix rollouts"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.forecasts_only and not args.paired:
        parser.error("--forecasts-only requires --paired")
    if args.quote_sensitivity:
        result = quote_sensitivity(load(args.checkpoint), args.cases)
    elif args.replay:
        result = alignment(args.checkpoint, args.replay)
    else:
        result = {
            args.paired: paired(
                load(args.checkpoint),
                args.paired,
                args.cases,
                forecasts_only=args.forecasts_only,
            )
        }
    print(json.dumps(result, indent=2, allow_nan=False))
