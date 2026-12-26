"""Post-game diagnostics. Never supply scoring-engine labels to the playing policy."""

import argparse
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_opponent_probe import binary_metrics
from experiments.mahjong_pairs import play_match
from experiments.mahjong_vs_sl import choose_greedy
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import open_yaku, yaku_distance
from vlm_rl.envs.mahjong.policy import encode


def response(t, row, counts, examples=None, *, won=False):
    kind = t.choices[1].kind
    if kind not in open_yaku.CALLS:
        return
    ob = encode(t.observation)
    labels = open_yaku.targets(t.board, t.observation, ob)
    known = labels[:, 1]
    category = (
        "with_yaku"
        if (known == 1).any()
        else ("no_yaku" if (known == 0).any() else "other")
    )
    if examples is not None and (category != "other" or kind in ("chi", "pon")):
        examples.append((t.observation, known, kind, category, labels[:, 0]))
    counts[f"{kind}.{category}.offers"] += 1
    if row["index"]:
        counts[f"{kind}.{category}.takes"] += 1
        if won:
            # Conditional on taking the call. Multiple calls can share a win.
            counts[f"{kind}.{category}.later_wins"] += 1
        # A chosen red/non-red copy may share its class with another option.
        choice = t.choices[row["index"]]
        key = tuple(x // 4 for x in choice.tiles)
        if any(
            y == 1 and tuple(x // 4 for x in c.tiles) == key
            for c, y in zip(t.choices, known, strict=True)
        ):
            counts[f"{kind}.{category}.yaku_choice"] += 1


def defense(t, row, counts):
    """When opponents are in riichi, is the discard in every such opponent's river?"""
    ob = t.observation
    rivers = [
        {x // 4 for x in s.discards}
        for i, s in enumerate(ob.seats)
        if i != ob.seat and s.reached
    ]
    if not rivers:
        return
    common = set.intersection(*rivers)
    faces = {c.tiles[0] // 4 for c in ob.choices}
    if not faces & common or faces <= common:
        return
    safe = t.choices[row["index"]].tiles[0] // 4 in common
    counts["river_choice"] += 1
    counts["river_taken"] += int(safe)
    if ob.round_index >= 4:
        rank = sorted(range(4), key=lambda j: (-ob.scores[j], j)).index(ob.seat) + 1
        counts[f"south_or_west.{rank}.river_choice"] += 1
        counts[f"south_or_west.{rank}.river_taken"] += int(safe)


def pon_group(ob):
    """Separate value honors, other winds and suited tiles using this seat's view."""
    face = ob.choices[1].tiles[0] // 4
    if face < 27:
        return "suited"
    seat_wind = 27 + (ob.seat - ob.dealer) % 4
    round_wind = 27 + ob.round_index // 4
    if face >= 31 or face in (seat_wind, round_wind):
        return "yakuhai"
    return "other_wind"


@torch.inference_mode()
def call_probe(policy, examples):
    """Separate predicting an available yaku from actually choosing to call."""
    counters = Counter()
    targets, scores, kinds = [], [], []
    ready_targets, ready_scores, joint_targets, joint_scores = [], [], [], []
    exact_total = exact_matches = 0
    call_probabilities = defaultdict(list)
    pon_offers = defaultdict(Counter)
    groups = []
    oracle = Counter()
    # Post-hoc sensitivity check. Keep the actor and encoder frozen and
    # replace only the conditional yaku estimate for checkable candidates.
    bias = policy.open_hand.bias
    yaku_weight = (
        bias.weight[0, 1]
        if bias is not None
        else next(policy.parameters()).new_zeros(())
    )
    for start in range(0, len(examples), 64):
        batch = examples[start : start + 64]
        inputs = policy._inputs([row[0] for row in batch])
        logits, _, pred = policy(inputs, call_predictions=True)
        ready, yaku, *later = pred.sigmoid().unbind(-1)
        # For checkable calls, exact structural readiness is always one.
        # Substituting the yaku probability also changes the delayed term.
        slope = (
            yaku_weight - later[0] * bias.weight[0, 2]
            if later and bias is not None
            else yaku_weight * ready
        )
        for i, (ob, known, kind, category, *structural) in enumerate(batch):
            if structural and kind in ("chi", "pon"):
                for j, truth in enumerate(structural[0]):
                    if truth < 0:
                        continue
                    ready_targets.append(truth)
                    chance = ready[i, j].item()
                    ready_scores.append(chance)
                    if policy.structured_aux:
                        chance = inputs[2][i, j, 6].item()
                        exact_total += 1
                        exact_matches += int(chance == truth)
                    # A non-ready shape is a known negative. Exhausted waits
                    # can have unknown yaku even when structurally ready.
                    if not truth or known[j] >= 0:
                        joint_targets.append(int(known[j] == 1))
                        joint_scores.append(chance * yaku[i, j].item())
            if category == "other":
                continue
            take = int(logits[i].argmax() > 0)
            group = pon_group(ob) if kind == "pon" else ""
            if group:
                pon_offers[group][category + ".offers"] += 1
                pon_offers[group][category + ".takes"] += take
            counters[kind + "." + category + ".offers"] += 1
            counters[kind + "." + category + ".takes"] += take
            call_probabilities[kind + "." + category].append(
                logits[i].softmax(-1)[1:].sum().item()
            )
            adjusted = logits[i].clone()
            for j, truth in enumerate(known):
                if truth >= 0:
                    adjusted[j] += slope[i, j] * (int(truth) - yaku[i, j])
                    targets.append(truth)
                    scores.append(yaku[i, j].item())
                    kinds.append(kind)
                    groups.append(group)
            oracle["changed"] += int(adjusted.argmax() != logits[i].argmax())
            oracle[kind + "." + category + ".takes"] += int(adjusted.argmax() > 0)
            oracle["tv_sum"] += (
                0.5 * (adjusted.softmax(-1) - logits[i].softmax(-1)).abs().sum()
            ).item()
    y = np.asarray(targets)
    scores = np.asarray(scores)
    kinds = np.asarray(kinds, dtype=str)
    groups = np.asarray(groups, dtype=str)

    return {
        **binary_metrics(y, scores),
        "learned_ready": binary_metrics(ready_targets, ready_scores),
        "structural_checks": {"total": exact_total, "matched": exact_matches},
        "joint_ready_yaku": binary_metrics(joint_targets, joint_scores),
        "offers": dict(counters),
        "oracle_yaku_only": {"weight": yaku_weight.item(), **oracle},
        "pon_by_tile": {
            k: {**binary_metrics(y[groups == k], scores[groups == k]), "offers": v}
            for k, v in pon_offers.items()
        },
        "mean_call_probability": {
            k: float(np.mean(v)) for k, v in call_probabilities.items()
        },
        "by_kind": {
            k: binary_metrics(y[kinds == k], scores[kinds == k])
            for k in np.unique(kinds)
        },
    }


@torch.inference_mode()
def direct_effects(policy, observations):
    """Remove a single path. Decoder ablation leaves strategy routing intact."""
    variants = {}
    if policy.opponents is not None:
        if policy.opponents.actor is not None:
            variants["opponent"] = deepcopy(policy)
            variants["opponent"].opponents.actor.weight.zero_()
        if policy.actor_decoder is not None:
            variants["opponent_cross"] = deepcopy(policy)
            for layer in variants["opponent_cross"].actor_decoder.decoder.layers:
                if not hasattr(layer, "multihead_attn"):
                    continue
                layer.multihead_attn.out_proj.weight.zero_()
                layer.multihead_attn.out_proj.bias.zero_()
        if policy.opponent_history:
            variants["previous_hands"] = deepcopy(policy)
            variants["previous_hands"].opponents.player.past = None
        if policy.public_players:
            # Remove the self token from gate and decoder only. Keep the
            # interaction between the four public queries intact.
            variants["public_self"] = deepcopy(policy)
            if policy.table_context:
                # Preserve private facts on the seat. Only drop its estimate.
                variants["public_self"].actor_table.prediction.register_forward_hook(
                    lambda module, args, out: torch.cat(
                        (torch.zeros_like(out[:, :1]), out[:, 1:]), 1
                    )
                )
            else:
                variants["public_self"].actor_decoder.register_forward_pre_hook(
                    lambda module, args: (args[0], args[1], args[2][:, 1:])
                )
            # Bypass only the private cross-attention residual block. Per-face
            # count features and the actor's own hand remain available.
            variants["hand_correction"] = deepcopy(policy)
            observer = variants["hand_correction"].opponents
            if observer.correction is not None:
                observer.correction.register_forward_hook(
                    lambda module, args, output: args[0]
                )
            else:
                observer.tiles.private_read.register_forward_hook(
                    lambda module, args, out: (torch.zeros_like(out[0]), out[1])
                )
        if policy.opponents.points is not None:
            variants["advice"] = deepcopy(policy)
            variants["advice"].opponents.advice.weight.zero_()
            variants["points"] = deepcopy(policy)
            variants["points"].opponents.advice.weight[:, 9:].zero_()
        if policy.opponents.calls is not None:
            variants["discard_calls"] = deepcopy(policy)
            variants["discard_calls"].opponents.calls.project.weight.zero_()
    if policy.yaku_features:
        variants["outcomes"] = deepcopy(policy)
        variants["outcomes"].actions.outcomes = None
    if policy.plans:
        split = yaku_distance.IMPROVING - yaku_distance.WIDTH
        end = len(yaku_distance.ROUTE_SCALE)
        for name, columns in (
            ("suit_routes", slice(0, split)),
            ("outcome_width", slice(split, end)),
            ("public_visibility", slice(end, None)),
        ):
            variants[name] = deepcopy(policy)
            variants[name].actions.outcomes.routes.weight[:, columns].zero_()
    if policy.has_forecast:
        for name, columns in (
            ("forecast", slice(None)),
            ("forecast_win", [hf.WIN, hf.GROSS]),
            ("forecast_value", [hf.HAN, hf.DRAWS, hf.POINTS, hf.GROSS]),
            ("forecast_goals", hf.YAKU),
            ("forecast_time", slice(hf.TIME.start, hf.DELAY + 1)),
            ("forecast_wait", hf.WAIT),
            ("forecast_overlap", hf.MATCH),
        ):
            variants[name] = deepcopy(policy)
            variants[name].actor_decoder.forecast.project.weight[:, columns] = 0
        variants["opponent_future"] = deepcopy(policy)
        variants["opponent_future"].player_forecast.project.weight.zero_()
        variants["opponent_future"].actor_decoder.forecast.project.weight[
            :, hf.MATCH
        ].zero_()
        variants["all_forecasts"] = deepcopy(variants["forecast"])
        variants["all_forecasts"].player_forecast.project.weight.zero_()
    shared_paths = set(variants) - {"opponent"}
    if policy.open_hand is not None and policy.open_hand.bias is not None:
        variants["yaku_only"] = deepcopy(policy)
        variants["yaku_only"].open_hand.bias.weight[:, 1].zero_()
        if policy.structured_aux:
            variants["later_only"] = deepcopy(policy)
            variants["later_only"].open_hand.bias.weight[:, 2].zero_()
        full = "all_open" if policy.structured_aux else "ready_and_yaku"
        variants[full] = deepcopy(policy)
        variants[full].open_hand.bias.weight.zero_()
    result = {k: {} for k in variants}
    for start in range(0, len(observations), 64):
        batch = observations[start : start + 64]
        inputs = policy._inputs(batch)
        original = policy(inputs, actor_only=True)[0]
        selected = [
            choose_greedy(o.choices, scores, policy)
            for o, scores in zip(batch, original, strict=True)
        ]
        for key, variant in variants.items():
            scores = variant(inputs, actor_only=True)[0]
            tv = 0.5 * (scores.softmax(-1) - original.softmax(-1)).abs().sum(-1)
            for i, ob in enumerate(batch):
                c = ob.choices
                kind = c[0].kind if c[0].kind == "discard" else c[1].kind
                if (
                    key not in shared_paths
                    and kind != "discard"
                    and (kind not in open_yaku.CALLS or key == "opponent")
                ):
                    continue
                if kind == "discard" and key == "later_only":
                    continue
                if (
                    kind == "discard"
                    and key != "opponent"
                    and key not in shared_paths
                    and all(m[0] == "ankan" for m in ob.seats[ob.seat].melds)
                ):
                    continue
                row = result[key].setdefault(kind, Counter())
                row["decisions"] += 1
                row["changed"] += int(
                    choose_greedy(c, scores[i], policy) != selected[i]
                )
                row["tv_sum"] += tv[i].item()
    return result


def report(folder, checkpoints=(), *, ablate=False):
    cfg = json.loads((folder / "config.json").read_text())
    totals = {"ppo": Counter(), "sl": Counter()}
    examples = [] if checkpoints else None
    observations = []
    for seed in range(cfg["start"], cfg["start"] + cfg["pairs"]):
        for side in (0, 1):
            d = json.loads((folder / f"{seed}-{side}.json").read_bytes())

            def inspect(t, row, side=side, rounds=d["match"]["rounds"]):
                if row["forced"]:
                    return
                counts = totals["ppo" if t.turn % 2 == side else "sl"]
                if ablate and t.turn % 2 == side:
                    observations.append(t.observation)
                if t.choices[0].kind == "pass":
                    hand = rounds[row["deal"]]
                    response(
                        t,
                        row,
                        counts,
                        examples if side == t.turn % 2 else None,
                        won=any(w["seat"] == t.turn for w in hand["wins"]),
                    )
                else:
                    defense(t, row, counts)

            replay = play_match(
                Table((), seed, 169),
                seed,
                side,
                d["moves"],
                None,
                None,
                inspect_move=inspect,
                candidate="ppo",
            )
            if json.loads(json.dumps(replay, default=int)) != d["match"]:
                raise ValueError("replay mismatch")
    for p in checkpoints:
        policy = load(p)
        stats = call_probe(policy, examples)
        if ablate:
            stats["direct_effects"] = direct_effects(policy, observations)
        totals.setdefault("checkpoints", {})[str(p)] = stats
    if ablate and not checkpoints:
        totals["direct_effects"] = direct_effects(
            load(Path(cfg["checkpoint"])), observations
        )
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--ablate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            report(args.folder, args.checkpoint, ablate=args.ablate),
            indent=2,
            sort_keys=True,
        )
    )
