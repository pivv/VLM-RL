"""Offline WU decision evidence. Recreate an opening and optional action prefix."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from experiments import mahjong_arena_discards as discards
from experiments import mahjong_counterfactual as cf
from experiments import mahjong_grp
from experiments.mahjong_mixed import load
from experiments.mahjong_parallel import infer
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import discard_calls, event_forecast, hand_forecast, ron_prices
from vlm_rl.envs.mahjong import opponents as opp
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.open_yaku import CALLS
from vlm_rl.envs.mahjong.policy import FACE, PLAIN_FACE
from vlm_rl.envs.mahjong.safety import durable_reads


def tile(code):
    rank = (code - 1) % 34
    if rank >= 27:
        return "동남서북백발중"[rank - 27]
    return ("0" if code > 34 else str(rank % 9 + 1)) + "mps"[rank // 9]


def facts(encoded, action):
    rows = encoded.outcomes
    rows = rows[(rows[:, yd.PARENT] == action + 1) & (rows[:, yd.KNOWN] != 0)]
    if not len(rows):
        return {}
    row = rows[0]
    return {
        "shanten": int(row[yd.SHANTEN]),
        "yaku_distance": {
            name: int(row[yd.DIST + i])
            for i, name in enumerate(yd.YAKU)
            if row[yd.POSSIBLE + i]
        },
        "live_win_points": sorted(
            {
                int(r[yd.POINTS]) * 100
                for r in rows
                if r[yd.POINTS] > 0 and r[yd.UNSEEN] > 0
            }
        ),
    }


def event_report(model, seat, inputs, pred, public, players):
    """Clean estimates in absolute seat order, including our public view."""
    report = {}
    events = inputs[1][:, PAD_HAND:].long()
    if players is not None and players.meld is not None:
        estimates = players.meld.inputs()
        # One shared categorical distribution given a win. Keep the mass of
        # each family intact rather than normalizing rare patterns to 100%.
        patterns = players.meld.pattern[0].float().softmax(-1).tolist()
        # The public outcome head predicts wins for the three rivals only.
        # Do not substitute our private estimate into the public self view.
        wins = [None, *players.conditional()[0, :, 0].tolist()]
        ids = event_forecast.groups(events)[0]
        names = tuple(hand_forecast.SINGLE_GOALS[i] for i in event_forecast.MELD_GOALS)
        report["public_yaku_given_win"] = []
        flush = players.meld.flush_probs() if players.meld.flush is not None else None
        concealed = (
            players.meld.concealed_probs()
            if players.meld.concealed is not None
            else None
        )
        outside = (
            players.meld.outside_probs() if players.meld.outside is not None else None
        )
        han = (
            players.scores.han[0].float().softmax(-1)
            if players.scores is not None
            else None
        )
        for who in range(4):
            offset = (who - seat) % 4
            pattern = patterns[offset]
            groups = []
            for i, values in enumerate(estimates.members[0, offset]):
                tiles = events[0, ids == 1 + 4 * offset + i, 1].tolist()
                if tiles:
                    related = dict(
                        zip(
                            names + event_forecast.FAMILIES,
                            values.tolist(),
                            strict=True,
                        )
                    )
                    group = {"tiles": [tile(k) for k in tiles], "related": related}
                    if offset:
                        group["p_win_and_related"] = {
                            name: wins[offset] * p for name, p in related.items()
                        }
                    groups.append(group)
            report["public_yaku_given_win"].append(
                {
                    "seat": who,
                    "p_win": wins[offset],
                    "pattern_details": {
                        "none": pattern[0],
                        "sanshoku_doujun": {
                            f"{r}{r + 1}{r + 2}": pattern[r] for r in range(1, 8)
                        },
                        "sanshoku_doukou": {
                            str(r): pattern[7 + r] for r in range(1, 10)
                        },
                        "ittsu": dict(zip("mps", pattern[17:], strict=True)),
                    },
                    "families": dict(
                        zip(
                            event_forecast.FAMILIES,
                            estimates.seats[0, offset].tolist(),
                            strict=True,
                        )
                    ),
                    "sets": groups,
                }
            )
            families = report["public_yaku_given_win"][-1]["families"]
            if concealed is not None:
                families.update(
                    zip(
                        event_forecast.CONCEALED,
                        concealed[0, offset].tolist(),
                        strict=True,
                    )
                )
            if outside is not None:
                families.update(
                    zip(
                        ("outside", *event_forecast.OUTSIDE),
                        outside[0, offset].tolist(),
                        strict=True,
                    )
                )
            if offset and han is not None:
                families["yakuman_including_counted"] = han[offset - 1, -1].item()
            for key in ("sangen", "suushi"):
                big = families["dai" + key]
                total = families["shou" + key] + big
                families[key] = total
                families["big_given_" + key] = big / total if total else None
            if flush is not None:
                either, pure, suits = (row[0, offset] for row in flush)
                report["public_yaku_given_win"][-1]["flush"] = {
                    "p_flush": either.item(),
                    "p_chinitsu_given_flush": pure.item() if either.item() else None,
                    "suit_given_flush": dict(zip("mps", suits.tolist(), strict=True))
                    if either.item()
                    else None,
                }
    if public is not None:
        reader = model.opponents.tiles
        ids = inputs[1][:, :PAD_HAND, 1].long()
        safe = durable_reads(
            events,
            ids,
            ids,
            reader.indices,
            reader.discard,
            reader.riichi,
            current=True,
        )[-1]
        keys = event_forecast.neighbors(events, reader)[0].tolist()
        risks = event_forecast.river_fields(events, reader, public, pred, safe)[
            0
        ].tolist()
        report["river_neighbors"] = [
            {
                "seat": (seat + event[5]) % 4,
                "discard": tile(event[1]),
                "nearby": [
                    {
                        "tile": tile(key % 34 + 1),
                        "safe_now": bool(row[4 + j]),
                        "wait_risk": row[8 + j],
                    }
                    for j, key in enumerate(faces)
                    if row[j]
                ],
            }
            for event, faces, row in zip(events[0].tolist(), keys, risks, strict=True)
            if any(row[:4])
        ]
    return report


@torch.inference_mode()
def explain(model, table, *, oracle=False, repeats=0, top=3, seed=0):
    if not model.decision_tokens:
        raise ValueError("Expected a WU policy")
    view = table.observation
    codes = PLAIN_FACE if view.game_type & 2 else FACE
    encoded = model.encode(view)
    inputs = model._inputs([encoded])
    if oracle:
        if model.central is None:
            raise ValueError("Oracle review requires VRPO weights")
        hidden = torch.zeros((1, 3, 14), device=inputs[0].device, dtype=torch.uint8)
        for j in range(3):
            hand = table.board.players[(view.seat + j + 1) % 4].hand
            hidden[0, j, : len(hand)] = hidden.new_tensor([codes[i] for i in hand])
        if model.oracle_forecast:
            from vlm_rl.envs.mahjong import oracle_forecast, wu_table

            rows = torch.as_tensor(
                wu_table.oracle_snapshot(table), device=hidden.device
            )[None]
            hidden = oracle_forecast.packet(rows, hidden)
        inputs = (*inputs, hidden)
    # A VRPO value is defined on the full table. No oracle in public reports.
    use_q = oracle or model.central is None
    river = model.opponents.river_risk is not None
    sets = model.opponents.meld_yaku is not None
    logits, value, pred, *q = model(
        inputs,
        predictions=True,
        public_predictions=river,
        forecast_predictions=sets,
        wait_predictions=True,
        actor_only=not use_q,
        action_values=use_q,
        vector_q=oracle,
    )
    public = q.pop(0) if river else None
    waits = q.pop(0)
    players = q.pop(0).players if sets else None
    calls = discard_calls.probabilities(pred[..., -discard_calls.SIZE :])[0].unflatten(
        -1, (3, 3)
    )
    later = (
        event_forecast.later_call_fields(
            inputs[1][:, :PAD_HAND, 1].long(), pred, waits.later_calls
        )[0]
        if waits.later_calls is not None
        else None
    )
    probability = logits[0].softmax(-1)
    ranked = [
        i
        for i in probability.argsort(descending=True).tolist()
        if logits[0, i].isfinite()
    ]
    report = {
        "seat": view.seat,
        "round_index": view.round_index,
        "hand": [tile(codes[t]) for t in view.hand],
        "mode": model.critic_mode,
        "actor_later_calls": model.actor_later_calls,
        "reader_passage": model.opponents.tiles.passage is not None,
        "reader_all_rivers": model.opponents.tiles.all_rivers,
        "oracle": oracle,
        "choices": [],
    }
    if use_q:
        report["value"] = float(value[0])
    if sets or river:
        report.update(event_report(model, view.seat, inputs, pred, public, players))
    distribution = None
    if waits.ron_prices is not None:
        report["ron_anchors"] = ron_prices.ANCHORS
        distribution = ron_prices.held(waits.ron_prices, waits.ron_codes)[0].softmax(-1)
    passage_history = [
        discards.previous_passes(view, (view.seat + j + 1) % 4) for j in range(3)
    ]
    for i in ranked[:top]:
        choice = view.choices[i]
        item = {
            "index": i,
            "kind": choice.kind,
            "tiles": [tile(codes[t]) for t in choice.tiles],
            "probability": float(probability[i]),
            "facts": facts(encoded, i),
        }
        if use_q:
            item["q_relative" if oracle else "q"] = q[0][0, i].tolist()
        if choice.kind in ("discard", "riichi"):
            slot = view.hand.index(choice.tiles[0])
            shape = encoded.shape[slot]
            item["facts"].update(
                effective_kinds=round(float(shape[3]) * 10),
                effective_copies=round(float(shape[4]) * 32),
            )
            item["opponents"] = []
            for j in range(3):
                row = pred[0, j]
                reason = discards.REASONS.get(encoded.safety[slot, j])
                safe = reason is not None
                ready = float(row[0].sigmoid())
                risk = 0.0 if safe else ready * float(row[35 + slot].sigmoid())
                amount = 8000 * float(
                    torch.nn.functional.softplus(row[opp.SCORE_START + slot])
                )
                estimate = {
                    "seat": (view.seat + j + 1) % 4,
                    "safe_now": safe,
                    "safety_reason": reason,
                    "prior_passage": None
                    if safe
                    else passage_history[j].get(choice.tiles[0] // 4),
                    "p_tenpai": ready,
                    "p_call": float(calls[slot, j].sum()),
                    "p_call_by_kind": dict(
                        zip(CALLS, calls[slot, j].tolist(), strict=True)
                    ),
                    "p_ron_legal": risk,
                    "conditional_points": round(amount),
                    "risk_times_points": round(risk * amount),
                }
                if later is not None:
                    estimate["p_call_if_discarded_later"] = float(later[slot, 3 + j])
                if players is not None and players.tsumo_logits is not None:
                    tsumo, passed, drop = players.tsumo_logits[0, j].sigmoid().tolist()
                    estimate.update(
                        p_tsumo=tsumo,
                        p_overtaken_given_tsumo=passed,
                        p_rank_drop_given_tsumo=drop,
                    )
                    passed, drop = (
                        row[opp.RISK_COLUMNS]
                        .reshape(PAD_HAND, 2)[slot]
                        .sigmoid()
                        .tolist()
                    )
                    if risk > 0:
                        estimate.update(
                            p_overtaken_given_ron=passed, p_rank_drop_given_ron=drop
                        )
                if distribution is not None:
                    estimate["conditional_probabilities"] = distribution[
                        j, slot
                    ].tolist()
                item["opponents"].append(estimate)
        report["choices"].append(item)
    if repeats and len(report["choices"]) > 1:
        root = cf.Root(seed, 1, "offline", tuple(ranked[:top]), table, 17)
        labels = {}
        counts = Counter()
        cf.evaluate(
            [root],
            repeats,
            lambda *_: model,
            infer,
            labels,
            counts,
            paired_walls=True,
            grp=mahjong_grp.PROGRESS,
            rank_only=True,
            rank_utility=model.rank_utility,
        )
        report["paired_trials"] = {
            "relative_to": ranked[0],
            "steps": counts["branch_steps"],
            "utility": "progress GRP or terminal rank",
            "fixed_opponent_hands": True,
            "differences": [
                {"index": c.alternative, "mean": c.gap, "trials": c.trial_gaps}
                for c in labels["branch", 1].contrasts()
            ],
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--seed", type=int, default=1222)
    parser.add_argument("--moves", nargs="*", type=int, default=[])
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--trials", type=int, default=0)
    parser.add_argument("--oracle", action="store_true")
    opts = parser.parse_args()
    if opts.top < 1 or opts.trials < 0:
        parser.error("use positive --top and nonnegative --trials")
    table = Table((), opts.seed, 169)
    for index in opts.moves:
        table.play(index)
        if table.phase != "play":
            if table.result["points"] is not None:
                parser.error("match already finished")
            table.deal()
    result = explain(
        load(opts.model),
        table,
        oracle=opts.oracle,
        repeats=opts.trials,
        top=opts.top,
        seed=opts.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
