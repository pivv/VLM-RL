"""Offline WU decision evidence. Recreate an opening and optional action prefix."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from experiments import mahjong_counterfactual as cf
from experiments import mahjong_grp
from experiments.mahjong_mixed import load
from experiments.mahjong_parallel import infer
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import opponents as opp
from vlm_rl.envs.mahjong import ron_prices
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.policy import FACE, PLAIN_FACE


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
                wu_table.Lane.from_table(table)._snap, device=hidden.device
            )[None]
            hidden = oracle_forecast.packet(rows, hidden)
        inputs = (*inputs, hidden)
    # A VRPO value is defined on the full table. No oracle in public reports.
    use_q = oracle or model.central is None
    logits, value, pred, waits, *q = model(
        inputs,
        predictions=True,
        wait_predictions=True,
        actor_only=not use_q,
        action_values=use_q,
        vector_q=oracle,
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
        "oracle": oracle,
        "choices": [],
    }
    if use_q:
        report["value"] = float(value[0])
    distribution = None
    if waits.ron_prices is not None:
        report["ron_anchors"] = ron_prices.ANCHORS
        distribution = ron_prices.held(waits.ron_prices, waits.ron_codes)[0].softmax(-1)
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
                safe = bool(encoded.safety[slot, j])
                ready = float(row[0].sigmoid())
                risk = 0.0 if safe else ready * float(row[35 + slot].sigmoid())
                amount = 8000 * float(
                    torch.nn.functional.softplus(row[opp.SCORE_START + slot])
                )
                estimate = {
                    "seat": (view.seat + j + 1) % 4,
                    "safe_now": safe,
                    "p_tenpai": ready,
                    "p_ron_legal": risk,
                    "conditional_points": round(amount),
                    "risk_times_points": round(risk * amount),
                }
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
