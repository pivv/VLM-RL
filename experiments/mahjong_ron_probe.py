"""Offline ron scoring diagnostics on paired Tenhou replays. No training inputs."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import softplus

from experiments.mahjong_mixed import load
from experiments.mahjong_pairs import play_match
from experiments.mahjong_vs_sl import choose_greedy
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.opponents import POINT_UNIT, SCORE_START, discard_targets
from vlm_rl.envs.mahjong.policy import FACE


def payments(board, seat, other, tile, label):
    """One legal ron. Vary only fu or remove the scored ippatsu, keeping honba."""
    _, basic, fu, style, kinds, values = board.compute_agari_availables(
        other, seat, tile, "ron"
    )[0]
    han = board.compute_value(style, values)

    def priced(value, units):
        base, _ = board.compute_basic_score(value, units)
        return int(-100 * board.compute_score(other, seat, base, True)[seat])

    full = priced(han, fu)
    if full != label * 100 or basic != board.compute_basic_score(han, fu)[0]:
        raise ValueError("score mismatch")
    # Remove before capping counted yakuman. Natural yakuman have no ippatsu.
    without = board.compute_value(
        style, [v for k, v in zip(kinds, values, strict=True) if k != 2]
    )
    simple = 40 if board.check_player_is_menzen(other) else 30
    return [
        han,
        fu,
        full,
        priced(han, 30),
        priced(han, 40),
        priced(han, simple),
        priced(without, fu),
    ]


def collect(folder, pairs):
    cfg = json.loads((folder / "config.json").read_text())
    if not (
        1 <= pairs <= cfg["pairs"]
        and cfg["rules"] == "tenhou"
        and cfg["game_type"] == 169
    ):
        raise ValueError("expected available pairs of Tenhou red four-player hanchan")
    cases = []
    stats = Counter(matches=0, rounds=0, added_kan_offers=0, robbable_added_kan=0)

    def inspect(t, row):
        if row["forced"]:
            return
        b = t.board
        for choice in t.choices:
            if choice.kind == "chakan":
                stats["added_kan_offers"] += 1
                stats["robbable_added_kan"] += int(
                    any(
                        j != t.turn
                        and not p.is_furiten
                        and not p.is_temp_furiten
                        and b.compute_agari_availables(
                            j, t.turn, choice.tiles[-1], "chakan"
                        )
                        for j, p in enumerate(b.players)
                    )
                )
        if t.choices[0].kind != "discard":
            return
        obs = t.observation
        labels = discard_targets(b, obs, points=True)
        offers = []
        for j, targets in enumerate(labels):
            other = (obs.seat + j + 1) % 4
            for pos, label in enumerate(targets[SCORE_START:]):
                if label >= 0:
                    scores = payments(b, obs.seat, other, obs.hand[pos], int(label))
                    offers.append((j, pos, obs.seats[other], scores))
        if offers:
            cases.append((obs, offers))

    for seed in range(cfg["start"], cfg["start"] + pairs):
        for side in (0, 1):
            record = json.loads((folder / f"{seed}-{side}.json").read_bytes())
            replay = play_match(
                Table((), seed, 169),
                seed,
                side,
                record["moves"],
                None,
                None,
                inspect_move=inspect,
                candidate="ppo",
            )
            if json.loads(json.dumps(replay, default=int)) != record["match"]:
                raise ValueError("replay mismatch")
            stats["matches"] += 1
            stats["rounds"] += len(replay["rounds"])
    return cases, stats


@torch.inference_mode()
def measure(cases, model):
    if not model.riichi_context or model.opponents.points is None:
        raise ValueError("use a public_players_riichi checkpoint with point prediction")
    # Isolate the path to hand tokens. Opponent memory and direct logit bias stay on.
    no_cost = deepcopy(model)
    no_cost.opponents.advice.weight[:, 9:].zero_()
    no_advice = deepcopy(model)
    no_advice.opponents.advice.weight.zero_()
    rows = []
    choices = []
    for start in range(0, len(cases), 64):
        batch = cases[start : start + 64]
        encoded = [model.encode(obs) for obs, _ in batch]
        off = []
        for item in encoded:
            x = item.riichi.copy()
            x[1:, 1] = 0
            off.append(replace(item, riichi=x))
        inputs = model._inputs(encoded)
        scores, _, pred = model(inputs, actor_only=True, predictions=True)
        alt, _, hidden = model(model._inputs(off), actor_only=True, predictions=True)
        variants = [
            scores,
            alt,
            no_cost(inputs, actor_only=True)[0],
            no_advice(inputs, actor_only=True)[0],
        ]
        for i, (obs, offers) in enumerate(batch):
            danger, one = set(), set()
            for j, pos, player, prices in offers:
                if player.reached:
                    danger.add(FACE[obs.hand[pos]])
                    if player.ippatsu:
                        one.add(FACE[obs.hand[pos]])
                amounts = [
                    float(softplus(p[i, j, SCORE_START + pos])) * POINT_UNIT * 100
                    for p in (pred, hidden)
                ]
                rows.append([*prices, player.ippatsu and player.reached, *amounts])
            if danger and {FACE[c.tiles[0]] for c in obs.choices} - danger:
                selected = [
                    FACE[obs.choices[choose_greedy(obs.choices, s[i], model)].tiles[0]]
                    for s in variants
                ]
                choices.append(
                    [(f, f in danger, f in one, bool(one)) for f in selected]
                )

    if not rows:
        return {"labels": 0}
    han, fu, actual, low, high, simple, without, active, predicted, masked = np.array(
        rows
    ).T
    out = {
        "labels": len(rows),
        "fu_counts": dict(sorted(Counter(map(int, fu)).items())),
        "han_counts": dict(sorted(Counter(map(int, han)).items())),
        "mae": {
            k: float(np.abs(x - actual).mean())
            for k, x in zip(
                (
                    "oracle_han_30fu",
                    "oracle_han_40fu",
                    "oracle_han_closed40_open30",
                    "network",
                ),
                (low, high, simple, predicted),
                strict=True,
            )
        },
    }
    m = active.astype(bool)
    if m.any():
        out["ippatsu"] = {
            "labels": int(m.sum()),
            "mean_with": float(actual[m].mean()),
            "mean_without": float(without[m].mean()),
            "unchanged": int((actual[m] == without[m]).sum()),
            "network": float(predicted[m].mean()),
            "network_flag_off": float(masked[m].mean()),
            "mean_abs_response": float(np.abs(predicted[m] - masked[m]).mean()),
        }
    if choices:
        arr = np.array(choices)
        out["order"] = [
            "full",
            "ippatsu_flag_off",
            "hand_points_off",
            "hand_advice_off",
        ]
        for name, subset, col in [
            ("riichi", arr, 1),
            ("ippatsu_choices", arr[arr[:, 0, 3] > 0], 2),
        ]:
            out[name] = {
                "n": len(subset),
                "dangerous": subset[:, :, col].sum(0).tolist(),
                "face_changed": (subset[:, :, 0] != subset[:, :1, 0]).sum(0).tolist(),
                "risk_changed": (subset[:, :, col] != subset[:, :1, col])
                .sum(0)
                .tolist(),
            }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--pairs", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases, stats = collect(args.folder, args.pairs)
    print(
        json.dumps(
            dict(
                source=str(args.folder),
                checkpoint=str(args.checkpoint),
                **stats,
                **measure(cases, load(args.checkpoint)),
            ),
            indent=2,
        )
    )
