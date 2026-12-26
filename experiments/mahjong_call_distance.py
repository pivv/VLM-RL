"""Compare passing and a single legal chi/pon using public information only."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_pairs import play_match
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import open_yaku
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.policy import encode


def exchange_distance(obs, choice):
    """0/1/2+ exchanges to a live ordinary yaku wait, with no further calls.

    Exhaust all legal immediate discards and one subsequent draw and discard.
    A public unseen tile is possible, not guaranteed to be in the live wall.
    A tsumo suffices, including menzen tsumo. No situational last-tile yaku.
    """
    melds = [(kind, tiles) for kind, _, _, tiles in obs.seats[obs.seat].melds]
    if choice.kind == "pass":
        hands = [list(obs.hand)]
    else:
        melds.append((choice.kind, choice.tiles))
        hands = list(open_yaku.after_call(obs, choice))
    board = yd._preview(obs, melds, False)
    board.remain_tile_num = 1
    seen = (
        set(obs.hand) | set(obs.indicators) | {t for m in obs.history for t in m.tiles}
    )
    if open_yaku._judge(board, obs.seat, hands, seen)[1] == 1:
        return 0
    # Equivalent copies never change ordinary yaku eligibility.
    unseen = {tile // 4: tile for tile in range(136) if tile not in seen}
    remaining = {}
    for hand in hands:
        for i in range(len(hand)):
            kept = hand[:i] + hand[i + 1 :]
            remaining[tuple(sorted(t // 4 for t in kept))] = kept
    for draw in unseen.values():
        variants = [hand + [draw] for hand in remaining.values()]
        if open_yaku._judge(board, obs.seat, variants, seen | {draw})[1] == 1:
            return 1
    return 2


def tracked_distance(rows):
    """Minimum structural distance over explicitly encoded routes and current wins."""
    if (rows[:, yd.POINTS] > 0).any():
        return 0
    possible = rows[:, yd.POSSIBLE : yd.SHAPE] > 0
    base = rows[:, yd.DIST : yd.POSSIBLE][possible]
    suit, han = rows[:, yd.WIDTH : yd.IMPROVING].reshape(-1, 2).T
    distances = np.concatenate((base, suit[han > 0]))
    return int(distances.min(initial=yd.INF))


def collect(files):
    cases = []

    def inspect(t, row):
        if (
            row["forced"]
            or t.choices[0].kind != "pass"
            or t.choices[1].kind not in ("chi", "pon")
        ):
            return
        obs = t.observation
        if not t.board.check_player_is_menzen(obs.seat):
            return
        enc = encode(obs)
        ids = np.flatnonzero(enc.choices[1:, 0]) + 1
        if len(ids) != 1:
            return
        j = int(ids[0])
        # Restrict to calls that can make structural tenpai, with unseen waits.
        label = int(open_yaku.targets(t.board, obs, enc)[j, 1])
        if label >= 0:
            cases.append((obs, j, label))

    for path in files:
        row = json.loads(path.read_text())
        seed = row["match"]["seed"]
        play_match(
            Table((), seed, 169),
            seed,
            0,
            row["moves"],
            None,
            None,
            inspect_move=inspect,
        )
    return cases


def ablate_yaku(model, inputs):
    """Remove explicit yaku routes and/or the predicted yaku logit adjustment.

    Preserve score, han, waits and other evidence. This measures dependence
    on two specific paths, not the total information available about yaku.
    """

    def no_bias(module, args):
        x = args[0].clone()
        x[..., 1:] = 0
        return (x,)

    def no_routes(module, args):
        query, rows, *rest = args
        x = rows.clone()
        x[..., yd.DIST : yd.SHAPE] = 0
        x[..., yd.YAKUHAI] = 0
        x[..., yd.TYPES : yd.IMPROVING] = 0
        return query, x, *rest

    out = {}
    for name in ("bias", "routes", "both"):
        hooks = []
        try:
            if name != "routes" and model.open_hand.bias is not None:
                hooks.append(model.open_hand.bias.register_forward_pre_hook(no_bias))
            if name != "bias":
                hooks.append(
                    model.actions.outcomes.register_forward_pre_hook(no_routes)
                )
            out[name] = model.action_logits(inputs).softmax(-1)
        finally:
            for hook in hooks:
                hook.remove()
    return out


@torch.inference_mode()
def measure(cases, checkpoints, *, ablate=False):
    report = {}
    facts = []
    for path in checkpoints:
        model = load(path)
        groups = defaultdict(list)
        for offset in range(0, len(cases), 32):
            batch = cases[offset : offset + 32]
            inputs = [model.encode(o) for o, _, _ in batch]
            logits, _, pred = model(
                model._inputs(inputs), actor_only=True, call_predictions=True
            )
            masked = ablate_yaku(model, inputs) if ablate else {}
            for i, (o, j, label) in enumerate(batch):
                if not report:
                    rows = inputs[i].outcomes
                    call = rows[rows[:, yd.PARENT] == j + 1]
                    passed = rows[rows[:, yd.PARENT] == 1]
                    assert call[:, yd.SHANTEN].min() == 0
                    after = exchange_distance(o, o.choices[j])
                    assert int(after == 0) == label
                    facts.append(
                        {
                            "kind": o.choices[j].kind,
                            "pass_shanten": int(passed[:, yd.SHANTEN].min()),
                            "pass_distance": exchange_distance(o, o.choices[0]),
                            "call_distance": after,
                            "encoded_call_distance": tracked_distance(call),
                            "quoted_yaku": int((call[:, yd.POINTS] > 0).any()),
                        }
                    )
                f = facts[offset + i]
                result = [
                    float(logits[i].softmax(-1)[j]),
                    float(pred[i, j, 1].sigmoid()),
                    float(logits[i].argmax() == j),
                ]
                groups[f"{f['kind']}.{label}"].append(result)
                for name, prob in masked.items():
                    groups[f"without_{name}.{label}"].append(
                        [float(prob[i, j]), float(prob[i].argmax() == j)]
                    )
                groups[f"exchange.{f['pass_distance']}.{f['call_distance']}"].append(
                    result
                )
        report[str(path)] = {
            k: {"count": len(v), "call_prob": p, "yaku_prob": y, "take_rate": t}
            for k, v in groups.items()
            if not k.startswith("without_")
            for p, y, t in [np.mean(v, axis=0)]
        }
        report[str(path)].update(
            {
                k: {"count": len(v), "call_prob": p, "take_rate": t}
                for k, v in groups.items()
                if k.startswith("without_")
                for p, t in [np.mean(v, axis=0)]
            }
        )
    return {"results": report, "cases": facts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--replays", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ablate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = collect(args.replays)
    print(len(rows), flush=True)
    args.out.write_text(
        json.dumps(
            measure(rows, args.checkpoints, ablate=args.ablate),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
