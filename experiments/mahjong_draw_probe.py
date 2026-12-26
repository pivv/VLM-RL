"""Compare frozen hand forecasts and computed draw / call opportunities at one shanten."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_opponent_probe import auc, logistic
from experiments.mahjong_pairs import play_match
from experiments.mahjong_turn_probe import Recorded
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import turn_forecast as tf
from vlm_rl.envs.mahjong.action_tokens import hit_within
from vlm_rl.envs.mahjong.constants import PAD_HAND
from vlm_rl.envs.mahjong.draw_belief import DrawBelief, call_masks
from vlm_rl.envs.mahjong.shape import distance


def call_faces(hand, useful):
    """Can a legal pon or chi followed by a discard leave a ready shape?
    Relative seats 1/2/3 are shimocha, toimen, kamicha. No yaku guarantee.
    """
    pon, chi = call_masks(hand, useful)
    return np.array(
        [[(v >> i) & 1 for i in range(34)] for v in (pon, pon, pon | chi)], bool
    )


@torch.inference_mode()
def collect(model, files):
    rows = []
    chunks = []
    latent = []

    def capture(module, inputs, output):
        latent.append(output[1])

    def flush():
        if not rows:
            return
        enc, idx, hand, useful, labels, seeds, can_call = zip(*rows, strict=True)
        x = model._inputs(enc)
        _, _, counts, p = model(
            x, actor_only=True, count_predictions=True, forecast_predictions=True
        )
        index = (range(len(rows)), list(idx))
        if not p.active[index].all():
            raise ValueError("inactive discard")
        t = perf_counter()
        calls = np.stack(
            [
                call_faces(a, b) if can else np.zeros((3, 34), bool)
                for a, b, can in zip(hand, useful, can_call, strict=True)
            ]
        )
        seconds = perf_counter() - t
        state, events = x[:2]
        left = (4 - 4 * state[:, 54:88]).round().long()
        melds = model.opponents.tiles.meld_counts(events[:, PAD_HAND:])[:, 1:]
        chunks.append(
            {
                "left": left.numpy(),
                "melds": melds.numpy(),
                "counts": counts[:, 1:].numpy(),
                "draws": np.array(
                    [[(v >> i) & 1 for i in range(34)] for v in useful], bool
                ),
                "calls": calls,
                "discards": p.players.discards[..., :34].numpy(),
                "baseline": p.features[index].numpy(),
                "embedding": latent.pop()[index].numpy(),
                "labels": np.array(labels),
                "seeds": np.array(seeds),
                "call_seconds": np.array([seconds]),
            }
        )
        rows.clear()

    hook = model.hand_observer.register_forward_hook(capture)
    try:
        for path in files:
            game = json.loads(path.read_bytes())
            match = game["match"]
            side, seed = match["ppo"][0], match["seed"]
            table = Recorded((), seed, 169)
            pending = []

            def inspect(t, move, side=side, pending=pending):
                if (
                    t.turn % 2 != side
                    or move["forced"]
                    or t.choices[0].kind != "discard"
                ):
                    return
                view = t.observation
                hand = [0] * 34
                for tile in view.hand:
                    hand[tile // 4] += 1
                hand[move["action"][1] // 4] -= 1
                s, useful = distance(hand)
                if s != 1:
                    return
                key = len(pending)
                t.timeline.record(key, t.turn, True)
                pending.append(
                    (
                        t.timeline,
                        key,
                        t.turn,
                        model.encode(view),
                        move["index"],
                        hand,
                        useful,
                        view.remaining > 1,
                    )
                )

            result = play_match(
                table,
                seed,
                side,
                game["moves"],
                None,
                None,
                inspect_move=inspect,
                candidate="ppo",
            )
            if json.loads(json.dumps(result, default=int)) != match:
                raise ValueError(f"mismatch in {path}")
            for timeline, key, seat, obs, idx, hand, useful, can in pending:
                y = timeline.future(key, seat)
                if y[0] != tf.ENDED:
                    rows.append((obs, idx, hand, useful, y, seed, can))
                    if len(rows) == 64:
                        flush()
        flush()
    finally:
        hook.remove()
    return {k: np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}


def cross_fit(features, y, folds):
    # Keep all turns, seats and both games with the same wall seed together.
    result = np.empty(len(y))
    for k in range(5):
        train = folds != k
        result[~train] = logistic(features, y, train)
    return result


def compare(data, prior):
    left, melds, c, draws = [
        torch.as_tensor(data[k]) for k in ("left", "melds", "counts", "draws")
    ]
    belief = DrawBelief()
    t = perf_counter()
    with torch.no_grad():
        weights = torch.cat(
            [
                belief.weights(l, m, z, prior)
                for l, m, z in zip(
                    left.split(64), melds.split(64), c.split(64), strict=True
                )
            ]
        )
        adjusted = belief.hit(weights, draws[:, None]).squeeze(1).numpy()
    ms = (perf_counter() - t) * 1000 / len(left)
    uniform = hit_within((draws * left).sum(-1), left.sum(-1)).numpy()
    # A repeated static chance of a callable discard, not a closed-loop rollout.
    # Freeze both the initial hand and discard distributions after each miss.
    allowed = data["calls"]
    throw = data["discards"]
    unseen = (left / left.sum(-1, keepdim=True)).numpy()

    def offer(mass):
        return 1 - np.prod(1 - (allowed * mass).sum(-1), axis=-1)

    frequency = offer(unseen[:, None])
    opponent = offer(throw)
    result = {
        "paired_seeds": len(np.unique(data["seeds"])),
        "decisions": len(left),
        "calls_ms": float(1000 * data["call_seconds"].sum() / len(left)),
        "belief_ms": ms,
        "mean_abs_draw_change": np.abs(uniform - adjusted).mean(0).tolist(),
        "horizons": [],
    }
    f = data["baseline"]
    for h in range(tf.HORIZON):
        observed = data["labels"][:, h] != tf.ENDED
        y = data["labels"][observed, h]
        groups = data["seeds"][observed]
        folds = np.unique(groups, return_inverse=True)[1] % 5
        calculated = np.column_stack(
            (uniform[:, h], adjusted[:, h], frequency, opponent)
        )
        latent = data["embedding"]
        scores = {
            "uniform": uniform[:, h],
            "conditioned": adjusted[:, h],
            "uniform_calls": 1 - (1 - uniform[:, h]) * (1 - frequency) ** (h + 1),
            "predicted_calls": 1 - (1 - adjusted[:, h]) * (1 - opponent) ** (h + 1),
            "wh_first_ready_4_draws": f[:, hf.TIME.start + 1],
            "wh_ever_ready": 1 - f[:, hf.TIME.stop - 1],
        }
        scores = {name: v[observed] for name, v in scores.items()}
        for name, v in (
            ("fit_calculation", calculated),
            ("fit_observer", latent),
            ("fit_both", np.column_stack((latent, calculated))),
        ):
            scores[name] = cross_fit(v[observed], y, folds)
        summary = {
            k: {
                "auc": auc(y, q),
                "brier": float(np.mean((y - q) ** 2)),
                "mean": float(q.mean()),
            }
            for k, q in scores.items()
        }
        rng = np.random.default_rng(334)
        blocks = [np.flatnonzero(groups == seed) for seed in np.unique(groups)]
        diff = []
        for _ in range(1000):
            sample = np.concatenate(
                [blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]
            )
            if not 0 < y[sample].sum() < len(sample):
                continue
            diff.append(
                [
                    auc(y[sample], scores[a][sample])
                    - auc(y[sample], scores[b][sample])
                    for a, b in (
                        ("predicted_calls", "fit_observer"),
                        ("predicted_calls", "uniform"),
                        ("predicted_calls", "uniform_calls"),
                        ("fit_both", "fit_observer"),
                    )
                ]
            )
        result["horizons"].append(
            {
                "h": h + 1,
                "n": len(y),
                "ready": int(y.sum()),
                "scores": summary,
                "paired_seed_intervals": dict(
                    zip(
                        (
                            "predicted_calls_minus_fit_observer",
                            "predicted_calls_minus_uniform",
                            "predicted_calls_minus_uniform_calls",
                            "both_minus_fit_observer",
                        ),
                        np.quantile(diff, [0.025, 0.975], axis=0).T.tolist(),
                        strict=True,
                    )
                ),
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    files = sorted(args.folder.glob("*-[01].json"))
    p = load(args.checkpoint)
    data = collect(p, files)
    if args.cache:
        np.savez(args.cache, **data)
    print(json.dumps(compare(data, p.opponents.tiles.prior), indent=2))
