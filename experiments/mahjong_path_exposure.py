"""Held-out WP diagnostic. Estimate routes to tenpai without reading the wall.

A route always draws an effective tile, conditional on drawing one. Only prices
and exposure along a short path are estimated, never the probability of reaching
the path. Replaying the arena supplies public views and held-out outcomes.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch

from experiments.mahjong_observer_fit import model, samples
from experiments.mahjong_opponent_probe import auc
from experiments.mahjong_pairs import play_match
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong import safety
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.policy import FACE, PLAIN_FACE
from vlm_rl.envs.mahjong.shape import _available, distance


def decisions(folder, seed, side, stride):
    game = json.loads((folder / f"{seed}-{side}.json").read_bytes())
    rng = Random(177 * seed + side)
    rows = []
    moves = game["moves"]
    index = 0

    def capture(t, move):
        nonlocal index
        j = index
        index += 1
        if (
            move["action"][0] in ("discard", "riichi")
            and not move["forced"]
            and rng.randrange(stride) == 0
        ):
            rows.append((j, t.observation, move["action"][1]))

    key = "ppo" if "ppo" in game["match"] else "candidate"
    result = play_match(
        Table((), seed, 169),
        seed,
        side,
        moves,
        None,
        None,
        inspect_move=capture,
        candidate=key,
    )
    if json.loads(json.dumps(result, default=int)) != game["match"]:
        raise ValueError("inconsistent arena replay")
    for index, view, tile in rows:
        deal = moves[index]["deal"]
        # Label only the realized path. Do not score hypothetical discards
        # against a future opponent hand which may itself depend on the move.
        discards = [
            j
            for j in range(index, len(moves))
            if moves[j]["deal"] == deal
            and moves[j]["seat"] == view.seat
            and moves[j]["action"][0] in ("discard", "riichi")
        ]
        payees = {
            w["seat"]
            for w in result["rounds"][deal]["wins"]
            if w["kind"] == "ron" and w["from"] == view.seat
        }
        yield view, tile, deal, len(discards), payees


def best_step(hand, seen, shanten, rng):
    """Sample one useful draw; retain the widest equally fast discard."""
    useful = distance(yd._counts(hand))[1]
    pool = [t for t in range(136) if useful >> (t // 4) & 1 and t not in seen]
    if not pool:
        return None
    drawn = rng.choice(pool)
    seen.add(drawn)
    visible = yd._counts(seen)
    holding = [*hand, drawn]
    best, options = -1, []
    for tile in sorted(set(holding), key=lambda t: FACE[t]):
        after = [t for t in holding if t != tile]
        s, mask = distance(yd._counts(after))
        if s != shanten - 1:
            continue
        width = _available(mask, visible)[1]
        if width > best:
            best, options = width, []
        if width == best:
            options.append((after, tile))
    return rng.choice(options) if options else None


def price(view, hand, seen, river):
    """Use the stable current rules, no invented future declaration or ura."""
    waits = yd.waits(np.asarray(yd._counts(hand)))
    base = np.zeros(yd.WIDTH, dtype=np.int64)
    base[yd.FURITEN] = bool(river.intersection(waits))
    me = view.seats[view.seat]
    melds = [(kind, tiles) for kind, _, _, tiles in me.melds]
    board = yd._preview(view, melds, me.reached)
    faces = PLAIN_FACE if view.game_type & 2 else FACE
    total = weight = 0
    for row in yd._quotes(base, board, view, hand, waits, seen, faces):
        w = row[yd.UNSEEN] * (3 if row[yd.MODE] == yd.RON else 1)
        total += w * row[yd.POINTS] * 100
        weight += w
    return total / weight if weight else None


def estimate(view, tile, wait, ready, paths, rng):
    hand = [t for t in view.hand if t != tile]
    s = distance(yd._counts(hand))[0]
    if not 1 <= s <= 3 or view.remaining < s or view.seats[view.seat].reached:
        return None
    seen = (
        set(view.hand)
        | set(view.indicators)
        | {t for event in view.history for t in event.tiles}
    )
    seats = [(view.seat + i) % 4 for i in (1, 2, 3)]
    safe = safety.face_safety(view)[seats]
    permanent = np.isin(safe, (safety.RIVER, safety.AFTER_RIICHI))
    # Tenpai is certain after riichi. Structural waits are a proxy for danger.
    ready = np.where([[view.seats[i].reached for i in seats]], 1.0, ready)
    now = ready[0] * wait[:, tile // 4] * (safe[:, tile // 4] == 0)
    prices, exposure = [], []
    for _ in range(paths):
        used, holding = seen.copy(), hand
        river = {t // 4 for t in view.seats[view.seat].discards} | {tile // 4}
        additional = np.zeros(3)
        for h in range(1, s + 1):
            step = best_step(holding, used, s + 1 - h, rng)
            if step is None:
                break
            holding, thrown = step
            face = thrown // 4
            river.add(face)
            additional += ready[h] * wait[:, face] * ~permanent[:, face]
        else:
            exposure.append(additional)
            amount = price(view, holding, used, river)
            if amount is not None:
                prices.append(amount)
    # Matched horizon control: a random tile from our current remaining hand
    # at each step, without looking at the selected path or future observations.
    pool = np.asarray(hand) // 4
    average = (wait[:, pool] * ~permanent[:, pool]).mean(1)
    return (
        s,
        now,
        average * ready[1 : s + 1].sum(0),
        np.mean(exposure, axis=0) if exposure else None,
        np.mean(prices) if prices else None,
    )


@torch.inference_mode()
def run(args):
    rows = samples(args.folder, True)
    ck = torch.load(args.model, map_location="cpu", weights_only=True)
    if set(ck["train_groups"]).intersection(r[4][0] for r in rows):
        raise ValueError("overlapping wall seeds")
    policy = model(ck["variant"], ck["seed"]).eval()
    missing, extra = policy.load_state_dict(ck["observers"], strict=False)
    assert not extra and not any(
        k in missing and p.requires_grad for k, p in policy.named_parameters()
    )
    views = iter(
        v
        for key in sorted({r[4][:2] for r in rows})
        for v in decisions(args.arena, *key, args.stride)
    )
    prices, risks, count = [], [], defaultdict(int)
    elapsed = 0
    rng = Random(1222)
    for start in range(0, len(rows), 64):
        batch = rows[start : start + 64]
        z, _, _, _, forecast = policy(
            policy._inputs([r[0] for r in batch]), observer_only=True
        )
        ready = (
            torch.cat((z[..., :1].sigmoid(), op.turn_distribution(z)[..., 1]), -1)
            .transpose(1, 2)
            .numpy()
        )
        wait = z[..., 1:35].sigmoid().numpy()
        for j, (obs, action, target, _, ids, _) in enumerate(batch):
            view, tile, deal, n, payees = next(views)
            if (deal, view.seat) != ids[2:] or obs.tokens[
                obs.choices[action, 2] - 1, 1
            ] != FACE[tile]:
                raise ValueError("different sample or red five")
            before = perf_counter()
            result = estimate(view, tile, wait[j], ready[j], args.paths, rng)
            elapsed += perf_counter() - before
            if result is None:
                continue
            s, now, average, later, amount = result
            count[s] += 1
            if later is not None:
                for k in range(3):
                    hit = (view.seat + k + 1) % 4 in payees and n <= s + 1
                    risks.append(
                        (
                            k,
                            hit,
                            now[k],
                            later[k],
                            ready[j, 0, k],
                            average[k],
                            ids[0],
                        )
                    )
            if target.result[hf.WIN]:
                net = float(forecast.features[j, action, hf.POINTS])
                y = target.result[hf.POINTS]
                prices.append((s, y, net, amount if amount is not None else np.nan))
    assert next(views, None) is None
    out = {
        "paths": args.paths,
        "decisions": dict(count),
        "ms_per_decision": 1000 * elapsed / sum(count.values()),
    }
    s, y, p, q = np.asarray(prices).T
    for i in range(4):
        selected = s == i if i else s > 0
        usable = selected & np.isfinite(q)
        out[f"shanten_{i or 'all'}"] = {
            "won": int(selected.sum()),
            "quoted": int(usable.sum()),
            "net_mae": float(np.abs(y[usable] - p[usable]).mean())
            if usable.any()
            else None,
            "half_mae": float(np.abs(y[usable] - (q[usable] + p[usable]) / 2).mean())
            if usable.any()
            else None,
            "quote_mae": float(np.abs(y[usable] - q[usable]).mean())
            if usable.any()
            else None,
        }
    seat, hit, now, later, ready, average, seed = np.asarray(risks).T
    for i in range(4):
        idx = seat == i if i < 3 else seat >= 0
        out[f"rival_{(i + 1) % 4 or 'all'}"] = {
            "pairs": int(idx.sum()),
            "deal_ins": int(hit[idx].sum()),
            **{
                k: float(auc(hit[idx], x[idx]))
                if 0 < hit[idx].sum() < idx.sum()
                else None
                for k, x in (
                    ("tenpai", ready),
                    ("now", now),
                    ("now_and_route", now + later),
                    ("now_and_random", now + average),
                )
            },
        }
    # The same hand can supply several decision records. Estimate uncertainty
    # with both seating rotations and all seats of a wall kept together.
    keys, group = np.unique(seed, return_inverse=True)
    rng = np.random.default_rng(1222)
    contrasts = []
    for _ in range(1000):
        copies = np.bincount(
            rng.integers(len(keys), size=len(keys)), minlength=len(keys)
        )
        idx = np.arange(len(hit)).repeat(copies[group])
        if 0 < hit[idx].sum() < len(idx):
            contrasts.append(
                auc(hit[idx], (now + later)[idx]) - auc(hit[idx], (now + average)[idx])
            )
    if contrasts:
        out["auc_gain_vs_random_ci"] = np.quantile(contrasts, [0.025, 0.975]).tolist()
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "model", "arena"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--paths", type=int, default=8)
    run(ap.parse_args())
