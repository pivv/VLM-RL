"""Time the optional exhaustive tenpai switch on unforced recorded decisions."""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter, perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch

from experiments import mahjong_upgrade_probe
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_observer_data import wk_config
from experiments.mahjong_pairs import play_match
from experiments.mahjong_parallel import infer
from experiments.mahjong_upgrade_probe import improvements, physical
from experiments.mahjong_wait_change_probe import measure
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import overtake, placement
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.policy import FACE, PLAIN_FACE, encode
from vlm_rl.envs.mahjong.prospects import visible_tiles
from vlm_rl.envs.mahjong.shape import distance


def parameter_groups(model):
    """Count registered parameter tensors once, including training-only heads."""
    groups = Counter()
    for name, tensor in model.named_parameters():
        root = name.split(".")[0]
        if root.startswith("critic"):
            group = "critic"
        elif root.startswith("public_"):
            group = "public"
        elif root in ("opponents", "player_forecast", "opponent_scores"):
            group = "opponents"
        elif root in ("hand_observer", "open_hand", "calibration"):
            group = root
        elif root.startswith("placement_"):
            group = "placement"
        else:
            group = "actor"
        groups[group] += tensor.numel()
    return groups


@torch.inference_mode()
def width_costs(obs, seed):
    """Identical encoded observations, cyclically rotate execution order."""
    configs = {
        "96_no_self_no_hand_table": (96, False, 0, 1),
        "96_no_self": (96, True, 0, 1),
        "96": (96, True, 1, 1),
        "112": (112, True, 1, 1),
        "128": (128, True, 1, 1),
        "96_self2": (96, True, 2, 1),
        "96_reads2": (96, True, 1, 2),
        "96_self2_reads2": (96, True, 2, 2),
        "128_self2": (128, True, 2, 1),
        "112_reads2": (112, True, 1, 2),
        "128_reads2": (128, True, 1, 2),
    }
    models, results = {}, {}
    cfg = wk_config("WQ")
    for key, (width, read, mix, reads) in configs.items():
        torch.manual_seed(seed)
        p = policy_from_config(
            cfg
            | {
                "width": width,
                "hand_table": read,
                "table_self": mix,
                "table_reads": reads,
            }
        ).eval()
        models[key] = p
        parts = parameter_groups(p)
        results[key] = {"parameters": sum(parts.values()), "groups": parts}
    for batch in (8, 32):
        times = Counter()
        for model in models.values():
            infer(model, obs[:batch], [0.3] * batch, "defense")
        n = len(obs) // batch * batch
        order = list(models)
        for start in range(0, n, batch):
            rows = obs[start : start + batch]
            for key in order:
                begin = perf_counter()
                infer(models[key], rows, [0.3] * batch, "defense")
                times[key] += perf_counter() - begin
            order = order[1:] + order[:1]
        for key, seconds in times.items():
            results[key][f"infer_{batch}_ms"] = 1000 * seconds / n
    return results


def ready_choices(v):
    tiles = {c.tiles[0] for c in v.choices if c.kind == "discard"}
    faces = PLAIN_FACE if v.game_type & 2 else FACE
    return [
        t
        for t in physical(tiles, faces)
        if distance(yd._counts([x for x in v.hand if x != t]))[0] == 0
    ]


def width_cost(discard_views, rng, limit):
    """Sample the best-shanten cuts in each stratum and measure a single switch."""
    groups = defaultdict(list)
    for v in discard_views:
        if v.seats[v.seat].reached or v.remaining < 5:
            continue
        hand = list(yd._counts(v.hand))
        opts = {}
        for cut in sorted({c.tiles[0] // 4 for c in v.choices if c.kind == "discard"}):
            hand[cut] -= 1
            opts[cut] = distance(hand)
            hand[cut] += 1
        best = min(s for s, _ in opts.values())
        groups[best].append(
            (v, hand, {i: mask for i, (s, mask) in opts.items() if s == best})
        )
    result = {}
    for s, cases in sorted(groups.items()):
        if s == 0:
            result[s] = {"count": len(cases)}
            continue
        times = []
        n = min(limit, len(cases))
        for i in rng.choice(len(cases), n, replace=False):
            v, hand, candidates = cases[i]
            left = [4 - x for x in yd._counts(visible_tiles(v))]
            start = perf_counter()
            measure(candidates, hand, left, set(), "widen", preserve=s)
            times.append((perf_counter() - start) * 1000)
        result[s] = {
            "count": len(cases),
            "sample": n,
            "mean_ms": np.mean(times),
            "p95_ms": np.percentile(times, 95),
        }
    return result


@contextmanager
def scoring_profile():
    """Inclusive timers for the optional search only. Children overlap parents."""
    counts, elapsed_ns = Counter(), Counter()

    def instrument(owner, name):
        fn = getattr(owner, name)

        def timed(*args, **kwargs):
            start = perf_counter_ns()
            result = fn(*args, **kwargs)
            if name == "_quotes":
                # Consume the generator here, excluding the caller's comparisons.
                result = list(result)
                counts["legal_rows"] += len(result)
            elapsed_ns[name] += perf_counter_ns() - start
            counts[name] += 1
            return result

        return patch.object(owner, name, timed)

    with ExitStack() as stack:
        stack.enter_context(instrument(yd, "_quotes"))
        stack.enter_context(instrument(mahjong_upgrade_probe, "waits"))
        for name in (
            "compute_best_agari",
            "acquire_agaris",
            "compute_machi_types",
            "compute_fu",
            "compute_yakus",
            "compute_player_dora_num",
            "compute_value",
            "compute_basic_score",
            "compute_score",
        ):
            stack.enter_context(instrument(yd.MahjongBoard, name))
        yield {"calls": counts, "inclusive_ns": elapsed_ns}


def run(
    arena,
    seed,
    sample,
    matches,
    width_only,
    profile_scoring=False,
    recovery_benchmark=None,
    compare_widths=False,
):
    files = sorted(
        p for p in arena.glob("*-[01].json") if int(p.stem.split("-")[0]) % 5 == 4
    )[:matches]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    p = policy_from_config(
        wk_config("WQ")
        | {
            "draw_recovery": compare_widths or recovery_benchmark == "on",
            "hand_table": compare_widths,
            "table_self": compare_widths,
            "table_reads": 2 if compare_widths else 1,
        }
    ).eval()
    moves = []

    def capture(t, row):
        if not row["forced"]:
            moves.append(t.observation)

    for path in files:
        wall, side = map(int, path.stem.split("-"))
        game = json.loads(path.read_bytes())
        result = play_match(
            Table((), wall, 169),
            wall,
            side,
            game["moves"],
            None,
            None,
            inspect_move=capture,
            candidate="ppo" if "ppo" in game["match"] else "candidate",
        )
        if json.loads(json.dumps(result, default=int)) != game["match"]:
            raise ValueError("replay mismatch")
    rng = np.random.default_rng(seed)
    if width_only:
        return {
            "voluntary": len(moves),
            "seed": seed,
            "by_shanten": width_cost(
                [v for v in moves if v.choices[0].kind == "discard"], rng, sample
            ),
        }
    if profile_scoring:
        with scoring_profile() as stats:
            times, actions = search_times(moves)
        return dict(stats, total_ms=sum(times), triggered=len(times), actions=actions)
    if sample < 32 or len(moves) < 32:
        raise ValueError("the paired inference benchmark needs at least 32 decisions")
    selected = rng.choice(len(moves), min(len(moves), sample), replace=False)
    if recovery_benchmark or compare_widths:
        # Compare separate processes with the same order and disjoint warm-up.
        from vlm_rl.envs.mahjong import draw_recovery as dr

        spare = np.setdiff1d(np.arange(len(moves)), selected)
        warm = [
            p.encode(moves[i]) for i in (spare if len(spare) >= 32 else selected)[:32]
        ]
        infer(p, warm, [0.3] * 32, "defense")
        times = []
        obs = []
        for i in selected:
            start = perf_counter()
            obs.append(p.encode(moves[i]))
            times.append(1000 * (perf_counter() - start))
        print(
            recovery_benchmark or "widths",
            "encode",
            np.mean(times),
            np.percentile(times, 95),
            flush=True,
        )
        result = {
            "seed": seed,
            "matches": len(files),
            "n": len(times),
            "enabled": p.draw_recovery,
            "parameters": sum(x.numel() for x in p.parameters()),
            "encode_ms": np.mean(times),
            "p95_ms": np.percentile(times, 95),
            "p99_ms": np.percentile(times, 99),
            "max_ms": max(times),
        }
        if p.draw_recovery:
            rows = [o.outcomes[:, -8 - dr.FIELDS : -8] for o in obs]
            for name, col in (
                ("width", dr.WIDER),
                ("checked", dr.CHECKED_OPEN),
                ("ron", dr.RON),
                ("tsumo", dr.TSUMO),
            ):
                result[name] = sum(bool(r[:, col].any()) for r in rows)
        if compare_widths:
            result["widths"] = width_costs(obs, seed)
            return result
        for batch in (8, 32):
            n = len(obs) // batch * batch
            start = perf_counter()
            for i in range(0, n, batch):
                infer(p, obs[i : i + batch], [0.3] * batch, "defense")
            result[f"rollout_{batch}_ms"] = (
                result["encode_ms"] + 1000 * (perf_counter() - start) / n
            )
        return result
    warm = [p.encode(moves[i]) for i in selected[:32]]
    infer(p, warm, [0.3] * len(warm), "defense")
    start = perf_counter()
    obs = [p.encode(moves[i]) for i in selected]
    encode_ms = (perf_counter() - start) * 1000 / len(obs)
    print(len(files), len(moves), len(obs), encode_ms, flush=True)
    results = {}
    for batch in (8, 32):
        for mode in ("rollout", "actor"):
            n = len(obs) if mode == "rollout" else min(512, len(obs))
            n = n // batch * batch
            start = perf_counter()
            for i in range(0, n, batch):
                infer(
                    p,
                    obs[i : i + batch],
                    [0.3] * batch,
                    "defense",
                    actor_only=mode == "actor",
                )
            results[f"{mode}_{batch}"] = {
                "n": n,
                "infer_ms": (perf_counter() - start) * 1000 / n,
            }
    discards = [v for v in moves if v.choices[0].kind == "discard"]
    eligible = [v for v in discards if not v.seats[v.seat].reached and v.remaining >= 5]
    times, actions = search_times(moves)
    extra = sum(times) / len(moves)
    for result in results.values():
        base = encode_ms + result["infer_ms"]
        result.update(
            base_ms=base, added_percent=100 * extra / base, with_switch_ms=base + extra
        )
    return {
        "files": [p.name for p in files],
        "seed": seed,
        "voluntary": len(moves),
        "discards": len(discards),
        "eligible": len(eligible),
        "triggered": len(times),
        "actions": actions,
        "mean_ms": np.mean(times),
        "p95_ms": np.percentile(times, 95),
        "per_move_ms": extra,
        "encode_n": len(obs),
        "encode_ms": encode_ms,
        "scenarios": results,
    }


def search_times(moves):
    times = []
    actions = 0
    for v in moves:
        if v.choices[0].kind != "discard" or v.seats[v.seat].reached or v.remaining < 5:
            continue
        options = ready_choices(v)
        if not options:
            continue
        actions += len(options)
        visible = visible_tiles(v)
        sets = [(kind, group) for kind, _, _, group in v.seats[v.seat].melds]
        state = torch.from_numpy(encode(v).state[None])
        need, chasing = overtake.requirements(placement.overtake_thresholds(state))
        start = perf_counter()
        for first in options:
            improvements(v, first, visible, sets, need[0].numpy(), chasing[0].numpy())
        times.append((perf_counter() - start) * 1000)
    return times, actions


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arena", type=Path)
    ap.add_argument("output", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--width-only", action="store_true")
    mode.add_argument("--profile-scoring", action="store_true")
    mode.add_argument("--recovery-benchmark", choices=("off", "on"))
    mode.add_argument("--compare-widths", action="store_true")
    ap.add_argument("--sample", type=int, default=2048)
    ap.add_argument("--matches", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1222)
    args = vars(ap.parse_args())
    dest = args.pop("output")
    dest.write_text(json.dumps(run(**args), indent=2, allow_nan=False) + "\n")
