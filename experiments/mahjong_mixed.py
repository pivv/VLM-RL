"""Seat-balanced comparison with the web AI on fresh, normal deals."""

import argparse
import json
import multiprocessing
from collections import Counter
from functools import partial
from itertools import permutations
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from experiments.mahjong_curriculum import deal_near_ready
from play.mahjong.model import CHECKPOINTS, load_models
from play.mahjong.table import Table
from vlm_rl.envs.mahjong.policy import MahjongPolicy

ORDERS = tuple(permutations(("initial", "regular", "curriculum")))


def lineups(index):
    # Rotate the whole table on each wall. Cycle relative positions on new walls.
    order = ("web", *ORDERS[index % len(ORDERS)])
    for seat in range(4):
        yield order[-seat:] + order[:-seat]


def policy_from_config(cfg):
    return MahjongPolicy(
        cfg["width"],
        cfg["layers"],
        hand_shape=cfg.get("hand_shape", False),
        opponent_aux=bool(cfg.get("opponent_aux", 0)),
        call_aux=bool(cfg.get("call_aux", 0)),
        structured_aux=cfg.get("structured_aux", False),
        architecture=cfg.get("architecture", "shared"),
        strategy_slots=cfg.get("strategy_slots", 0),
        opponent_history=cfg.get("opponent_history", False),
        opponent_points=cfg.get("opponent_points", False),
        action_tokens=cfg.get("action_tokens", False),
        yaku_features=cfg.get("yaku_features", False),
        value_head=cfg.get("value_head", "mse"),
        tile_safety=cfg.get("tile_safety", False),
        tile_context=cfg.get("tile_context", False),
        yaku_widths=cfg.get("yaku_widths", False),
        discard_context=cfg.get("discard_context", False),
        call_routes=cfg.get("call_routes", False),
        opponent_tiles=cfg.get("opponent_tiles", False),
        public_layers=cfg.get("public_layers", 1),
        **{
            k: cfg[k]
            for k in (
                "hand_observer_layers",
                "hand_observer_width",
                "reader_width",
                "seat_focus",
                "final_read",
                "local_supervision",
                "direct_yaku",
                "river_counts",
                "river_context",
                "whole_waits",
                "action_payments",
                "score_routes",
                "face_memory",
                "token_roles",
                "decision_tokens",
                "ron_distribution",
                "critic_mode",
                "reader_layers",
                "reader_ffn",
                "reader_passage",
                "reader_discard_sources",
                "reader_all_rivers",
                "hand_ron",
                "reader_counts_only",
                "canonical_suits",
                "public_interaction",
                "actor_placement",
                "all_seat_ranks",
                "joint_ranks",
                "public_latent",
                "public_hybrid",
                "opponent_style",
                "action_outcomes",
                "oracle_draws",
                "matchup_forecast",
                "rival_settlement",
                "rival_shape",
                "pair_hands",
                "pair_input_mlp",
                "pair_melds",
                "placement_outcomes",
                "early_faces",
                "meld_visibility",
                "actor_seat_latent",
                "actor_later_calls",
                "oracle_predictor",
                "river_risk",
                "meld_yaku",
                "flush_profiles",
                "outside_profiles",
                "concealed_profiles",
                "dora_profiles",
                "detailed_routes",
                "oracle_forecast",
                "oracle_risk",
                "draw_gate_layer",
                "wu_arch",
                "calculated_hand",
                "hand_table",
                "hand_table_mode",
                "hand_late_context",
                "observer_face_self",
                "compact_waits",
                "hand_melds",
                "draw_recovery",
                "table_details",
                "table_reads",
                "table_fusion",
                "table_self",
            )
            if k in cfg
        },
        separate_public=cfg.get("separate_public", False),
        opponent_yaku=cfg.get("opponent_yaku", False),
        rank_forecast=cfg.get("rank_forecast", False),
        rank_utility=cfg.get("rank_utility"),
        rank_targets=cfg.get("rank_targets", False),
        # A running trainer may have imported an older policy before loading
        # the first league opponent. Forward only flags the checkpoint uses.
        **{
            key: True
            for key in (
                "defense_targets",
                "extended_plans",
                "grouped_responses",
                "action_critic",
                "mirror_towers",
                "rank_changes",
                "table_context",
                "tile_heads",
                "pooled_value",
                "no_prediction_bias",
                "independent_hand",
                "wait_profiles",
                "opponent_shanten",
                "turn_forecasts",
            )
            if cfg.get(key)
        },
        **({"call_head": cfg["call_head"]} if cfg.get("call_head") else {}),
        critic_layers=cfg.get("critic_layers"),
        match_format=cfg.get("match_format", False),
    )


def load(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cfg = checkpoint["config"]
    p = policy_from_config(cfg)
    p.load_state_dict(checkpoint["policy"])
    return p.eval().requires_grad_(False)


@torch.inference_mode()
def match(seed, order, policies, legacy):
    table = Table(legacy, seed, 161)
    rng = [torch.Generator().manual_seed(seed * 4 + s) for s in range(4)]
    np.random.seed(seed % 2**32)
    stats = [Counter() for _ in order]
    rounds = 0
    while True:
        seat = table.turn
        name = order[seat]
        if len(table.choices) == 1:
            a = 0
        elif name == "web":
            a = table.suggest()
        else:
            p = policies[name]
            logits = p.action_logits([table.observation])
            a = torch.multinomial(logits.softmax(-1), 1, generator=rng[seat]).item()
        for kind in {c.kind for c in table.choices}:
            stats[seat]["offers." + kind] += 1
        stats[seat]["actions." + table.choices[a].kind] += 1
        table.play(a)
        if table.phase == "play":
            continue
        rounds += 1
        r = table.result
        for w in r["wins"]:
            stats[w["seat"]]["wins"] += 1
        for s in {w["from"] for w in r["wins"] if "from" in w}:
            stats[s]["deal_in"] += 1
        if r["draw"] in ("exhaustive", "nm"):
            for i in range(4):
                stats[i]["draws"] += 1
                stats[i]["tenpai"] += i in r["tenpai"]
        if table.phase == "end":
            break
        table.deal()
    scores = table.scores()
    ranking = sorted(range(4), key=lambda i: (-scores[i], i))
    return {
        "seed": seed,
        "rounds": rounds,
        "players": {
            name: dict(
                seat=i,
                score=scores[i],
                rank=ranking.index(i) + 1,
                points=r["points"][i],
                **stats[i],
            )
            for i, name in enumerate(order)
        },
    }


def summarize(rows):
    rounds = sum(r["rounds"] for r in rows)
    players = {}
    for name in rows[0]["players"]:
        data = [r["players"][name] for r in rows]
        counts = Counter()
        for d in data:
            counts.update(d)
        players[name] = {
            "rank": mean(d["rank"] for d in data),
            "first": counts_for_rank(data, 1),
            "last": counts_for_rank(data, 4),
            "score": mean(d["score"] for d in data),
            "points": mean(d["points"] for d in data),
            "ahead_web": sum(
                r["players"][name]["rank"] < r["players"]["web"]["rank"] for r in rows
            ),
            "score_vs_web": mean(
                r["players"][name]["score"] - r["players"]["web"]["score"] for r in rows
            ),
            "wins": counts["wins"],
            "win_offers": counts["offers.ron"] + counts["offers.tsumo"],
            "riichi_offers": counts["offers.riichi"],
            "deal_in": counts["deal_in"],
            "tenpai": counts["tenpai"],
            "draws": counts["draws"],
        }
    return {"matches": len(rows), "rounds": rounds, "players": players}


def counts_for_rank(data, rank):
    return sum(d["rank"] == rank for d in data)


def alternate_draw(wall, rng, *, tile):
    """Swap one initial tile and the first draw, retaining all fourteen tiles."""
    deal_near_ready(wall, rng, one_away=False)
    pos = wall.tolist().index(tile)
    assert 1 <= pos <= 13
    wall[pos], wall[53] = wall[53], wall[pos]


def ready_choices(t):
    hand = t.observation.hand
    return {
        c.tiles[0]
        for c in t.choices
        if t.board.compute_hand_is_tenpai([x for x in hand if x != c.tiles[0]])
    }


def ready_metrics(t, policies, good):
    keeps = torch.tensor([c.tiles[0] in good for c in t.choices])
    row = {} if t.models is None else {"web": int(keeps[t.suggest()])}
    for name, model in policies.items():
        logits, _ = model(model._inputs([t.observation]))
        probs = logits[0].softmax(-1)
        row[name] = probs[keeps].sum().item()
        row[name + "_greedy"] = int(keeps[probs.argmax()])
        # The web player picks a tile before deciding riichi. Joint
        # argmax can penalize good tiles whose mass splits across both.
        tile_mass = Counter()
        for choice, prob in zip(t.choices, probs.tolist(), strict=True):
            tile_mass[choice.tiles[0]] += prob
        tile = max(tile_mass, key=tile_mass.get)
        row[name + "_tile_first"] = int(tile in good)
        row[name + "_tsumogiri"] = int(tile == t.observation.hand[-1])
    return row


@torch.inference_mode()
def ready_probe(start, count, policies, legacy):
    """Pair first-discard decisions. Only the identity of the draw changes."""
    transform = partial(deal_near_ready, one_away=False)
    rows = []
    seed = start - 1
    while len(rows) < count:
        seed += 1
        t = Table(legacy, seed, 161, wall_transform=transform)
        if t.choices[0].kind != "discard":
            continue
        good = ready_choices(t)
        assert t.observation.hand[-1] in good
        other = [x for x in t.observation.hand if x not in good]
        if not other:
            continue
        swap = partial(alternate_draw, tile=Random(seed).choice(other))
        u = Table(legacy, seed, 161, wall_transform=swap)
        if u.choices[0].kind != "discard":
            continue
        assert sorted(t.observation.hand) == sorted(u.observation.hand)
        assert good == ready_choices(u) and u.observation.hand[-1] not in good
        row = {"seed": seed, **ready_metrics(t, policies, good)}
        row.update(
            {"swapped_" + k: v for k, v in ready_metrics(u, policies, good).items()}
        )
        rows.append(row)
    return rows


def _init_worker(policies, legacy):
    # CPU inference only. Fork shares the large read-only legacy weights.
    global _models
    _models = policies, legacy


def _run(job):
    return match(*job, *_models)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--regular", type=Path, required=True)
    p.add_argument("--curriculum", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=1000000010)
    p.add_argument("--seeds", type=int, default=6)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--probe",
        type=int,
        default=0,
        help="only measure first-discard tenpai retention on N synthetic hands",
    )
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if min(args.seeds, args.workers) < 1:
        p.error("expected positive counts for seeds and workers")
    torch.set_num_threads(1)
    policies = {
        "initial": load(args.regular.with_name("step-0000.pt")),
        "regular": load(args.regular),
        "curriculum": load(args.curriculum),
    }
    legacy = load_models()
    if args.probe:
        if args.probe < 0 or args.resume:
            p.error("use a positive probe size without --resume")
        with args.out.open("x") as f:
            rows = ready_probe(args.start, args.probe, policies, legacy)
            for row in rows:
                print(json.dumps(row), file=f)
        print({k: mean(r[k] for r in rows) for k in rows[0] if k != "seed"})
        return
    header = {
        "web": list(CHECKPOINTS[:3]),
        "regular": str(args.regular),
        "curriculum": str(args.curriculum),
        "start": args.start,
        "seeds": args.seeds,
    }
    rows = []
    if args.resume:
        stored, *rows = map(json.loads, args.out.read_text().splitlines())
        if any(stored[k] != v for k, v in header.items()):
            p.error("different evaluation settings")
    done = {(r["seed"], r["players"]["web"]["seat"]) for r in rows}
    jobs = [
        (args.start + i, order)
        for i in range(args.seeds)
        for s, order in enumerate(lineups(i))
        if (args.start + i, s) not in done
    ]
    start = perf_counter()

    def collect(output, f):
        for row in output:
            rows.append(row)
            print(json.dumps(row), file=f, flush=True)
            print(
                len(rows),
                round(perf_counter() - start, 2),
                row["rounds"],
                [v["score"] for v in row["players"].values()],
                flush=True,
            )

    with args.out.open("a" if args.resume else "x") as f:
        if not args.resume:
            print(json.dumps(header), file=f, flush=True)
        if args.workers == 1:
            collect((match(*job, policies, legacy) for job in jobs), f)
        else:
            with multiprocessing.get_context("fork").Pool(
                args.workers, initializer=_init_worker, initargs=(policies, legacy)
            ) as pool:
                collect(pool.imap_unordered(_run, jobs), f)
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
