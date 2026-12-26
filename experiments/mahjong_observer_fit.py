"""Fit WK observers only on recorded games. Never optimize action probabilities."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_observer_data import read, wk_config
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import opponents as op

WL_CORE = {
    "final_read": "joint",
    "local_supervision": True,
    "hand_observer_width": 128,
    "direct_yaku": True,
}
TABLE_MODES = {
    "wq_opponent_joint": "single",
    "wq_late_double": "double",
    "wq_late_split": "split",
    "wq_late_balanced": "balanced",
    "wq_double": "double",
    "wq_joint": "joint",
}
TABLE_VARIANTS = (
    "wq_hand_table",
    "wq_mix",
    "wq_late",
    "wq_mix_late",
    "wq_pool",
    *TABLE_MODES,
)
VARIANTS = {
    "wq_melds": {"compact_waits": True, "hand_melds": True},
    **{name: {"compact_waits": True, "hand_melds": True} for name in TABLE_VARIANTS},
    "wq_compact": {"compact_waits": True, "hand_melds": False},
    "wq": {"compact_waits": False, "hand_melds": False},
    "wp": {},  # Use the complete current-hand-only recipe, including payments.
    "wo": {},
    "wn": WL_CORE | {"river_context": True, "whole_waits": True},
    "wl_no_river": WL_CORE,
    "wl": WL_CORE | {"river_context": True},
    "base": {},
    "local": {"final_read": "private"},
    "joint": {"final_read": "joint"},
    "joint_aux": {"final_read": "joint", "local_supervision": True},
    "split_aux": {"final_read": "split", "local_supervision": True},
    "focused": {"seat_focus": True},
    "combined": {
        "seat_focus": True,
        "direct_yaku": True,
        "river_counts": True,
        "hand_observer_width": 128,
    },
    "facts": {"direct_yaku": True, "river_counts": True},
    "hand_deep": {"hand_observer_layers": 3},
    "hand_wide": {"hand_observer_width": 128},
    "hand_both": {"hand_observer_layers": 3, "hand_observer_width": 128},
    "deep": {"public_layers": 3, "hand_observer_layers": 3},
    "wide": {"width": 128},
    "reader": {"reader_width": 64},
}
MODULES = (
    "public_state",
    "public_inputs",
    "public_encoder",
    "opponents",
    "player_forecast",
    "opponent_scores",
    "hand_observer",
)


def model(variant, seed):
    torch.manual_seed(seed)
    recipe = {
        **dict.fromkeys(TABLE_VARIANTS, "WQ"),
        "wq_melds": "WQ",
        "wo": "WO",
        "wp": "WP",
        "wq": "WQ",
        "wq_compact": "WQ",
    }
    cfg = wk_config(recipe.get(variant, "WK")) | VARIANTS[variant]
    # Observer-only checkpoints never run either decision tower. Keep the
    # original seat projection layout for existing diagnostic weights.
    cfg.pop("face_memory", None)
    cfg.pop("table_self", None)
    cfg.pop("table_reads", None)
    cfg.pop("table_details", None)
    cfg.pop("draw_recovery", None)
    cfg["hand_table"] = variant in TABLE_VARIANTS
    cfg["observer_face_self"] = variant in ("wq_mix", "wq_mix_late")
    cfg["hand_late_context"] = variant.startswith("wq_late") or variant == "wq_mix_late"
    cfg["hand_table_mode"] = TABLE_MODES.get(variant, "single")
    if variant == "wq_opponent_joint":
        cfg["final_read"] = "unified"
    policy = policy_from_config(cfg).requires_grad_(False)
    if variant == "wq_pool":
        policy.hand_observer.pool_hand = True
    for name in MODULES:
        getattr(policy, name).requires_grad_(True)
    return policy


def samples(folder, validation):
    rows = []
    for path in sorted(folder.glob("*-[01].json.gz")):
        if (int(path.name.split("-")[0]) % 5 == 4) == validation:
            rows.extend(read(path, training=not validation))
    if not rows:
        raise ValueError("empty seed group")
    return rows


def losses(policy, batch, *, contrast_ron=False):
    obs, actions, targets, defense, *_ = zip(*batch, strict=True)
    z, pub, c, seat, pred = policy(policy._inputs(obs), observer_only=True)
    parts = op.losses(
        z,
        defense,
        public_logits=pub,
        count_logits=c,
        profiles=seat,
        ron_safety=[o.safety for o in obs] if contrast_ron else None,
    )
    parts.update(hf.losses(pred, actions, targets, rare_yaku_weight=2.0))
    return parts


def run(args):
    start = time.monotonic()
    policy = model(args.variant, args.seed)
    rows = samples(args.folder, False)
    if policy.action_payments and any(
        not r[2].payments or (r[2].result[0] and not r[2].own_score) for r in rows
    ):
        raise ValueError("rebuild the observer cache with settlement labels")
    print("rows", len(rows), "seed groups", len({r[4][0] for r in rows}))
    rng = np.random.default_rng(args.seed)
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.rate)
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        order = rng.permutation(len(rows))
        total = 0.0
        for i in range(0, len(rows), args.batch):
            batch = [rows[j] for j in order[i : i + args.batch]]
            optimizer.zero_grad(set_to_none=True)
            parts = losses(policy, batch, contrast_ron=args.contrast_ron)
            loss = sum(parts.values()) / len(parts)
            if not math.isfinite(loss.item()):
                raise ValueError(
                    {
                        k: v.item()
                        for k, v in parts.items()
                        if not math.isfinite(v.item())
                    }
                )
            loss.backward()
            if i == 0 and epoch == 0:
                print(
                    "params receiving gradients",
                    sum(p.numel() for p in params if p.grad is not None),
                    list(parts),
                )
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(batch)
            if i % (40 * args.batch) == 0:
                print(
                    epoch + 1,
                    i,
                    round(total / (i + len(batch)), 5),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        weights = {
            k: p.detach() for k, p in policy.named_parameters() if p.requires_grad
        }
        path = args.dest.with_suffix(".tmp")
        torch.save(
            {
                "observers": weights,
                "variant": args.variant,
                "contrast_ron": args.contrast_ron,
                "seed": args.seed,
                "batch": args.batch,
                "rate": args.rate,
                "fit_parameters": sum(p.numel() for p in params if p.grad is not None),
                "train_groups": sorted({r[4][0] for r in rows}),
                "epoch": epoch + 1,
                "train_loss": total / len(rows),
                "samples": len(rows),
            },
            path,
        )
        path.replace(args.dest)
        print(
            "done", epoch + 1, total / len(rows), time.monotonic() - start, flush=True
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--variant", choices=VARIANTS, default="base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--contrast-ron", action="store_true")
    ap.add_argument("--seed", type=int, default=1222)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--rate", type=float, default=0.0005)
    run(ap.parse_args())
