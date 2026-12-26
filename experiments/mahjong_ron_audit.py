"""Held-out diagnostics for wait vs legal ron, first hands and gross win receipts."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from random import Random

import numpy as np
import torch

from experiments.mahjong_observer_eval import Metrics
from experiments.mahjong_observer_fit import model, samples
from experiments.mahjong_pairs import play_match
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import opponents as op
from vlm_rl.envs.mahjong.constants import PAD_HAND


def compare(metrics, z, y, faces, safe):
    """Restrict all comparisons to the SAME physical discard slots with labels."""
    idx = (faces[:, None, :] - 1).remainder(34).expand(-1, 3, -1)
    structural = y[:, :3, 1:35].gather(2, idx)
    legal = y[:, :3, 35 : op.SCORE_START]
    known = (legal >= 0) & (y[:, :3, :1] == 1) & ~safe
    if ((legal == 1) & (structural != 1)).any():
        raise ValueError("legal ron without a matching wait")
    wait = z[..., 1:35].gather(2, idx).sigmoid()
    ron = z[..., 35 : op.SCORE_START].sigmoid()
    ready = z[..., :1].sigmoid()
    metrics.add("same_tiles.wait", structural, wait, known)
    for name, pred in (
        ("wait", wait),
        ("ron", ron),
        ("ready_wait", ready * wait),
        ("ready_ron", ready * ron),
    ):
        metrics.add("legal." + name, legal, pred, known)
        pair = (known & (legal == 1))[..., None] & (known & (legal == 0))[..., None, :]
        margin = pred[..., None] - pred[..., None, :]
        metrics.accuracy("pair." + name, 0.5 + 0.5 * margin.sign(), pair)


def payments(samples):
    """Compare forecasts to retrospective constant baselines on exactly the same rows."""
    paid, win, points, gross = np.concatenate(samples).T
    wins = paid > 0

    def rmse(truth, pred):
        return round(float(np.sqrt(np.mean((truth - pred) ** 2))), 2)

    if not wins.any():
        return {"rows": len(paid), "wins": 0}
    return {
        "rows": len(paid),
        "wins": int(wins.sum()),
        "conditional_mae": round(float(np.abs(paid[wins] - points[wins]).mean()), 2),
        "conditional_rmse": rmse(paid[wins], points[wins]),
        "conditional_constant_rmse": rmse(paid[wins], paid[wins].mean()),
        "gross_observed": round(float(paid.mean()), 2),
        "gross_estimated": round(float(gross.mean()), 2),
        "gross_rmse": rmse(paid, gross),
        "gross_win_only_rmse": rmse(paid, win * paid[wins].mean()),
        "gross_constant_rmse": rmse(paid, paid.mean()),
    }


@torch.inference_mode()
def probe(policy, rows):
    metrics = Metrics()
    outcomes = []
    for start in range(0, len(rows), 64):
        obs, actions, targets, defenses, *_ = zip(
            *rows[start : start + 64], strict=True
        )
        inp = policy._inputs(obs)
        z, _, _, _, p = policy(inp, observer_only=True)
        y = torch.as_tensor(np.stack(defenses))
        ready = y[:, :3, 0]
        metrics.add(
            "ready", ready, z[..., 0].sigmoid(), (ready >= 0) & (inp[0][:, 5:8] == 0)
        )
        wait = y[:, :3, 1:35]
        metrics.add(
            "wait_all_faces",
            wait,
            z[..., 1:35].sigmoid(),
            (wait >= 0) & (y[:, :3, op.SAFE] == 0),
        )
        compare(metrics, z, y, inp[1][:, :PAD_HAND, 1], inp[9].transpose(1, 2) != 0)
        idx = torch.arange(len(obs)), torch.tensor(actions)
        pred = p.features[idx]
        truth = torch.tensor([t.result for t in targets])
        known = p.active[idx]
        metrics.add("win", truth[:, hf.WIN], pred[:, hf.WIN], known)
        paid = truth[:, hf.POINTS].clamp_min(0)
        outcomes.append(
            torch.stack(
                (paid, pred[:, hf.WIN], pred[:, hf.POINTS], pred[:, hf.GROSS]), 1
            )[known].numpy()
        )
    return dict(metrics.report(), payments=payments(outcomes))


def reasons(games, keys):
    """Reproduce the sampler and scoring checks from the observer cache."""
    counts = Counter()
    for seed, side in sorted(keys):
        game = json.loads((games / f"{seed}-{side}.json").read_bytes())
        rng = Random(177 * seed + side)

        def inspect(t, row):
            if (
                row["action"][0] not in ("discard", "riichi")
                or row["forced"]
                or rng.randrange(4)
            ):
                return
            view = t.observation
            y = op.discard_targets(
                t.board,
                view,
                points=True,
                public_players=True,
                calls=True,
                opponent_tiles=True,
                rank_changes=True,
                turn_forecasts=True,
            )
            for i, target in enumerate(y[:3]):
                player = t.board.players[(view.seat + i + 1) % 4]
                for slot in np.flatnonzero(target[35 : op.SCORE_START] >= 0):
                    tile = view.hand[slot]
                    if target[op.SAFE][tile // 4]:
                        continue
                    counts["candidates"] += 1
                    if target[1 + tile // 4] != 1:
                        continue
                    if target[35 + slot]:
                        counts["legal"] += 1
                    elif player.is_furiten or player.is_temp_furiten:
                        counts["furiten_first"] += 1
                    else:
                        counts["no_yaku_after_furiten_check"] += 1

        tag = "ppo" if "ppo" in game["match"] else "candidate"
        result = play_match(
            Table((), seed, 169),
            seed,
            side,
            game["moves"],
            None,
            None,
            inspect_move=inspect,
            candidate=tag,
        )
        if json.loads(json.dumps(result, default=int)) != game["match"]:
            raise ValueError("arena replay mismatch")
    return dict(counts)


def audit(folder, path, games=None):
    rows = samples(folder, True)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    keys = {r[4][:2] for r in rows}
    if {k[0] for k in keys}.intersection(ck["train_groups"]):
        raise ValueError("training wall in validation")
    policy = model(ck["variant"], ck["seed"]).eval()
    missing, extra = policy.load_state_dict(ck["observers"], strict=False)
    if extra or any(
        n in missing for n, p in policy.named_parameters() if p.requires_grad
    ):
        raise ValueError("incomplete observer checkpoint")
    first = [r for r in rows if r[4][2] == 0]
    if not first or any(np.any(r[0].previous) for r in first):
        raise ValueError("expected first deals without past hands")
    blank = [
        (replace(r[0], previous=np.zeros_like(r[0].previous)), *r[1:]) for r in rows
    ]
    out = {
        "variant": ck["variant"],
        "games": len(keys),
        "all": probe(policy, rows),
        "first": probe(policy, first),
        "no_past": probe(policy, blank),
    }
    if games:
        data = reasons(games, keys)
        if (
            data["candidates"] != out["all"]["same_tiles.wait"]["rows"]
            or data.get("legal", 0) != out["all"]["legal.ron"]["positive"]
            or sum(v for k, v in data.items() if k != "candidates")
            != out["all"]["same_tiles.wait"]["positive"]
        ):
            raise ValueError("mismatched replay or stride")
        out["reasons"] = data
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--games",
        type=Path,
        help="paired Tenhou hanchan used with the default discard sampling stride of four",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.folder, args.model, args.games), allow_nan=False, indent=2
        )
    )
