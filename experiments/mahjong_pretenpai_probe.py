"""Check the hand forecasts before tenpai, with no policy or replay updates."""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from experiments.mahjong_mixed import load
from experiments.mahjong_own_forecast import score
from experiments.mahjong_parallel import ParallelTables
from vlm_rl.envs.mahjong import hand_forecast as hf
from vlm_rl.envs.mahjong import yaku_distance as yd
from vlm_rl.envs.mahjong.action_tokens import RESERVE_FIELDS, ROUTE_FIELDS

INPUTS = ("settlement", "route_han", "distances")
OUTPUTS = ("points", "han", "yaku", "all_three")


def select(paths, aux, stage=None):
    """First eligible discard per seat and hand. Stage is best attainable shanten."""
    if stage not in (None, 1, 2, 3):
        raise ValueError("use 1, 2, or 3 (including further hands)")
    out = []
    for path in paths:
        last = None
        for s in path.steps:
            o = s.obs
            if (
                o.choices[s.action, 0] != 1
                or o.choices[s.action, 1] == 1
                or (o.choices[:, 0] == 1).sum() < 2
            ):
                continue
            best = o.outcomes[:, yd.SHANTEN].min()
            if best <= 0 or (stage is not None and min(best, 3) != stage):
                continue
            target = aux.get(("forecast", id(o)))
            if target is None:
                continue
            # Each hand advances the round or changes the honba count.
            group = tuple(o.state[16:18])
            if group == last:
                continue
            last = group
            out.append((o, s.action, target))
    return out


@contextmanager
def mask(model, mode):
    """Ablate normalized features at the projection, preserving legality and labels."""
    if model.training or torch.is_grad_enabled():
        raise RuntimeError("requires frozen inference")
    with ExitStack() as stack:

        def hide(layer, columns):
            def hook(_, args):
                x = args[0].clone()
                x[..., columns] = 0
                return (x,)

            stack.callback(layer.register_forward_pre_hook(hook).remove)

        a = model.hand_observer.actions
        r = a.outcomes
        if mode == "settlement":
            hide(r.project, slice(yd.POINTS - yd.DIST, None))
        elif mode == "route_han":
            hide(r.routes, slice(1, yd.IMPROVING - yd.WIDTH, 2))
        elif mode == "distances":
            # Keep feasibility, widths, general shanten and visible bonuses.
            hide(r.project, slice(0, len(yd.YAKU)))
            hide(r.routes, slice(0, yd.IMPROVING - yd.WIDTH, 2))
            width = yd.NAGASHI - yd.STANDARD
            hide(r.extra, slice(width + 1, 2 * width))
            hide(a.route_widths, slice(1, None, 5))
        elif mode in OUTPUTS:
            # Only the actor's input projections. Do not mask raw rule data.
            p = model.actor_decoder.forecast
            fields = []
            if mode in ("points", "all_three"):
                fields.extend([hf.POINTS, hf.GROSS])
            if mode in ("han", "all_three"):
                fields.append(hf.HAN)
            if mode in ("yaku", "all_three"):
                fields.extend(range(hf.YAKU.start, hf.YAKU.stop))
                hide(p.details, slice(0, hf.FINISH.index("tsumo")))
            hide(p.project, fields)
        else:
            raise ValueError(mode)
        yield


def gradients(model, inputs, actions, targets):
    """Norms and cosines on parameters shared by all tasks, before Adam/clipping."""
    h = model.hand_observer
    params = tuple(
        p
        for module in (
            h.encoder,
            h.actions,
            h.status,
            h.tile,
            h.face,
            h.flag,
            h.source,
            h.change,
            h.risk,
            h.seats,
            h.future,
        )
        for p in module.parameters()
    )
    with ExitStack() as stack:
        for p in params:
            if not p.requires_grad:
                stack.callback(p.requires_grad_, False)
                p.requires_grad_(True)
        f = model(inputs, actor_only=True, forecast_predictions=True)[-1]
        parts = hf.losses(f, actions, targets)
        terms = {
            k: parts["forecast_" + k]
            for k in ("win", "time", "points", "han", "goal", "finish")
        }
        vec = {}
        for k, term in terms.items():
            grad = torch.autograd.grad(
                term, params, retain_graph=k != "finish", allow_unused=True
            )
            vec[k] = torch.cat(
                [
                    (g if g is not None else torch.zeros_like(p)).flatten()
                    for g, p in zip(grad, params, strict=True)
                ]
            )
    # The two yaku outputs have separate denominators in the actual training loss.
    vec["yaku"] = vec["goal"] + vec["finish"]
    norms = {k: float(g.norm()) for k, g in vec.items()}
    cos = {
        f"{a}_vs_{b}": float(vec[a].dot(vec[b]) / (norms[a] * norms[b]))
        for a, b in combinations(("points", "han", "yaku", "time"), 2)
        if norms[a] and norms[b]
    }
    return norms, cos


@torch.no_grad()
def readout(model, inputs, actions):
    logits, *_, f = model(inputs, actor_only=True, forecast_predictions=True)
    idx = (torch.arange(len(actions)), torch.as_tensor(actions))
    assert f.active[idx].all()
    chosen = f.features[idx]
    return (
        logits.softmax(-1),
        chosen,
        f.possible[idx],
        torch.cat(
            (f.logits[idx][:, hf.YAKU], f.details.finish[idx][:, :-1]), 1
        ).sigmoid(),
    )


def audit(model, samples, seed=1000953000, batch_size=64):
    if not samples or model.training or not model.independent_hand or batch_size <= 0:
        raise ValueError(
            "requires an independent hand observer in eval mode and nonempty samples"
        )
    by_mode = defaultdict(list)
    gradients_by_task = defaultdict(list)
    alignment = defaultdict(list)
    forecasts = []
    eligible = []
    labels = []
    order = np.random.default_rng(seed).permutation(len(samples))
    for i in range(0, len(order), batch_size):
        obs, actions, targets = zip(
            *(samples[j] for j in order[i : i + batch_size]), strict=True
        )
        x = model._inputs(obs)
        norms, cos = gradients(model, x, actions, targets)
        for k, v in norms.items():
            gradients_by_task[k].append(v)
        for k, v in cos.items():
            alignment[k].append(v)
        p, f, possible, y = readout(model, x, actions)
        eligible.append(possible.numpy())
        forecasts.append(f.numpy())
        labels.extend(t.result for t in targets)
        with torch.no_grad():
            for mode in (*INPUTS, *OUTPUTS):
                with mask(model, mode):
                    q, other, _, z = readout(model, x, actions)
                by_mode[mode].append(
                    torch.stack(
                        (
                            (p - q).abs().sum(-1) / 2,
                            (p.argmax(-1) != q.argmax(-1)).float(),
                            (other[:, hf.POINTS] - f[:, hf.POINTS]).abs(),
                            (other[:, hf.HAN] - f[:, hf.HAN]).abs(),
                            (y - z).abs().mean(-1),
                        ),
                        dim=1,
                    )
                )
    result = {}
    for mode, values in by_mode.items():
        tv, changes, points, han, yaku = torch.cat(values).unbind(1)
        result[mode] = {
            "mean_tv": tv.mean().item(),
            "top_changes": int(changes.sum()),
            "mean_abs_points": points.mean().item(),
            "mean_abs_han": han.mean().item(),
            "mean_abs_conditional_yaku": yaku.mean().item(),
        }
    f, y = np.concatenate(forecasts), np.array(labels)
    won = y[:, hf.WIN] == 1
    stats = {
        "win": score(won, f[:, hf.WIN]),
        "tenpai_later": score(
            np.array([s[2].when for s in samples])[order] != hf.NEVER,
            1 - f[:, hf.TIME.stop - 1],
        ),
    }
    if won.any():
        # Retained dora are known after each candidate, unlike final yaku.
        if all(
            o.candidates.shape[1] == 2 + ROUTE_FIELDS + RESERVE_FIELDS
            for o, _, _ in samples
        ):
            dora = np.array([o.candidates[a, -1] for o, a, _ in samples])[order]
            stats["kept_dora"] = {}
            for name, where in (("0", dora == 0), ("1", dora == 1), ("2+", dora >= 2)):
                ix = where & won
                if ix.any():
                    stats["kept_dora"][name] = {
                        "wins": int(ix.sum()),
                        "predicted": float(f[ix, hf.POINTS].mean()),
                        "actual": float(y[ix, hf.POINTS].mean()),
                        "predicted_han": float(f[ix, hf.HAN].mean()),
                        "actual_han": float(y[ix, hf.HAN].mean()),
                    }
        for k, name in ((hf.HAN, "han"), (hf.POINTS, "points")):
            a, b = f[won, k], y[won, k]
            stats[name] = {
                "mean": float(a.mean()),
                "std": float(a.std()),
                "actual_mean": float(b.mean()),
                "actual_std": float(b.std()),
                "rmse": float(np.sqrt(((a - b) ** 2).mean())),
                "corr": float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None,
            }

        def corr(a, b):
            return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None

        stats["han_points_corr"] = {
            label: corr(data[won, hf.HAN], data[won, hf.POINTS])
            for label, data in (("predicted", f), ("actual", y))
        }
        # Impossible routes are masked at inference. Report discrimination on
        # eligible hands separately to isolate what the predictor has learned.
        available = np.concatenate(eligible)[won]
        stats["yaku"] = {}
        for k, g in enumerate(hf.GOALS):
            j = hf.YAKU.start + k
            truth = y[won, j] > 0
            predicted = f[won, j] / np.maximum(f[won, hf.WIN], 1e-10)
            valid = available[:, k]
            stats["yaku"][g] = {
                **score(truth, predicted),
                "eligible": score(truth[valid], predicted[valid]),
                "mask_auc": score(truth, valid.astype(float)).get("auc"),
            }
    return {
        "samples": len(samples),
        "direct_han_routes": sum(
            int(np.any(o.outcomes[:, yd.WIDTH + 1 : yd.IMPROVING : 2]))
            for o, _, _ in samples
        ),
        "shanten": {
            str(k): sum(
                int(min(3, o.outcomes[:, yd.SHANTEN].min()) == k) for o, _, _ in samples
            )
            for k in range(1, 4)
        },
        "winning_samples": int(won.sum()),
        "nonzero_quotes": sum(
            int(np.any(o.outcomes[:, yd.POINTS : yd.WIDTH])) for o, _, _ in samples
        ),
        "metrics": stats,
        "sensitivity": result,
        "minibatches": len(gradients_by_task["points"]),
        "mean_grad_norm": {k: float(np.mean(v)) for k, v in gradients_by_task.items()},
        "gradient_cosine": {
            k: {
                "mean": float(np.mean(v)),
                "negative": int((np.array(v) < 0).sum()),
                "batches": len(v),
            }
            for k, v in alignment.items()
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument(
        "--by-shanten",
        action="store_true",
        help="first eligible discard per hand/seat at 1, 2, or 3+ shanten",
    )
    ap.add_argument("--matches", type=int, default=32)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--start", type=int, default=1000953000)
    args = ap.parse_args()
    if min(args.matches, args.workers) < 1:
        ap.error("matches and workers must be positive")
    torch.set_num_threads(1)
    model = load(args.checkpoint)
    stages = (1, 2, 3) if args.by_shanten else (None,)
    samples = {k: [] for k in stages}
    rounds = 0
    with ParallelTables(model, args.workers) as pool:
        for i in range(0, args.matches, 16):
            aux = {}
            paths, stats = pool.collect(
                model,
                list(range(args.start + i, args.start + min(i + 16, args.matches))),
                game_type=169,
                supervision=aux,
            )
            for k in stages:
                samples[k].extend(select(paths, aux, k))
            rounds += stats["rounds"]
            del paths, aux
    result = (
        {
            "by_shanten": {
                k: audit(model, samples[k], args.start) for k in stages if samples[k]
            }
        }
        if args.by_shanten
        else audit(model, samples[None], args.start)
    )
    result.update(
        checkpoint=str(args.checkpoint),
        start=args.start,
        workers=args.workers,
        matches=args.matches,
        rounds=rounds,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
