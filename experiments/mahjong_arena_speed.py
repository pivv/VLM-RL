"""Time the current PyTorch Mahjong self-play path, with no training or SL bots."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from experiments import mahjong_parallel as parallel
from experiments import mahjong_ppo, mahjong_recipe
from experiments.mahjong_aux_replay import narrow
from experiments.mahjong_mixed import load, policy_from_config
from play.mahjong.table import Table
from vlm_rl.envs.mahjong import wu_resident, wu_table, wu_turn, wu_wall
from vlm_rl.envs.mahjong.wt_batch import backend_settings, encode_batch, feature_backend


def speed_shard(view, seeds, *, steps, predict, rival, supervision, native=None):
    """Worker side of the benchmark. No PPO paths or rewards leave this loop."""
    resident = (
        native is None
        and bool(backend_settings()[0])
        and getattr(view, "decision_tokens", False)
    )
    if resident:
        tables = [wu_table.Lane(s, 169) for s in seeds]
        wu_wall.deal(tables)
        walls = wu_wall.WallPool()
        walls.reset(tables)
        engine = wu_table.Engine(tables, walls)
        engine.deal(tables)
    elif native is None:
        tables = [Table((), s, 169) for s in seeds]
    else:
        native.reset(seeds, lambda _: False)
        tables = list(native.tables.values())
    streams = [Random(s * 4) for s in seeds]
    encoding = playing = 0.0
    for k in range(steps):
        start = perf_counter()
        dispatch = wu_resident.Dispatch(tables) if resident and engine.cuda else None
        batch = encode_batch(
            view,
            (t.observation for t in tables),
            tables=tables if resident else None,
            dispatch=dispatch,
        )
        batch[:] = [narrow(o) for o in batch]
        encoding += perf_counter() - start
        results = predict(
            view,
            batch,
            [s.random() for s in streams],
            view.has_forecast,
            **({"dispatch": dispatch} if dispatch is not None else {}),
        )
        start = perf_counter()
        if dispatch is not None and dispatch.report is not None:
            reports = dispatch.finish(results)
            for t, row in zip(tables, results, strict=True):
                t.commit(row[0], reports.pop(id(t)))
        elif native is None:
            wu_turn.play_batch(
                [(t, row[0]) for t, row in zip(tables, results, strict=True)]
            )
        if resident:
            fresh = []
            for i, t in enumerate(tables):
                if t.phase == "end":
                    tables[i] = engine.restart(t, seeds[i] + (k + 1) * 100000)
                if t.phase != "play":
                    fresh.append(tables[i])
            if fresh:
                wu_wall.deal(fresh)
                walls.refresh(fresh)
                engine.deal(fresh)
            playing += perf_counter() - start
            continue
        for i, (t, row) in enumerate(zip(tables, results, strict=True)):
            if native is not None:
                native.play(seeds[i], t, row[0])
                continue
            if t.phase == "round":
                t.deal()
            elif t.phase == "end":
                tables[i] = Table((), seeds[i] + (k + 1) * 100000, 169)
        if native is not None:
            native.advance()
            if k + 1 < steps and any(t.phase == "end" for t in tables):
                raise ValueError(
                    "Native timing window crossed a match end. Reduce --steps."
                )
        playing += perf_counter() - start
    return [], {
        "env_steps": steps * len(seeds),
        "encoding": encoding,
        "playing": playing,
        **(native.stats if native is not None else {}),
    }


def model_for(args):
    if args.checkpoint:
        return load(args.checkpoint)
    # Only parse the existing recipe. GRP is a training reward, never an input.
    command = mahjong_recipe.command(
        "public_players_forecast_critic",
        "train",
        experiment=args.experiment,
        grp_checkpoint="unused"
        if args.experiment in mahjong_recipe.GRP_EXPERIMENTS
        else None,
    )
    _, values = mahjong_ppo.parse_args(command[4:])
    return (
        policy_from_config(mahjong_ppo.training_config(values))
        .eval()
        .requires_grad_(False)
    )


@torch.no_grad()
def forward_only(model, args, device):
    """Time only a policy/value forward on already encoded opening hands."""
    model.to(device)
    inputs = model._inputs(
        [Table((), args.seed + i, 169).observation for i in range(args.tables)]
    )
    samples = []
    for i in range(args.repeats + 1):
        start = perf_counter()
        for _ in range(args.steps):
            logits, value = model(inputs)[:2]
            if device == "cuda":
                torch.cuda.synchronize()
        if i:
            samples.append((perf_counter() - start) * 1000 / args.steps)
    if (
        not torch.isfinite(logits.max(-1).values).all()
        or not torch.isfinite(value).all()
    ):
        raise RuntimeError("invalid network output")
    return {
        "ms_per_batch": median(samples),
        "ms_per_step": median(samples) / args.tables,
        "samples_ms_per_batch": samples,
    }


def run(model, args, device, reference=None):
    model.to(device)
    decisions = []
    inference = 0.0
    differences = 0
    # Diagnostic mode adds synchronization at the two forward boundaries.
    # Keep these barriers out of the ordinary throughput measurement.
    profile = getattr(args, "profile", False)
    phases = {"prepare": 0.0, "forward": 0.0, "sample_and_return": 0.0}
    boundary = 0.0
    details = Counter()
    intervals = []

    def track(fn, name):
        # Report exclusive times. _public_memory runs inside _opponent_outputs.
        def wrapped(*a, **kw):
            if device == "cuda":
                torch.cuda.synchronize()
            intervals.append(0.0)
            before = perf_counter()
            result = fn(*a, **kw)
            if device == "cuda":
                torch.cuda.synchronize()
            duration = perf_counter() - before
            details[name] += duration - intervals.pop()
            if intervals:
                intervals[-1] += duration
            return result

        return wrapped

    def mark(phase):
        nonlocal boundary
        if device == "cuda":
            torch.cuda.synchronize()
        now = perf_counter()
        phases[phase] += now - boundary
        boundary = now

    def timed(*inputs, **kwargs):
        nonlocal inference, differences, boundary
        start = boundary = perf_counter()
        output = parallel.infer(*inputs, **kwargs)
        if profile:
            mark("sample_and_return")
        # infer() already materializes actions, values and forecasts on CPU.
        inference += perf_counter() - start
        actual = [row[0] for row in output]
        if reference is not None:
            # Keep both devices on the very same states if rounding changes a draw.
            replay = reference[len(decisions)]
            delta = sum(a != b for a, b in zip(replay, actual, strict=True))
            differences += delta
            if delta and kwargs.get("dispatch") is not None:
                # Replace the proposed bank with the reference actions.
                kwargs["dispatch"].report = None
            output = [(a, *row[1:]) for a, row in zip(replay, output, strict=True)]
        decisions.append(actual)
        return output

    # Use disjoint warm-up hands and compile the same native batch shape.
    print(f"{device} warm-up", flush=True)
    with ExitStack() as hooks:
        platform = getattr(args, "jax_tables", None)
        backend = getattr(args, "batch_features", None)
        if backend == "match":
            backend = device
        if backend == "cuda" and device == "cpu":
            backend = None  # --device both compares original CPU against CUDA
        check = getattr(args, "check_features", False) and bool(backend)
        hooks.enter_context(feature_backend(backend, check))
        if platform:
            from experiments.mahjong_jax_wt import native_tables

            if platform == "match":
                platform = "gpu" if device == "cuda" else "cpu"
            native = hooks.enter_context(native_tables(platform))
        if platform or backend or args.workers == 1:

            def collect(model, seeds, *, steps, predict=parallel.infer):
                return speed_shard(
                    model,
                    seeds,
                    steps=steps,
                    predict=predict,
                    rival=None,
                    supervision=None,
                    native=native if platform else None,
                )
        else:
            collect = hooks.enter_context(
                parallel.ParallelTables(model, args.workers, driver=speed_shard)
            ).collect
        collect(model, range(args.seed - args.tables, args.seed), steps=args.warmup)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        if profile:
            from vlm_rl.envs.mahjong import calculated_hand, wt_batch, wt_kernels

            for obj, method, label in (
                (wt_kernels, "run", "structural_kernels"),
                (wt_batch, "_prepare", "build_and_decode"),
                (model, "_opponent_outputs", "opponents"),
                (model, "_public_memory", "public_encoder"),
                (calculated_hand, "calculate", "hand_calculation"),
                (model, "_visibility", "visibility"),
            ):
                hooks.enter_context(
                    patch.object(obj, method, track(getattr(obj, method), label))
                )
            for name in (
                "draw_belief",
                "actor_table",
                "critic_table",
                "encoder",
                "critic_encoder",
                "actor_decoder.decoder",
                "critic_decoder",
                "placement_head",
                "player_forecast",
            ):
                module = dict(model.named_modules()).get(name)
                if module is not None:
                    hooks.enter_context(
                        patch.object(module, "forward", track(module.forward, name))
                    )
            hooks.enter_context(
                model.register_forward_pre_hook(lambda *_: mark("prepare"))
            )
            hooks.enter_context(model.register_forward_hook(lambda *_: mark("forward")))
        start = perf_counter()
        _, stats = collect(
            model,
            range(args.seed, args.seed + args.tables),
            steps=args.steps,
            predict=timed,
        )
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
    n = stats["env_steps"]
    report = {
        "steps": n,
        "batch_features": backend,
        "resident_tables": bool(
            backend and not platform and getattr(model, "decision_tokens", False)
        ),
        "compared_lanes": n if check else 0,
        "seconds": elapsed,
        "steps_per_second": n / elapsed,
        "inference_ms_per_batch": 1000 * inference / len(decisions),
        "encoder_worker_ms_per_step": 1000 * stats["encoding"] / n,
        "environment_worker_ms_per_step": 1000 * stats["playing"] / n,
        "non_inference_ms_per_batch": 1000 * (elapsed - inference) / len(decisions),
        "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20
        if device == "cuda"
        else None,
        "different_actions": differences if reference is not None else None,
    }
    if platform:
        report.update(
            jax_device=platform,
            **{k: v for k, v in stats.items() if k.startswith("jax_")},
        )
    if profile:
        report["exclusive_ms_per_step"] = {
            key: 1000 * value / n for key, value in details.items()
        }
        report["synchronized_ms_per_batch"] = {
            phase: 1000 * duration / len(decisions)
            for phase, duration in phases.items()
        }
    print(device, json.dumps(report), flush=True)
    return report, decisions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("both", "cpu", "cuda"), default="both")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument(
        "--experiment",
        choices=(
            "L",
            "Q",
            "R",
            "S",
            "T",
            "U",
            "V",
            "W",
            *mahjong_recipe.TABLE_EXPERIMENTS,
            "X",
        ),
        default="S",
    )
    choice.add_argument("--checkpoint", type=Path)
    p.add_argument("--tables", type=int, default=8)
    p.add_argument("--workers", type=int)
    p.add_argument("--batch-features", choices=("match", "cpu", "cuda"))
    p.add_argument(
        "--check-features",
        action="store_true",
        help="Compare every encoded field against CPU. Includes validation time.",
    )
    p.add_argument(
        "--jax-tables",
        choices=("cpu", "gpu", "match"),
        help="Use the checked WT collector. match follows the PyTorch device.",
    )
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--seed", type=int, default=1000570000)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--forward-only",
        action="store_true",
        help="Time repeated FP32 policy/value forwards with pre-encoded opening hands.",
    )
    p.add_argument(
        "--profile",
        action="store_true",
        help="Time input packing, model forward and sampling/return separately. Adds CUDA barriers.",
    )
    args = p.parse_args()
    if args.forward_only and (args.batch_features or args.jax_tables or args.profile):
        p.error("--forward-only omits rollout and feature calculation")
    if args.check_features and not args.batch_features:
        p.error("--check-features needs --batch-features")
    if args.batch_features == "cuda" and args.device == "cpu":
        p.error("CUDA features require a CUDA benchmark")
    if args.workers is None:
        args.workers = 1 if args.jax_tables or args.batch_features else 2
    if args.batch_features and args.workers != 1:
        p.error("--batch-features uses one collector for all lanes")
    if args.jax_tables and args.workers != 1:
        p.error("--jax-tables uses one collector for all lanes")
    if (
        min(
            args.workers,
            args.tables,
            args.threads,
            args.steps,
            args.warmup,
            args.repeats,
        )
        < 1
        or args.tables < args.workers
    ):
        p.error("use positive counts and at least one table per worker")
    devices = ["cpu", "cuda"] if args.device == "both" else [args.device]
    if "cuda" in devices:
        if not torch.cuda.is_available():
            p.error(
                f"CUDA unavailable in Torch {torch.__version__}. Check nvidia-smi and PYTHON_BIN. No fallback."
            )
        print("GPU", torch.cuda.get_device_name())
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model = model_for(args)
    report = {
        "model": str(args.checkpoint or args.experiment),
        "parameters": sum(p.numel() for p in model.parameters()),
        "tables": args.tables,
        "workers": args.workers,
        "threads": args.threads,
        "warmup": args.warmup,
        "seed": args.seed,
        "torch": str(torch.__version__),
    }
    print(json.dumps(report))
    decisions = None
    for device in devices:
        if args.forward_only:
            report[device] = forward_only(model, args, device)
            print(device, json.dumps(report[device]), flush=True)
            continue
        trials = [run(model, args, device, decisions) for _ in range(args.repeats)]
        report[device], decisions = sorted(trials, key=lambda t: t[0]["seconds"])[
            len(trials) // 2
        ]
        if args.repeats > 1:
            speeds = [r["steps_per_second"] for r, _ in trials]
            print(f"{device} median {median(speeds):.2f} steps/s")
            report[device]["samples_per_second"] = speeds
    if len(devices) == 2 and not args.forward_only:
        cpu, gpu = report["cpu"], report["cuda"]
        report["arena_speedup"] = cpu["seconds"] / gpu["seconds"]
        report["inference_speedup"] = (
            cpu["inference_ms_per_batch"] / gpu["inference_ms_per_batch"]
        )
        print(
            f"GPU speedup  arena {report['arena_speedup']:.2f}x  inference {report['inference_speedup']:.2f}x  different actions {gpu['different_actions']}/{gpu['steps']}"
        )
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
