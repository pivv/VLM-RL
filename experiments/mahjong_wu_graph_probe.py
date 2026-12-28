"""Compare inference on the same repeating WU action fixtures, outside training."""

import argparse
import gc
import json
import os
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from experiments import mahjong_wu_graph as graph
from experiments.run_storage import atomic


def played_lanes():
    """Mix full rivers and calls into the otherwise short opening fixtures."""
    from random import Random

    from play.mahjong.table import Table
    from vlm_rl.envs.mahjong.wu_table import Lane

    rng = Random(1222)
    for seed in range(1222, 1228):
        table = Table((), seed, 169)
        turn = 0
        while table.phase == "play":
            if turn % 3 == 0:
                yield Lane.from_table(table)
            table.play(rng.randrange(len(table.choices)))
            turn += 1


def fixture(arch=None, *, played=False, evidence=None):
    from experiments import mahjong_ppo as ppo
    from experiments import mahjong_recipe as recipe
    from experiments.mahjong_mixed import policy_from_config
    from experiments.mahjong_wu_args import architecture, evidence_settings
    from experiments.mahjong_wu_compat import fixtures
    from vlm_rl.envs.mahjong import vrpo, wt_batch, wu_resident, wu_table, wu_wall

    cmd = recipe.command("public_players_forecast_critic", "train", experiment="WU")
    _, args = ppo.parse_args(cmd[4:] + ["--critic-mode", "vrpo"])
    args.oracle_forecast = args.reader_ffn = args.oracle_risk = True
    args.reader_layers = 2
    args.wu_arch = architecture(arch or {})
    vars(args).update(evidence_settings(None, "vrpo", evidence))
    args.oracle_risk = args.oracle_predictor and (evidence or {}).get(
        "oracle_risk", True
    )
    torch.manual_seed(args.seed)
    model = policy_from_config(ppo.training_config(args)).eval()
    tables = [wu_table.Lane.from_table(t) for t in fixtures()]
    if played:
        tables.extend(played_lanes())
    with wt_batch.feature_backend("cpu"):
        walls = wu_wall.WallPool()
        walls.reset(tables)
        wu_table.Engine(tables, walls)
        dispatch = wu_resident.Dispatch(tables)
        dispatch.device_inputs = True
        obs = wt_batch.encode_batch(model, tables, tables=tables, dispatch=dispatch)
        return model, (*model._inputs(obs), vrpo.hands(dispatch, True))


def flags(kind):
    return {
        "actor_only": kind == "branch",
        "return_discard_risks": True,
        "predictions": kind == "normal",
        "forecast_predictions": kind == "normal",
        "action_values": kind == "normal",
        "vector_q": kind == "normal",
        "practice": kind == "practice",
    }


def capture(model, actual, kwargs, label):
    """Benchmark only an accepted graph, including after a padding rejection."""
    cache = graph.Graphs()
    cache.hits = 1
    cache.infer(model, actual, kwargs)
    if cache.padding_errors:
        print(
            f"{label}  동일 크기 재생 일치  원본 크기로 재검사",
            flush=True,
        )
        # The rejected graph may still be referenced by an assertion cycle.
        # Only the standalone probe immediately retries on another stream.
        gc.collect()
        if actual[0].is_cuda:
            torch.cuda.synchronize(actual[0].device)
        cache.infer(model, actual, kwargs)
    if not cache.slots:
        raise RuntimeError(f"{label}: No verified graph captured")
    return cache


def check_widths(cache, model, batch, kwargs):
    """Vary the three masked widths without changing real choices or prices."""
    shape = next(iter(cache.slots.values())).shape
    actual = graph.layout(batch)
    varied = list(actual)
    for i in (2, 3, 5):
        varied[i] = min(shape[i], actual[i] + 1)
    if tuple(varied) == actual:
        return None  # Exact-size fallback or no spare columns.
    other = graph.static_inputs(batch, varied)
    graph.fill(other, batch)
    replay = cache.infer(model, other, kwargs)
    if replay is None or len(cache.slots) != 1:
        raise RuntimeError("WU 가변 입력이 같은 그래프를 재사용하지 못했습니다.")
    torch.testing.assert_close(replay, model(other, **kwargs), atol=3e-3, rtol=1e-2)
    return tuple(varied)


def precision_check(model, batch, kwargs):
    """Isolate matmul precision from graph replay on identical fixture rows."""
    shape = graph.bucket(batch)
    if shape is None:
        raise ValueError("WU 검사 배치가 그래프 상한을 초과했습니다")
    static = graph.static_inputs(batch, shape)
    vis = graph.visibility(model, batch)
    padded = vis.new_empty(shape[0], shape[3], vis.size(-1))
    graph.fill((*static, padded), (*batch, vis))
    output = model(static, **kwargs, _wu_visibility=padded)
    result = graph.trim(output, len(vis), batch[2].size(1), kwargs)
    expected = model(batch, **kwargs)
    try:
        torch.testing.assert_close(result, expected, atol=3e-3, rtol=1e-2)
    except AssertionError as exc:
        head, message = graph._failure(exc, kwargs)
        return {"ok": False, "head": head, "error": message}
    return {"ok": True}


def _legacy_moments(device):
    """Previous float atomic reduction, isolated to the standalone A/B probe."""
    k = torch.arange(5.0, device=device)[:, None]
    basis = (k - torch.arange(3, device=device)).cumprod(-1)

    def moments(probability, w):
        q = probability.new_zeros((*w.shape[:-1], 5))
        return q.scatter_add_(-1, w.clamp_min(0), probability) @ basis

    return moments


def _difference(x, y):
    # Legal masks use matching -inf entries. Do not hide a mask change or NaN.
    delta = (x - y).masked_fill(x == y, 0).abs()
    return {
        "max_abs": delta.max().item(),
        "changed": (delta != 0).sum().item(),
        "outside_tolerance": (~torch.isclose(x, y, atol=1e-5, rtol=1e-5)).sum().item(),
    }


def repeat_check(model, batch, kwargs):
    """Use identical static buffers and visibility for both inference paths."""
    shape = graph.bucket(batch)
    if shape is None:
        raise ValueError("WU 검사 배치가 그래프 상한을 초과했습니다")
    vis = graph.visibility(model, batch)
    # Keep the draw features produced by CUDA capture alive for readback.
    draws = None

    def save_draws(module, inputs, output):
        nonlocal draws
        draws = output.clone()

    with model.draw_belief.register_forward_hook(save_draws):
        slot = graph.Slot(model, batch, vis, shape, kwargs)
        captured = draws
        first = slot.run(batch, vis, kwargs)[0]
        first_draws = captured.clone()
        second = slot.run(batch, vis, kwargs)[0]
        eager = slot.reference(model, batch, kwargs)[0]
        eager_draws = draws
        again = slot.reference(model, batch, kwargs)[0]
        graph._release(slot)

    n, width = batch[7].shape[:2]

    def compare(a, b, x, y):
        return {
            "actor": _difference(a, b),
            "draws": _difference(x[:n, :width], y[:n, :width]),
        }

    return {
        "eager": compare(eager, again, eager_draws, draws),
        "replay": compare(first, second, first_draws, captured),
        "cross": compare(first, eager, first_draws, eager_draws),
    }


def draw_comparison(model, batch, index):
    kw = flags("normal")
    with patch.object(model.draw_belief, "_moments", _legacy_moments(batch[0].device)):
        old = repeat_check(model, batch, kw)
    new = repeat_check(model, batch, kw)
    for mode, result in (("기존", old), ("고정", new)):
        lines = []
        for name, label in (
            ("eager", "기본 반복"),
            ("replay", "그래프 반복"),
            ("cross", "경로 간"),
        ):
            pair = result[name]
            lines.append(
                f"{label} 쯔모 {pair['draws']['max_abs']:.3g} "
                f"Actor {pair['actor']['max_abs']:.3g} ({pair['actor']['outside_tolerance']}개 초과)"
            )
        print(
            f"GPU{index} 쯔모 합산 {mode}  최대 차이  " + "  ".join(lines), flush=True
        )
    return {"legacy": old, "direct": new}


def _write(path, stats):
    with atomic(path) as f:
        f.write(json.dumps(stats, allow_nan=False, ensure_ascii=False).encode())


@torch.no_grad()
def worker(index, args):
    stats = {}
    path = args.result / f"{index}.json"
    try:
        _measure_worker(index, args, stats, partial(_write, path, stats))
    except Exception as exc:
        # spawn may terminate the other GPU immediately. Each rank publishes
        # completed timings independently, before starting its next stage.
        stats["failed"] = f"{type(exc).__name__}  {str(exc)[:1000]}"
        _write(path, stats)
        raise


def _measure_worker(index, args, stats, save):
    torch.cuda.set_device(index)
    graph.collector_precision()
    model, batch = fixture(args.arch, played=bool(args.weights), evidence=args.evidence)
    if args.weights:
        state = torch.load(args.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state["policy"], strict=True)
        del state
    model.cuda().requires_grad_(False)
    if (
        args.evidence.get("event_mask")
        or args.evidence.get("event_noise")
        or args.evidence.get("event_shuffle")
    ):
        from vlm_rl.envs.mahjong.event_forecast import configure

        configure(
            model,
            (
                args.evidence["event_mask"],
                args.evidence["event_noise"],
                args.evidence["event_shuffle"],
                1222,
            ),
        )
    batch = tuple(
        x.index_select(0, torch.arange(args.rows) % len(x)).cuda() for x in batch
    )
    if args.weights:
        print(
            f"GPU{index} 대국 이력 포함  {graph.layout(batch)} → {graph.bucket(batch)}",
            flush=True,
        )
        stats["draw_comparison"] = draw_comparison(model, batch, index)
        save()

    def measure(fn):
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(args.repeats):
            fn()
        torch.cuda.synchronize()
        return (perf_counter() - start) * 1000 / args.repeats

    for kind in ("normal", "practice", "branch"):
        actual = batch[:-1] if kind == "branch" else batch
        kwargs = flags(kind)

        if args.weights:
            try:
                torch.set_float32_matmul_precision("high")
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
                old = precision_check(model, actual, kwargs)
            finally:
                graph.collector_precision()
            new = precision_check(model, actual, kwargs)
            stats[kind + "_precision"] = {"previous": old, "current": new}
            save()
            print(
                f"GPU{index} {kind}  패딩 대조  이전 {old.get('head', '통과')}  현재 {new.get('head', '통과')}",
                flush=True,
            )
        model(actual, **kwargs)
        eager = measure(partial(model, actual, **kwargs))
        start = perf_counter()
        cache = capture(model, actual, kwargs, f"GPU{index} {kind}")
        torch.cuda.synchronize()
        shape = next(iter(cache.slots.values())).shape
        mode = "exact" if shape == graph.layout(actual) else "padded"
        cold = perf_counter() - start
        # Reuse the same graph on different lane contents and a shifted batch.
        changed = tuple(x.roll(1, 0) for x in actual)
        expected = model(changed, **kwargs)
        replay = cache.infer(model, changed, kwargs)
        torch.testing.assert_close(replay, expected, atol=3e-3, rtol=1e-2)
        precision = {}
        if kind == "normal":
            precision["q_max_abs_error"] = (
                (replay[-1] - expected[-1]).abs().max().item()
            )
            print(
                f"GPU{index} {kind}  VRPO Q 최대 절대 오차 {precision['q_max_abs_error']:.6g}",
                flush=True,
            )
        del expected, replay
        varied = check_widths(cache, model, changed, kwargs)
        if varied is not None:
            print(
                f"GPU{index} {kind}  가변 입력 {varied}  재사용 대조 통과", flush=True
            )
        fast = measure(partial(cache.infer, model, actual, kwargs))
        stats[kind] = {
            "mode": mode,
            "input_shape": graph.layout(actual),
            "captured_shape": shape,
            "verified_reuse_shape": varied,
            "padding_rejection": next(iter(cache.padding_errors.values()), None),
            **precision,
            "eager_ms": eager,
            "graph_ms": fast,
            "first_seconds": cold,
            "speedup": eager / fast,
        }
        print(
            f"GPU{index} {kind}  {mode}  {eager:.2f} → {fast:.2f} ms  {eager / fast:.2f}배  캡처·대조 {cold:.2f}초",
            flush=True,
        )
        cache.clear()
        save()
    from experiments.mahjong_wu_rolling import preview_routes
    from experiments.mahjong_wu_schedule import branch_tick, live_tick

    # Synthetic scheduling data is independent of the action fixtures.
    n = args.rows
    ids = torch.arange(n, device="cuda")
    state = torch.randint(3, (n * 2, 270), dtype=torch.int32, device="cuda")
    held = ids % 5 == 0
    owner = torch.randint(2, (n, 4), device="cuda")
    clock = ids.new_ones(())
    os.environ["WU_COLLECT_COMPILE"] = "1"
    for op, inputs in (
        (
            live_tick,
            (state, ids * 2, ids < n, held, owner == 0, ids, clock, owner, False, None),
        ),
        (branch_tick, (state, ids * 2, ids * 0, held, owner, ids, 2, clock)),
        (
            preview_routes,
            (
                state,
                ids * 2,
                torch.arange(53, device="cuda"),
                state[:n, :6].contiguous(),
                ids % 2,
                2,
                held,
            ),
        ),
    ):
        eager = measure(partial(op, *inputs))
        start = perf_counter()
        result = graph.dispatch(op, *inputs)
        torch.cuda.synchronize()
        cold = perf_counter() - start
        torch.testing.assert_close(result, op(*inputs), atol=0, rtol=0)
        fast = measure(partial(graph.dispatch, op, *inputs))
        stats[op.__name__] = {
            "eager_ms": eager,
            "compiled_ms": fast,
            "first_seconds": cold,
            "speedup": eager / fast,
        }
        print(
            f"GPU{index} {op.__name__}  {eager:.3f} → {fast:.3f} ms  {eager / fast:.2f}배  첫 실행 {cold:.2f}초",
            flush=True,
        )
        save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", type=int, default=2)
    p.add_argument("--arch", type=json.loads, default={})
    p.add_argument("--evidence", type=json.loads, default={})
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    if args.rows < 2 or args.repeats < 1:
        p.error("Need at least two rows and one repeat")
    os.environ["WU_COLLECT_STRICT"] = "1"
    torch.multiprocessing.spawn(worker, args=(args,), nprocs=args.gpus)
