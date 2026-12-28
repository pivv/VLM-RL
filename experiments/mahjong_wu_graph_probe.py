"""Compare inference on the same repeating WU action fixtures, outside training."""

import argparse
import json
import os
from functools import partial
from pathlib import Path
from time import perf_counter

import torch

from experiments import mahjong_wu_graph as graph


def fixture(arch=None):
    from experiments import mahjong_ppo as ppo
    from experiments import mahjong_recipe as recipe
    from experiments.mahjong_mixed import policy_from_config
    from experiments.mahjong_wu_args import architecture
    from experiments.mahjong_wu_compat import fixtures
    from vlm_rl.envs.mahjong import vrpo, wt_batch, wu_resident, wu_table, wu_wall

    cmd = recipe.command("public_players_forecast_critic", "train", experiment="WU")
    _, args = ppo.parse_args(cmd[4:] + ["--critic-mode", "vrpo"])
    args.oracle_forecast = args.reader_ffn = args.oracle_risk = True
    args.reader_layers = 2
    args.wu_arch = architecture(arch or {})
    torch.manual_seed(args.seed)
    model = policy_from_config(ppo.training_config(args)).eval()
    tables = [wu_table.Lane.from_table(t) for t in fixtures()]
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


@torch.no_grad()
def worker(index, args):
    torch.cuda.set_device(index)
    graph.collector_precision()
    model, batch = fixture(args.arch)
    if args.weights:
        state = torch.load(args.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state["policy"], strict=True)
        del state
    model.cuda().requires_grad_(False)
    batch = tuple(
        x.index_select(0, torch.arange(args.rows) % len(x)).cuda() for x in batch
    )
    stats = {}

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
        del cache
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
    (args.result / f"{index}.json").write_text(json.dumps(stats, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", type=int, default=2)
    p.add_argument("--arch", type=json.loads, default={})
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    if args.rows < 2 or args.repeats < 1:
        p.error("Need at least two rows and one repeat")
    os.environ["WU_COLLECT_STRICT"] = "1"
    torch.multiprocessing.spawn(worker, args=(args,), nprocs=args.gpus)
