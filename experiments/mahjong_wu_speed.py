"""Time the actual WU PPO learner on repeated, labelled self-play decisions."""

import argparse
import gc
import json
import os
from copy import deepcopy
from dataclasses import replace
from math import isfinite
from time import perf_counter

import torch

from experiments import mahjong_ppo as ppo
from experiments import mahjong_recipe as recipe
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_wu_profile import ppo_text
from vlm_rl.envs.mahjong import wt_batch, wu_rollout
from vlm_rl.envs.mahjong.wu_minibatch import LocalParallel


def example(seed):
    # A real East-only game, not a constructed drill. Keep the linked targets,
    # rewards and old log probabilities in the same order as the collector.
    cmd = recipe.command("public_players_forecast_critic", "train", experiment="WU")
    _, args = ppo.parse_args(cmd[4:])
    torch.manual_seed(seed)
    model = policy_from_config(ppo.training_config(args)).eval()
    capture = wu_rollout.Capture()
    with wt_batch.feature_backend("cpu"):
        paths, _ = ppo.play(
            model,
            [seed],
            game_type=161,
            round_rewards=True,
            supervision={},
            compact=True,
            window=256,
            async_review=True,
            rollout_cache=capture,
        )
    bank = capture.finish(paths)
    if bank.truth is None or bank.frozen is None or bank.rewards is None:
        raise RuntimeError("WU benchmark requires linked labels and frozen decisions")
    return model, args, paths, bank


def repeated(paths, bank, device, length):
    data = replace(
        bank,
        **{
            k: getattr(bank, k).to(device)
            for k in ("data", "truth", "frozen", "rewards")
        },
    )
    rows = []
    while length:
        offset = 0
        for path in paths:
            if not path.steps:
                continue
            n = min(len(path.steps), length)
            steps = tuple(
                replace(step, obs=wu_rollout.Row(data, offset + j))
                for j, step in enumerate(path.steps[:n])
            )
            if n == len(path.steps):
                rows.append(replace(path, steps=steps))
            else:
                rows.append(
                    replace(
                        path,
                        steps=steps,
                        terminated=False,
                        truncated=True,
                        bootstrap=float(bank.frozen[offset + n, 2]),
                    )
                )
            offset += n
            length -= n
            if not length:
                return rows
    return rows


def measure(sample, devices, micro, size, steps, *, reuse=True):
    base, args, paths, bank = sample
    primary = devices[0]

    def sync():
        for dev in devices:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

    policy = deepcopy(base).to(primary)
    parallel = (
        LocalParallel(policy, device_ids=[d.index for d in devices])
        if len(devices) > 1
        else None
    )

    def run(n, limit):
        data = []
        for j, d in enumerate(devices):
            data.extend(
                repeated(paths, bank, d, n // len(devices) + int(j < n % len(devices)))
            )
        optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
        torch.manual_seed(123)
        sync()
        start = perf_counter()
        result = ppo.minibatch_update(
            policy,
            optimizer,
            data,
            1,
            limit,
            args.gae_lambda,
            supervision={},
            aux_weight=args.opponent_aux,
            call_weight=args.call_aux,
            q_weight=args.q_weight,
            value_lambda=args.value_lambda,
            rare_yaku_weight=args.rare_yaku_weight,
            microbatch=micro,
            forward=parallel,
            progress=lambda *a, **kw: None,
        )
        sync()
        elapsed = perf_counter() - start
        if not all(isfinite(v) for v in result.values() if isinstance(v, float)):
            raise ValueError("nonfinite PPO benchmark result")
        return result, elapsed

    with_replica = os.environ.get("WU_ACCUMULATE_REPLICAS")
    try:
        os.environ["WU_ACCUMULATE_REPLICAS"] = str(int(reuse))
        # Warm up forward, backward, reduction and Adam. Reset the weights,
        # moments and shuffle for the measured run.
        run(min(size, 2 * micro), size)
        policy.load_state_dict(base.state_dict())
        policy.zero_grad(set_to_none=True)
        result, seconds = run(size * steps, size)
    finally:
        if with_replica is None:
            os.environ.pop("WU_ACCUMULATE_REPLICAS", None)
        else:
            os.environ["WU_ACCUMULATE_REPLICAS"] = with_replica
    stats = result["ppo_timing"]
    return {
        "devices": len(devices),
        "accumulation": reuse,
        "microbatch": micro,
        "logical": size,
        "decisions": result["ppo_steps"],
        "seconds": seconds,
        "rows_s": result["ppo_steps"] / seconds,
        "grad_norm": result["grad_norm"],
        "replica_groups": result["ppo_replica_groups"],
        "ppo": stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1222)
    parser.add_argument("--microbatches", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()
    if (
        not 1 <= args.gpus <= torch.cuda.device_count()
        or args.steps < 1
        or not all(args.gpus <= m <= args.batch for m in args.microbatches)
    ):
        parser.error("check visible GPUs, steps and microbatches <= batch")
    os.environ["WU_DEVICE_MINIBATCH"] = "1"
    torch.set_num_threads(1)
    print(
        "WU PPO 속도 비교  CPU에서 실제 동풍전 1회와 라벨 생성 중  저장 없음",
        flush=True,
    )
    sample = example(args.seed)
    bank = sample[-1]
    print(
        f"원본 {len(bank.rows):,}결정 반복  최대 입력 폭 {bank.rows[:, 2:].max(0).tolist()}  PRISM 없음  전체 수집 뱅크 메모리 제외",
        flush=True,
    )
    devices = [torch.device("cuda", i) for i in range(args.gpus)]
    trials = []
    if not args.skip_baseline and args.gpus > 1:
        trials.extend(
            [
                (devices, False, args.microbatches[0]),
                (devices[:1], True, args.microbatches[0]),
            ]
        )
    trials.extend((devices, True, m) for m in args.microbatches)
    reference = None
    best = 0
    for devs, shared, m in trials:
        gc.collect()
        torch.cuda.empty_cache()
        print(f"GPU {len(devs)}장  전체 {m}행  복제본 누적 {shared}", flush=True)
        try:
            record = measure(sample, devs, m, args.batch, args.steps, reuse=shared)
        except torch.cuda.OutOfMemoryError:
            print(f"OOM  {m}행  이 설정 제외", flush=True)
            continue
        if not shared:
            reference = record
        elif reference and len(devs) == args.gpus and m == args.microbatches[0]:
            print(
                f"복제본 누적 전후 gradient norm {reference['grad_norm']:.6g} → {record['grad_norm']:.6g}"
                f"  처리량 {record['rows_s'] / reference['rows_s']:.2f}배",
                flush=True,
            )
        print(ppo_text(record["ppo"]))
        print(json.dumps(record, allow_nan=False), flush=True)
        best = max(best, record["rows_s"])
    if not best:
        raise RuntimeError("No PPO batch fit")
    print(
        f"최고 실측 {best:,.0f}행/s  정식 실행은 수집 메모리까지 고려해 결정",
        flush=True,
    )


if __name__ == "__main__":
    main()
