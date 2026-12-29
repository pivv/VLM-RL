"""Time the actual WU PPO learner on repeated, labelled self-play decisions."""

import argparse
import gc
import json
import os
from copy import deepcopy
from dataclasses import replace
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch.multiprocessing.spawn import ProcessRaisedException

from experiments import mahjong_ppo as ppo
from experiments import mahjong_recipe as recipe
from experiments import mahjong_wu_args as wa
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_wu_profile import ppo_text
from vlm_rl.envs.mahjong import wt_batch, wu_fast, wu_rollout
from vlm_rl.envs.mahjong.wu_minibatch import LocalParallel


def example(
    seed,
    matches=0,
    critic_mode="ppo",
    *,
    device="cpu",
    rollin=False,
    stats_out=None,
    timer=None,
    prism_batch=1024,
    architecture=None,
    evidence=None,
    reader_layers=2,
    reader_ffn=None,
    oracle_forecast=None,
    oracle_risk=True,
):
    # A real East-only game, not a constructed drill. Keep the linked targets,
    # rewards and old log probabilities in the same order as the collector.
    cmd = recipe.command("public_players_forecast_critic", "train", experiment="WU")
    _, args = ppo.parse_args(cmd[4:] + ["--critic-mode", critic_mode])
    if getattr(evidence, "input_width", None) is not None:
        args.width = evidence.input_width
    vars(args).update(wa.evidence_settings(evidence, critic_mode))
    args.oracle_forecast = (
        critic_mode == "vrpo" if oracle_forecast is None else oracle_forecast
    )
    args.reader_layers = reader_layers
    args.reader_ffn = reader_layers is not None if reader_ffn is None else reader_ffn
    args.oracle_risk = oracle_risk and args.oracle_predictor
    if architecture is not None:
        args.wu_arch = wa.architecture(architecture)
    torch.manual_seed(seed)
    model = policy_from_config(ppo.training_config(args)).to(device).eval()
    if args.event_mask or args.event_noise or args.event_shuffle:
        from vlm_rl.envs.mahjong.event_forecast import configure

        configure(model, (args.event_mask, args.event_noise, args.event_shuffle, seed))
    capture = wu_rollout.Capture()
    labels = {}
    options = {}
    if matches:
        from experiments import mahjong_grp

        options.update(
            branches_per_match=args.branches_per_match,
            branch_repeats=args.branch_repeats,
            grp_branches=True,
            grp_checkpoint=mahjong_grp.PROGRESS,
            rank_only=True,
            prism_selection=True,
            paired_walls=True,
            risk_branches=True,
            defense_prism=True,
            tactics_prism=True,
            rare_prism=True,
            review_contrasts=True,
            native_prism=True,
            prism_batch=prism_batch,
        )
    with wt_batch.feature_backend(device):
        paths, stats = ppo.play(
            model,
            range(seed, seed + max(1, matches)),
            game_type=169 if matches else 161,
            round_rewards=True,
            supervision=labels,
            **options,
            compact=True,
            window=256,
            async_review=True,
            rollout_cache=capture,
            prism_rollin=rollin,
            timer=timer,
        )
    if stats_out is not None:
        stats_out.update(stats)
    bank = capture.finish(paths)
    if bank.truth is None or bank.frozen is None or bank.rewards is None:
        raise RuntimeError("WU benchmark requires linked labels and frozen decisions")
    targets = {}
    for i, step in enumerate(s for path in paths for s in path.steps):
        for tag in ("branch", "review"):
            key = (tag, id(step.obs))
            if key in labels:
                targets.setdefault(i, {})[tag] = labels[key]
    return model, args, paths, bank, targets


def repeated(paths, bank, device, length, targets, supervision):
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
            for step in steps:
                for tag, value in targets.get(step.obs.index, {}).items():
                    supervision[tag, id(step.obs)] = value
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


def measure(
    sample,
    devices,
    micro,
    size,
    steps,
    *,
    reuse=True,
    partitions=None,
    resident_mib=0,
    rank=None,
):
    base, args, paths, bank, targets = sample
    partitions = partitions or len(devices)
    primary = devices[0]

    def sync():
        for dev in devices:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

    # Hold a per-device allocation throughout warm-up and measurement to
    # approximate the space taken by real captured games, without an IPC peer.
    held = [
        torch.empty(resident_mib * 2**20, device=d, dtype=torch.uint8) for d in devices
    ]
    policy = deepcopy(base).to(primary)
    parallel = None
    if rank is not None:
        parallel = torch.nn.parallel.DistributedDataParallel(
            policy,
            device_ids=[primary.index] if primary.type == "cuda" else None,
            gradient_as_bucket_view=True,
            find_unused_parameters=policy.central is not None,
            **wu_fast.ddp_options(),
        )
    elif len(devices) > 1:
        parallel = LocalParallel(policy, device_ids=[d.index for d in devices])

    def run(n, limit):
        data = []
        supervision = {}
        # The one-device reference must repeat/truncate the same trajectories
        # at the same boundaries as the multi-GPU runs.
        for j in range(partitions):
            length = n // partitions + int(j < n % partitions)
            data.extend(
                repeated(
                    paths, bank, devices[j % len(devices)], length, targets, supervision
                )
            )
        optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
        torch.manual_seed(123 + (rank or 0))
        sync()
        if rank is not None:
            torch.distributed.barrier()
        start = perf_counter()
        result = ppo.minibatch_update(
            policy,
            optimizer,
            data,
            1,
            limit,
            args.gae_lambda,
            supervision=supervision,
            branch_weight=args.branch_weight if targets else 0,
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
        result["prism_pairs"] = sum(k == "branch" for k, _ in supervision)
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
    stats["reserved_mib"] = [
        round(torch.cuda.max_memory_reserved(d) / 2**20)
        for d in devices
        if d.type == "cuda"
    ]
    stats["resident_mib"] = held[0].nbytes // 2**20
    stats["backend"] = (
        "ddp" if rank is not None else "local" if len(devices) > 1 else "single"
    )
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
        "prism_pairs": result["prism_pairs"],
        "ppo": stats,
    }


def _aggregate_ddp(records):
    """Critical path, including reductions in backward, with per-rank peaks."""
    result = dict(max(records, key=lambda r: r["seconds"]))
    ppo_stats = result["ppo"].copy()
    for k in ("microbatch", "logical", "decisions", "devices", "prism_pairs"):
        result[k] = sum(row[k] for row in records)
    result["rows_s"] = result["decisions"] / result["seconds"]
    result["accumulation"] = result["microbatch"] < result["logical"]
    ppo_stats["microbatch"] = result["microbatch"]
    ppo_stats["rows_per_second"] = result["rows_s"]
    for key in ("peak_mib", "reserved_mib"):
        ppo_stats[key] = [m for row in records for m in row["ppo"][key]]
    for key in wu_fast.TOTALS:
        if key in ppo_stats:
            ppo_stats[key] = sum(row["ppo"].get(key, 0) for row in records)
    result["ppo"] = ppo_stats
    return result


def _rank_speed(rank, world, device, root, payload, micro, size, steps, resident_mib):
    torch.set_num_threads(1)
    cuda = device == "cuda"
    if cuda:
        torch.cuda.set_device(rank)
    torch.distributed.init_process_group(
        "nccl" if cuda else "gloo",
        rank=rank,
        world_size=world,
        init_method=(root / "rendezvous").as_uri(),
    )
    try:
        state, args, training, *rows = payload
        model = policy_from_config(ppo.training_config(args)).eval()
        model.load_state_dict(state)
        from vlm_rl.envs.mahjong.event_forecast import configure

        configure(model, training)
        record = measure(
            (model, args, *rows),
            [torch.device("cuda", rank) if cuda else torch.device("cpu")],
            micro // world,
            size // world,
            steps,
            rank=rank,
            resident_mib=resident_mib,
        )
        (root / f"{rank}.json").write_text(json.dumps(record, allow_nan=False))
    finally:
        torch.distributed.destroy_process_group()


def measure_ddp(sample, world, micro, size, steps, resident_mib=0, device="cuda"):
    # Each worker sees a shard of equal length with a separate shuffle.
    # This isolates throughput, not distributed training on uneven games.
    if world < 2 or micro % world or size % world:
        raise ValueError("DDP benchmark requires equally sized shards")
    base, args, paths, bank, targets = sample
    paths = [
        replace(p, steps=tuple(replace(s, obs=None) for s in p.steps)) for p in paths
    ]
    payload = (base.state_dict(), args, base.event_training, paths, bank, targets)
    with TemporaryDirectory(prefix="wu-speed-") as temp:
        root = Path(temp).resolve()
        torch.multiprocessing.spawn(
            _rank_speed,
            nprocs=world,
            args=(world, device, root, payload, micro, size, steps, resident_mib),
        )
        return _aggregate_ddp(
            [json.loads((root / f"{i}.json").read_text()) for i in range(world)]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input_width", *wa.DEFAULTS, "critic_draw_gate_layer"):
        parser.add_argument("--" + key.replace("_", "-"), type=int)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1222)
    parser.add_argument("--microbatches", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--batch", type=int, default=8192)
    wa.evidence_options(parser)
    parser.add_argument("--critic-mode", choices=("ppo", "vrpo"), default="ppo")
    reader = parser.add_mutually_exclusive_group()
    reader.add_argument("--reader-layers", type=int, default=2)
    reader.add_argument(
        "--legacy-reader", dest="reader_layers", action="store_const", const=None
    )
    parser.add_argument("--reader-ffn", action=argparse.BooleanOptionalAction)
    parser.add_argument("--oracle-forecast", action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--oracle-risk", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument(
        "--matches",
        type=int,
        default=0,
        help="generate N full hanchans with PRISM (default one East game without PRISM)",
    )
    parser.add_argument(
        "--resident-mib",
        type=int,
        default=0,
        help="hold this much memory per GPU, included in reported peaks",
    )
    parser.add_argument(
        "--ddp",
        action="store_true",
        help="also benchmark one learner process per GPU on equal-size repeated shards",
    )
    parser.add_argument("--ddp-only", action="store_true", help="run only DDP trials")
    args = parser.parse_args()
    if args.ddp_only:
        args.ddp = True
    print("WU 학습 최적화", wu_fast.settings(), flush=True)
    if (
        not 1 <= args.gpus <= torch.cuda.device_count()
        or args.steps < 1
        or args.matches < 0
        or args.resident_mib < 0
        or (
            args.ddp
            and (
                args.gpus < 2
                or args.batch % args.gpus
                or any(m % args.gpus for m in args.microbatches)
            )
        )
        or not all(args.gpus <= m <= args.batch for m in args.microbatches)
    ):
        parser.error("check visible GPUs, steps and microbatches <= batch")
    os.environ["WU_DEVICE_MINIBATCH"] = "1"
    torch.set_num_threads(1)
    print(
        "WU PPO 속도 비교  CPU에서 "
        + (f"{args.matches}반장과 PRISM" if args.matches else "동풍전 1회")
        + " 라벨 생성 중  저장 없음",
        flush=True,
    )
    arch = {
        k: vars(args)[k]
        for k in (*wa.DEFAULTS, "critic_draw_gate_layer")
        if vars(args)[k] is not None
    }
    sample = example(
        args.seed,
        args.matches,
        args.critic_mode,
        architecture=arch or None,
        evidence=args,
        reader_layers=args.reader_layers,
        reader_ffn=args.reader_ffn,
        oracle_forecast=args.oracle_forecast,
        oracle_risk=args.oracle_risk,
    )
    print(
        f"WU {args.critic_mode}  {sum(p.numel() for p in sample[0].parameters()):,} parameters  입력 {sample[1].width}  {wa.architecture(arch)}  34패 합류 층수 {args.reader_layers or '기존 별도 보정'}  FFN {sample[1].reader_ffn}",
        flush=True,
    )
    bank, targets = sample[-2:]
    pairs = sum("branch" in labels for labels in targets.values())
    print(
        f"원본 {len(bank.rows):,}결정 반복  최대 입력 폭 {bank.rows[:, 2:].max(0).tolist()}  PRISM {pairs}지점  수집 메모리 모사 {args.resident_mib:,} MiB/GPU (최대 할당에 포함)",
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
    if args.ddp_only:
        trials.clear()
    if args.ddp:
        trials.extend((devices, None, m) for m in args.microbatches)
    reference = None
    best = 0
    for devs, shared, m in trials:
        gc.collect()
        torch.cuda.empty_cache()
        ddp = shared is None
        mode = "DDP" if ddp else f"복제본 누적 {shared}"
        print(f"GPU {len(devs)}장  전체 {m}행  {mode}", flush=True)
        try:
            if ddp:
                record = measure_ddp(
                    sample, len(devs), m, args.batch, args.steps, args.resident_mib
                )
            else:
                record = measure(
                    sample,
                    devs,
                    m,
                    args.batch,
                    args.steps,
                    reuse=shared,
                    partitions=args.gpus,
                    resident_mib=args.resident_mib,
                )
        except ProcessRaisedException as exc:
            if "OutOfMemoryError" not in str(exc) and "CUDA out of memory" not in str(
                exc
            ):
                raise
            print(f"DDP OOM  {m}행  이 설정 제외", flush=True)
            continue
        except torch.cuda.OutOfMemoryError:
            print(f"OOM  {m}행  이 설정 제외", flush=True)
            continue
        if shared is False:
            reference = record
        elif (
            shared
            and reference
            and len(devs) == args.gpus
            and m == args.microbatches[0]
        ):
            print(
                f"복제본 누적 전후 gradient norm {reference['grad_norm']:.6g} → {record['grad_norm']:.6g}"
                f"  처리량 {record['rows_s'] / reference['rows_s']:.2f}배",
                flush=True,
            )
        print(ppo_text(record["ppo"]))
        print(
            f"PRISM 학습 쌍 {record['prism_pairs']:,}개  최대 예약 {record['ppo']['reserved_mib']} MiB"
        )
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
