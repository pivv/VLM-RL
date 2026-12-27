"""One DDP process per WU collection bank, on normal match updates only.

GAE, PPO normalization and PRISM alignment run once in the coordinator. Only
the small targets are redistributed. The learner process owns the underlying
CUDA storage for the entire lifetime of the rank-local views.
"""

import json
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vlm_rl.envs.mahjong.wu_minibatch import _splits


def partitions(counts, size, microbatch):
    """Same proportional sampling as DeviceBatches._read, without dummy rows."""
    remaining = list(counts)
    schedules = [[] for _ in counts]
    for logical, _, _ in _splits(sum(counts), size):
        for k, first, last in _splits(logical, microbatch):
            total = sum(remaining)
            left = k
            for i, available in enumerate(remaining):
                take = (left * available + total // 2) // total if total else 0
                if not 0 < take <= available:
                    raise ValueError(
                        "WU DDP needs at least one decision per rank per microbatch. Use WU_DDP=0 for small runs."
                    )
                schedules[i].append((take, logical, first, last))
                remaining[i] -= take
                left -= take
                total -= available
            if left:
                raise RuntimeError("incomplete WU microbatch")
    if any(remaining):
        raise RuntimeError("incomplete WU epoch")
    return schedules


def local_plan(plan, shard, schedule, tensors):
    local = copy(plan)
    part = copy(shard)
    part.bank = SimpleNamespace(
        data=shard.bank.data, truth=shard.bank.truth, rollin=shard.bank.rollin
    )
    local.shards = [part]
    local.partition = schedule
    local.device = part.bank.data.device
    local.replica_devices = ()
    local.n = len(shard.rows)
    ids = shard.rows[:, 0].to(plan.device)
    part.rows = shard.rows.clone()
    part.rows[:, 0] = torch.arange(local.n, device=local.device)

    def select(value):
        if value is not None:
            selected = value.index_select(0, ids) if value.ndim else value
            return selected.to(local.device, non_blocking=True)

    local.reviews = select(plan.reviews)
    return local, {key: select(value) for key, value in tensors.items()}


def _rank(rank, root, mailboxes, devices, config, options, training, seed):
    from experiments import mahjong_ppo as ppo
    from experiments.mahjong_mixed import policy_from_config
    from experiments.mahjong_wu_progress import Progress

    torch.set_num_threads(1)
    device = devices[rank]
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_device(device)
    world = len(devices)
    plan, tensors = mailboxes[rank].get()
    dist.init_process_group(
        "nccl" if cuda else "gloo",
        init_method=(root / "init").as_uri(),
        rank=rank,
        world_size=world,
    )
    try:
        model = policy_from_config(config).to(device).train(training)
        optimizer = torch.optim.Adam(model.parameters())
        weights, state = torch.load(
            root / "initial.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(weights)
        optimizer.load_state_dict(state)
        parallel = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if cuda else None,
            gradient_as_bucket_view=True,
            # The one-hand reward marker is unused in normal matches.
            find_unused_parameters=config.get("critic_mode") == "vrpo",
        )
        torch.manual_seed(seed + rank)
        report = (
            Progress(root / "progress.json") if not rank else lambda *_a, **_kw: None
        )
        result = ppo._optimize(
            model, optimizer, plan, parallel, report, world=world, **options, **tensors
        )
        if cuda:
            result["ppo_timing"]["reserved_mib"] = [
                round(torch.cuda.max_memory_reserved(device) / 2**20)
            ]
        (root / f"{rank}.json").write_text(json.dumps(result, allow_nan=False))
        if not rank:
            torch.save(
                (model.state_dict(), optimizer.state_dict()), root / "completed.pt"
            )
    finally:
        dist.destroy_process_group()


def validate_devices(devices, replicas):
    """Gloo can use several banks on CPU. CUDA needs one per configured learner."""
    if len(devices) < 2 or (
        any(d.type == "cuda" for d in devices)
        and (
            len(set(devices)) != len(devices)
            or len(devices) != len(replicas)
            or set(devices) != set(replicas)
        )
    ):
        raise ValueError(
            "WU DDP needs one rollout bank per learner GPU and WU_LOCAL_INPUTS=1. "
            f"Rollout banks={list(map(str, devices))}, learners={list(map(str, replicas))}"
        )


def update(policy, optimizer, config, plan, tensors, options, progress):
    """Commit the learner and Adam state together, only after all ranks finish."""
    start = perf_counter()
    shards = plan.shards
    devices = [s.bank.data.device for s in shards]
    world = len(shards)
    validate_devices(devices, plan.replica_devices)
    counts = [len(s.rows) for s in shards]
    if sum(counts) != options["n"]:
        raise RuntimeError("WU DDP row count mismatch")
    schedules = partitions(counts, options["size"], options["microbatch"])
    if progress:
        progress(f"PPO DDP {world}개 장치 준비  결정 {counts}")
    with TemporaryDirectory(prefix="wu-ddp-") as tmp:
        root = Path(tmp)
        torch.save((policy.state_dict(), optimizer.state_dict()), root / "initial.pt")
        payloads = [
            local_plan(plan, s, schedule, tensors)
            for s, schedule in zip(shards, schedules, strict=True)
        ]
        for device in devices:
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.current_stream().synchronize()
                    torch.cuda.empty_cache()
        ctx = mp.get_context("spawn")
        mailboxes = [ctx.SimpleQueue() for _ in devices]
        seed = int(torch.randint(2**31, ()).item())
        processes = mp.spawn(
            _rank,
            args=(root, mailboxes, devices, config, options, policy.training, seed),
            nprocs=world,
            join=False,
        )
        try:
            for mailbox, payload in zip(mailboxes, payloads, strict=True):
                mailbox.put(payload)
            record = root / "progress.json"
            previous = None
            while not processes.join(timeout=1):
                if progress and record.exists():
                    status = json.loads(record.read_text())
                    now = status.pop("time")
                    if now != previous:
                        previous = now
                        # The coordinator sees only rank zero's live report.
                        report = status.get("ppo", {})
                        report.update(backend="ddp", rank_rows=counts)
                        progress(status.pop("phase") + " DDP", **status)
        finally:
            for p in processes.processes:
                if p.is_alive():
                    p.terminate()
                p.join()
            for mailbox in mailboxes:
                mailbox.close()
        results = [json.loads((root / f"{i}.json").read_text()) for i in range(world)]
        weights, state = torch.load(
            root / "completed.pt", map_location="cpu", weights_only=True
        )
        policy.load_state_dict(weights)
        optimizer.load_state_dict(state)
    result = min(results, key=lambda r: r["ppo_timing"]["rows_per_second"])
    timing = result["ppo_timing"]
    timing.update(
        backend="ddp",
        rank_rows=counts,
        reserved_mib=[
            v for r in results for v in r["ppo_timing"].get("reserved_mib", [])
        ],
        peak_mib=[p for r in results for p in r["ppo_timing"]["peak_mib"]],
    )
    result.update(
        ppo_ddp_seconds=perf_counter() - start,
        ppo_local_forward_rows=options["n"] * options["epochs"],
    )
    return result
