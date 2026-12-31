"""One DDP process per WU collection bank for matches and VRPO practice.

GAE, PPO normalization and PRISM alignment run once in the coordinator. Only
the small targets are redistributed. The learner process owns the underlying
CUDA storage for the entire lifetime of the rank-local views.
"""

import gc
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from experiments.mahjong_wu_adam import SettlementAdam
from experiments.run_storage import atomic
from vlm_rl.envs.mahjong import wu_fast
from vlm_rl.envs.mahjong.wu_minibatch import _splits


class SparsePartition(ValueError):
    """A collective would lack a real training row on at least one rank."""


def partitions(counts, size, microbatch):
    """Same proportional sampling as DeviceBatches.batches, without dummy rows."""
    remaining = list(counts)
    schedules = [[] for _ in counts]
    for logical, _, _ in _splits(sum(counts), size):
        for k, first, last in _splits(logical, microbatch):
            total = sum(remaining)
            left = k
            for i, available in enumerate(remaining):
                take = (left * available + total // 2) // total if total else 0
                if not 0 < take <= available:
                    raise SparsePartition(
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
    # Share an index for both kinds of labels. Transfer only this shard's
    # roots, retaining the empty row on ranks with no PRISM comparison.
    lookup = ("rank_trials", "response_trials")
    data = {
        key: select(value)
        for key, value in tensors.items()
        if key not in lookup and key != "rank_index"
    }
    index = tensors.get("rank_index")
    if index is not None:
        source = index.index_select(0, ids)
        present = source != 0
        compact = present.cumsum(0, dtype=torch.int32).masked_fill_(~present, 0)
        data["rank_index"] = compact.to(local.device, non_blocking=True)
        selected = torch.cat((source.new_zeros(1), source[present]))
        for key in lookup:
            if tensors.get(key) is not None:
                data[key] = (
                    tensors[key]
                    .index_select(0, selected)
                    .to(local.device, non_blocking=True)
                )
    return local, data


def _learn(
    rank,
    world,
    device,
    parallel,
    optimizer,
    root,
    training,
    seed,
    options,
    plan,
    tensors,
):
    from experiments import mahjong_ppo as ppo
    from experiments.mahjong_wu_progress import Progress

    # Some updates may run locally between distributed ones. Always import
    # both Adam and the model. Never persist a rollout or an autograd graph.
    model = parallel.module.train(training)
    from vlm_rl.envs.mahjong.event_forecast import configure

    weights, state, event_training = torch.load(
        root / "initial.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(weights)
    configure(model, event_training)
    optimizer.load_state_dict(state)
    torch.manual_seed(seed + rank)
    report = Progress(root / "progress.json") if not rank else lambda *_a, **_kw: None
    result = ppo._optimize(
        model, optimizer, plan, parallel, report, world=world, **options, **tensors
    )
    result["ppo_timing"]["pid"] = os.getpid()
    result["ppo_timing"]["batched_grad_copy"] = getattr(
        parallel, "batched_grad_copy", False
    )
    if device.type == "cuda":
        result["ppo_timing"]["reserved_mib"] = [
            round(torch.cuda.max_memory_reserved(device) / 2**20)
        ]
    if not rank:
        torch.save((model.state_dict(), optimizer.state_dict()), root / "completed.pt")
    optimizer.zero_grad(set_to_none=True)
    return result


def _rank(rank, rendezvous, mailboxes, devices, config):
    from experiments.mahjong_mixed import policy_from_config

    torch.set_num_threads(1)
    device = devices[rank]
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_device(device)
    world = len(devices)
    dist.init_process_group(
        "nccl" if cuda else "gloo",
        init_method=rendezvous.as_uri(),
        rank=rank,
        world_size=world,
    )
    try:
        model = policy_from_config(config).to(device)
        adam = (
            SettlementAdam
            if model.rival_settlement or model.rival_shape
            else torch.optim.Adam
        )
        optimizer = adam(model.parameters())
        parallel = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if cuda else None,
            gradient_as_bucket_view=True,
            find_unused_parameters=config.get("critic_mode") == "vrpo",
            **wu_fast.ddp_options(),
        )
        (rendezvous.parent / f"{rank}.ready").touch()
        while (job := mailboxes[rank].get()) is not None:
            root = job[0]
            result = _learn(rank, world, device, parallel, optimizer, *job)
            del job
            # This acknowledgement also releases the producer's IPC lease.
            # Return unused cached blocks to collectors before their next deal.
            gc.collect()
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
            with atomic(root / f"{rank}.json") as f:
                f.write(json.dumps(result, allow_nan=False).encode())
    finally:
        dist.destroy_process_group()


class _Workers:
    def __init__(self, devices, config):
        self.devices, self.config = devices, config
        self.directory = TemporaryDirectory(prefix="wu-ranks-")
        ctx = mp.get_context("spawn")
        self.mailboxes = [ctx.SimpleQueue() for _ in devices]
        self.processes = mp.spawn(
            _rank,
            args=(Path(self.directory.name) / "init", self.mailboxes, devices, config),
            nprocs=len(devices),
            join=False,
        )

    def close(self, healthy):
        try:
            if healthy:
                for mailbox in self.mailboxes:
                    mailbox.put(None)
                deadline = perf_counter() + 30
                while not self.processes.join(timeout=1):
                    if perf_counter() > deadline:
                        raise TimeoutError("WU DDP workers failed to exit")
        finally:
            for p in self.processes.processes:
                if p.is_alive():
                    p.terminate()
                p.join()
            for mailbox in self.mailboxes:
                mailbox.close()
            self.directory.cleanup()

    def run(self, root, training, seed, options, payloads, progress, counts):
        # A large IPC message can fill the pipe before the first read. Check
        # worker startup before blocking on put if NCCL/model allocation fails.
        while not all(
            (Path(self.directory.name) / f"{i}.ready").exists()
            for i in range(len(counts))
        ):
            if self.processes.join(timeout=0.1):
                raise RuntimeError("WU DDP workers exited before startup")
        for mailbox, payload in zip(self.mailboxes, payloads, strict=True):
            mailbox.put((root, training, seed, options, *payload))
        record = root / "progress.json"
        previous = None
        files = [root / f"{i}.json" for i in range(len(counts))]
        while not all(f.exists() for f in files):
            # Re-raise a failing rank immediately instead of waiting for a file.
            if self.processes.join(timeout=0.1):
                raise RuntimeError("WU DDP workers exited before publication")
            if progress and record.exists():
                status = json.loads(record.read_text())
                now = status.pop("time")
                if now != previous:
                    previous = now
                    report = status.get("ppo", {})
                    report.update(backend="ddp", rank_rows=counts)
                    progress(status.pop("phase") + " DDP", **status)
        return [json.loads(f.read_text()) for f in files]


_pool = ContextVar("wu_ddp_session", default=None)


@contextmanager
def session():
    """Keep ranks and their compile caches only for a single fleet training run."""
    workers = []
    token = _pool.set(workers)
    healthy = False
    try:
        yield
        healthy = True
    finally:
        _pool.reset(token)
        for worker in workers:
            worker.close(healthy)


@contextmanager
def _workers(devices, config):
    workers = _pool.get() if wu_fast.enabled("PERSIST_DDP") else None
    if workers is None:
        worker = _Workers(devices, config)
        healthy = False
        try:
            yield worker, False
            healthy = True
        finally:
            worker.close(healthy)
    elif workers:
        worker = workers[0]
        if worker.devices != devices or worker.config != config:
            raise ValueError("WU DDP configuration changed within a training session")
        yield worker, True
    else:
        worker = _Workers(devices, config)
        workers.append(worker)
        yield worker, False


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
    # Tiny drills (including the pipeline check) can leave a GPU without
    # a decision. Fall back only before dispatch. Never retry a failed rank.
    practice = config.get("critic_mode") == "vrpo" and tensors["vector_targets"] is None
    counts = [len(s.rows) for s in shards]
    if sum(counts) != options["n"]:
        raise RuntimeError("WU DDP row count mismatch")
    if practice and (world < 2 or world < len(plan.replica_devices)):
        return None
    validate_devices(devices, plan.replica_devices)
    try:
        schedules = partitions(counts, options["size"], options["microbatch"])
    except SparsePartition:
        if practice:
            return None
        raise
    if progress:
        progress(f"PPO DDP {world}개 장치 준비  결정 {counts}")
    with TemporaryDirectory(prefix="wu-ddp-") as tmp:
        root = Path(tmp)
        torch.save(
            (
                policy.state_dict(),
                optimizer.state_dict(),
                getattr(policy, "event_training", None),
            ),
            root / "initial.pt",
        )
        payloads = [
            local_plan(plan, s, schedule, tensors)
            for s, schedule in zip(shards, schedules, strict=True)
        ]
        for device in devices:
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.current_stream().synchronize()
                    torch.cuda.empty_cache()
        seed = int(torch.randint(2**31, ()).item())
        with _workers(devices, config) as (workers, reused):
            results = workers.run(
                root, policy.training, seed, options, payloads, progress, counts
            )
        weights, state = torch.load(
            root / "completed.pt", map_location="cpu", weights_only=True
        )
        policy.load_state_dict(weights)
        optimizer.load_state_dict(state)
    result = min(results, key=lambda r: r["ppo_timing"]["rows_per_second"])
    timing = result["ppo_timing"]
    for key in wu_fast.TOTALS:
        if any(key in r["ppo_timing"] for r in results):
            timing[key] = sum(r["ppo_timing"].get(key, 0) for r in results)
    widths = [step[0] for rank in schedules for step in rank]
    timing.update(
        rank_batch_range=[min(widths), max(widths)],
        backend="ddp",
        rank_rows=counts,
        reused_ranks=reused,
        rank_pids=[r["ppo_timing"]["pid"] for r in results],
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
