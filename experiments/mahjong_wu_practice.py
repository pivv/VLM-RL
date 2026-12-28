"""Bounded CPU preparation of WU opening positions. No model or GPU in helpers."""

import os
import time
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace


def groups(seeds, count, coverage=None):
    """Split consecutive drill cases and any extra yaku curriculum separately.

    A stride of eight pins each GPU to a single wait/pressure case. Contiguous
    slices cover complete case cycles. Put remainders at opposite ends to
    keep the total sizes balanced too.
    """
    n = len(seeds)
    base = bisect_left(seeds, coverage[0]) if coverage else n
    width, spare = divmod(base, count)
    bonus, remainder = divmod(n - base, count)
    result = []
    start, extra = 0, base
    for i in range(count):
        stop = start + width + (i < spare)
        end = extra + bonus + (i >= count - remainder)
        result.append(list(seeds[start:stop]) + list(seeds[extra:end]))
        start, extra = stop, end
    return result


def cpu_count(workers):
    """Share the job's CPU allowance across collectors, including each caller."""
    override = os.getenv("WU_PREP_CPUS")
    if override is not None:
        n = int(override)
        if not 1 <= n <= 16:
            raise ValueError("WU_PREP_CPUS must be 1..16 per collector")
        return n
    # Reserve CPU time for learner-side batching, checkpointing and driver work.
    return max(1, min(4, (available_cpus() - 1) // workers))


def available_cpus():
    cores = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    if cap := os.getenv("SLURM_CPUS_PER_TASK"):
        cores = min(cores, int(cap))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cores = min(cores, int(quota) // int(period))
    except OSError:
        pass
    return max(1, cores)


def _start():
    from multiprocessing import parent_process
    from threading import Thread

    import torch

    # A collector can be killed between updates. Descendants must not retain
    # the CPU pool, its RAM or the old job after a replacement is started.
    parent = parent_process()

    def watch_collector():
        parent.join()
        os._exit(0)

    Thread(target=watch_collector, daemon=True).start()
    torch.set_num_threads(1)


def executor(cpus):
    # Never fork a CUDA process. Reuse each helper across all practice stages.
    return ProcessPoolExecutor(
        max_workers=cpus - 1, mp_context=get_context("spawn"), initializer=_start
    )


def _part(seeds, options, league, flags):
    from experiments import mahjong_ppo as ppo
    from vlm_rl.envs.mahjong import wu_table
    from vlm_rl.envs.mahjong.wt_batch import feature_backend

    # Only the two drill switches and league seat rotation affect the opening.
    policy = SimpleNamespace(rank_utility=(), **flags)
    with feature_backend("cpu"):
        loaded = ppo.play(
            policy,
            seeds,
            prepare_only=True,
            rival=policy if league else None,
            **options,
        )
    tables, pending = loaded[:2]
    if pending:
        raise ValueError("practice helpers require fully dealt, single-round starts")
    for key, t in tables.items():
        lane = wu_table.Lane.from_table(t)
        # The transform closure has already been applied. There is no next deal.
        lane._state.game.wall_transform = None
        tables[key] = lane
    return loaded


def _measure_part(*task):
    start = time.perf_counter()
    r = _part(*task)
    return r, time.perf_counter() - start


def parallel(pool, cpus, request, policy, *, profile=None):
    seeds, options, league = request
    flags = {
        k: getattr(policy, k, False) for k in ("decision_tokens", "action_payments")
    }
    # Cyclic assignment aliases the four turn bands and eight-case drills.
    # Contiguous blocks distribute these costs and preserve the original order.
    width = (len(seeds) + cpus - 1) // cpus
    tasks = []
    for i in range(0, len(seeds), width):
        group = seeds[i : i + width]
        opts = options.copy()
        if (ctx := options.get("contexts")) is not None:
            opts["contexts"] = {s: ctx[s] for s in group if s in ctx}
        tasks.append((group, opts, league, flags))
    futures = [pool.submit(_measure_part, *task) for task in tasks[1:]]
    result, seconds = _measure_part(*tasks[0])
    parts = [seconds]
    join = time.perf_counter()
    for future in futures:
        other, seconds = future.result()
        parts.append(seconds)
        for dest, src in zip(result, other, strict=True):
            if isinstance(dest, list):
                dest.extend(src)
            else:
                # The last field is a Counter and sums the per-block stats.
                dest.update(src)
    if profile is not None:
        profile.update(
            part_seconds=parts,
            part_sizes=[len(task[0]) for task in tasks],
            join_seconds=time.perf_counter() - join,
        )
    return result


class StagedOpening:
    """One worker-local drill, uploaded while the learner trains on the previous shard."""

    def __init__(self, prepared, stream):
        import torch

        from vlm_rl.envs.mahjong import wu_table, wu_wall

        self.prepared = prepared
        tables, pending = prepared[:2]
        if pending or not tables:
            raise ValueError("only dealt WU drills can be staged")
        for key, t in tables.items():
            if not isinstance(t, wu_table.Lane):
                tables[key] = wu_table.Lane.from_table(t)
        walls = wu_wall.WallPool()
        walls.reset(tables.values(), device="cpu")
        engine = self.engine = wu_table.Engine(tables.values(), walls)
        # Pack only the occupied bank. Do not send a second uninitialized
        # bank or collect any decisions with the preceding policy.
        n = len(tables)
        width = engine.states.shape[1]
        pinned = torch.empty((n, width + 136), dtype=torch.int32, pin_memory=True)
        pinned[:, :width].numpy()[:] = engine.states[::2]
        pinned[:, width:].numpy()[:] = walls.data
        self.nbytes = pinned.numel() * pinned.element_size()
        with torch.cuda.stream(stream):
            self.start = torch.cuda.Event(enable_timing=True)
            self.ready = torch.cuda.Event(enable_timing=True)
            self.start.record(stream)
            rows = pinned.to(stream.device, non_blocking=True)
            engine.states = rows.new_empty((2 * n, width))
            engine.states[::2].copy_(rows[:, :width])
            walls.data = rows[:, width:].contiguous()
            engine.cuda = True
            self.ready.record(stream)

    def acquire(self):
        import torch

        engine = self.engine
        current = torch.cuda.current_stream(engine.states.device)
        self.wait_start = torch.cuda.Event(enable_timing=True)
        self.wait_end = torch.cuda.Event(enable_timing=True)
        self.wait_start.record(current)
        current.wait_event(self.ready)
        self.wait_end.record(current)
        engine.states.record_stream(current)
        engine.walls.data.record_stream(current)
        return engine

    def metrics(self):
        # The first table report already depends on this copy. Do not add
        # a host barrier to measure the prefetch.
        result = {"gpu_bytes": self.nbytes}
        if self.wait_end.query():
            result["gpu_copy_ms"] = self.start.elapsed_time(self.ready)
            result["gpu_wait_ms"] = self.wait_start.elapsed_time(self.wait_end)
        return result
