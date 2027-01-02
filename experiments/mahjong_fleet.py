"""One WT learner, local or remote rollout workers. No model-side distributed state."""

import argparse
import gc
import io
import os
import pickle
import subprocess
import sys
import time
import zlib
from contextlib import ExitStack, contextmanager
from multiprocessing.connection import Connection, Pipe
from pathlib import Path
from traceback import format_exc

import torch

from experiments import mahjong_ppo as ppo
from experiments import mahjong_recipe as recipe
from experiments import mahjong_recovery as recovery
from experiments import mahjong_shard as shard
from experiments import mahjong_wu_graph as graph
from experiments import mahjong_wu_practice as practice
from experiments import mahjong_wu_scale as scale
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_parallel import keys, merge
from experiments.mahjong_wu_args import (
    MICRO_BATCH,
    MICRO_BATCHES,
    policy_flags,
    policy_options,
)
from experiments.mahjong_wu_progress import Progress, background_reports
from experiments.rollout_pool import Pool, lock
from experiments.run_storage import atomic, digest
from vlm_rl.envs.mahjong import latency, wu_rollout
from vlm_rl.envs.mahjong.wt_batch import feature_backend


class ShardReader(pickle.Unpickler):
    # Only locally generated, trusted training data should be on the volume.
    # Restrict result reconstruction to the rollout schema and NumPy buffers.
    def find_class(self, module, name):
        allowed = {
            "vlm_rl.rollout": {"Rollout", "PolicyStep"},
            "vlm_rl.envs.mahjong.policy": {"Encoded"},
            "vlm_rl.envs.mahjong.hand_forecast": {"Target"},
            "experiments.mahjong_counterfactual": {"Comparison"},
            "numpy": {"ndarray", "dtype"},
            "numpy._core.numeric": {"_frombuffer"},
            "numpy.core.numeric": {"_frombuffer"},
            "numpy._core.multiarray": {"_reconstruct", "scalar"},
            "numpy.core.multiarray": {"_reconstruct", "scalar"},
        }
        if name not in allowed.get(module, ()):
            raise pickle.UnpicklingError(f"unknown rollout field {module}.{name}")
        return super().find_class(module, name)


def pack(
    job,
    seeds,
    paths,
    stats,
    supervision,
    *,
    columns=False,
    zstd=False,
    device_rows=False,
    device_rewards=False,
    linked=False,
):
    started = time.perf_counter()
    compressor = (
        shard.zstd.ZstdCompressor(level=1) if columns and zstd and shard.zstd else None
    )
    # Limit the pickle memo and decompression buffer to a few trajectories.
    # A thousand hanchans in one pickle can exceed the worker's host RAM.
    data = io.BytesIO()

    def write(block, *, body=False):
        raw = pickle.dumps(block, protocol=5)
        chunk = (
            compressor.compress(raw) if body and compressor else zlib.compress(raw, 1)
        )
        data.write(len(chunk).to_bytes(8, "little"))
        data.write(chunk)

    header = (job, seeds, stats, len(paths))
    codec = ("device-" if device_rows else "") + ("zstd" if compressor else "zlib")
    write((*header, codec) if columns else header)
    for start in range(0, len(paths), 32):
        group = paths[start : start + 32]
        labels = [
            (
                getattr(supervision.get(("forecast", id(s.obs))), "yaku_review", ()),
                supervision.get(("branch", id(s.obs))),
            )
            if linked
            else tuple(supervision.get(k) for k in keys(s.obs))
            for path in group
            for s in path.steps
        ]
        write(
            shard.encode(
                group, labels, device_rows=device_rows, device_rewards=device_rewards
            )
            if columns
            else (group, labels),
            body=True,
        )
    if columns:
        write(time.perf_counter() - started)
    return data.getvalue()


def unpack(data, job, seeds, supervision, *, bank=None):
    stream = io.BytesIO(data) if isinstance(data, bytes) else data

    def read(decompress=zlib.decompress):
        size = int.from_bytes(stream.read(8), "little")
        return ShardReader(io.BytesIO(decompress(stream.read(size)))).load()

    generation, received, stats, count, *codec = read()
    decompress = zlib.decompress
    if bank is not None:
        if codec not in (["device-zlib"], ["device-zstd"]):
            raise ValueError("expected device rollout metadata")
        codec = [codec[0].removeprefix("device-")]
    offset = 0
    if codec == ["zstd"]:
        decompress = shard.zstd.ZstdDecompressor().decompress
    elif codec and codec != ["zlib"]:
        raise ValueError("unknown rollout codec")
    if generation != job or received != seeds:
        raise ValueError("stale policy or incorrect rollout seeds")
    paths = []
    for _ in range(0, count, 32):
        block = read(decompress)
        group, labels = (
            shard.decode(*block, bank=bank, offset=offset) if codec else block
        )
        offset += len(labels)
        for s, row in zip((s for p in group for s in p.steps), labels, strict=True):
            if bank is not None and bank.truth is not None:
                review, pair = row
                if review:
                    supervision["review", id(s.obs)] = review
                if pair is not None:
                    supervision["branch", id(s.obs)] = pair
                continue
            for k, v in zip(keys(s.obs), row, strict=True):
                if v is not None:
                    supervision[k] = v
        paths.extend(group)
    if codec:
        stats["shard_pack_seconds"] = read()
    if bank is not None and offset != len(bank.rows):
        raise ValueError("invalid device row count")
    if len(paths) != count or stream.read(1):
        raise ValueError("invalid rollout length")
    return paths, stats


def prism_after_play(workers):
    """Wall time left draining trials after the last local worker entered PRISM."""
    if not workers or not all(
        "prism_end_ns" in w and "prism_begin_ns" in w for w in workers
    ):
        return None
    return (
        max(w["prism_end_ns"] for w in workers)
        - max(w["prism_begin_ns"] for w in workers)
    ) / 1e9


class Runtime:
    def __init__(self, options, poll=None, *, publish=None):
        self.opts = options
        self.probe_shards = (
            options.shards if getattr(options, "role", None) == "probe" else 0
        )
        self.pool = Pool(options.out / "rollouts")
        self.poll = poll
        self.links = getattr(poll, "links", {})
        self.progress = Progress(options.out / "learner-progress.json", publish=publish)
        self.ppo_microbatch = getattr(options, "ppo_microbatch", MICRO_BATCH)
        self.normal_ppo = getattr(options, "normal_ppo", "original")
        self.practice_minibatch = getattr(options, "practice_minibatch", None)

    def configure(self, policy, config, begin):
        self.config = config
        if getattr(self.opts, "until_rounds", None):
            from experiments.mahjong_wu_review import committed

            rows = committed(self.opts.out / "metrics.jsonl", max(0, begin - 1))
            if any(r.get("metrics_incomplete") or "rounds" not in r for r in rows):
                raise ValueError("--until-rounds requires a complete settlement count")
            self.rounds_seen = sum(r["rounds"] for r in rows)
            if self.rounds_seen >= self.opts.until_rounds:
                return False
        self.device_rows = bool(
            self.links
            and config.get("wu_tables")
            and not config.get("aux_replay")
            and os.environ.get("WU_GPU_ROLLOUT", "auto") != "0"
            and (
                (self.opts.device == "cuda" and config.get("batch_features") == "cuda")
                or os.environ.get("WU_GPU_ROLLOUT") == "1"
            )
        )
        if self.device_rows and self.opts.device == "cuda":
            self.device_rows = all(
                torch.cuda.can_device_access_peer(0, i)
                for i in range(1, len(self.links))
            )
        if config.get("prism_rollin") and not self.device_rows:
            raise ValueError(
                "WU roll-in needs device IPC, peer access and no auxiliary replay"
            )
        if config.get("critic_mode") == "vrpo" and not self.device_rows:
            raise ValueError(
                "VRPO requires WU device IPC, peer access and no auxiliary replay"
            )
        if config.get("wu_tables"):
            print(
                "수집 입력 전송",
                "장치 IPC" if self.device_rows else "CPU 압축",
                "연습 사전 준비",
                "켜짐"
                if self.links and os.getenv("WU_PREFETCH", "1") != "0"
                else "꺼짐",
                f"수집기당 연습 CPU 최대 {practice.cpu_count(len(self.links))}개"
                if self.links and os.getenv("WU_PREFETCH", "1") != "0"
                else "",
                flush=True,
            )
        if self.device_rows and self.opts.device == "cuda":
            self.review_batch = scale.review_batch(
                self.ppo_microbatch, self.opts.learner_gpus
            )
        self.forward = None
        if self.opts.learner_gpus > 1:
            # LocalParallel provides DDP's device list and runs local updates.
            if (
                config.get("wu_tables")
                and os.getenv("WU_DDP") == "1"
                and (
                    not self.device_rows
                    or self.opts.shards != self.opts.learner_gpus
                    or os.getenv("WU_LOCAL_INPUTS") == "0"
                    or os.getenv("WU_DEVICE_MINIBATCH") == "0"
                )
            ):
                raise ValueError(
                    "WU_DDP requires IPC and one resident rollout shard per learner GPU"
                )
            from vlm_rl.envs.mahjong.wu_minibatch import LocalParallel

            self.forward = LocalParallel(
                policy, device_ids=list(range(self.opts.learner_gpus))
            )
        return self.opts.until is None or begin <= self.opts.until

    def recover(self, out):
        data = recovery.recover(out)
        # Only committed updates survive a restart. A new set of local IPC
        # banks can use another rank count once the saved prefix is verified.
        if data["rollout_shards"] != self.opts.shards and (
            scale.elastic_workers(data["config"].get("wu_packing", ""))
            != data["rollout_shards"]
            or scale.elastic_workers(getattr(self.opts, "wu_packing", ""))
            != self.opts.shards
            or self.opts.workers != self.opts.shards
            or self.opts.learner_gpus != self.opts.shards
        ):
            raise ValueError("keep --shards fixed when changing the worker count")
        # The same persistent volume may have another mount point on a replacement host.
        data["config"]["out"] = str(out)
        print(f"Resuming after committed update {data['iteration']}", flush=True)
        return data

    def commit(self, out, state, league, *, before_publish=None):
        started = time.perf_counter()
        state["rollout_shards"] = self.opts.shards
        cfg = state["config"]
        arena_name = None
        if cfg.get("wu_tables"):
            from experiments.mahjong_wu_evaluation import (
                checkpoint_name,
                trio_checkpoints,
            )

            tables, drills = cfg["wu_tables"], cfg.get("wu_drills", 1)
            step = state["iteration"]
            options = scale.plan_options(cfg)
            arena_name = checkpoint_name(tables, drills, step, **options)
            name = arena_name
            if not name:
                trio = trio_checkpoints(tables, drills, **options).get(step)
                if trio:
                    name = trio.model
            if name:
                # Readers only use exports up to the latest committed iteration.
                folder = out / "models"
                folder.mkdir(exist_ok=True)
                with atomic(folder / name) as stream:
                    torch.save({"config": cfg, "policy": state["policy"]}, stream)
                print(f"학습 단계 모델 저장  {folder / name}", flush=True)
        exported = time.perf_counter()

        def saved(timing):
            if before_publish:
                before_publish(
                    dict(
                        timing,
                        model_export_seconds=exported - started,
                        checkpoint_seconds=time.perf_counter() - started,
                    )
                )

        recovery.commit(
            out, state, league, before_publish=saved, retain_grp=bool(arena_name)
        )
        if getattr(self.opts, "until_rounds", None):
            return self.rounds_seen >= self.opts.until_rounds
        return self.opts.until is not None and state["iteration"] >= self.opts.until

    def prefetch(self, args, index, games):
        if (
            not self.links
            or os.getenv("WU_PREFETCH", "1") == "0"
            or (self.opts.until is not None and index > self.opts.until)
        ):
            return
        request = ppo.next_practice(args, index, games)
        if not request:
            return
        self.queue_practice(request)

    def queue_practice(self, request):
        seeds, options, league = request
        count = min(len(seeds), self.opts.shards)
        if count != len(self.links):
            return
        groups = practice.groups(seeds, count, options.get("coverage"))
        for i, pipe in self.links.items():
            group = groups[i]
            pipe.send((group, practice_options(options, group), league))

    def collect(self, policy, seeds, *, supervision, rival, **kwargs):
        seeds = list(seeds)
        count = min(self.opts.shards, len(seeds))
        drill = self.config.get("wu_tables") and kwargs.get("single_round")
        groups = (
            practice.groups(seeds, count, kwargs.get("coverage"))
            if drill
            else [seeds[i::count] for i in range(count)]
        )
        if self.config.get("wu_tables"):
            key = "practice_prism_batch" if drill else "prism_batch"
            if width := getattr(self.opts, key, None):
                kwargs["prism_batch"] = width
            stage = "practice" if drill else "normal"
            if cap := getattr(self.opts, f"{stage}_tables_per_gpu", None):
                kwargs[f"{stage}_limit"] = cap
        # All workers use one immutable policy and rival snapshot. No league
        # checkpoint is selected on a worker and no PPO steps happen in flight.
        plan = {
            "config": self.config,
            "policy": policy.state_dict(),
            "event_training": getattr(policy, "event_training", None),
            "rival": None if rival is None else rival.state_dict(),
            "groups": groups,
            "device_rows": getattr(self, "device_rows", False),
            "columns": getattr(self, "device_rows", False)
            or bool(self.config.get("wu_tables"))
            and os.getenv("WU_SHARD_COLUMNS", "1") != "0",
            "zstd": shard.zstd is not None,
            "options": kwargs,
            "check": self.opts.check_features,
        }
        # The learner and collector are different CUDA processes on the
        # same cards. Relinquish idle blocks only at the handover, never
        # between rollout batches or PPO minibatches.
        learner_mib = []
        if getattr(self.opts, "device", None) == "cuda":
            torch.cuda.empty_cache()
            if plan["device_rows"]:
                # Sample before any new banks arrive. Live allocations from
                # the previous update cannot be reclaimed by empty_cache().
                learner_mib = [
                    round(torch.cuda.memory_allocated(i) / 2**20) for i in range(count)
                ]
        publish = time.perf_counter()
        meta = self.pool.publish(lambda f: torch.save(plan, f), count, self.opts.lease)
        published = time.perf_counter()
        pieces = [None] * count
        transfers = [None] * count
        started = time.perf_counter()
        load = 0.0

        def receive(index, file):
            nonlocal load
            before = time.perf_counter()
            # The shard schema is acyclic. Avoid scanning the entire growing
            # set of live rollouts on every higher-generation collection.
            enabled = gc.isenabled()
            try:
                if plan["columns"]:
                    gc.disable()
                bank = None
                if plan["device_rows"]:
                    bank = wu_rollout.accept(
                        self.links[index], meta["job"], index, self.opts.timeout
                    )
                handover = time.perf_counter()
                with file.open("rb") as stream:
                    pieces[index] = unpack(
                        stream, meta["job"], groups[index], supervision, bank=bank
                    )
            finally:
                if enabled:
                    gc.enable()
            unpacked = time.perf_counter()
            transfers[index] = {
                "arrived_seconds": before - published,
                "ipc_seconds": handover - before,
                "unpack_seconds": unpacked - handover,
                "mib": file.stat().st_size / 2**20,
            }
            load += unpacked - before

        try:
            files = self.pool.wait(
                meta,
                self.opts.timeout,
                self.poll,
                ready=receive,
                signals=self.links if plan["device_rows"] else None,
            )
            size = sum(path.stat().st_size for path in files)
        except RuntimeError as exc:
            if learner_mib and "CUDA out of memory" in str(exc):
                exc.add_note(
                    f"수집 시작 시 학습기 PID {os.getpid()}  GPU별 할당(MiB) {learner_mib}"
                )
            raise
        finally:
            self.pool.close(meta)
        # Worker completion order never changes PPO shuffling or replay IDs.
        paths = [p for group, _ in pieces for p in group]
        stats = [metrics for _, metrics in pieces]
        profiles = [s.pop("collector_latency", {}) for s in stats]
        packing = [s.pop("shard_pack_seconds", 0.0) for s in stats]
        late = [s.pop("prefetch_overrun", 0.0) for s in stats]
        ready = [s.pop("collector_completed_ns", None) for s in stats]
        tails = [s.pop("prism_tail_seconds", 0.0) for s in stats]
        workers = [s.pop("worker_timing", {}) for s in stats]
        result = merge(stats)
        if getattr(self.opts, "until_rounds", None):
            # Includes each drill exactly once. PRISM simulations are separate.
            self.rounds_seen += result["rounds"]
            result["rounds_cumulative"] = self.rounds_seen
        if learner_mib:
            result["learner_pid"] = os.getpid()
            result["learner_before_collect_mib"] = learner_mib
        if self.config.get("wu_tables"):
            result["publish_seconds"] = published - publish
            for j, w in enumerate(workers):
                w.update(
                    transfers[j] or {},
                    shard=j,
                    pack_seconds=packing[j],
                    prism_tail_seconds=tails[j],
                    prefetch_late_seconds=late[j],
                )
                if self.links and all(ready):
                    w["finish_lag_seconds"] = (ready[j] - min(ready)) / 1e9
            result["workers_timing"] = workers
            result["setup_max_seconds"] = max(w.get("init_seconds", 0) for w in workers)
            result["prefetch_max_seconds"] = max(
                w.get("prep_seconds", 0) for w in workers
            )
        # Only compare monotonic clocks on a shared host. Trials already
        # co-scheduled with play are included in the live collection time.
        if self.links and (tail_seconds := prism_after_play(workers)) is not None:
            result["prism_after_play_seconds"] = tail_seconds
        if self.links and all(ready):
            result["collector_finish_spread_seconds"] = (max(ready) - min(ready)) / 1e9
        if any(tails):
            result["prism_tail_max_seconds"] = max(tails)
        if result.get("prefetch_hits"):
            result["prefetch_late_max_seconds"] = max(late)
            for key in ("gpu_wait_ms", "gpu_copy_ms"):
                values = [w["prep"][key] for w in workers if key in w.get("prep", {})]
                if values:
                    result["prefetch_" + key] = max(values)
            result["prefetch_on_time_workers"] = sum(n == 0 for n in late)
        result["shard_wait_seconds"] = time.perf_counter() - started - load
        result["shard_load_seconds"] = load
        result["shard_pack_max_seconds"] = max(packing)
        result["shard_mib"] = size / 2**20
        if any(profiles):
            result["collector_latency"] = profiles
        return paths, result


def practice_options(options, group):
    keys = (
        "game_type",
        "start",
        "round_rewards",
        "shuffle_opening",
        "suit_swap",
        "drill_block",
        "call_offset",
        "riichi_offset",
        "coverage",
        "shape_pass",
        "single_round",
        "focus_only",
    )
    selected = {k: options.get(k) for k in keys}
    ctx = options.get("contexts")
    selected["contexts"] = (
        {s: ctx[s] for s in group if s in ctx} if ctx is not None else None
    )
    return selected


def prepare(models, request):
    group, options, league = request
    if models.get("policy") is None:
        return
    start = time.perf_counter()
    profile = {}
    backend = models["config"].get("batch_features")
    if models.get("practice_pool") is not None and backend and len(group) >= 32:
        prepared = practice.parallel(
            models["practice_pool"],
            models["practice_cpus"],
            request,
            models["policy"],
            profile=profile,
        )
    else:
        with feature_backend("cpu" if backend == "cuda" else backend, False):
            prepared = ppo.play(
                models["policy"],
                group,
                prepare_only=True,
                rival=models["policy"] if league else None,
                **options,
            )
    elapsed = time.perf_counter() - start
    if not profile:
        profile.update(
            part_sizes=[len(group)], part_seconds=[elapsed], join_seconds=0.0
        )
    if (
        backend == "cuda"
        and getattr(models["policy"], "decision_tokens", False)
        and group
        and not prepared[1]
    ):
        if "practice_stream" not in models:
            models["practice_stream"] = torch.cuda.Stream()
        prepared = practice.StagedOpening(prepared, models["practice_stream"])
    models["prep_timing"] = profile
    models["prepared"] = (
        request,
        prepared,
        time.perf_counter() - start,
        time.monotonic_ns(),
    )


def execute(ticket, device, models, native):
    # A renewed lease has a different token. A late worker can never overwrite
    # the replacement worker's progress record.
    def diagnostics():
        fields = {}
        if device == "cuda":
            if "WU_WORKER_INDEX" in os.environ:
                fields["gpu_index"] = torch.cuda.current_device()
            fields["cuda_mib"] = [
                int(measure() / 2**20)
                for measure in (
                    torch.cuda.memory_allocated,
                    torch.cuda.memory_reserved,
                )
            ]
        if (timer := latency.current()) and timer.phase:
            fields["latency"] = timer.snapshot()
        return fields

    assigned = time.monotonic_ns()
    report = Progress(
        ticket.folder / f"{ticket.token}.progress",
        diagnostics,
        publish=models.get("progress_writer"),
    )
    report("정책과 대국 설정 로드")
    if models.get("job") != ticket.meta["job"]:
        path = ticket.folder / "plan"
        if digest(path) != ticket.meta["sha256"]:
            raise ValueError("rollout plan checksum mismatch")
        plan = torch.load(path, map_location="cpu", weights_only=True)
        cfg = plan["config"]
        if cfg["device"] != device:
            raise ValueError("worker device does not match the training run")
        for name in ("policy", "rival"):
            weights = plan.pop(name)
            if weights is None:
                models[name] = None
            else:
                if models.get(name) is None or models.get("config") != cfg:
                    models[name] = (
                        policy_from_config(cfg).to(device).eval().requires_grad_(False)
                    )
                models[name].load_state_dict(weights)
        from vlm_rl.envs.mahjong.event_forecast import configure

        configure(models["policy"], plan.get("event_training"))
        models.update(plan, job=ticket.meta["job"])
    cfg = models["config"]
    kw = dict(models["options"])
    if isinstance(kw["grp_checkpoint"], (tuple, list)):
        name, sha = kw["grp_checkpoint"]
        kw["grp_checkpoint"] = str(ticket.pool.root.parent / Path(name).name), sha
    if cfg.get("jax_tables") and kw["start"] == "normal":
        kw["native"] = native(cfg["jax_tables"])
    group = models["groups"][ticket.index]
    supervision = {}
    report("탁 초기화", current=0, total=len(group))
    capture = (
        wu_rollout.Capture(
            check=models["check"] or os.getenv("WU_CHECK_LINKS") == "1",
            ipc=device == "cuda",
            review=kw.get("start") == "normal"
            and kw.get("prism_selection")
            and kw.get("branches_per_match")
            and os.getenv("WU_REUSE_REVIEW", "1") != "0",
        )
        if models.get("device_rows")
        else None
    )
    profile = models.pop("prep_timing", {})
    request, prepared, elapsed, ready_ns = models.pop("prepared", (None, None, 0, 0))
    if request is not None and request != (
        group,
        practice_options(kw, group),
        models["rival"] is not None,
    ):
        prepared = None
    loaded = time.monotonic_ns()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with (
        feature_backend(cfg.get("batch_features"), models["check"]),
        latency.collect() as timer,
    ):
        if device == "cuda":
            timer.cuda_device = torch.cuda.current_device()
        paths, stats = ppo.play(
            models["policy"],
            group,
            supervision=supervision,
            rival=models["rival"],
            progress=report,
            timer=timer,
            prepared=prepared,
            rollout_cache=capture,
            **kw,
        )
    played = time.monotonic_ns()
    if device == "cuda":
        torch.cuda.empty_cache()
    if isinstance(prepared, practice.StagedOpening):
        profile.update(prepared.metrics())
        stats["prefetch_gpu_tables"] = len(group)
    if prepared is not None:
        stats["prefetch_hits"] = len(group)
        stats["prefetch_worker_seconds"] = elapsed
        # Local children share the monotonic clock. No cross-node comparison.
        stats["prefetch_overrun"] = max(
            0, (ready_ns - ticket.meta["published_ns"]) / 1e9
        )
    worker = stats["worker_timing"] = timer.details
    worker.update(
        tables=len(group),
        load_seconds=(loaded - assigned) / 1e9,
        play_seconds=(played - loaded) / 1e9,
        prep_seconds=elapsed,
        prep=profile,
        prefetch="hit"
        if prepared is not None
        else "miss"
        if request
        else "inline"
        if kw.get("single_round")
        else "none",
    )
    if os.getenv("WU_LINK_FD") and "published_ns" in ticket.meta:
        worker["pickup_seconds"] = max(
            0.0, (assigned - ticket.meta["published_ns"]) / 1e9
        )
        if prepared is not None:
            worker["prefetch_slack_seconds"] = (
                ticket.meta["published_ns"] - ready_ns
            ) / 1e9
    bank = (
        capture.finish(paths, supervision=supervision) if capture is not None else None
    )
    if bank is not None:
        if bank.truth is not None and capture.check:
            from vlm_rl.envs.mahjong import wu_link

            wu_link.validate(bank.truth, paths, supervision)
        stats["device_rows"] = len(bank.rows)
        stats["device_mib"] = (
            bank.data.nbytes
            + (
                bank.rollin.data.nbytes + bank.rollin.frozen.nbytes
                if bank.rollin is not None
                else 0
            )
            + (bank.truth.nbytes if bank.truth is not None else 0)
            + (bank.frozen.nbytes if bank.frozen is not None else 0)
            + (bank.rewards.nbytes if bank.rewards is not None else 0)
            + (bank.grp.nbytes if bank.grp is not None else 0)
        ) / 2**20
        worker.update(
            input_mib=bank.data.nbytes / 2**20, rollout_mib=stats["device_mib"]
        )
        if device == "cuda":
            # Only fixed-size input blocks cross IPC. Make temporary storage
            # available to the learner before it assembles its private bank.
            before = time.perf_counter()
            torch.cuda.empty_cache()
            worker.update(
                handoff_release_seconds=time.perf_counter() - before,
                handoff_allocated_mib=torch.cuda.memory_allocated() / 2**20,
                handoff_reserved_mib=torch.cuda.memory_reserved() / 2**20,
            )
    worker.update(finish_seconds=(time.monotonic_ns() - played) / 1e9)
    if device == "cuda":
        worker.update(
            peak_mib=max(
                [torch.cuda.max_memory_allocated() / 2**20]
                + [r["peak_mib"] for r in timer.completed.values()]
            ),
            peak_reserved_mib=max(
                [torch.cuda.max_memory_reserved() / 2**20]
                + [r["reserved_mib"] for r in timer.completed.values()]
            ),
        )
    stats["collector_latency"] = timer.completed
    stats["collector_completed_ns"] = time.monotonic_ns()
    report(
        "수집 결과 압축",
        tables=len(group),
        done=len(group),
        unit="국" if kw.get("single_round") else "반장",
        rounds=stats["rounds"],
        steps=stats["env_steps"] + stats.get("branch_steps", 0),
    )
    data = pack(
        ticket.meta["job"],
        group,
        paths,
        stats,
        supervision,
        columns=models.get("columns", False),
        zstd=models.get("zstd", False),
        device_rows=bank is not None,
        device_rewards=bank is not None
        and bank.rewards is not None
        and not capture.check,
        linked=bank is not None and bank.truth is not None,
    )
    return (data, bank) if capture is not None else data


def work(out, device):
    pool = Pool(out / "rollouts")
    models = {}
    supervisor = int(os.environ.get("WT_SUPERVISOR_PID", "0"))
    with ExitStack() as stack:
        models["progress_writer"] = stack.enter_context(background_reports())
        link = None
        if "WU_LINK_FD" in os.environ:
            link = stack.enter_context(Connection(int(os.environ["WU_LINK_FD"])))
            worker = int(os.environ["WU_WORKER_INDEX"])
            if device == "cuda":
                torch.cuda.set_device(worker)
        tables = {}

        def native(platform):
            from experiments.mahjong_jax_wt import native_tables

            if platform not in tables:
                tables[platform] = stack.enter_context(native_tables(platform))
            return tables[platform]

        while not supervisor or os.getppid() == supervisor:
            if link and link.poll():
                try:
                    request = link.recv()
                except EOFError:
                    return
                cpus = practice.cpu_count(int(os.environ["WU_WORKERS"]))
                if cpus > 1 and len(request[0]) >= 32 and "practice_pool" not in models:
                    models["practice_cpus"] = cpus
                    models["practice_pool"] = stack.enter_context(
                        practice.executor(cpus)
                    )
                prepare(models, request)
                continue
            meta = pool.current()
            if not meta:
                if (out / "complete").exists():
                    return
                if link:
                    link.poll(0.2)
                else:
                    time.sleep(0.25)
                continue
            try:
                own = (
                    worker
                    if link and meta["count"] == int(os.environ["WU_WORKERS"])
                    else None
                )
                ticket = pool.claim(meta, assigned=own)
                if ticket is None:
                    if link:
                        link.poll(0.2)
                    else:
                        time.sleep(0.2)
                    continue
                with ticket.heartbeat():
                    try:
                        data = execute(ticket, device, models, native)
                        bank = None
                        if models.get("device_rows"):
                            data, bank = data
                        published = ticket.finish(
                            lambda f, result=data: f.write(result)
                        )
                        del data
                        if published and models.get("device_rows"):
                            wu_rollout.offer(link, meta["job"], ticket.index, bank)
                            del bank
                            if device == "cuda":
                                torch.cuda.empty_cache()
                    except Exception as exc:
                        if pool.current() == meta:
                            if device == "cuda" and isinstance(
                                exc, torch.cuda.OutOfMemoryError
                            ):
                                exc.add_note(
                                    f"수집기 PID {os.getpid()}  GPU {torch.cuda.current_device()}  조각 {ticket.index}"
                                )
                            ticket.error(format_exc())
                            raise
            except FileNotFoundError:
                if pool.current() == meta:
                    raise


@contextmanager
def local_workers(args):
    children = {}
    failures = {}
    links = {}
    local = bool(getattr(args, "wu_tables", None) and args.workers == args.shards)
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")

    def poll():
        for index in range(args.workers):
            proc = children.get(index)
            if proc and proc.poll() is None:
                continue
            if proc is not None:
                failures[index] = failures.get(index, 0) + 1
                if failures[index] > 3:
                    raise RuntimeError(f"local worker {index} repeatedly exited")
            env = os.environ.copy()
            env["WT_SUPERVISOR_PID"] = str(os.getpid())
            if local:
                if index in links:
                    links.pop(index).close()
                links[index], child = Pipe()
                env.update(
                    WU_LINK_FD=str(child.fileno()),
                    WU_WORKER_INDEX=str(index),
                    WU_WORKERS=str(args.workers),
                )
            elif args.device == "cuda":
                env["CUDA_VISIBLE_DEVICES"] = (
                    devices[index] if devices[0] else str(index)
                )
            command = [
                sys.executable,
                "-u",
                "-m",
                "experiments.mahjong_fleet",
                "collect",
                "--out",
                str(args.out),
                "--device",
                args.device,
            ]
            if local:
                with child:
                    children[index] = subprocess.Popen(
                        command, env=env, pass_fds=(child.fileno(),)
                    )
            else:
                children[index] = subprocess.Popen(command, env=env)

    poll.links = links
    try:
        poll()
        yield poll
    finally:
        for link in links.values():
            link.close()
        for proc in children.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in children.values():
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def train(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with lock(out / "learner.lock", wait=False):
        resume = any(out.glob("commit-*.json"))
        # A crash while publishing update zero can leave the initial weights
        # without a manifest. No games have been used at this point.
        owned = (out / "fleet").exists()
        snapshots = [
            p for p in out.glob("step-*.pt") if not owned or p.name != "step-0000.pt"
        ]
        if not resume and (
            snapshots
            or (out / "metrics.jsonl").exists()
            or any(out.glob("recovery-*.pt"))
        ):
            raise ValueError(
                "existing training directory has no fleet commit. Use a dedicated --out"
            )
        if not owned and (resume or (out / "config.json").exists()):
            raise ValueError("refusing to change another experiment")
        (out / "fleet").touch()
        (out / "complete").unlink(missing_ok=True)
        pool = Pool(out / "rollouts")
        if stale := pool.current():
            pool.close(stale)
        cmd = recipe.command(
            "public_players_forecast_critic",
            "resume" if resume else "train",
            experiment=args.experiment,
            device=args.device,
            workers=1,
            batch_features=args.features or args.device,
            jax_tables=args.jax_tables,
        )[4:]
        if args.wu_tables:
            cmd += [
                "--wu-tables",
                str(args.wu_tables),
                "--wu-drills",
                str(args.wu_drills),
            ]
            if args.wu_packing:
                cmd += ["--wu-packing", args.wu_packing]
            if args.aux_replay is not None:
                cmd += ["--aux-replay", str(args.aux_replay)]
            cmd += ["--replay-half-life", str(args.replay_half_life)]
        cmd += scale.schedule_flags(vars(args))
        if args.wu_arch:
            cmd += ["--wu-arch", args.wu_arch]
        cmd += policy_flags(vars(args))
        cmd[cmd.index("--out") + 1] = str(out)
        from experiments.mahjong_wu_ddp import session

        with local_workers(args) as poll, background_reports() as publish, session():
            ppo.main(cmd, runtime=Runtime(args, poll, publish=publish))
            (out / "complete").touch()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=("train", "worker", "collect", "probe"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--experiment", choices=("WT", "WU"), default="WT")
    ap.add_argument(
        "--workers", type=int, default=1, help="local rollout processes, one per GPU"
    )
    ap.add_argument(
        "--learner-gpus", type=int, default=1, help="local PPO forward devices"
    )
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument(
        "--shards", type=int, default=2, help="fixed groups per update on all nodes"
    )
    ap.add_argument("--lease", type=int, default=120)
    ap.add_argument("--timeout", type=int, default=7200)
    stop = ap.add_mutually_exclusive_group()
    stop.add_argument("--until", type=int, help="stop after this committed update")
    stop.add_argument(
        "--until-rounds", type=int, help="stop after this many settled non-branch hands"
    )
    ap.add_argument("--check-features", action="store_true")
    ap.add_argument("--jax-tables", choices=("cpu", "gpu"))
    ap.add_argument("--aux-replay", type=int)
    ap.add_argument("--replay-half-life", type=int, default=0)
    ap.add_argument("--wu-tables", type=int, default=0)
    ap.add_argument("--normal-ppo", choices=("mahjax", "original"), default="original")
    ap.add_argument("--practice-minibatch", type=int, choices=scale.PRACTICE_BATCHES)
    ap.add_argument(
        "--ppo-microbatch", type=int, choices=MICRO_BATCHES, default=MICRO_BATCH
    )
    from experiments.mahjong_wu_args import collection_options

    collection_options(ap)
    ap.add_argument("--wu-packing", default="")
    ap.add_argument("--wu-drills", type=int, default=1)
    ap.add_argument("--wu-arch")
    scale.schedule_options(ap)
    policy_options(ap)
    ap.add_argument("--league-size", type=int)
    ap.add_argument("--features", choices=["cpu", "cuda"])
    args = ap.parse_args()
    if args.until_rounds is not None and (
        args.until_rounds < 1
        or args.role != "train"
        or args.experiment != "WU"
        or not args.wu_tables
    ):
        ap.error("--until-rounds requires WU training and a positive hand count")
    if args.until is not None and args.until < 0:
        ap.error("--until must be nonnegative")
    if (
        not 1 <= args.shards <= 8
        or min(args.workers, args.learner_gpus, args.lease, args.timeout) < 1
    ):
        ap.error("use 1..8 shards and positive worker, GPU and timeout counts")
    if args.device == "cuda":
        if torch.cuda.device_count() < max(args.workers, args.learner_gpus):
            ap.error("not enough visible GPUs")
        if args.role == "collect" and graph.enabled("GRAPH"):
            graph.collector_precision()
        else:
            torch.set_float32_matmul_precision("high")
    elif args.learner_gpus > 1:
        ap.error("multi-device learner requires CUDA")
    torch.set_num_threads(1)
    if args.role == "probe":
        from experiments.mahjong_wu_e2e import check

        check(args, train)
    elif args.role == "collect":
        work(args.out, args.device)
    elif args.role == "worker":
        with local_workers(args) as poll:
            while not (args.out / "complete").exists():
                time.sleep(1)
                poll()
    else:
        train(args)


if __name__ == "__main__":
    main()
