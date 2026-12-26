"""One WT learner, local or remote rollout workers. No model-side distributed state."""

import argparse
import io
import os
import pickle
import subprocess
import sys
import time
import zlib
from contextlib import ExitStack, contextmanager
from pathlib import Path
from traceback import format_exc

import torch

from experiments import mahjong_ppo as ppo
from experiments import mahjong_recipe as recipe
from experiments import mahjong_recovery as recovery
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_parallel import keys, merge
from experiments.mahjong_wu_progress import Progress
from experiments.rollout_pool import Pool, lock
from experiments.run_storage import atomic, digest
from vlm_rl.envs.mahjong import latency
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


def pack(job, seeds, paths, stats, supervision):
    # Limit the pickle memo and decompression buffer to a few trajectories.
    # A thousand hanchans in one pickle can exceed the worker's host RAM.
    data = io.BytesIO()

    def write(block):
        chunk = zlib.compress(pickle.dumps(block, protocol=5), 1)
        data.write(len(chunk).to_bytes(8, "little"))
        data.write(chunk)

    write((job, seeds, stats, len(paths)))
    for start in range(0, len(paths), 32):
        group = paths[start : start + 32]
        labels = [
            tuple(supervision.get(k) for k in keys(s.obs))
            for path in group
            for s in path.steps
        ]
        write((group, labels))
    return data.getvalue()


def unpack(data, job, seeds, supervision):
    stream = io.BytesIO(data) if isinstance(data, bytes) else data

    def read():
        size = int.from_bytes(stream.read(8), "little")
        return ShardReader(io.BytesIO(zlib.decompress(stream.read(size)))).load()

    generation, received, stats, count = read()
    if generation != job or received != seeds:
        raise ValueError("stale policy or incorrect rollout seeds")
    paths = []
    for _ in range(0, count, 32):
        group, labels = read()
        for s, row in zip((s for p in group for s in p.steps), labels, strict=True):
            for k, v in zip(keys(s.obs), row, strict=True):
                if v is not None:
                    supervision[k] = v
        paths.extend(group)
    if len(paths) != count or stream.read(1):
        raise ValueError("invalid rollout length")
    return paths, stats


class Runtime:
    def __init__(self, options, poll=None):
        self.opts = options
        self.pool = Pool(options.out / "rollouts")
        self.poll = poll
        self.progress = Progress(options.out / "learner-progress.json")

    def configure(self, policy, config, begin):
        self.config = config
        self.forward = None
        if self.opts.learner_gpus > 1:
            # Shard only the dense minibatch forward. Exact GAE, masked means,
            # entropy, clipping, Q, optimizer and replay remain on one learner.
            self.forward = torch.nn.DataParallel(
                policy, device_ids=list(range(self.opts.learner_gpus))
            )
        return self.opts.until is None or begin <= self.opts.until

    def recover(self, out):
        data = recovery.recover(out)
        if data["rollout_shards"] != self.opts.shards:
            raise ValueError("keep --shards fixed when changing the worker count")
        # The same persistent volume may have another mount point on a replacement host.
        data["config"]["out"] = str(out)
        print(f"Resuming after committed update {data['iteration']}", flush=True)
        return data

    def commit(self, out, state, league):
        state["rollout_shards"] = self.opts.shards
        cfg = state["config"]
        if cfg.get("wu_tables"):
            from experiments.mahjong_wu_scale import milestones

            name = milestones(cfg["wu_tables"], cfg.get("wu_drills", 1)).get(
                state["iteration"]
            )
            if name:
                # Only a committed manifest makes this file visible to pack.
                folder = out / "models"
                folder.mkdir(exist_ok=True)
                with atomic(folder / name) as stream:
                    torch.save({"config": cfg, "policy": state["policy"]}, stream)
                print(f"학습 단계 모델 저장  {folder / name}", flush=True)
        recovery.commit(out, state, league)
        return self.opts.until is not None and state["iteration"] >= self.opts.until

    def collect(self, policy, seeds, *, supervision, rival, **kwargs):
        seeds = list(seeds)
        count = min(self.opts.shards, len(seeds))
        groups = [seeds[i::count] for i in range(count)]
        # All workers use one immutable policy and rival snapshot. No league
        # checkpoint is selected on a worker and no PPO steps happen in flight.
        plan = {
            "config": self.config,
            "policy": policy.state_dict(),
            "rival": None if rival is None else rival.state_dict(),
            "groups": groups,
            "options": kwargs,
            "check": self.opts.check_features,
        }
        # The learner and collector are different CUDA processes on the
        # same cards. Relinquish idle blocks only at the handover, never
        # between rollout batches or PPO minibatches.
        if getattr(self.opts, "device", None) == "cuda":
            torch.cuda.empty_cache()
        meta = self.pool.publish(lambda f: torch.save(plan, f), count, self.opts.lease)
        paths, stats, profiles = [], [], []
        started = time.perf_counter()
        try:
            files = self.pool.wait(meta, self.opts.timeout, self.poll)
            collected = time.perf_counter()

            for file, group in zip(files, groups, strict=True):
                with file.open("rb") as stream:
                    rollouts, metrics = unpack(stream, meta["job"], group, supervision)
                paths.extend(rollouts)
                profiles.append(metrics.pop("collector_latency", {}))
                stats.append(metrics)
        finally:
            self.pool.close(meta)
        result = merge(stats)
        result["shard_wait_seconds"] = collected - started
        result["shard_load_seconds"] = time.perf_counter() - collected
        if any(profiles):
            result["collector_latency"] = profiles
        return paths, result


def execute(ticket, device, models, native):
    # A renewed lease has a different token. A late worker can never overwrite
    # the replacement worker's progress record.
    def diagnostics():
        fields = {}
        if device == "cuda":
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

    report = Progress(ticket.folder / f"{ticket.token}.progress", diagnostics)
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
    with (
        feature_backend(cfg.get("batch_features"), models["check"]),
        latency.collect() as timer,
    ):
        paths, stats = ppo.play(
            models["policy"],
            group,
            supervision=supervision,
            rival=models["rival"],
            progress=report,
            timer=timer,
            **kw,
        )
    if device == "cuda":
        torch.cuda.empty_cache()
    stats["collector_latency"] = timer.completed
    report(
        "수집 결과 압축",
        tables=len(group),
        done=len(group),
        unit="국" if kw.get("single_round") else "반장",
        rounds=stats["rounds"],
        steps=stats["env_steps"] + stats.get("branch_steps", 0),
    )
    return pack(ticket.meta["job"], group, paths, stats, supervision)


def work(out, device):
    pool = Pool(out / "rollouts")
    models = {}
    supervisor = int(os.environ.get("WT_SUPERVISOR_PID", "0"))
    with ExitStack() as stack:
        tables = {}

        def native(platform):
            from experiments.mahjong_jax_wt import native_tables

            if platform not in tables:
                tables[platform] = stack.enter_context(native_tables(platform))
            return tables[platform]

        while not supervisor or os.getppid() == supervisor:
            meta = pool.current()
            if not meta:
                if (out / "complete").exists():
                    return
                time.sleep(0.25)
                continue
            try:
                ticket = pool.claim(meta)
                if ticket is None:
                    time.sleep(0.2)
                    continue
                with ticket.heartbeat():
                    try:
                        data = execute(ticket, device, models, native)
                        ticket.finish(lambda f, result=data: f.write(result))
                        del data
                    except Exception:
                        if pool.current() == meta:
                            ticket.error(format_exc())
                            raise
            except FileNotFoundError:
                if pool.current() == meta:
                    raise


@contextmanager
def local_workers(args):
    children = {}
    failures = {}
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
            if args.device == "cuda":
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
            children[index] = subprocess.Popen(command, env=env)

    try:
        poll()
        yield poll
    finally:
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
        if args.wu_lr:
            cmd += ["--wu-lr", args.wu_lr]
        if args.wu_arch:
            cmd += ["--wu-arch", args.wu_arch]
        cmd[cmd.index("--out") + 1] = str(out)
        with local_workers(args) as poll:
            ppo.main(cmd, runtime=Runtime(args, poll))
            (out / "complete").touch()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=("train", "worker", "collect"))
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
    ap.add_argument("--until", type=int, help="stop after this committed update")
    ap.add_argument("--check-features", action="store_true")
    ap.add_argument("--jax-tables", choices=("cpu", "gpu"))
    ap.add_argument("--wu-tables", type=int, default=0)
    ap.add_argument("--wu-drills", type=int, default=1)
    ap.add_argument("--wu-arch")
    ap.add_argument("--wu-lr", choices=["matches", "updates"])
    ap.add_argument("--features", choices=["cpu", "cuda"])
    args = ap.parse_args()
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
        torch.set_float32_matmul_precision("high")
    elif args.learner_gpus > 1:
        ap.error("multi-device learner requires CUDA")
    torch.set_num_threads(1)
    if args.role == "collect":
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
