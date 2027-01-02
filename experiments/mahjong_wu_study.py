"""Pin a common WU arena budget, then evaluate two paths and the hybrid masks."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments import mahjong_wu_review as review
from experiments.mahjong_wu_trio import DEFAULT_RUNS, NAMES, snapshots
from experiments.rollout_pool import lock
from experiments.run_storage import digest, write_json

ROOT = Path("runs/wu-paper-matches")
MASKS = ("prob", "latent", "both")
LOOKAHEAD = ("hand", "draw", "hand-draw")
SCRIPT = ["bash", "scripts/mahjong_wu.sh"]


def epsilon_files():
    players = Path("runs/refs/players")
    folder = players / "epsilon-prism-v760"
    weights = folder / "m0/weights.bin"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    files = [
        players / "epsilon-prism-1.0-SNAPSHOT-all.jar",
        Path("integrations/mahjong/PrismBridge.java"),
        *sorted(p for p in folder.rglob("*") if p.is_file()),
    ]
    return {str(p): digest(p) for p in files}


def pin(runs, budget):
    stages = {}
    for k, out in runs.items():
        stages[k] = {}
        for count, stage in snapshots(out, None, []).items():
            files = (
                out / "models" / stage.model,
                out / "arena-progress" / f"{stage.step:04}" / "model.pt",
            )
            if path := next((p for p in files if p.is_file()), None):
                stages[k][count] = stage.step, path
    common = set.intersection(*(set(v) for v in stages.values()))
    count = budget or max(common, default=None)
    if not count or count not in common:
        raise ValueError(
            f"공통 정규 아레나 저장본 없음  선택 가능 {sorted(common)[-8:]}"
        )
    info = {k: review.read(out / "run.json") for k, out in runs.items()}
    first, second = (info[k].get("fork") or {} for k in NAMES[:2])
    if not first.get("sha256") or any(
        first.get(k) != second.get(k) for k in ("step", "sha256")
    ):
        raise ValueError("prob·latent 공통 원본 불일치")
    models = {}
    for k, index in stages.items():
        step, path = index[count]
        if step <= info[k].get("fork", {}).get("step", 0):
            raise ValueError(f"분기 이전 저장본  {path}")
        models[k] = {"step": step, "path": str(path), "sha256": digest(path)}
    return {"matches": count, "models": models, "origin": first["sha256"]}


def command(plan, folder, job, pairs, workers):
    if job in NAMES:
        a = plan["models"][job]
        return [
            *SCRIPT,
            "duel",
            a["path"],
            "epsilon",
            "--arena-gpus",
            "1",
            "--arena-tables",
            "256",
            "--pairs",
            str(pairs),
            "--workers",
            str(workers),
            "--start",
            str(plan["start"]),
            "--out",
            str(folder / job),
        ]
    model = plan["models"]["hybrid"]
    return [
        *SCRIPT,
        "pair-audit",
        "--out",
        plan["hybrid"],
        "--step",
        str(model["step"]),
        "--opponents",
        "self",
        "--remove",
        job.removeprefix("no-"),
        "--device",
        "cuda",
        "--start",
        str(plan["start"] + 1_000_000),
        "--pairs",
        str(pairs),
        "--tables",
        "128",
    ]


def result(plan, folder, job, pairs):
    if job in NAMES:
        game = folder / job
        vals = {
            k: review.read(game / f"{k}.json")
            for k in ("config", "paired", "comparison", "behavior", "excluded")
        }
        model = plan["models"][job]
        stats = vals.pop("comparison")
        cfg = vals["config"]
        if (
            cfg["checkpoint"] != model["sha256"]
            or stats["A"]["sha256"] != model["sha256"]
            or cfg["start"] != plan["start"]
            or cfg["opponent"] != "epsilon"
            or stats["requested_pairs"] != pairs
            or len(vals["paired"]["seeds"]) != stats["pairs"]
            or stats["pairs"] + len(vals["excluded"]) != pairs
        ):
            raise ValueError(f"대결 기록 불일치 {game}")
        stats["B"]["sha256"] = hashlib.sha256(
            json.dumps(plan["epsilon"], sort_keys=True).encode()
        ).hexdigest()
        return dict(step=model["step"], matches=plan["matches"], result=stats, **vals)
    model = plan["models"]["hybrid"]
    path = (
        Path(plan["hybrid"])
        / "pair-audit"
        / f"{model['step']:04}-{model['sha256'][:10]}"
        / "self"
    )
    data = review.read(path / f"{plan['start'] + 1_000_000}-cuda-{job}.json")
    if data["config"]["sha256"] != model["sha256"] or data["summary"]["pairs"] != pairs:
        raise ValueError(f"입력 대조 자료 불일치 {job}  {path}")
    return data["summary"]


def run_jobs(args, plan, folder, jobs, devices):
    # One child per GPU, also respecting scheduler-assigned UUIDs.
    def lane(device, queue):
        for job in queue:
            target = folder / f"{job}.json"
            previous = review.read(target) if target.is_file() else {}
            done = previous.get("pairs", 0)
            if done >= args.pairs:
                print(f"{job}  기존 {done:,}쌍 유지", flush=True)
                continue
            log = folder / f"{job}.log"
            print(f"GPU {device}  {job}  {done:,}→{args.pairs:,}쌍  {log}", flush=True)
            cmd = command(plan, folder, job, args.pairs, args.workers)
            start = time.monotonic()
            with log.open("a") as stream:
                subprocess.run(
                    cmd,
                    env=dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=device,
                        PYTHON_BIN=sys.executable,
                        WU_ARENA_SUMMARY_ONLY="0",
                        WU_ARENA_SCORES="0",
                    ),
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            elapsed = time.monotonic() - start
            data = result(plan, folder, job, args.pairs)
            if job in NAMES and epsilon_files() != plan["epsilon"]:
                raise ValueError("측정 중 Epsilon 파일 변경")
            times = previous.get("timings", [])
            times.append({"before": done, "after": args.pairs, "seconds": elapsed})
            write_json(target, {"pairs": args.pairs, "timings": times, "data": data})
            print(
                f"{job}  {args.pairs:,}쌍 완료  {elapsed:.1f}초  같은 속도 1,024쌍 {elapsed * 1024 / (args.pairs - done) / 60:.1f}분",
                flush=True,
            )

    with ThreadPoolExecutor(len(devices)) as pool:
        tasks = [
            pool.submit(lane, d, jobs[i :: len(devices)]) for i, d in enumerate(devices)
        ]
        for task in tasks:
            task.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tag", default="main", help="같은 이름은 고정된 저장본·시드를 재사용"
    )
    parser.add_argument(
        "--matches",
        type=int,
        help="공통 일반 반장 수. 최초 생략 시 최신 공통 정규 아레나",
    )
    parser.add_argument(
        "--only", choices=("external", "masks", "lookahead", "all"), default="all"
    )
    parser.add_argument(
        "--with-lookahead",
        action="store_true",
        help="hybrid 공개 예측 입력 대조에 타패 직후·34종·둘 다 가림을 추가",
    )
    parser.add_argument("--pairs", type=int, default=1024)
    parser.add_argument("--start", type=int, default=1800000000)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--workers", type=int, default=8, help="Epsilon CPU 워커 수, GPU당"
    )
    parser.add_argument("--plan", action="store_true", help="저장본과 실행 명령만 확인")
    args = parser.parse_args()
    if args.with_lookahead and args.only == "external":
        parser.error("--with-lookahead는 입력 대조에서만 사용하세요")
    if not (
        0 < args.pairs <= 1_000_000
        and args.pairs % 4 == 0
        and args.workers > 0
        and 0 <= args.start <= 2**32 - 2_000_000
    ):
        parser.error("쌍 수는 4의 배수, 100만 이하. 시드·워커 확인 필요")
    folder = ROOT / review.name(args.tag)
    folder.mkdir(exist_ok=True, parents=True)
    runs = dict(zip(NAMES, DEFAULT_RUNS, strict=True))
    with lock(folder / "study.lock", wait=False):
        path = folder / "plan.json"
        old = review.read(path) if path.exists() else {}
        plan = pin(
            runs, args.matches if args.matches is not None else old.get("matches")
        )
        plan.update(start=args.start, hybrid=str(runs["hybrid"]))
        if args.only in ("all", "external"):
            plan["epsilon"] = epsilon_files()
        elif old.get("epsilon"):
            plan["epsilon"] = old["epsilon"]
        if old and any(plan.get(k) != v for k, v in old.items()):
            raise ValueError(
                "이 태그의 저장본·시드·상대가 바뀌었습니다. 다른 --tag를 지정하세요."
            )
        jobs = []
        if args.only in ("all", "external"):
            jobs.extend(NAMES)
        if args.only in ("all", "masks"):
            jobs.extend("no-" + m for m in MASKS)
        if args.with_lookahead or args.only == "lookahead":
            jobs.extend("no-" + m for m in LOOKAHEAD)
        print(
            f"{plan['matches']:,}반장  "
            + "  ".join(
                f"{k}@{v['step']} {v['sha256'][:12]}" for k, v in plan["models"].items()
            ),
            flush=True,
        )
        if args.plan:
            import shlex

            for job in jobs:
                print(shlex.join(command(plan, folder, job, args.pairs, args.workers)))
            return
        import torch

        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = (
            visible.split(",")
            if visible
            else list(map(str, range(torch.cuda.device_count())))
        )
        if min(len(devices), torch.cuda.device_count()) < args.gpus:
            raise ValueError("요청한 GPU 수를 확인하세요")
        if "epsilon" not in old or not path.exists():
            write_json(path, plan)
        run_jobs(args, plan, folder, jobs, devices[: args.gpus])
    subprocess.run([*SCRIPT, "paper"], check=True)


if __name__ == "__main__":
    main()
