"""Pin a common WU arena budget for external players or hybrid input masks."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments import mahjong_wu_analysis as analysis
from experiments import mahjong_wu_review as review
from experiments.mahjong_wu_trio import DEFAULT_RUNS, NAMES, ready, snapshots
from experiments.rollout_pool import lock
from experiments.run_storage import digest, write_json

ROOT = Path("runs/wu-paper-matches")
MASKS = ("prob", "latent", "both")
LOOKAHEAD = ("hand", "draw", "hand-draw")
SCRIPT = ["bash", "scripts/mahjong_wu.sh"]


def web_files(*, verify=False):
    """Pin the same three files that duel prepares before each CPU match."""
    files = {}
    root = Path(os.environ.get("MAHJONG_MODEL_DIR") or "model")
    for name in ("thrown0", "player"):
        for line in Path(f"docs/mahjong-web-{name}.sha256").read_text().splitlines():
            expected, rel = line.split()
            if verify and digest(root / rel) != expected:
                raise ValueError(f"웹 AI 가중치 불일치  {rel}")
            files[rel] = expected
    if len(files) != 3:
        raise ValueError("웹 AI 가중치 3개 필요")
    return files


def opponent_hash(plan):
    player = "web" if "web" in plan else "epsilon"
    return hashlib.sha256(json.dumps(plan[player], sort_keys=True).encode()).hexdigest()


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


def epsilon_arenas(out):
    games, sources = analysis.completed(out)
    return {
        (g["matches"], g["step"]): {
            "source": g["forecast_key"],
            "sha256": sources[g["step"], "epsilon"]["result"]["A"]["sha256"],
            "pairs": g["pairs"],
        }
        for g in games
        if g["opponent"] == "epsilon" and not g["error"] and g["matches"]
    }


def pin(runs, budget, *, regular=False):
    stages = {}
    arenas = {}
    for k, out in runs.items():
        stages[k] = {}
        if regular:
            arenas[k] = epsilon_arenas(out)
        for count, stage in snapshots(out, None, []).items():
            if regular and (count, stage.step) not in arenas[k]:
                continue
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
    plan = {"matches": count, "models": models, "origin": first["sha256"]}
    if regular:
        plan["arena"] = {}
        for k, model in models.items():
            entry = arenas[k][count, model["step"]]
            if entry["sha256"] != model["sha256"]:
                raise ValueError(f"정규 Epsilon 대결과 저장본 불일치  {k}")
            plan["arena"][k] = entry
    return plan


def backfill(plan, name):
    """Use the exact journal row pinned at launch, even if training moves on."""
    model = plan["models"][name]
    entry = plan["arena"][name]
    out = DEFAULT_RUNS[NAMES.index(name)]
    game = {
        "step": model["step"],
        "opponent": "epsilon",
        "forecast_key": entry["source"],
    }
    row = analysis.cached(out, game)
    scores = ((row or {}).get("audit") or {}).get("forecast_scores", {})
    if row and (
        row.get("model") != model["sha256"] or row.get("pairs") != entry["pairs"]
    ):
        raise ValueError(f"정규 아레나 분석과 대결 불일치  {name}")
    if scores and ready(out, game, False, public=True):
        return None
    return [
        *SCRIPT,
        "arena-backfill",
        "--out",
        str(out),
        "--step",
        str(model["step"]),
        "--opponent",
        "epsilon",
        "--device",
        "cuda",
        "--gpus",
        "1",
        *(["--refresh"] if row and not scores else []),
    ]


def command(plan, folder, job, pairs, workers):
    if job.startswith("audit-"):
        return backfill(plan, job.removeprefix("audit-"))
    if job in NAMES:
        a = plan["models"][job]
        web = "web" in plan
        return [
            *SCRIPT,
            "duel",
            a["path"],
            "web" if web else "epsilon",
            "--arena-gpus",
            "0" if web else "1",
            "--arena-tables",
            "0" if web else "256",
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
            or cfg["opponent"] != ("web" if "web" in plan else "epsilon")
            or stats["requested_pairs"] != pairs
            or len(vals["paired"]["seeds"]) != stats["pairs"]
            or stats["pairs"] + len(vals["excluded"]) != pairs
        ):
            raise ValueError(f"대결 기록 불일치 {game}")
        if "arena" in plan:
            expected = set(range(plan["start"], plan["start"] + pairs))
            valid = {r["seed"] for r in vals["paired"]["seeds"]}
            if (
                cfg["game_type"] != 169
                or cfg["rules"] != "tenhou"
                or len(valid) != stats["pairs"]
                or valid - expected
                or {int(k) for k in vals["excluded"]} != expected - valid
            ):
                raise ValueError(f"평가 규칙 또는 제외 시드 불일치 {game}")
        stats["B"]["sha256"] = opponent_hash(plan)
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
            audit = job.startswith("audit-")
            target = folder / f"{job}.json"
            previous = review.read(target) if target.is_file() else {}
            done = previous.get("pairs", 0)
            if not audit and done >= args.pairs:
                if job in NAMES and previous["data"] != result(plan, folder, job, done):
                    raise ValueError(f"기존 대결 결과 불일치  {job}")
                print(f"{job}  기존 {done:,}쌍 유지", flush=True)
                continue
            log = folder / f"{job}.log"
            label = f"GPU {device}" if device else "CPU"
            cmd = command(plan, folder, job, args.pairs, args.workers)
            if not cmd:
                print(f"{job}  정규 아레나 분석 재사용", flush=True)
                continue
            task = "정규 아레나 백필" if audit else f"{done:,}→{args.pairs:,}쌍"
            print(f"{label}  {job}  {task}  {log}", flush=True)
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
            if audit:
                if backfill(plan, job.removeprefix("audit-")):
                    raise ValueError(f"백필 미완료  {log}")
                print(f"{job}  정규 아레나 분석 완료  {elapsed:.1f}초", flush=True)
                continue
            data = result(plan, folder, job, args.pairs)
            if job in NAMES:
                if "web" in plan:
                    if web_files(verify=True) != plan["web"]:
                        raise ValueError("측정 중 웹 AI 파일 변경")
                elif epsilon_files() != plan["epsilon"]:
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
        "--tag",
        help="같은 이름은 고정된 저장본·시드를 재사용. 기본 main, now는 fixed, 웹 AI는 web",
    )
    parser.add_argument(
        "--matches",
        type=int,
        help="공통 일반 반장 수. 최초 생략 시 최신 공통 정규 아레나",
    )
    parser.add_argument(
        "--only",
        choices=("now", "external", "masks", "lookahead", "all", "web"),
        default="all",
        help="now는 새 Epsilon 대결과 같은 저장본의 정규 백필. web은 CPU 대결. all은 Epsilon 대결과 hybrid 입력 대조",
    )
    parser.add_argument(
        "--with-lookahead",
        action="store_true",
        help="hybrid 공개 예측 입력 대조에 타패 직후·34종·둘 다 가림을 추가",
    )
    parser.add_argument("--pairs", type=int, help="기본 1024, 웹 AI는 32")
    parser.add_argument("--start", type=int, help="기본 1800000000, now는 1720000000")
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    parser.add_argument("--workers", type=int, default=8, help="대결별 CPU 워커 수")
    parser.add_argument("--plan", action="store_true", help="저장본과 실행 명령만 확인")
    args = parser.parse_args()
    web = args.only == "web"
    now = args.only == "now"
    if args.start is None:
        args.start = 1_720_000_000 if now else 1_800_000_000
    if args.pairs is None:
        args.pairs = 32 if web else 1024
    if args.tag is None:
        args.tag = "web" if web else "fixed" if now else "main"
    if args.with_lookahead and args.only in ("external", "web", "now"):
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
        if old and web != ("web" in old):
            raise ValueError("웹 AI 대결은 별도의 --tag를 사용하세요")
        if old and now != ("arena" in old):
            parser.error("now 고정 평가에는 별도 --tag를 사용하세요")
        budget = args.matches if args.matches is not None else old.get("matches")
        plan = pin(runs, budget, regular=True) if now else pin(runs, budget)
        plan.update(start=args.start, hybrid=str(runs["hybrid"]))
        if now:
            plan["requested_pairs"] = args.pairs
            plan["workers"] = args.workers
        if web:
            plan["web"] = web_files()
        elif args.only in ("all", "external", "now"):
            plan["epsilon"] = epsilon_files()
        elif old.get("epsilon"):
            plan["epsilon"] = old["epsilon"]
        if old and any(plan.get(k) != v for k, v in old.items()):
            raise ValueError(
                "이 태그의 저장본·시드·상대가 바뀌었습니다. 다른 --tag를 지정하세요."
            )
        jobs = []
        if args.only in ("all", "external", "web", "now"):
            jobs.extend(NAMES)
        if now:
            jobs.extend("audit-" + name for name in NAMES)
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
        if now:
            print(
                f"정규 Epsilon 분석과 별도 대결  {args.pairs:,}쌍 × 3모델  "
                f"총 {args.pairs * 6:,}반장  시드 {args.start}~{args.start + args.pairs - 1}  {folder}",
                flush=True,
            )
        if args.plan:
            import shlex

            for job in jobs:
                cmd = command(plan, folder, job, args.pairs, args.workers)
                print(shlex.join(cmd) if cmd else f"{job}  정규 아레나 분석 재사용")
            return
        devices = [""] if web else gpu_devices(args.gpus)
        if not old or plan != old:
            write_json(path, plan)
        run_jobs(args, plan, folder, jobs, devices)
    subprocess.run(
        [*SCRIPT, "paper", *(["--brief", args.tag] if now else [])], check=True
    )
    if now:
        subprocess.run([*SCRIPT, "paper", "--verify"], check=True)


def gpu_devices(count):
    import torch

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    available = torch.cuda.device_count()
    devices = (
        [d.strip() for d in visible.split(",") if d.strip()]
        if visible
        else list(map(str, range(available)))
    )
    if min(len(set(devices[:count])), available) < count:
        raise ValueError("요청한 GPU 수를 확인하세요")
    return devices[:count]


if __name__ == "__main__":
    main()
