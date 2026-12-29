"""Run training and the final tournament in separate processes."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments import mahjong_wu_compare as arena
from experiments import mahjong_wu_evaluation as evaluation
from experiments import mahjong_wu_review as review
from experiments.rollout_pool import lock
from experiments.run_storage import digest, write_json

SCRIPT = ["bash", "scripts/mahjong_wu.sh"]


def finished(out, *, package_missing=False):
    """An --until pause can also create 'complete'. Check the transaction."""
    pointer = review.latest(out)
    if (
        not pointer
        or not (out / "complete").is_file()
        or (
            (out / "failed.json").exists()
            and not review.completed_after_failure(out, pointer)
        )
    ):
        return None
    info = review.read(pointer)
    step = info["step"]
    if step != len(review.read(out / "run.json")["schedule"]):
        return None
    folder = out / "review" / f"{out.name}-{step:04}"
    if not folder.exists():
        if not package_missing:
            return None
        # If the launcher exited before the learner, it never got to pack().
        # Use the same Python environment as the ordinary training export.
        print("최종 저장 확인  결과 폴더 생성", flush=True)
        subprocess.run([*SCRIPT, "pack", "--out", str(out)], check=True)
    manifest = review.verify(folder)
    if (
        manifest["checkpoint"] != info["sha256"]
        or not review.read(folder / "summary.json")["finished"]
    ):
        raise ValueError("final review does not match the committed model")
    return folder


def bundle(folder, results, pairs, suite="all"):
    """Keep the training review immutable and make a portable tournament report."""
    manifest = review.verify(folder)
    stem, step = manifest["id"].rsplit("-", 1)
    suffix = "" if suite == "all" else f"-{suite}"
    run_id = review.name(f"{stem}-arena{pairs}{suffix}-{step}")
    target = folder.parent / run_id
    report = {}
    for name in arena.SUITES[suite]:
        row = review.read(results / name / "comparison.json")
        cfg = review.read(results / name / "config.json")
        if (
            not 0 < row["pairs"] <= pairs
            or row.get("requested_pairs", row["pairs"]) != pairs
            or row["pairs"] + row.get("excluded_pairs", 0) != pairs
            or row["A"]["sha256"] != manifest["files"]["model.pt"]
        ):
            raise ValueError(f"inconsistent comparison for {name}")
        if cfg["checkpoint"] != row["A"]["sha256"] or cfg["opponent"] != (
            "past" if name in arena.REFERENCES else name
        ):
            raise ValueError(f"inconsistent matchup for {name}")
        if name in arena.REFERENCES and row["B"]["sha256"] != arena.REFERENCES[name][1]:
            raise ValueError(f"unexpected reference weights for {name}")
        for key in ("A", "B"):
            row[key].pop("path", None)
        report[name] = dict(row, settings=cfg)
    if target.exists():
        review.verify(target)
        if review.read(target / "arena.json") != report:
            raise ValueError("an incompatible tournament report already exists")
        return target
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / run_id
        stage.mkdir()
        for file in manifest["files"]:
            shutil.copyfile(folder / file, stage / file)
        write_json(stage / "arena.json", report)
        manifest["files"]["arena.json"] = digest(stage / "arena.json")
        write_json(stage / review.MANIFEST, manifest | {"id": run_id})
        review.verify(stage)
        stage.rename(target)
    return target


def run(args, train_flags):
    out = args.out
    review.name(out.name)
    if (args.pairs is not None and args.pairs < 1) or args.workers < 1:
        raise SystemExit("--pairs and --workers must be positive")
    gpu_count = getattr(args, "arena_gpus", None)
    if gpu_count is None:
        # A CPU node may be watching the shared volume using --wait-only.
        gpu_count = 0
        if not args.wait_only:
            for i, flag in enumerate(train_flags):
                if flag == "--gpus":
                    gpu_count = int(train_flags[i + 1])
                elif flag.startswith("--gpus="):
                    gpu_count = int(flag.split("=", 1)[1])
    options = ["--arena-gpus", str(gpu_count)]
    for key in ("arena_tables", "arena_jobs"):
        if (value := getattr(args, key, None)) is not None:
            options.extend(["--" + key.replace("_", "-"), str(value)])
    jobs = getattr(args, "arena_jobs", None)
    tables = getattr(args, "arena_tables", None)
    if (
        gpu_count < 0
        or (jobs is not None and jobs < 1)
        or (tables is not None and tables < int(gpu_count > 0))
    ):
        raise SystemExit("invalid arena GPU, job or table count")
    if args.wait_only and (train_flags or not (out / "wu.lock").exists()):
        raise SystemExit("--wait-only requires an existing run and no training options")
    out.mkdir(exist_ok=True, parents=True)
    suite = getattr(args, "arena_suite", None) or evaluation.suite_for(out)
    with (
        lock(out / "train-arena.lock", wait=False),
        evaluation.alongside(
            out, getattr(args, "interim", False), args.workers, suite
        ) as finish_interim,
    ):
        try:
            with lock(out / "wu.lock", wait=False):
                waiting = False
        except BlockingIOError:
            print(f"진행 중인 학습 완료를 기다립니다. {out}", flush=True)
            with lock(out / "wu.lock"):
                waiting = True
        if args.wait_only:
            # The old launcher may have released wu.lock with its independent
            # fleet still writing. Never launch training or package it early.
            print("학습기 종료 및 최종 저장 확인 대기", flush=True)
            with lock(out / "wu.lock"), lock(out / "learner.lock"):
                folder = finished(out, package_missing=True)
        else:
            folder = finished(out)
        if not folder and not (waiting or args.wait_only):
            print(f"1/2  WU 학습 시작 또는 재개  {out}", flush=True)
            try:
                subprocess.run(
                    [*SCRIPT, "train", "--out", str(out), *train_flags], check=True
                )
            except subprocess.CalledProcessError as exc:
                # The train process already reported the original error.
                print(
                    f"학습 종료 코드 {exc.returncode}  대결 생략  {out / 'train.log'} 확인",
                    flush=True,
                )
                raise SystemExit(
                    exc.returncode if exc.returncode > 0 else 128 - exc.returncode
                ) from None
            folder = finished(out)
            if (
                not folder
                and (out / "complete").is_file()
                and (pointer := review.latest(out))
            ):
                run = review.read(out / "run.json")
                step = review.read(pointer)["step"]
                if (
                    run.get("sessions")
                    and step == run["sessions"][-1].get("until")
                    and step < len(run["schedule"])
                ):
                    print(
                        f"예약 정지  {step:,}회 저장 완료  최종 대결은 전체 학습 완료 후 실행",
                        flush=True,
                    )
                    if finish_interim is not None:
                        print("저장된 시점까지 중간 아레나를 마칩니다.", flush=True)
                        finish_interim.set()
                    return
        if not folder:
            raise SystemExit(
                "최종 저장이 확인되지 않아 대결을 시작하지 않습니다. 학습 상태를 확인하세요."
            )
        results = out / "arena"
        run_info = review.read(out / "run.json")
        long_eval = evaluation.long_arena(
            run_info.get("wu_matches"), run_info.get("wu_eval_through")
        )
        if args.pairs is None:
            args.pairs = evaluation.FINAL_GAMES // 2 if long_eval else 128
        if long_eval:
            if finish_interim is not None:
                finish_interim.set()
            options.extend(["--start", str(evaluation.FINAL_SEED)])
        print(
            f"2/2  최종 모델 대결  {', '.join(arena.SUITES[suite])}  상대당 {2 * args.pairs}반장",
            flush=True,
        )
        subprocess.run(
            [
                *SCRIPT,
                "compare",
                str(folder / "model.pt"),
                suite,
                "--pairs",
                str(args.pairs),
                "--workers",
                str(args.workers),
                *options,
                "--arena-log",
                str(out),
                "--out",
                str(results),
            ],
            check=True,
        )
        target = bundle(folder, results, args.pairs, suite)
        print(f"분석용 파일  {out / 'analysis.jsonl.gz'}")
        print(f"대결 완료  {target.resolve() / 'arena.json'}")
        print(f"bash scripts/mahjong_wu.sh receive 'SERVER:{target.resolve()}'")
        print(f"bash scripts/mahjong_wu.sh publish runs/incoming/{target.name}")
