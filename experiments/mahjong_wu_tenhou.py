"""One-shot public observer adaptation. Never start PPO or modify the parent."""

import argparse
import math
import shlex
from pathlib import Path

import torch

from experiments import mahjong_tenhou_source as source
from experiments import mahjong_wu_tenhou_fit as observer
from experiments.mahjong_mixed import policy_from_config
from experiments.mahjong_wu_display import show_tenhou
from experiments.mahjong_wu_fork import fork
from experiments.rollout_pool import lock


def adapt(saved, args, files):
    cfg = saved["config"]
    model = policy_from_config(cfg)
    model.load_state_dict(saved["policy"], strict=True)
    model.to(args.device).eval()
    train, valid = source.split(files, args.games, args.validation, args.seed)
    print(
        f"저장 {saved['iteration']}회  {args.device}  천봉 학습 {len(train):,}반장  검증 {len(valid):,}반장  "
        f"WU 검증 {args.selfplay}반장",
        flush=True,
    )
    print("천봉 검증 표본 준비", flush=True)
    checks = {
        "tenhou": list(observer.batches(files, valid, args, min(256, args.batch)))
    }
    views = []
    size = min(args.batch, 32)
    if args.selfplay:
        print("원본 WU 자기대국 생성", flush=True)
        checks["selfplay"], views = observer.selfplay(model, args.selfplay, args.seed)
        if views:
            baseline = observer.choices(model, views, size)
    else:
        print("WU 자기대국 검증 생략")
    scores = {}
    for key, data in checks.items():
        if not data:
            raise ValueError(f"검증 타패 없음  {key}")
        scores[key] = {
            "rows": sum(len(b[0]) for b in data),
            "before": observer.score(model, data),
        }
    training = observer.fit(
        model, observer.batches(files, train, args, args.batch), cfg, args.lr
    )
    training.update(
        games=len(train),
        lr=args.lr,
        batch=args.batch,
        samples=args.samples,
        seed=args.seed,
    )
    for key, data in checks.items():
        scores[key]["after"] = observer.score(model, data)
    if views:
        scores["selfplay"]["actor"] = observer.changes(
            views, baseline, observer.choices(model, views, size)
        )
    show_tenhou(scores)
    # Start from the original CPU tensors, including all buffers and all other
    # weights. Keep Adam history for every parameter that did not change.
    policy = saved["policy"].copy()
    opt = saved["optimizer"]
    (group,) = opt["param_groups"]
    state = opt["state"].copy()
    changed = []
    for (name, p), i in zip(model.named_parameters(), group["params"], strict=True):
        if not p.requires_grad:
            continue
        value = p.detach().cpu()
        if not torch.equal(policy[name], value):
            if not torch.isfinite(value).all():
                raise ValueError(f"nonfinite parameter {name}")
            changed.append(name)
            policy[name] = value
            state.pop(i, None)
    if not changed:
        raise ValueError("변경된 공개 예측기 가중치 없음")
    saved.update(policy=policy, optimizer=dict(opt, state=state))
    return {
        "training": training,
        "validation": len(valid),
        "selfplay": args.selfplay,
        "checks": scores,
        "changed": changed,
        "files": [f.name for f in files],
        "archive_sha256": source.SHA256
        if args.data is None or args.data.suffix not in (".db", ".sqlite")
        else None,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="WU latent의 공개 예측기만 천봉 봉황탁 기보로 추가 학습하고 자기대국용 분기를 만듭니다."
    )
    ap.add_argument(
        "--from", dest="parent", type=Path, help="기존 WU FTT latent 실행 폴더"
    )
    ap.add_argument("--out", type=Path, help="새 자기대국 폴더")
    ap.add_argument(
        "--control-out", type=Path, help="같은 저장본에서 원본 예측기를 고정하는 대조군"
    )
    ap.add_argument("--cache", type=Path, default=Path("runs/tenhou-data"))
    ap.add_argument(
        "--data",
        type=Path,
        help="기존 원본 압축 파일, 해당 폴더 또는 연도별 SQLite DB. 생략하면 원본 다운로드",
    )
    ap.add_argument(
        "--years",
        type=int,
        nargs="+",
        choices=source.YEARS,
        default=[2025],
        help="압축 파일에서 사용할 연도. 기본 2025",
    )
    ap.add_argument(
        "--prepare-only", action="store_true", help="다운로드와 DB 준비만 수행"
    )
    ap.add_argument(
        "--device",
        type=torch.device,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    ap.add_argument("--workers", type=int, default=4, help="기보 재생 CPU 프로세스 수")
    ap.add_argument(
        "--games",
        type=int,
        default=10000,
        help="천봉 학습 반장 상한. 0이면 검증용 10%%를 제외한 전체",
    )
    ap.add_argument("--validation", type=int, default=512, help="천봉 검증 반장 상한")
    ap.add_argument(
        "--selfplay",
        type=int,
        default=8,
        help="검증용 원본 WU 자기대국 반장 수. 0이면 생략",
    )
    ap.add_argument("--samples", type=int, default=4, help="국당 타패 표본 상한")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=17001222)
    args = ap.parse_args(argv)
    if (
        min(args.games, args.workers, args.selfplay) < 0
        or min(args.validation, args.samples, args.batch) < 1
        or not math.isfinite(args.lr)
        or args.lr <= 0
    ):
        ap.error("게임 수, 배치, 워커 수 또는 학습률을 확인하세요")
    if not args.prepare_only:
        if not args.parent or not args.out or not (args.parent / "run.json").is_file():
            ap.error("--from 기존_실행 --out 새_실행 지정 필요")
        for dst in (args.out, args.control_out):
            if dst is not None and (
                dst.exists()
                or dst.is_symlink()
                or dst.resolve().is_relative_to(args.parent.resolve())
            ):
                ap.error(f"원본 밖에 새 폴더를 지정하세요  {dst}")
        if args.device.type == "cuda" and not torch.cuda.is_available():
            ap.error("CUDA 사용 불가")
    files = source.prepare(args.data, args.cache, args.years)
    print("천봉 DB 준비 완료  " + "  ".join(map(str, files)), flush=True)
    if args.prepare_only:
        return
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with lock(args.out.parent / f".{args.out.name}.tenhou.lock", wait=False):
        fork(
            args.parent,
            args.out,
            public_latent=True,
            control_out=args.control_out,
            train_observer=lambda saved: adapt(saved, args, files),
        )
    print(f"검증 보고서  {args.out / 'tenhou.json'}")
    for dst in (args.out, args.control_out):
        if dst:
            print(
                f"자기대국 시작 명령  bash scripts/mahjong_wu.sh ftt --out {shlex.quote(str(dst))}"
            )


if __name__ == "__main__":
    main()
