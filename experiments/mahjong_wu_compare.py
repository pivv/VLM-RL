"""Compare two WU runs on paired walls using their own saved architectures."""

from pathlib import Path

from experiments import mahjong_wu_review as review

STAGES = {
    "curriculum": "curriculum.pt",
    "102400": "hanchan-102400.pt",
    "final": "model.pt",
}


def options(p):
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--stage", choices=STAGES, default="final")
    p.add_argument(
        "--pairs",
        type=int,
        default=128,
        help="two hanchans per pair, multiples of four balance all starting seats",
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--start", type=int, default=1000570000)
    p.add_argument("--out", type=Path)
    p.add_argument("--verify-only", action="store_true")


def resolve(path, stage):
    if path.is_file():
        return path
    file = STAGES[stage]
    if (path / review.MANIFEST).is_file():
        manifest = review.verify(path)
        if stage == "final" and not review.read(path / "summary.json")["finished"]:
            raise ValueError(
                "incomplete review. Select an earlier stage or the explicit model.pt file"
            )
        if file not in manifest["files"]:
            raise ValueError(f"{file} not in this review")
        return path / file
    if (path / "run.json").is_file():
        pointer = review.latest(path)
        cfg = review.read(path / "config.json")
        step = review.read(pointer)["step"] if pointer else -1
        if file not in {name for i, name in review.snapshots(cfg).items() if i <= step}:
            raise ValueError(f"{file} has not been committed in {path}")
        path = path / "models"
    if not (path / file).is_file():
        raise FileNotFoundError(path / file)
    return path / file


def compare(args):
    from experiments import mahjong_arena as arena
    from experiments.rollout_pool import lock

    a, b = [resolve(path, args.stage) for path in (args.a, args.b)]
    if args.pairs < 1 or args.workers < 1:
        raise ValueError("positive pair and worker counts required")
    if args.pairs % 4:
        print("시작 좌석 균형을 맞추려면 --pairs를 4의 배수로 지정하세요.")
    print(f"A {a}\nB {b}\n{args.pairs}쌍, 총 {2 * args.pairs}반장", flush=True)
    out = (
        args.out
        or Path("runs/wu-arena")
        / f"{arena.fingerprint(a)[:12]}-vs-{arena.fingerprint(b)[:12]}-{args.start}"
    )
    out.mkdir(exist_ok=True, parents=True)
    cmd = [
        "past",
        "--checkpoint",
        str(a),
        "--previous",
        str(b),
        "--games",
        str(args.pairs),
        "--start",
        str(args.start),
        "--workers",
        str(args.workers),
        "--out",
        str(out),
    ]
    if args.verify_only:
        cmd.append("--verify-only")
    with lock(out / "compare.lock", wait=False):
        arena.main(cmd)
        seats = review.read(out / "all_seats.json")
        pairs = review.read(out / "paired.json")
        print("모델   평균순위      1위      2위      3위      4위    화료율    방총률")
        report = {}
        for key, name, path in (("A", "ppo", a), ("B", "past", b)):
            row = seats[name]
            report[key] = dict(row, path=str(path), sha256=arena.fingerprint(path))
            rates = [*row["rank_rates"], row["agari_rate"], row["deal_in_rate"]]
            print(
                f"{key}      {row['avg_rank']:.3f}   "
                + " ".join(f"{r:7.2%}" for r in rates)
            )
        ci = pairs.get("bootstrap_95", {}).get("rank_gap")
        print(f"평균 순위 차이 A−B {pairs['rank_gap']:+.3f} (음수면 A 우세)")
        if ci:
            print(f"시드 쌍 기준 95% 신뢰구간 [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        arena.dump(
            out / "comparison.json",
            dict(report, pairs=args.pairs, rank_gap=pairs["rank_gap"], rank_gap_95=ci),
        )
        print(f"비교 결과  {out.resolve()}")
