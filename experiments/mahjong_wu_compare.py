"""Compare a WU checkpoint on paired walls against another run or a reference player."""

import os
import subprocess
import sys
from pathlib import Path

from experiments import mahjong_wu_review as review

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = {
    "wh": (
        "wh-0388.pt",
        "bd8f3bb59e86cf9ff12b7e323f7c6a2eb8a935725c96a449b726b64bea7e13e7",
    ),
    "wt": (
        "wt-0264.pt",
        "25eb909fe4690e08419633175234103de69e1c5310f4d7d4c42aeffe19e43c0c",
    ),
}
CHECKPOINTS = ROOT / "checkpoints/mahjong"
EXTERNAL = ("mahjax", "epsilon", "miai")
SUITE = (*REFERENCES, *EXTERNAL)
STAGES = {
    "curriculum": "curriculum.pt",
    "102400": "hanchan-102400.pt",
    "final": "model.pt",
}


def options(p):
    p.add_argument("a", type=Path, help="run directory, review, .pt, wh or wt")
    p.add_argument(
        "b",
        type=Path,
        help=f"same as A, or mortal, all ({', '.join(SUITE)}) or any individual opponent",
    )
    p.add_argument("--stage", choices=(*STAGES, "latest"), default="final")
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
    name = str(path).lower()
    if name == "best":
        name = "wh"
    if name in REFERENCES and not path.exists():
        filename, checksum = REFERENCES[name]
        checkpoint = CHECKPOINTS / filename
        if review.digest(checkpoint) != checksum:
            raise ValueError(f"{filename} checkpoint checksum mismatch")
        return checkpoint
    if (
        stage == "latest"
        and (path / "run.json").is_file()
        and not (path / review.MANIFEST).exists()
    ):
        # Recovery files can be pruned while opponents download. Pin this
        # committed policy once so all opponents face the same weights.
        return review.pack(path) / "model.pt"
    file = STAGES["final" if stage == "latest" else stage]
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
    if args.pairs < 1 or args.workers < 1:
        raise ValueError("positive pair and worker counts required")
    if args.pairs % 4:
        print("시작 좌석 균형을 맞추려면 --pairs를 4의 배수로 지정하세요.")
    a = resolve(args.a, args.stage)
    if str(args.b).lower() == "all" and not args.b.exists():
        for name in SUITE:
            match(args, a, Path(name), args.out / name if args.out else None)
    else:
        match(args, a, args.b, args.out)


def setup_opponent(opponent, env):
    from experiments.rollout_pool import lock

    refs = ROOT / "runs/refs"
    refs.mkdir(parents=True, exist_ok=True)
    with lock(refs / f"{opponent}.lock"):
        subprocess.run(
            ["bash", "scripts/mahjong_opponents.sh", opponent], env=env, check=True
        )


def prepare(check_only):
    """Prepare a shared checkout from a network-enabled CPU node."""
    import torch

    from experiments.mahjong_mixed import load
    from experiments.mahjong_vs_sl import choose_greedy
    from play.mahjong.table import Table

    torch.set_num_threads(1)
    print(f"CPU  {sys.executable}  {ROOT}", flush=True)
    for name in REFERENCES:
        model = load(resolve(Path(name), "final"))
        t = Table((), 1000570000, 169)
        t.play(choose_greedy(t.choices, model.action_logits([t.observation])[0], model))
        print(f"{name}  추론 통과", flush=True)
    env = dict(
        os.environ,
        PYTHON_BIN=sys.executable,
        CUDA_VISIBLE_DEVICES="",
        WU_ARENA_OFFLINE="1" if check_only else "0",
    )
    # Use the JDK in the shared checkout even if the CPU node has a system JDK.
    env.pop("JAVA_HOME", None)
    for name in EXTERNAL:
        print(f"{name}  {'오프라인 검사' if check_only else '준비'}", flush=True)
        setup_opponent(name, env)
        subprocess.run(
            ["bash", "scripts/mahjong_arena.sh", name, "--check-only"],
            env=env,
            check=True,
        )
    if not check_only:
        (ROOT / "runs/refs/players/.wu-ready").touch()
    print("WU 대결 준비 완료  WH, WT, MahJax, Epsilon, Miai")


def match(args, a, reference, out):
    from experiments import mahjong_arena as arena
    from experiments.rollout_pool import lock

    name = str(reference).lower()
    external = name in (*EXTERNAL, "mortal") and not reference.exists()
    opponent = name if external else "past"
    b = None if external else resolve(reference, args.stage)
    a_hash = arena.fingerprint(a)
    b_hash = arena.fingerprint(b) if b else None
    tag = b_hash[:12] if b_hash else opponent
    print(
        f"A {a}\nB {b or opponent}\n{args.pairs}쌍, 총 {2 * args.pairs}반장", flush=True
    )
    out = out or Path("runs/wu-arena") / f"{a_hash[:12]}-vs-{tag}-{args.start}"
    out.mkdir(exist_ok=True, parents=True)
    cmd = [
        opponent,
        "--checkpoint",
        str(a),
        "--games",
        str(args.pairs),
        "--start",
        str(args.start),
        "--workers",
        str(args.workers),
        "--out",
        str(out),
    ]
    if b:
        cmd.extend(["--previous", str(b)])
    if args.verify_only:
        cmd.append("--verify-only")
    with lock(out / "compare.lock", wait=False):
        if external and not args.verify_only:
            env = dict(os.environ, PYTHON_BIN=sys.executable)
            # Keep JAX, Java and the opponents' Python extensions out of PPO.
            setup_opponent(opponent, env)
            subprocess.run(
                ["bash", "scripts/mahjong_arena.sh", *cmd], env=env, check=True
            )
        else:
            arena.main(cmd)
        seats = review.read(out / "all_seats.json")
        pairs = review.read(out / "paired.json")
        print("모델   평균순위      1위      2위      3위      4위    화료율    방총률")
        report = {}
        for key, name, path, checksum in (
            ("A", "ppo", a, a_hash),
            ("B", opponent, b or opponent, b_hash),
        ):
            row = seats[name]
            report[key] = dict(row, path=str(path), sha256=checksum)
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
