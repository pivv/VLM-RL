"""Compare a WU checkpoint on paired walls against another run or a reference player."""

import os
import subprocess
import sys
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue
from time import perf_counter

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
VARIANTS = ("miai-a", "miai-c", "miai-h")
SUITE = (*REFERENCES, *EXTERNAL, *VARIANTS)
CORE = ("mahjax", "epsilon")
SUITES = {"standard": (*REFERENCES, *CORE), "all": SUITE, "core": CORE}
STAGES = {
    "curriculum": "curriculum.pt",
    "102400": "hanchan-102400.pt",
    "final": "model.pt",
}


def resources(p):
    p.add_argument("--arena-gpus", type=int, help="GPU slots for matchups (0 for CPU)")
    p.add_argument(
        "--arena-tables",
        type=int,
        help="tables per matchup, 0 for scalar CPU (web uses --workers)",
    )
    p.add_argument("--arena-jobs", type=int, help="concurrent opponent processes")


def options(p):
    resources(p)
    p.add_argument(
        "a",
        type=Path,
        help="run, run@update, review, .pt, wh, wt, web or external player",
    )
    p.add_argument(
        "b",
        type=Path,
        help=f"same as A, mortal, standard (wh, wt, mahjax, epsilon), core (mahjax, epsilon), all ({', '.join(SUITE)}) or any individual opponent",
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
    p.add_argument("--arena-log", type=Path, help="record final suite on this run")


def resolve(path, stage):
    if path.is_file():
        return path
    run, marker, update = str(path).rpartition("@")
    if marker and run and update.isdecimal() and not path.exists():
        checkpoint = Path(run) / "arena-progress" / f"{int(update):04d}" / "model.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"중간 아레나 모델이 없습니다  {checkpoint}")
        return checkpoint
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
    from experiments.mahjong_wu_practice import available_cpus

    candidate = adapter(args.a)
    a = args.a if candidate else resolve(args.a, args.stage)
    suite = None if args.b.exists() else SUITES.get(str(args.b).lower())
    refs = [Path(x) for x in suite if x != candidate] if suite else [args.b]
    devices = args.arena_gpus or 0
    if devices < 0 or (args.arena_tables is not None and args.arena_tables < 0):
        raise ValueError("invalid arena resources")
    if args.verify_only:
        devices = 0
    web = "web" in (candidate, adapter(args.b))
    if devices and web:
        raise ValueError("웹 AI는 CPU 대국만 지원합니다. --arena-gpus를 빼세요.")
    if devices:
        import torch

        if devices > torch.cuda.device_count():
            raise ValueError(
                f"arena requested {devices} GPUs but {torch.cuda.device_count()} are visible"
            )
        if args.arena_tables == 0:
            raise ValueError("scalar evaluation requires --arena-gpus 0")
    cpus = available_cpus()
    jobs = (
        args.arena_jobs
        if args.arena_jobs is not None
        else (devices or max(1, cpus // max(3, args.workers + 1)))
    )
    if jobs < 1:
        raise ValueError("--arena-jobs must be positive")
    jobs = min(len(refs), jobs)
    tables = 0 if web else args.arena_tables
    if tables is None:
        tables = 256 if devices else 32
    limit = min(2 * args.pairs, tables or args.workers)
    print(
        f"대결 {len(refs)}종  동시 {jobs}종  CPU 한도 {cpus}  GPU {devices}  상대당 최대 {limit}탁  CPU 워커 {args.workers}",
        flush=True,
    )
    slots = SimpleQueue()
    for j in range(jobs):
        slots.put(j % devices if devices else None)

    from experiments import mahjong_wu_evaluation as evaluation

    failed = []
    if args.arena_log:
        if not suite or args.out is None:
            raise ValueError("final arena log needs a suite and an output directory")
        meta = review.read(args.arena_log / "run.json")
        final = evaluation.Stage(
            len(meta["schedule"]), meta["goals"]["matches"], "model.pt", ()
        )

    def run(ref):
        index = slots.get()
        try:
            local = Namespace(**vars(args))
            local.arena_jobs = jobs
            local.arena_tables = tables
            local.gpu_index = index
            out = args.out / ref.name if suite and args.out else args.out
            match(local, a, ref, out)
            if args.arena_log:
                evaluation.record(args.arena_log, out, final, ref.name)
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            subprocess.SubprocessError,
        ) as exc:
            if not args.arena_log:
                raise
            failed.append(ref.name)
            evaluation.failure(args.arena_log, final, ref.name, exc)
        finally:
            if args.arena_log:
                evaluation.refresh(args.arena_log)
            slots.put(index)

    started = perf_counter()
    if jobs == 1:
        for ref in refs:
            run(ref)
    else:
        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(run, refs))
    print(f"전체 대결 경과 {perf_counter() - started:.1f}초", flush=True)
    if failed:
        raise SystemExit(f"아레나 일부 실패 {failed}  완료한 대결은 보존했습니다.")


def adapter(path):
    name = str(path).lower()
    # The checkout itself includes a web/ directory.
    if name == "miai-b":
        return "miai"
    return name if name in (*EXTERNAL, *VARIANTS, "mortal", "web") else None


def setup_opponent(opponent, env):
    from experiments.rollout_pool import lock

    if opponent == "miai-a":
        opponent = "miai"
    refs = ROOT / "runs/refs"
    refs.mkdir(parents=True, exist_ok=True)
    if "WU_ARENA_OFFLINE" not in env and (
        (opponent == "miai-h" and (refs / "players/.wu-ready").exists())
        or (opponent in CORE and (refs / "players/.wu-core-ready").exists())
    ):
        env = dict(env, WU_ARENA_OFFLINE="1")
    family = "miai" if opponent in ("miai-h", "miai-c") else opponent
    with lock(refs / f"{family}.lock"):
        subprocess.run(
            ["bash", "scripts/mahjong_opponents.sh", opponent], env=env, check=True
        )


def _preflight_players(suite):
    # Include late FTT opponents even when the final tournament is unchanged.
    return (*SUITES[suite], "miai-c") if suite == "standard" else SUITES[suite]


def prepare(check_only, mortal=False, suite="standard"):
    """Prepare a shared checkout from a network-enabled CPU node."""
    import torch

    from experiments.mahjong_mixed import load
    from experiments.mahjong_vs_sl import choose_greedy
    from play.mahjong.table import Table

    torch.set_num_threads(1)
    print(f"CPU  {sys.executable}  {ROOT}", flush=True)
    for name in SUITES[suite]:
        if name not in REFERENCES:
            continue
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
    players = _preflight_players(suite)
    for name in (*players, *(["mortal"] if mortal else [])):
        if name in REFERENCES:
            continue
        print(f"{name}  {'오프라인 검사' if check_only else '준비'}", flush=True)
        if name not in ("miai-a", "miai-c") or "miai" not in players:
            setup_opponent(name, env)
        subprocess.run(
            ["bash", "scripts/mahjong_arena.sh", name, "--check-only"],
            env=env,
            check=True,
        )
    if not check_only:
        marker = ".wu-ready" if suite == "all" else ".wu-core-ready"
        (ROOT / "runs/refs/players" / marker).touch()
    print(
        "WU 대결 준비 완료  " + ", ".join(players) + (", Mortal-S42" if mortal else "")
    )


def arena_rates(seats, behavior):
    """All verified seats in both lineups, never the focal-only summary."""
    ranks = seats.get("rank_rates")
    if ranks is None:
        counts = seats.get("ranks", ())
        ranks = [n / sum(counts) for n in counts] if sum(counts) else [None] * 4
    hands = seats.get("hands")
    observed = behavior.get("hands")

    def rate(name):
        value = seats.get(name + "_rate")
        if value is None and hands and name in seats:
            value = seats[name] / hands
        return value

    def decision(name):
        if observed and (not hands or hands == observed) and name in behavior:
            return behavior[name] / observed
        return None

    return (
        hands or observed,
        *ranks,
        rate("agari"),
        rate("deal_in"),
        decision("riichi_hands"),
        decision("open_hands"),
    )


def print_rates(sides):
    """Rank rates use seats. Other rates use seat-rounds, including draws."""
    if not any(value is not None for rates in sides.values() for value in rates[1:]):
        return
    from experiments.mahjong_wu_display import cells

    print(
        "  모델  좌석·국     1위     2위     3위     4위    화료    방총    리치    부로"
    )
    for name, (hands, *rates) in sides.items():
        n = f"{hands:,}" if hands else "-"
        cols = "".join(f"{x:8.2%}" if x is not None else "       -" for x in rates)
        print(f"  {name}{' ' * (4 - cells(name))}{n:>9}{cols}")


def match(args, a, reference, out):
    from experiments import mahjong_arena as arena
    from experiments.rollout_pool import lock

    candidate = adapter(a) or "ppo"
    opponent = adapter(reference) or "past"
    if candidate == opponent:
        raise ValueError("select two different players")
    external = [
        x for x in (candidate, opponent) if x in (*EXTERNAL, *VARIANTS, "mortal")
    ]
    b = resolve(reference, args.stage) if opponent == "past" else None
    a_hash = arena.fingerprint(a) if candidate == "ppo" else None
    b_hash = arena.fingerprint(b) if b else None
    tag = b_hash[:12] if b_hash else opponent
    print(
        f"A {a}\nB {b or opponent}\n{args.pairs}쌍, 총 {2 * args.pairs}반장", flush=True
    )
    out = (
        out
        or Path("runs/wu-arena") / f"{(a_hash or candidate)[:12]}-vs-{tag}-{args.start}"
    )
    out.mkdir(exist_ok=True, parents=True)
    cmd = [
        opponent,
        "--checkpoint" if a_hash else "--candidate",
        str(a) if a_hash else candidate,
        "--games",
        str(args.pairs),
        "--start",
        str(args.start),
        "--workers",
        str(args.workers),
        "--out",
        str(out),
    ]
    device = (
        "cuda"
        if args.gpu_index is not None and "web" not in (candidate, opponent)
        else "cpu"
    )
    cmd += ["--arena-device", device, "--arena-tables", str(args.arena_tables)]
    if b:
        cmd.extend(["--previous", str(b)])
    if args.verify_only:
        cmd.append("--verify-only")
    else:
        cmd.append("--skip-failed-pairs")
    with lock(out / "compare.lock", wait=False):
        if (
            (external and not args.verify_only)
            or args.arena_jobs > 1
            or device == "cuda"
        ):
            env = dict(os.environ, PYTHON_BIN=sys.executable)
            if device == "cuda":
                visible = env.get("CUDA_VISIBLE_DEVICES")
                env["CUDA_VISIBLE_DEVICES"] = (
                    visible.split(",")[args.gpu_index]
                    if visible
                    else str(args.gpu_index)
                )
            else:
                env["CUDA_VISIBLE_DEVICES"] = ""
            if not args.verify_only:
                for bot in external:
                    setup_opponent(bot, env)
            subprocess.run(
                ["bash", "scripts/mahjong_arena.sh", *cmd], env=env, check=True
            )
        else:
            arena.main(cmd)
        seats = review.read(out / "all_seats.json")
        pairs = review.read(out / "paired.json")
        path = out / "behavior.json"
        behavior = review.read(path) if path.exists() else {}
        report = {}
        sides = {}
        for key, name, path, checksum in (
            ("A", candidate, a, a_hash),
            ("B", opponent, b or opponent, b_hash),
        ):
            row = seats[name]
            report[key] = dict(row, path=str(path), sha256=checksum)
            sides[key] = arena_rates(row, behavior.get(name, {}))
        print(
            f"평균 순위  A {report['A']['avg_rank']:.3f}  B {report['B']['avg_rank']:.3f}"
        )
        print_rates(sides)
        if pairs["pairs"] < args.pairs:
            print(
                f"유효 {pairs['pairs']}/{args.pairs}쌍  제외 {args.pairs - pairs['pairs']}쌍  {out / 'excluded.json'} 확인"
            )
        ci = pairs.get("bootstrap_95", {}).get("rank_gap")
        print(f"평균 순위 차이 A−B {pairs['rank_gap']:+.3f} (음수면 A 우세)")
        if ci:
            print(f"시드 쌍 기준 95% 신뢰구간 [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        arena.dump(
            out / "comparison.json",
            dict(
                report,
                pairs=pairs["pairs"],
                requested_pairs=args.pairs,
                excluded_pairs=args.pairs - pairs["pairs"],
                rank_gap=pairs["rank_gap"],
                rank_gap_95=ci,
            ),
        )
        print(f"비교 결과  {out.resolve()}")


def smoke(devices, mortal=False, suite="standard"):
    """Offline inference through each adapter, collecting all failures at once."""
    import torch

    from experiments import mahjong_arena_batch as batch
    from experiments import mahjong_ppo as ppo
    from experiments import mahjong_recipe as recipe
    from experiments.mahjong_mixed import load, policy_from_config
    from vlm_rl.envs.mahjong import wt_batch, wu_table, wu_turn, wu_wall

    if not 0 <= devices <= torch.cuda.device_count():
        raise ValueError("invalid number of visible arena GPUs")
    torch.set_num_threads(1)
    failures = []
    for i in range(max(1, devices)):
        device = "cuda" if devices else "cpu"
        if devices:
            torch.cuda.set_device(i)
        with torch.inference_mode(), wt_batch.feature_backend(device):
            lanes = [batch.EventLane(1222 + j, 169) for j in range(4)]
            wu_wall.deal(lanes)
            walls = wu_wall.WallPool()
            walls.reset(lanes)
            wu_table.Engine(lanes, walls).deal(lanes)
            for name in ("wu", *SUITES[suite]):
                if name != "wu" and name not in REFERENCES:
                    continue
                try:
                    if name == "wu":
                        cmd = recipe.command(
                            "public_players_forecast_critic", "train", experiment="WU"
                        )
                        _, args = ppo.parse_args(cmd[4:] + ["--critic-mode", "vrpo"])
                        model = policy_from_config(ppo.training_config(args))
                    else:
                        model = load(resolve(Path(name), "final"))
                    actions = batch.decisions(model.to(device).eval(), lanes)
                    wu_turn.play_batch(list(zip(lanes, actions, strict=True)))
                    print(f"{name}  {device} {i}  4탁 추론·전이 통과", flush=True)
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    ImportError,
                    subprocess.SubprocessError,
                ) as exc:
                    failures.append((name, str(exc)))
    env = dict(
        os.environ,
        PYTHON_BIN=sys.executable,
        WU_ARENA_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
    )
    for name in (*_preflight_players(suite), *(["mortal"] if mortal else [])):
        if name in REFERENCES:
            continue
        try:
            setup_opponent(name, env)
            subprocess.run(
                ["bash", "scripts/mahjong_arena.sh", name, "--check-only"],
                check=True,
                env=env,
                timeout=180,
            )
        except (
            OSError,
            ValueError,
            RuntimeError,
            ImportError,
            subprocess.SubprocessError,
        ) as exc:
            failures.append((name, str(exc)))
    if failures:
        raise SystemExit(f"아레나 사전 검사 실패  {failures}")
    print("아레나 사전 검사 통과  학습·모델 저장 없음")
