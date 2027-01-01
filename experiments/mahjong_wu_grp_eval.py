"""Compare frozen WU reward predictors on the same unfinished hand boundaries."""

import hashlib
import json

import numpy as np
import torch

from experiments import mahjong_grp as grp
from experiments import mahjong_wu_analysis as analysis
from experiments import mahjong_wu_placement as placement
from experiments import mahjong_wu_rank_audit as rank
from experiments import mahjong_wu_review as review
from experiments.mahjong_wu_scale import WU_UTILITY
from experiments.run_storage import digest, write_json


def _checkpoint(out, commit, active):
    """Read only the pending cohort and learner. Never invoke resume/repair."""
    name = commit.get("file")
    if not name or not (out / name).is_file():
        return None, [], None
    path = out / name
    if path.name != name or digest(path) != commit["sha256"]:
        raise ValueError("최근 학습 체크포인트 SHA-256 불일치")
    saved = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    state = saved["self_grp"]
    if (
        saved["iteration"] != commit["step"]
        or (state["active"] or grp.PROGRESS) != active
    ):
        raise ValueError("학습 체크포인트와 GRP 기록 불일치")
    learner = state.get("learner")
    if not learner:
        # Legacy sliding windows contain previously fitted games.
        return None, [], None
    model = grp.GlobalReward(learner.get("inputs", "gaps"))
    model.load_state_dict(learner["model"])
    fresh = state["seen"] - state["last_fit"]
    if not 0 <= fresh <= len(state["games"]):
        raise ValueError("GRP 미학습 반장 수 불일치")
    # Ignore the 64 retained practice contexts even when fresh == 0.
    games = state["games"][-fresh:] if fresh else []
    if len({g["seed"] for g in games}) != fresh:
        raise ValueError("GRP 미학습 반장 시드 중복")
    return model.eval(), games, state["seen"]


def _models(out, commit, sources, baseline):
    step = commit["step"]
    active = sources.get(step)
    if not active or active == grp.PROGRESS:
        raise ValueError("보상용 GRP 첫 채택 대기 중")
    candidate, fresh, seen = _checkpoint(out, commit, active)
    judges, labels = {}, {}
    if baseline is None:
        # Use a stable reference across later promotions. Runs that started
        # with the global architecture can use their earliest distinct model.
        prior = [
            i
            for i, s in sources.items()
            if isinstance(s, dict) and s["sha256"] != active["sha256"]
        ]
        old = [i for i in prior if sources[i].get("inputs", "rank") != "global"]
        ref = old[-1] if old else prior[0] if prior else None
    else:
        ref = baseline
        if not isinstance(sources.get(ref), dict) or ref >= step:
            raise ValueError("기준 저장 회차에 이전 GRP가 없습니다")
        if sources[ref]["sha256"] == active["sha256"]:
            raise ValueError("지정한 기준과 현역이 같은 GRP입니다")
    for label, index in (("기준", ref), ("현역", step)):
        if index is None:
            continue
        judge, origin = rank.evaluator(out, index, sources=sources)
        if judge is None:
            if label == "기준" and baseline is None:
                print(f"자동 기준 {index}회 제외  {origin}", flush=True)
                continue
            raise ValueError(origin)
        source = sources[index]
        judges[label] = judge
        labels[label] = {
            "step": index,
            "inputs": judge.inputs,
            "sha256": source["sha256"],
        }
    labels["현역"]["first"] = min(i for i, s in sources.items() if s == active)
    if candidate is not None:
        judges["후보"] = candidate
        labels["후보"] = {
            "step": step,
            "inputs": candidate.inputs,
            "sha256": commit["sha256"],
        }
    return judges, labels, fresh, seen


def _arena(args, completed, sources, paired_jobs, step):
    games = [
        g
        for g in completed
        if not g.get("error")
        and g["step"] <= step
        and (args.step is None or g["step"] == args.step)
        and (not args.opponent or g["opponent"] == args.opponent)
    ]
    if not games and (args.step is not None or args.opponent):
        raise ValueError("필터에 해당하는 완료 대결 없음")
    steps = sorted({g["step"] for g in games}, reverse=True)[: args.last or 3]
    selected, rows = [], []
    for game in games:
        if game["step"] not in steps:
            continue
        name = game["opponent"]
        source = sources[game["step"], name]
        _, jobs, _, _ = paired_jobs(args, game, source)
        print(f"점수판  {name}@{game['step']}  {len(jobs):,}반장", flush=True)
        selected.append(
            {k: game[k] for k in ("opponent", "step", "pairs", "forecast_key")}
        )
        for job in jobs:
            data, _ = rank.read_game(job)
            match = data["match"]
            rows.append(
                (
                    match["seed"],
                    name,
                    match["ranks"],
                    list(placement.scoreboards(match)),
                )
            )
    return selected, rows


def _comparison(seeds, base, new):
    # A single wall can recur across lineups, opponents and arena saves.
    delta = base - new
    return {"gain": float(delta.mean()), "ci": placement.paired_interval(seeds, delta)}


@torch.inference_mode()
def evaluate(rows, judges, device, *, seen=0):
    """Each hanchan contributes equally, regardless of length or WU lineup."""
    games = [r for r in rows if len(r[3]) > 1]
    if not games:
        return {}
    seeds, rivals, ranks, histories = zip(*games, strict=True)
    y = np.asarray(ranks) - 1
    if not (np.sort(y, axis=1) == np.arange(4)).all():
        raise ValueError("반장 최종 순위 오류")
    seeds = np.asarray(seeds)
    lengths = np.asarray([len(h) - 1 for h in histories])
    start = lengths.cumsum() - lengths
    indices = np.repeat(np.arange(len(games)), lengths)
    truth = y[indices]
    target = np.eye(4)[truth]
    boards = np.vstack(histories)
    # Every board up to the start of the last hand appears exactly once.
    # Each post-settlement prediction uses the following hand's opening board.
    pre = np.arange(len(indices)) + indices
    post = pre + 1
    x = torch.as_tensor(boards, device=device, dtype=torch.long)
    utility = np.asarray(WU_UTILITY) / 1000
    # Use the trainer's sampling rule on the pending cohort.
    rng = torch.Generator().manual_seed(grp.WU_SELF_GRP["seed"] + seen)
    probe = torch.randperm(len(post), generator=rng)[: grp.PROBE_BOARDS].numpy()
    sample = x[torch.as_tensor(post[probe], device=device)]
    result = {
        "matches": len(games),
        "seeds": len(np.unique(seeds)),
        "boards": len(post),
        "excluded": len(rows) - len(games),
        "probe_boards": len(probe),
        "scores": {},
        "comparisons": {},
        "slices": {},
    }
    errors = {}
    groups = {}
    if any(rivals):
        for name in sorted(set(rivals)):
            groups[name] = np.asarray(rivals)[indices] == name
    rounds = boards[post, 1]
    points = np.sort(boards[post, 3:], axis=1)
    groups.update(
        {
            "남3·4국": (rounds >= 6) & (rounds < 8),
            "서장": rounds >= 8,
            "3·4위 ≤3천점": points[:, 1] - points[:, 0] <= 3000,
        }
    )

    def average(rows):
        return np.add.reduceat(rows.mean(1), start) / lengths

    def measure(label, probabilities):
        before, after = probabilities[pre], probabilities[post]
        if not np.isfinite(probabilities).all():
            raise ValueError(f"{label} GRP 확률 오류")
        a = average((before @ utility - utility[truth]) ** 2)
        b = (after @ utility - utility[truth]) ** 2
        errors[label] = average(b)
        record = {
            "rmse": float(np.sqrt(errors[label].mean()) * 1000),
            "pre_rmse": float(np.sqrt(a.mean()) * 1000),
            "top1": float(average(after.argmax(-1) == truth).mean()),
            "brier4": float(average((after[..., 3] - target[..., 3]) ** 2).mean()),
            "brier": float(average(((after - target) ** 2).sum(-1)).mean()),
        }
        result["scores"][label] = record
        if label == "현역":
            record["update"] = _comparison(seeds, a, errors[label])
        if label not in judges:
            return
        record["nll"] = float(
            average(-np.log((after * target).sum(-1).clip(1e-12))).mean()
        )
        for name, mask in groups.items():
            if mask.any():
                group = result["slices"].setdefault(
                    name, {"boards": int(mask.sum()), "rmse": {}}
                )
                # Subgroup unit is one boundary; no extra weight for its actions.
                group["rmse"][label] = float(np.sqrt(b[mask].mean()) * 1000)
        judge = judges[label]
        record["probe"] = grp._probe(
            judge, sample, grp.placement(judge, sample, WU_UTILITY), WU_UTILITY
        )

    current = (-boards[:, 3:]).argsort(kind="stable").argsort()
    measure("순위 유지", np.eye(4)[current])
    measure(
        "진행도",
        torch.stack([grp.proxy(x, u.tolist())[1] for u in torch.eye(4)], -1)
        .cpu()
        .numpy(),
    )
    for label, judge in judges.items():
        print(
            f"  {label}  {judge.inputs}  {len(games):,}반장  {len(post):,}국",
            flush=True,
        )
        p = torch.cat([judge(chunk).ranks for chunk in x.split(4096)])
        measure(label, p.cpu().numpy().astype(float))
    for base, new in (
        ("기준", "현역"),
        ("현역", "후보"),
        ("진행도", "현역"),
        ("순위 유지", "현역"),
    ):
        if base in errors and new in errors:
            result["comparisons"][f"{base}→{new}"] = _comparison(
                seeds, errors[base], errors[new]
            )
    return result


def run(args, completed, arena_sources, paired_jobs):
    out = args.out
    pointer = review.latest(out)
    if pointer is None:
        raise ValueError("저장된 WU 실행 없음")
    commit = review.read(pointer)
    step = commit["step"]
    sources = rank.placement_sources(out, step)
    print(f"저장 {step}회  GRP 대조  {args.device}", flush=True)
    judges, labels, pending, seen = _models(out, commit, sources, args.baseline_step)
    for judge in judges.values():
        judge.to(args.device)
    selected, arena = _arena(args, completed, arena_sources, paired_jobs, step)
    fresh = [
        (
            g["seed"],
            "",
            g["ranks"],
            [
                (g["length"], 0, 0, *([25000] * 4)),
                *((g["length"], *b) for b in g["boundaries"]),
            ],
        )
        for g in pending
    ]
    data = {
        "step": step,
        "seen": seen,
        "models": labels,
        "utility": WU_UTILITY,
        "arenas": selected,
        "samples": {},
    }
    for name, rows, offset in (("자기대국", fresh, seen), ("아레나", arena, 0)):
        if rows:
            print(name, flush=True)
            stats = evaluate(rows, judges, args.device, seen=offset)
            if stats:
                data["samples"][name] = stats
    if not data["samples"]:
        raise ValueError("미학습 반장 또는 평가 가능한 아레나 국이 없습니다")
    folder = out / "grp-eval"
    folder.mkdir(exist_ok=True)
    key = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]
    path = folder / f"{step:04}-{key}.json"
    write_json(path, data)
    write_json(out / "grp-eval.json", data)
    analysis.grp_eval(data, detail=True)
    print(f"결과 저장  {path}")
