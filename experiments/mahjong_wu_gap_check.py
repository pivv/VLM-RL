"""Rescore frozen riichi/hold trials without changing the continuation policy."""

from argparse import Namespace

import numpy as np
import torch

from experiments import mahjong_wu_audit as audit
from experiments import mahjong_wu_evaluation as arena
from experiments import mahjong_wu_review as review
from experiments.mahjong_wu_discard_check import decisions
from experiments.mahjong_wu_placement import paired_interval
from vlm_rl.envs.mahjong import wt_batch, wu_interaction


def _forecast(action):
    p = np.asarray(action["later_by_seat"])
    if p.shape != (3, 2) or len(action["rival_draw_by_seat"]) != 3:
        raise ValueError("상대별 리치 예측 형식 오류")
    return [
        *p[:, 0],
        *p[:, 1],
        action["self_draw"],
        np.mean(action["rival_draw_by_seat"]),
    ]


def _events(arm):
    # Archived trials preserve winners of each ron but only a flag for rival draws.
    return [
        *(int(j in arm[k]) for k in ("later_to", "ron_from") for j in range(3)),
        int(arm["won"] and not arm["ron_from"]),
        int(arm["rival_draw"]) / 3,
    ]


def score(rows, forecasts):
    """Matched MSE reductions. Keep the three rival-specific targets distinct."""
    sites, events = [], []
    for i, row in enumerate(rows):
        expected = [a["index"] for a in row["actions"]]
        for trial in row["trials"]:
            if [a["action"] for a in trial] != expected:
                raise ValueError("저장된 선언·보류 분기 순서 불일치")
            if any(a["direct"] for a in trial):
                continue
            sites.append(i)
            events.append([_events(a) for a in trial])
    if not sites:
        raise ValueError("첫 타패를 양쪽 모두 통과한 분기가 없습니다.")
    seeds = np.array([rows[i]["seed"] for i in sites])
    pressure = np.array([rows[i]["threat"] == "reach" for i in sites])
    order = sorted(forecasts)
    values = np.array([forecasts[k] for k in order], dtype=float)
    if (
        values.shape != (len(order), len(rows), 2, 8)
        or not np.isfinite(values).all()
        or ((values < 0) | (values > 1)).any()
    ):
        raise ValueError("유효하지 않은 리치 예측값")
    # [reference + checkpoints, walls, actions, event fields]
    all_values = np.concatenate([np.asarray(events)[None], values[:, sites]], axis=0)
    gaps = 100 * (all_values[:, :, 0] - all_values[:, :, 1])
    results = []

    def measure(label, delta, mask):
        if not mask.any():
            return
        y = delta[0, mask]
        p = delta[1:, mask]
        error = p - y
        mse = np.square(error).mean(-1)
        gain = np.square(y).mean(-1) - mse
        change = mse[:-1] - mse[1:]
        results.append(
            {
                "label": label,
                "walls": int(mask.sum()),
                "actual": float(y.mean()),
                "predictions": p.mean((1, 2)).tolist(),
                "biases": error.mean((1, 2)).tolist(),
                "vs_zero": gain.mean(1).tolist(),
                "vs_zero_ci": paired_interval(seeds[mask], gain[-1]),
                "gains": change.mean(1).tolist(),
                "intervals": [paired_interval(seeds[mask], d) for d in change],
            }
        )

    all_walls = np.ones(len(sites), dtype=bool)
    measure("이후 방총", gaps[..., :3], all_walls)
    measure("내 론", gaps[..., 3:6], all_walls)
    measure("내 쯔모", gaps[..., 6:7], all_walls)
    measure("상대 쯔모 평균", gaps[..., 7:], all_walls)
    # Also reproduce the original rank-audit metric, which averages seats
    # before squaring and can therefore hide errors in the identity of a rival.
    measure("방총 자리평균", gaps[..., :3].mean(-1, keepdims=True), all_walls)
    measure("내 론 자리평균", gaps[..., 3:6].mean(-1, keepdims=True), all_walls)
    measure("상대 리치 방총", gaps[..., :3], pressure)
    measure("리치 없음 방총", gaps[..., :3], ~pressure)
    return {
        "steps": order,
        "sites": len(set(sites)),
        "walls": len(sites),
        "seeds": len(np.unique(seeds)),
        "results": results,
    }


def _replay(out, report, read_game):
    rows = report["riichi"]
    source = report["step"]
    jobs = list(
        audit._games(
            Namespace(
                out=out,
                arena=out / "arena-progress" / f"{source:04}",
                opponents=list(dict.fromkeys(review.name(r["opponent"]) for r in rows)),
                pairs=0,
                oracle=False,
            )
        )
    )
    if not jobs or jobs[0][2]["model"] != report["model"]:
        raise ValueError("리치 보고서와 아레나 가중치 불일치")
    # Replay only recorded decisions. No resampling, continuation or oracle input.
    views = []
    ordered = []
    for view, _, row in decisions(jobs, read_game, "all", 0, 0, rows):
        indices = [a["index"] for a in row["actions"]]
        if (
            len(indices) != 2
            or row["recorded"] not in indices
            or any(
                not 0 <= i < len(view.choices)
                or view.choices[i].kind != kind
                or tuple(view.choices[i].tiles) != (row["tile"],)
                for i, kind in zip(indices, ("riichi", "discard"), strict=True)
            )
        ):
            raise ValueError("패보와 리치·보류 행동 불일치")
        views.append(view)
        ordered.append(row)
    return views, ordered


@torch.inference_mode()
def _predict(views, model, batch, step):
    public = getattr(model, "public_interaction", False)
    if model.opponent_history or (
        not public and (not model.opponent_style or not model.action_outcomes)
    ):
        raise ValueError("나 vs 상대 리치·보류 결과 예측이 필요한 점검입니다.")
    predictions = []
    with wt_batch.feature_backend("cpu"):
        for start in range(0, len(views), batch):
            # Identical inputs and arm ordering to rank-audit --riichi visibility().
            x = model._inputs(
                [model.encode(v, followups={}) for v in views[start : start + batch]]
            )
            _, _, profile = model(x, actor_only=True, wait_predictions=True)
            if public:
                outcomes, draw, rival_draw, _ = wu_interaction.riichi_audit(
                    profile.interaction, x[0][:, 5:8] > 0
                )
                hit, ron = outcomes[..., 0], outcomes[..., 1]
            else:
                raw = profile.matchup_logits[:, :, :2].float()
                hit, ron = raw[..., 0].sigmoid(), raw[..., 1].sigmoid()
                draw, rival_draw = (
                    raw[..., 11].mean(1).sigmoid(),
                    raw[..., 14].sigmoid(),
                )
            p = torch.cat(
                (
                    hit.transpose(1, 2),
                    ron.transpose(1, 2),
                    draw.unsqueeze(-1),
                    rival_draw.mean(1).unsqueeze(-1),
                ),
                -1,
            )
            predictions.extend(p.flip(1).cpu().tolist())
            print(
                f"리치 예측  {step}회  {len(predictions):,}/{len(views):,}지점",
                flush=True,
            )
    return predictions


def _committed_policy(out):
    """Pin the policy before replay. The trainer prunes older recovery files."""
    from experiments.mahjong_mixed import policy_from_config

    pointer = review.latest(out)
    if not pointer:
        raise ValueError("학습 저장 기록이 없습니다.")
    marker = review.read(pointer)
    step = marker["step"]
    if int(pointer.stem[7:]) != step or marker["file"] not in (
        f"recovery-{step:04}.pt",
        f"step-{step:04}.pt",
    ):
        raise ValueError("학습 저장 회차와 파일 이름 불일치")
    path = out / marker["file"]
    print(f"최신 확정 저장 {step}회  가중치 확인", flush=True)
    if review.digest(path) != marker["sha256"]:
        raise ValueError("학습 저장 파일 SHA-256 불일치")
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["iteration"] != step or not saved["config"].get("decision_tokens"):
        raise ValueError("WU 학습 저장 회차 또는 모델 형식 불일치")
    policy = policy_from_config(saved["config"])
    policy.load_state_dict(saved["policy"])
    return step, marker["sha256"], policy.eval().requires_grad_(False)


def _weight(row):
    session = row.get("learner_session") or {}
    return row.get("prism_response_weight", session.get("prism_response_weight"))


def _history(out, source, target, *, pinned=False):
    low, high = sorted((source, target))
    latest = review.latest(out)
    if not latest or review.read(latest)["step"] < high:
        raise ValueError(f"{high}회 저장이 아직 완료되지 않았습니다.")
    stages = {
        s.step: out / "models" / s.model
        for s in arena.plan_for_run(review.read(out / "run.json"), out)
    }
    if not pinned and (target not in stages or not stages[target].is_file()):
        raise ValueError(f"{target}회 중간 아레나 모델이 없습니다.")
    metrics = review.committed(out / "metrics.jsonl", high)
    normal = [r for r in metrics if r.get("start") == "normal"]
    active = [r for r in normal if (_weight(r) or 0) > 0]
    first = active[0]["iteration"] if active else None
    chosen = {} if pinned else {target: stages[target]}
    boundary = first if first and low < first <= high else None
    if pinned or boundary:
        # Prefer the last arena before supervision, otherwise the preceding arena.
        before = [
            s for s, p in stages.items() if low < s < (boundary or high) and p.is_file()
        ]
        if before:
            chosen[max(before)] = stages[max(before)]
    span = [r for r in active if low < r["iteration"] <= high]
    measured = [r for r in span if r.get("aux_prism_response_gap") is not None]
    history = {
        "first": first,
        "active": len(span),
        "measured": len(measured),
        "trials": sum(r.get("prism_response_trials", 0) for r in span),
    }
    # Pin this to committed losses, not the options of a later launch.
    shape_start = next(
        (r["iteration"] for r in normal if r.get("aux_rival_shanten") is not None),
        None,
    )
    if shape_start is not None:
        history["rival_shape_start"] = shape_start
    if normal:
        last = normal[-1]
        history["last"] = {
            "step": last["iteration"],
            "revision": (last.get("learner_session") or {}).get("revision"),
            "weight": _weight(last),
            "trials": last.get("prism_response_trials"),
            "gap": last.get("aux_prism_response_gap"),
        }
    return chosen, history


def compare(args, report, read_game):
    if not report.get("riichi"):
        raise ValueError("다른 회차와 비교할 --riichi 보고서가 필요합니다.")
    out = args.from_report.parent
    source = report["step"]
    target = args.compare_step
    pinned = None
    hashes = {source: report["model"]}
    if target == "latest":
        target, checksum, pinned = _committed_policy(out)
        hashes[target] = checksum
    if target == source:
        raise ValueError("비교할 두 저장 회차가 같습니다.")
    chosen, history = _history(out, source, target, pinned=pinned is not None)
    steps = sorted(set(chosen) | {target})
    print(
        f"저장 {source}회 패보와 분기 재사용  비교 {steps}  {args.device}",
        flush=True,
    )
    views, rows = _replay(out, report, read_game)
    forecasts = {source: [[_forecast(a) for a in r["actions"]] for r in rows]}
    for step in steps:
        if pinned is not None and step == target:
            model = pinned.to(args.device)
        else:
            path = chosen[step]
            hashes[step] = review.digest(path)
            model = audit._load_model(path, args.device, False).eval()
        forecasts[step] = _predict(views, model, args.batch, step)
        del model
    data = dict(score(rows, forecasts), history=history, source=source, hashes=hashes)
    display(data)
    return data


def display(data):
    def ci(bounds):
        return f" [{bounds[0]:+.2f}, {bounds[1]:+.2f}]" if bounds else ""

    h = data["history"]
    if last := h.get("last"):
        revision = (last["revision"] or "기록 없음")[:8]
        weight = f"×{last['weight']:g}" if last["weight"] is not None else "미기록"
        trials = f"{last['trials']:,}분기" if last["trials"] is not None else "미기록"
        loss = f"{last['gap']:.6f}" if last["gap"] is not None else "미기록"
        print(
            f"구간 마지막 일반 {last['step']}회  학습 코드 {revision}  보조 {weight}  수집 {trials}  차이 손실 {loss}"
        )
    first = f"{h['first']}회" if h["first"] else f"{data['steps'][-1]}회까지 기록 없음"
    print(
        f"PRISM 보조 시작 {first}  비교 구간 적용 {h['active']}갱신  차이 손실 기록 {h['measured']}갱신  수집 {h['trials']:,}분기"
    )
    if not h["measured"]:
        print(
            "구간 내 차이 손실 기록이 없어 이번 비교로 보조 학습의 효과를 판단할 수 없습니다."
        )
    if start := h.get("rival_shape_start"):
        print(f"상대 샨텐·장수 보조 시작 {start}회  일반 학습 손실 기록 기준")
    print(
        f"선언−보류  {data['source']}회 속행 고정  양쪽 통과 {data['sites']:,}지점 {data['walls']:,}패산  시드 {data['seeds']:,}개"
    )
    steps = data["steps"]
    print(
        "저장 순서  "
        + " → ".join(map(str, steps))
        + "회  평균 차이 단위 %p  제곱오차 감소 단위 (%p)²"
    )
    for item in data["results"]:
        values = " → ".join(f"{p:+.2f}" for p in item["predictions"])
        gains = "  ".join(
            f"{steps[i]}→{steps[i + 1]} {g:+.2f}{ci(item['intervals'][i])}"
            for i, g in enumerate(item["gains"])
        )
        print(
            f"{item['label']}  {item['walls']:,}패산  분기 {item['actual']:+.2f}  예측 {values}  오차 감소 {gains}  최신 0 대비 {item['vs_zero'][-1]:+.2f}{ci(item['vs_zero_ci'])}"
        )
    print(
        "양수면 개선. 최신 0 대비는 두 선택의 확률 차이를 0으로 예측한 경우와 비교. 대괄호는 시드별 재표집 95% CI."
    )
    print(
        "방총·론은 상대별로 오차를 계산. 자리평균은 세 자리 평균 후 계산. 상대 쯔모는 세 자리 평균만 사용."
    )
    print(
        "일반 학습·교란 설정 등도 함께 달라질 수 있어 차이 손실만의 인과 효과는 미측정."
    )
