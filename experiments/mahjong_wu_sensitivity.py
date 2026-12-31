"""Intervene on one frozen WU forecast at a time at recorded riichi opportunities."""

from contextlib import ExitStack, contextmanager
from functools import partial
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from experiments.mahjong_vs_sl import choose_greedy
from experiments.mahjong_wu_noise import attempts
from vlm_rl.envs.mahjong import (
    calculated_hand,
    event_forecast,
    ron_prices,
    wt_batch,
)
from vlm_rl.envs.mahjong import table_context as tc
from vlm_rl.envs.mahjong.constants import PAD_HAND

REMOVALS = {
    "no_pair": "나 vs 상대 제거",
    "no_risk": "직접 위험 제거",
    "no_reader": "예측기 입력 제거",
}
LABELS = {
    "ready": "비리치 상대 텐파이",
    "ron": "선언 가능 패 론|텐파이",
    "hit": "선언 후 방총",
    "hold_hit": "보류 후 방총",
    "win": "선언 후 내 론",
    "draw": "선언 후 내 쯔모",
    "rival_draw": "선언 후 상대 쯔모",
    "fold": "선언 후 상대 수비",
    "switch": "선언 후 밀기→수비",
    "income": "선언 후 내 화료 수입",
    "quote": "선언패 계산 타점",
}
PROBABILITY = {"hit": 0, "hold_hit": 0, "win": 1, "rival_draw": 14, "switch": 22}


def scaled_logit(raw, factor):
    return torch.logit(raw.float().sigmoid() * factor, eps=1e-7).to(raw.dtype)


def scale_price(raw, factor):
    # Invert softplus on the scaled conditional payment.
    amount = F.softplus(raw.float()) * factor
    return torch.where(
        amount > 0, amount + torch.log(-torch.expm1(-amount)), raw.float()
    ).to(raw.dtype)


def change_personal(personal, reached, key, factor):
    """Change one forecast before Responses.evidence rebuilds all derived fields."""
    if personal.size(-1) != 23:
        raise ValueError("행동별 예측 필드 수가 달라 점검할 수 없습니다.")
    result = personal.clone()
    arm = 0 if key == "hold_hit" else 1
    z = result[:, :, arm]
    if key == "swap":
        result[:, :, :2] = personal[:, :, :2].flip(2)
    elif key in PROBABILITY:
        raw = z[..., PROBABILITY[key]]
        value = scaled_logit(raw, factor)
        raw.copy_(torch.where(reached, raw, value) if key == "switch" else value)
    elif key == "fold":
        # Change just the fold probability, preserving the other four ratios.
        raw = z[..., 5]
        rest = torch.cat((z[..., 3:5], z[..., 6:8]), -1).float().logsumexp(-1)
        value = rest + scaled_logit(raw.float() - rest, factor)
        raw.copy_(torch.where(reached, raw, value))
    elif key in ("draw", "income"):
        # Own tsumo is one event. The policy averages its logits over seats.
        idx = 11 if key == "draw" else 12
        mean = z[..., idx].float().mean(1, keepdim=True)
        transform = scaled_logit if key == "draw" else scale_price
        z[..., idx] += transform(mean, factor) - mean
        if key == "income":
            z[..., 10] = scale_price(z[..., 10], factor)
    else:
        raise ValueError(key)
    return result


def intervene(model, x, key, factor):
    """Temporary hooks on the audit model only. No change to weights or inputs."""
    reached = x[0][:, 5:8] > 0
    choices = x[2]
    declare = (choices[..., 0] == 1) & (choices[..., 1] == 1)
    reader = model.opponents
    if key == "ready":

        def ready(module, args, output):
            # The same projection also reads the four-seat public view.
            if output.ndim == 3 and output.size(1) == 3:
                changed = output.clone()
                raw = output[..., 0]
                changed[..., 0] = torch.where(reached, raw, scaled_logit(raw, factor))
                return changed

        return reader.ready_wait.register_forward_hook(ready)
    if key == "ron":
        slots = choices[..., 2].long().clamp(0, PAD_HAND)
        counts = slots.new_zeros(len(slots), PAD_HAND + 1)
        counts.scatter_add_(1, slots, declare.long())
        eligible = (counts[:, None, 1:] > 0) & (x[8].transpose(1, 2) == 0)

        def ron(module, args, output):
            return torch.where(
                eligible[..., None], scaled_logit(output, factor), output
            )

        return reader.ron.register_forward_hook(ron)
    if key == "quote":
        # Isolate the Actor's direct calculated quote from predicted income.
        def quote(module, args):
            values = args[0].clone()
            values[..., calculated_hand.QUOTE_END - 1] *= torch.where(
                declare, factor, 1.0
            )
            return (values, *args[1:])

        return model.actor_decoder.forecast.register_forward_pre_hook(quote)

    def responses(module, args, output):
        behavior, personal, ids = output
        return behavior, change_personal(personal, reached, key, factor), ids

    return reader.responses.register_forward_hook(responses)


@contextmanager
def remove_forecasts(model, key):
    """Cut forecast inputs at the policy boundary, including indirect placement paths.

    Use on discard decisions, including the previews at a riichi offer.
    Do not zero logits (which can mean a 50% chance), safety or rule quotes.
    """
    reader = model.opponents
    pair = key in ("no_pair", "no_reader")
    risk = key in ("no_risk", "no_reader")
    full = key == "no_reader"
    response = reader.responses
    personal = 3 * (response.PERSONAL + response.OUTCOMES)
    prices = slice(-ron_prices.FIELDS, None)
    calc = calculated_hand

    with ExitStack() as stack:

        def mask(layer, *columns):
            def remove(module, args):
                fields = args[0].clone()
                for column in columns:
                    fields[..., column] = 0
                return (fields, *args[1:])

            stack.enter_context(layer.register_forward_pre_hook(remove))

        everything = slice(None)
        if pair:
            mask(model.actor_style, slice(2 * response.PUBLIC, -1))
            for layer in (
                model.actor_matchup,
                model.actor_outcomes,
                model.actor_outcome_seats,
            ):
                mask(layer, everything)
        if risk:
            # Ready, wait, ron, price, their products, and ron rank changes.
            for layer in (reader.advice, model.actor_rank_risk.hand, model.ron_hand):
                mask(layer, everything)
            first = calc.QUOTE_END if full else calc.EXPOSURE.start
            exposure = slice(first, calc.EXPOSURE.stop)
            mask(model.actor_decoder.forecast, exposure)
            board = [prices]
            if full:
                board.append(slice(tc.FACE_FACTS, tc.FACE_FIELDS))
            mask(model.actor_table.faces, *board)
        if model.placement_outcomes:
            # placement_options ends in immediate risks, the four calculated
            # settlement fields for each rival, then the three matchup vectors.
            stop = -personal - 3 * (calc.SETTLEMENT_FIELDS - 1)
            columns = [slice(-personal, None)] if pair else []
            if risk:
                columns.extend((exposure, slice(stop - 3, stop)))
            mask(model.placement_option, *columns)
        if full:
            for layer in (
                model.actor_table.prediction,
                model.actor_routes,
                model.actor_wait,
                model.tile_beliefs,
                model.self_visibility,
                reader.calls.project,
            ):
                mask(layer, everything)
            # Keep public safe flags and the legality of future calls.
            mask(model.actor_table.river, slice(-event_forecast.MELD_FIELDS - 4, None))
            calls = [slice(i, i + 2) for i in (9, 14, 19)]
            if model.actor_later_calls:
                calls.append(slice(-3, None))
            mask(model.actor_decision, *calls)

            def actions(module, args, kwargs):
                visible = kwargs["visibility"].clone()
                visible[..., 1:3] = 0
                visible[..., 4] = 0
                chances = kwargs["opportunities"].clone()
                # Three learned stock estimates and the rival discard offer.
                # The uniform offer and all rule-based draw routes stay intact.
                chances[..., :3] = 0
                chances[..., 4] = 0
                return args, dict(kwargs, visibility=visible, opportunities=chances)

            stack.enter_context(
                model.actions.register_forward_pre_hook(actions, with_kwargs=True)
            )
        yield


@contextmanager
def perturb(model, rates, seed):
    previous = model.event_training
    saved_seed = model.event_seed.item()
    try:
        event_forecast.configure(model, (*rates, seed))
        yield
    finally:
        event_forecast.configure(model, previous)
        model.event_seed.fill_(saved_seed)


def forward(model, x, key=None, factor=None, *, capture=None, cached=None):
    """Tap the actual projection inputs downstream of masks and action routing."""
    fields = []

    def capture_fields(module, args):
        fields.append(args[0].flatten(1))

    with ExitStack() as hooks:
        # Responses and event perturbations run downstream of the expensive
        # reader. Recompute whenever a probe edits a module inside that reader.
        if cached is not None and key not in ("ready", "ron", "no_risk", "no_reader"):
            hooks.enter_context(
                patch.object(model, "_opponent_outputs", lambda *args: cached)
            )
        if key in REMOVALS:
            hooks.enter_context(remove_forecasts(model, key))
        elif key:
            hooks.enter_context(intervene(model, x, key, factor))
        for layer in (
            model.actor_table.prediction,
            model.actor_routes,
            model.actor_table.river,
            model.actor_table.faces,
            model.actions,
            model.actor_matchup,
            model.actor_outcomes,
            model.actor_decoder.forecast.project,
        ):
            hooks.enter_context(layer.register_forward_pre_hook(capture_fields))
        logits = model(x, actor_only=True, _capture=capture)[0].float()
    return logits, torch.cat(fields, 1)


def check_model(model):
    if (
        not all(
            getattr(model, field, False)
            for field in (
                "decision_tokens",
                "opponent_style",
                "action_outcomes",
                "placement_outcomes",
                "rival_settlement",
                "ron_distribution",
            )
        )
        or model.opponents.tiles.hand_ron is not None
        or model.opponents.meld_yaku is None
        or model.opponents.river_risk is None
    ):
        raise ValueError(
            "행동별 나 vs 상대 예측을 지원하는 WU placement 저장본이 필요합니다."
        )
    if model.training or model.event_training is not None:
        raise ValueError("Actor 교란을 끈 평가 모드가 필요합니다.")


@torch.inference_mode()
def evaluate(samples, model, rates, trials, batch, seed, *, brief=False):
    check_model(model)
    probes = [] if brief else [(key, factor) for key in LABELS for factor in (0.5, 2.0)]
    probes = [(key, None) for key in REMOVALS] + [("swap", None)] + probes
    if not any(rates):
        trials = 0
    rows = []
    started = monotonic()
    passes = 2 + len(probes) + trials
    print(
        f"Actor 입력 점검 시작  {len(samples):,}기회  장치 {next(model.parameters()).device}  배치 {batch}  배치당 {passes}회 추론",
        flush=True,
    )
    with wt_batch.feature_backend("cpu"):
        for offset in range(0, len(samples), batch):
            chunk = samples[offset : offset + batch]
            views = [table.observation for table, _ in chunk]
            print(
                f"Actor 입력 준비  {offset + 1:,}~{offset + len(chunk):,}/{len(samples):,}기회",
                flush=True,
            )
            # Keep the same clean discard previews throughout this batch.
            x = tuple(model._inputs(wt_batch.encode_batch(model, views)))
            frozen = SimpleNamespace()
            base, reference = forward(model, x, capture=frozen)
            last = monotonic()
            print(
                f"Actor 기준 완료  1/{passes}  경과 {last - started:.1f}초", flush=True
            )

            def progress(done):
                nonlocal last
                if monotonic() - last >= 5:
                    last = monotonic()
                    print(
                        f"Actor 입력 점검  이번 배치 {done}/{passes}  경과 {last - started:.1f}초",
                        flush=True,
                    )

            logits, changes = [base], []
            for key, factor in probes:
                scores, fields = forward(model, x, key, factor, cached=frozen.opponents)
                logits.append(scores)
                changes.append((fields - reference).abs().amax(1))
                progress(len(logits))
            kinds = []
            for trial in range(trials):
                with perturb(model, rates, seed + trial):
                    kinds.append(attempts(model, x))
                    scores, fields = forward(model, x, cached=frozen.opponents)
                logits.append(scores)
                changes.append((fields - reference).abs().amax(1))
                progress(len(logits))
            clean, fields = forward(model, x)
            if not torch.allclose(base, clean, atol=1e-6, rtol=0) or not torch.allclose(
                reference, fields, atol=1e-6, rtol=0
            ):
                raise ValueError(
                    "변경 없이 반복한 기준 입력 또는 Actor 출력이 일치하지 않습니다."
                )
            scores = torch.stack(logits, 1).cpu()
            deltas = torch.stack(changes, 1).cpu()
            groups = torch.stack(kinds, 1).tolist() if kinds else [[] for _ in chunk]
            for (table, info), values, delta, group in zip(
                chunk, scores, deltas, groups, strict=True
            ):
                choices = table.choices
                is_reach = torch.tensor([c.kind == "riichi" for c in choices])
                p = values[:, : len(choices)].softmax(-1)[:, is_reach].sum(-1)
                picked = [choose_greedy(choices, v, model) for v in values]
                rows.append(
                    {
                        **info,
                        "recorded_reach": is_reach[info["recorded"]].item(),
                        "p": p.tolist(),
                        "declare": is_reach[picked].tolist(),
                        "picked": picked,
                        "input_max_delta": delta.tolist(),
                        "attempts": group,
                    }
                )
            print(f"Actor 입력 점검  {len(rows):,}/{len(samples):,}기회", flush=True)
    return {
        "probes": probes,
        "rows": rows,
        "rates": rates,
        "trials": trials,
        "seed": seed,
    }


def _show(p, declared, changed, title, columns, selected=None):
    prob = p[:, columns]
    active = changed[:, columns - 1]
    delta = 100 * (prob - p[:, :1])
    base, new = declared[:, :1], declared[:, columns]
    down, up = base & ~new, ~base & new
    if selected is not None:
        if not selected.any():
            return
        prob, active, delta, down, up = (
            v[selected] for v in (prob, active, delta, down, up)
        )
    width = 20 - sum(ord(c) > 0x3000 for c in title)
    count = f"{active.sum():,}/{prob.size:,}"
    print(
        f"{title:<{width}} {count:>13} {prob.mean():9.3%} {delta.mean():+8.4f} "
        f"{np.abs(delta).mean():8.4f} {np.quantile(np.abs(delta), 0.95):8.4f} "
        f"{down.sum():9,}/{up.sum():,}"
    )


def display(data):
    mask, noise, shuffle = data["rates"]
    print(
        f"Actor 입력 대조  가림 {mask:.1%}  확신도 변경 {noise:.1%}  대기 교환 {shuffle:.1%}  기회당 {data['trials']}회"
    )
    print(
        "같은 국면·가중치·후속 타패 제안 고정. 확률 변화 단위 %p. 입력변경은 측정한 Actor 입력에서 차이가 난 횟수."
    )
    n = len(data["probes"])
    for label, groups in (
        ("전체", None),
        ("상대 리치", ("reach",)),
        ("리치 없음", ("closed", "open")),
    ):
        rows = [r for r in data["rows"] if not groups or r["threat"] in groups]
        if not rows:
            continue
        p = np.array([r["p"] for r in rows])
        declared = np.array([r["declare"] for r in rows])
        changed = np.array([r["input_max_delta"] for r in rows]) > 1e-7
        attempts = np.array([r["attempts"] for r in rows])
        replay = sum(r["recorded_reach"] == r["declare"][0] for r in rows)
        print(
            f"\n{label}  선언 여부 재현 {replay:,}/{len(rows):,}  정상 평균P {p[:, 0].mean():.2%}  "
            f"선언율 {declared[:, 0].mean():.2%}"
        )
        print(
            "조건                  입력변경/전체     평균P     평균Δ   평균|Δ|  p95|Δ|   선언→미선언/역방향"
        )

        show = partial(_show, p, declared, changed)
        if data["trials"]:
            cols = np.arange(1 + n, p.shape[1])
            show("현재 교란", cols)
            show("교란 시도만", cols, attempts > 0)
            show("교란 입력변경만", cols, (attempts > 0) & changed[:, n:])
            if groups is None:
                for k, name in enumerate(
                    ("시도 없음", "가림", "확신도 변경", "대기 교환")
                ):
                    show(name, cols, attempts == k)
        for j, (key, _) in enumerate(data["probes"], 1):
            if key in REMOVALS or key == "swap":
                show(REMOVALS.get(key, "선언↔보류 교환"), np.array([j]))
    if not any(key in LABELS for key, _ in data["probes"]):
        return
    print("\n선언 확률 변화  전체 기회 기준  평균Δ / 평균|Δ|  (%p)")
    print(
        "입력                     절반                    두 배                  두 배 시 전환"
    )
    rows = data["rows"]
    p = np.array([r["p"] for r in rows])
    d = np.array([r["declare"] for r in rows])
    lookup = {(k, f): i for i, (k, f) in enumerate(data["probes"], 1)}
    for key, title in LABELS.items():
        if (key, 2) not in lookup:
            continue
        width = 23 - sum(ord(c) > 0x3000 for c in title)
        vals = []
        for factor in (0.5, 2):
            j = lookup[key, factor]
            delta = 100 * (p[:, j] - p[:, 0])
            vals.append(f"{delta.mean():+8.4f} / {np.abs(delta).mean():7.4f}")
        flips = (d[:, 0] != d[:, lookup[key, 2]]).sum()
        print(f"{title:<{width}} {'   '.join(vals)} {flips:9,}")
    print(
        "제거는 해당 예측 입력을 0으로 둔 실험. 계산 전망과 안전 표시는 유지. 학습 중 교란의 누적 효과는 미측정."
    )


def compare_branches(report, paired):
    """Reweight the recorded tile's two continuations, never a different discard."""
    from experiments.mahjong_wu_placement import paired_interval

    if (
        report["model"] != paired["model"]
        or report["step"] != paired["step"]
        or not paired.get("riichi")
    ):
        raise ValueError("같은 저장 회차와 가중치의 --riichi 결과가 필요합니다.")
    data = report["actor_check"]

    def identity(row):
        return tuple(row[k] for k in ("opponent", "side", "seed", "move"))

    lookup = {identity(row): row for row in data["rows"]}
    matched = []
    for row in paired["riichi"]:
        actor = lookup.get(identity(row))
        if not actor:
            continue
        if any(actor[k] != row[k] for k in ("seat", "deal", "recorded", "threat")):
            raise ValueError("동일한 리치 기회의 패보 정보가 다릅니다.")
        for a, b in row["trials"]:
            hit = (
                None
                if a["direct"] or b["direct"]
                else int(a["later"]) - int(b["later"])
            )
            matched.append((actor, a["delta"] - b["delta"], hit))
    if not matched:
        raise ValueError("두 결과에 공통 리치 기회가 없습니다.")
    actors, points, hits = zip(*matched, strict=True)
    valid = np.array([v is not None for v in hits])
    hits = np.asarray(hits, dtype=float)
    seeds = np.array([r["seed"] for r in actors])
    p = np.array([r["p"] for r in actors])
    d = np.array([r["declare"] for r in actors], dtype=float)
    print(
        f"\n같은 실물 패 분기 대조  공통 {len({identity(r) for r in actors}):,}기회  {len(actors):,}패산  "
        f"양쪽 통과 {valid.sum():,}패산  시드 {len(np.unique(seeds)):,}개"
    )
    print(
        "정상 대비 국당 점수와 통과 후 방총률 변화. 선언 여부만 교체. 점수는 전체 패산, 방총은 복수 론 1건."
    )
    print(
        "조건                  아레나 최빈 선택                선언 확률 가중  [시드별 95% CI]"
    )

    def show(label, cols):
        greedy = d[:, cols].mean(1) - d[:, 0]
        prob = p[:, cols].mean(1) - p[:, 0]
        gain = prob * points
        ci = paired_interval(seeds, gain)

        def rate(diff):
            return (
                f"{100 * (diff[valid] * hits[valid]).mean():+.3f}%p"
                if valid.any()
                else "-"
            )

        width = 20 - sum(ord(c) > 0x3000 for c in label)
        print(
            f"{label:<{width}} {(greedy * points).mean():+8.2f}점 {rate(greedy):>10}  "
            f"{gain.mean():+12.2f}점 {rate(prob):>10}"
            + (f"  [{ci[0]:+.2f}, {ci[1]:+.2f}]점" if ci else "")
        )

    if data["trials"]:
        show("현재 교란", slice(len(data["probes"]) + 1, None))
    for i, (key, _) in enumerate(data["probes"], 1):
        if key in REMOVALS or key == "swap":
            show(REMOVALS.get(key, "선언↔보류 교환"), [i])
    print(
        "기록된 타패 고정 후 전원 WU로 속행한 분기 추정. 보류 후 재선언 가능. 다른 타패·최종 순위·재학습은 미반영."
    )
