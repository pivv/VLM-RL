"""Read-only WU views shared by one-shot reports and paged terminal monitors."""

import argparse
import json
import os
import select
import shutil
import sys
import time
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path

from experiments import mahjong_wu_analysis as analysis
from experiments import mahjong_wu_display as display
from experiments import mahjong_wu_evaluation as evaluation
from experiments import mahjong_wu_prism as prism
from experiments import mahjong_wu_profile as profile
from experiments import mahjong_wu_review as review
from experiments import mahjong_wu_scale as scale
from experiments import mahjong_wu_standings as standings

SECTIONS = {
    "speed": ("gpu", "speed", "profile"),
    "train": (
        "learning",
        "settings",
        "actor",
        "kan",
        "riichi",
        "predictor",
        "yaku",
        "response",
        "defense",
        "river",
        "meld",
        "q",
        "grp",
        "rank",
        "prism",
        "practice",
    ),
    "arena": analysis.SECTIONS,
}

# Keep narrow filters without duplicating them in the normal rotation.
TRAIN_SUBSECTIONS = {
    "river": "yaku",
    "meld": "yaku",
    "defense": "response",
    "kan": "actor",
}

# Unfiltered watch rotates the keys. 'd' expands the related reports in place.
# Explicit sections and one-shot monitor keep their independent report names.
WATCH_GROUPS = {
    "speed": {name: () for name in SECTIONS["speed"]},
    "train": {
        "learning": ("settings", "practice"),
        "actor": ("riichi",),
        "predictor": (),
        "yaku": (),  # already includes river and meld
        "response": (),  # includes defense and hand-level diagnostics
        "q": (),
        "rank": ("grp",),
        "prism": (),
    },
    "arena": {
        "match": ("timing",),
        "riichi": ("situations", "draw", "inputs"),
        "predictor": ("response", "river", "meld", "yaku"),
        "defense": ("diagnosis", "safety", "q"),
        "rank": ("overview", "grp", "endgame"),
    },
}

# All measured predictor heads are included in detail, including keys added later.
CORE = {
    "tenpai",
    "wait_ready",
    "ron_ready",
    "tenpai_quiet",
    "ron_quiet",
    "ron_riichi",
    "noten_one",
    "noten_two_or_less",
    "noten_upto_8",
    "ready_upto_2",
    "ready_upto_4",
    "ready_in_1",
    "ready_in_2",
    "held",
    "held_count",
    "called",
    "later_calls",
    "win_points",
    "rival_win",
    "rival_tanyao",
    "rival_yakuhai",
    "rival_toitoi",
    "rival_flush",
    *display.YAKU_PROFILES,
    *display.DORA_AMOUNTS,
    "rival_chiitoitsu",
    "rival_sanshoku_doujun",
    "rival_sanshoku_doukou",
    "rival_ittsu",
    "public_self_ready",
    "public_self_wait",
}


def family(key):
    if key.startswith(
        ("tsumo", "ron_rank", "ron_overtaken", "response_pressure_", "response_quiet_")
    ):
        return "defense"
    for prefix, section in (
        ("river_", "river"),
        ("meld_", "meld"),
        ("rival_", "yaku"),
        ("response_", "response"),
        ("interaction_", "response"),
    ):
        if key.startswith(prefix):
            return section
    return "predictor"


def _number(x, fmt=".3f"):
    return "-" if x is None else format(x, fmt)


def predictions(rows, section, detail, *, info=None):
    samples = display.predictor_rows(rows)
    step, metrics = next(samples, (None, {}))
    if section == "yaku":
        info = info or {}
        for key, flag, name in (
            ("rival_hidden_dora", "dora_profiles", "숨은 도라·적5"),
            ("rival_outside", "outside_profiles", "찬타 계열"),
            ("rival_sanankou", "concealed_profiles", "산안커·이페코·량페코"),
        ):
            if key in metrics:
                continue
            enabled = info.get(flag)
            if enabled is True:
                print(f"{name} 켬  측정값이 저장된 일반 갱신 대기")
            elif enabled is False:
                print(f"{name} 예측 끔  실행 설정은 train / settings에서 확인")
            elif info.get("public_interaction") or "rival_flush" in metrics:
                print(f"{name} 예측 미기록  새 코드로 학습 재개 후 일반 갱신부터 표시")
    if not metrics:
        print("일반 예측기 측정 대기")
        return
    previous, old = next(samples, (None, {}))
    print(f"학습 표본 {step}회  이전 {previous or '-'}회  예측/실측(%)")
    labels = dict(display.predictor_labels()) | display.DORA_AMOUNTS
    labels["held_count"] = "34패 보유 장수"
    labels["win_points"] = "상대 화료 타점"
    table, amounts, bonus = {}, {}, {}
    keys = dict.fromkeys((*labels, *metrics))
    for key in sorted(keys, key=lambda k: family(k) != section):
        m = metrics.get(key)
        group = family(key)
        if not m or (not m.get("n") and key not in display.YAKU_PROFILES):
            continue
        if group != section and TRAIN_SUBSECTIONS.get(group) != section:
            continue
        if not detail and group in ("predictor", "yaku") and key not in CORE:
            continue
        label = labels.get(key, key)
        if "brier" in m:
            n = m["n"]
            mean = m.get("mean_p")
            expected = _number(100 * mean if mean is not None else None, ".2f")
            table[label] = {
                "AUC": _number(m.get("auc")),
                "이전": _number(old.get(key, {}).get("auc")),
                "Brier": _number(m["brier"], ".4f"),
                "예측/실측": f"{expected}/{100 * m['positive'] / n:.2f}" if n else "-",
                "양성/표본": f"{m['positive']:,}/{n:,}" if n else "표본 없음",
            }
        elif key in display.DORA_AMOUNTS or key == "held_count":
            bonus[label] = {
                "예측": _number(m["mean_p"]),
                "실측": _number(m["mean_y"]),
                "MAE": _number(m["mae"]),
                "RMSE": _number(m["rmse"]),
                "이전 RMSE": _number(old.get(key, {}).get("rmse")),
                "표본": f"{m['n']:,}",
            }
        elif "mae" in m:
            amounts[label] = {
                "MAE": _number(m.get("mae"), ",.0f"),
                "편향": _number(m.get("bias"), "+,.0f"),
                "표본": f"{m['n']:,}",
            }
    if section == "predictor":
        if "wait_whole_ryanmen" not in metrics:
            print("대기 형태 미기록  새 코드로 학습 재개 후 일반 갱신부터 표시")
        elif detail:
            print(
                "대기 포함·위치는 상대 좌석별, 대기패별은 실제 대기 패종별. 첫 텐파이·재진입·대기 변경·리치 기준."
            )
        else:
            display.wait_summary({f"학습 {step}회": metrics})
    if table:
        display.print_table("항목", table)
    if bonus and section == "predictor":
        display.print_table("패종별(장)", bonus)
    elif bonus:
        display.print_table("도라(판)", bonus)
        print(
            "숨은 도라는 현재 손패 기준. 34패는 패종별 보유 예측으로 환산. 화료는 상대 화료 시 정산 기준."
        )
    if amounts:
        display.print_table("점수", amounts)
    diagnostics = section == "predictor" and "wait_whole_ryanmen" in metrics
    if section == "response":
        for pool, title in (("all", "34종"), ("held", "실제 보유 2종 이상")):
            if c := metrics.get(f"interaction_top_{pool}"):
                diagnostics = True
                print(
                    f"상대 3타 내 방출  {title}  1위 {c['top']:.2%}  균등 추첨 {c['uniform']:.2%}  {c['n']:,}건"
                )
    if section in ("defense", "response"):
        for key, title in (
            ("hand_ron", "손패 내"),
            ("no_safe_riichi", "공통 안전패 없는 리치"),
        ):
            c = metrics.get(key, {})
            if c.get("decisions"):
                diagnostics = True
                print(
                    f"{title}  론 구분 AUC {_number(c.get('ron_auc'))} ({c['n']:,}건)  "
                    f"론 최저 선택 시 노출 {_number(c.get('ron_min'), '.2%')} ({c['decisions']:,}건)"
                )
        if c := metrics.get("vs_riichi"):
            diagnostics = True
            print(
                f"상대 리치  {c['discards']:,}타  공통 안전패 없음 {c['no_safe']:,}  "
                f"선택 가능 {c['choice']:,}  안전패 {c['safe']:,}  미확인 {c['unconfirmed']:,}"
            )
    if section in ("river", "yaku"):
        print("실제 텐파이에서 버림패 주변의 미확인 패종 기준")
    if section in ("meld", "yaku"):
        print("역은 화료한 자리 기준. 부로로 확정된 역패는 예측에서 제외.")
    if section == "yaku" and detail:
        print("찬타 계열은 찬타·준짱·혼노두·청노두. 청일 계열은 구련·순정구련 포함.")
        print("계열 내 대삼원·대사희는 대소 미확정 표본만 집계.")
        if "rival_peikou" in metrics:
            print(
                "이페코 계열은 이페코와 량페코의 합. 계열 중 량페코는 두 역이 모두 가능했던 계열 화료 기준."
            )
    if not table and not amounts and not diagnostics:
        print("해당 예측 표본 없음")


def _rank_setting(session):
    version = session.get("rank_prism_version")
    if session.get("rank_prism") is False or version == 0:
        return "끔"
    if version:
        return f"켬 v{version}"
    return "켬" if session.get("rank_prism") else "-"


def settings(out, info, row, detail):
    """Compare the last launcher with the learner that committed normal play."""
    launch = (info.get("sessions") or [{}])[-1]
    saved = dict(row.get("learner_session") or {})
    if "prism_response_weight" in row:
        saved["prism_response_weight"] = row["prism_response_weight"]
    print(f"{out if detail else out.name}  최근 실행 {launch.get('start', '-')}")
    if "arena_legacy_through" in info:
        cutoff = info["arena_legacy_through"]
        print(
            f"아레나 상대당  {evaluation.INTERIM_INTERVAL:,}마다 {evaluation.SMALL_GAMES}반장"
            f"  {evaluation.LARGE_INTERVAL:,}마다 {evaluation.INTERIM_GAMES}반장"
            + (f"  {cutoff}회까지 기존 일정" if cutoff else "")
        )
        if info.get("wu_arena_align_from"):
            print(
                f"아레나 수집 경계  일반 {info['wu_arena_align_from']:,}반장부터 목표와 일치"
            )
    if info.get("wu_predictor_lr_factor") == 0:
        entry = info.get("fork", {}).get("tenhou", {})
        print(
            "공개 예측기 고정  "
            + ("천봉 추가 학습" if entry.get("trained") else "자기대국 원본")
            + f"  원본 {info.get('fork', {}).get('step', '-')}회"
        )
    if info.get("public_interaction"):
        print(
            "네 좌석 공개 상호작용 1층  "
            + (
                "Actor prob + latent  확률과 잠재표현 입력"
                if info.get("public_hybrid")
                else "Actor 공개 토큰 잠재표현 입력  확률 입력 끔"
                if info.get("public_latent")
                else "Actor 네 좌석 확률 입력"
            )
            + "  개인 예측 PRISM 보조 끔"
        )
        if info.get("actor_placement"):
            seats = (
                "네 좌석 24조합 (GRP와 같은 순위 분포)"
                if info.get("joint_ranks")
                else "네 좌석 (내 자리 50% · 상대 세 자리 합계 50%)"
                if info.get("all_seat_ranks")
                else "내 좌석"
            )
            print(
                f"Actor 끝단 순위 보조  {seats}  국 정산·반장 최종 1~4위  순위 확률 입력 끔"
            )
        if origin := info.get("fork"):
            checksum = origin.get("sha256", "")[:12]
            print(
                f"원본 {origin['source']}  저장 {origin['step']}회에서 분기  {checksum}".rstrip()
            )
            if frozen := origin.get("placement"):
                print(
                    f"아레나 고정 상대 placement  {frozen['source']}  저장 {frozen['step']}회  {frozen['sha256'][:12]}"
                )
    if not row:
        print("일반 갱신 저장 대기")
    elif launch.get("start_unix") is None or saved.get("start_unix") is None:
        print("실행 일치 여부 미확인  - 는 기록 없음")
    elif launch["start_unix"] == saved["start_unix"]:
        print("최근 실행에서 일반 갱신 저장 확인")
    else:
        print("마지막 일반 저장은 다른 실행 기록입니다. 최근 실행의 일반 저장 미확인.")

    sources = {"최근 실행": launch}
    if row:
        sources[f"일반 {row['iteration']}회"] = saved
    table = {}

    def add(label, value):
        table[label] = {k: value(s) for k, s in sources.items()}

    add("코드", lambda s: (s.get("revision") or "-")[:8])
    add("GPU 수", lambda s: str(len(s["gpus"])) if "gpus" in s else "-")
    add(
        "trio 직접 저장",
        lambda s: f"{s['trio_interval']:,}반장" if s.get("trio_interval") else "-",
    )
    add("PPO 순전파 상한", lambda s: _number(s.get("ppo_microbatch"), ","))
    add("1~4위 보상(천점)", lambda s: scale.rank_points(s.get("rank_utility")))
    if any("grp_continual" in s for s in sources.values()):
        add(
            "GRP 학습",
            lambda s: (
                "글로벌+4좌석 64×2"
                if s.get("grp_inputs") == "global"
                else "점수차·지속"
                if s.get("grp_continual")
                else "기존"
                if s
                else "-"
            ),
        )
    if any(s.get("grp_paired_gate") for s in sources.values()):
        add("GRP 채택", lambda s: "2SE·단조성" if s.get("grp_paired_gate") else "-")
    if info.get("actor_placement"):
        add(
            "순위 보조 대상",
            lambda s: (
                "네 좌석 24조합"
                if s.get("joint_ranks")
                else "네 좌석"
                if s.get("all_seat_ranks")
                else "내 좌석"
                if "all_seat_ranks" in s
                else "-"
            ),
        )
    if any("outside_profiles" in s for s in sources.values()):
        add(
            "찬타 계열 예측",
            lambda s: (
                "3종"
                if s.get("outside_profiles")
                else "끔"
                if "outside_profiles" in s
                else "-"
            ),
        )
    if any("concealed_profiles" in s for s in sources.values()):
        add(
            "산안커·이페코·량페코",
            lambda s: (
                "켬"
                if s.get("concealed_profiles")
                else "끔"
                if "concealed_profiles" in s
                else "-"
            ),
        )
    if any("detailed_routes" in s for s in sources.values()):
        add(
            "내 역 거리·34종 쯔모",
            lambda s: "31경로" if s.get("detailed_routes") else "20경로",
        )
    if any("dora_profiles" in s for s in sources.values()):
        add(
            "숨은 도라·적5",
            lambda s: {True: "켬", False: "끔"}.get(s.get("dora_profiles"), "-"),
        )
    add("순위 PRISM", _rank_setting)
    add(
        "후보·슬롯 배분·보충",
        lambda s: (
            f"{s.get('prism_actions', '-')} · {s.get('prism_layout', '-')}"
            + (f" · 1/{s['prism_refill_parts']}" if "prism_refill_parts" in s else "")
        ),
    )
    add("오판 추첨", lambda s: _number(s.get("prediction_prism_rate"), ".1%"))
    add(
        "책임지불 추첨",
        lambda s: (
            _number(s.get("pao_prism_rate"), ".1%")
            + (
                f" (희귀 v{s['rare_prism_version']})"
                if s.get("rare_prism_version")
                else ""
            )
        ),
    )
    if any("riichi_ankan_prism" in s for s in sources.values()):
        add(
            "리치 후 안깡 유지",
            lambda s: (
                _number(s.get("prism_keep", {}).get("riichi_ankan", 1), ".1%")
                if s.get("riichi_ankan_prism")
                else "끔"
                if "riichi_ankan_prism" in s
                else "-"
            ),
        )
    if detail or not info.get("public_interaction"):
        add(
            "나 vs 상대 보조",
            lambda s: (
                f"×{s['prism_response_weight']:g}"
                if s.get("prism_response_weight") is not None
                else "-"
            ),
        )
    for key, name in (
        ("defense_sacrifice", "공수판단"),
        ("hand_change", "손패변화"),
        ("wait_switch", "대기교체"),
    ):
        add(
            f"{name} 유지",
            lambda s, k=key: _number(s.get("prism_keep", {}).get(k), ".1%"),
        )
    display.print_table("설정", table)
    noise = ("event_mask", "event_noise", "event_shuffle")
    brief_noise = (
        not detail and launch.get("normal_ppo") and all(info.get(k) == 0 for k in noise)
    )
    if launch.get("normal_ppo"):
        print(
            f"최근 실행  일반 PPO {launch['normal_ppo']}  DDP {'켬' if launch.get('ddp') else '끔'}"
            f"  PRISM 분기 상한 {_number(launch.get('prism_batch'), ',')}"
            + ("  Actor 교란 끔" if brief_noise else "")
        )
    if not brief_noise and all(k in info for k in noise):
        print(
            f"Actor 교란  가림 {info['event_mask']:.1%}  확신도 {info['event_noise']:.1%}  대기 교환 {info['event_shuffle']:.1%}"
        )
    if info.get("no_normal_prism"):
        print("최근 실행  일반 PRISM 전체 끔")
    else:
        if layout := launch.get("prism_layout"):
            print("최근 실행  반장당 상한  " + prism.allocation(layout))
        if launch.get("rank_prism_version") == 6 and launch.get("rank_prism", True):
            print(
                "순위 v6  남3·4국과 서1~4국 합쳐 최대 1지점  4·3·2·1위 40·40·10·10% 우선"
            )
    if row.get("standing.matches"):
        print(
            f"일반 {row['iteration']}회  순위 대상 {row['standing.matches']:,}반장  후보 {row.get('standing.nominated', 0):,}건"
        )
        if saved.get("rank_prism_version", 0) >= 6:
            standings.show_rounds(Counter(row))
    elif saved.get("rank_prism"):
        print(f"일반 {row['iteration']}회  순위 PRISM 실행 기록 없음")
    if detail:
        for title, values in (
            ("run.json  최근 실행", launch),
            ("metrics.jsonl  마지막 일반 저장", row.get("learner_session")),
            (
                "run.json  실행 설정",
                {k: v for k, v in info.items() if k not in ("sessions", "schedule")},
            ),
            (
                "config.json  학습 설정",
                review.read(out / "config.json")
                if (out / "config.json").is_file()
                else None,
            ),
        ):
            print(title)
            if values:
                print(json.dumps(values, ensure_ascii=False, indent=2, sort_keys=True))
            else:
                print("기록 없음")


def _grp_result(check):
    if check.get("rollback"):
        return "복귀+AdamW" if check["rollback"] == "adamw" else "가중치 복귀"
    if check["candidate_rmse"] is None:
        return "첫 학습"
    if check["accepted"]:
        return "채택"
    return {
        "worse": "오차 악화",
        "monotonicity": "단조성 초과",
        "hold": "차이 작음",
    }.get(check.get("decision"), "유지")


def _grp_summary(checks, normal, current, window):
    step, latest = checks[-1]
    adopted = next(((s, c) for s, c in reversed(checks) if c["accepted"]), None)
    if adopted and isinstance(current, dict):
        start, c = adopted
        after = [v for s, v in checks if s > start and "decision" in v]
        count = sum(v["held_matches"] for v in after)
        print(
            f"최근 채택  저장 {start}회  일반 {c['normal_matches']:,}반장 시점"
            f"  이후 일반 {sum(r['iteration'] > start for r in normal)}갱신"
            f"  채택 당시 RMSE {c['previous_rmse']:,.1f} → {c['candidate_rmse']:,.1f}점"
        )
        if count:
            rmse = (
                sum(v["held_matches"] * v["previous_rmse"] ** 2 for v in after) / count
            ) ** 0.5
            print(
                f"현역 채택 이후 새 표본  {count:,}반장  최종 순위 보상 RMSE {rmse:,.1f}점"
            )
        elif "decision" in c:
            print("현역 채택 이후 새 표본 검증 대기")
    elif not isinstance(current, dict):
        print("첫 GRP 채택 대기  진행도 사용")
    else:
        print("이전 저장본에서 이어받은 GRP  채택 회차 기록 없음")
    if "decision" not in latest:
        return
    recent = [
        c
        for _, c in checks[-window:]
        if "decision" in c and c["candidate_rmse"] is not None
    ]
    print(
        f"최근 검증 {len(recent)}회 중 채택 {sum(c['accepted'] for c in recent)}회"
        f"  단조성 초과 {sum(c['decision'] == 'monotonicity' for c in recent)}회"
        f"  복귀 {sum(bool(c['rollback']) for c in recent)}회"
        f"  저장 {step}회  {_grp_result(latest)}  GRP LR {latest['lr']:g}"
    )
    predicted = sum(r.get("branch_grp_predicted", 0) for r in normal[-window:])
    terminal = sum(r.get("branch_grp_terminal", 0) for r in normal[-window:])
    if predicted + terminal:
        print(
            f"PRISM 분기 정산  미종료 추정 {predicted:,}건 ({predicted / (predicted + terminal):.1%})"
            f"  반장 종료 실측 {terminal:,}건"
        )


def _grp_decisions(checks, detail):
    def display_rate(k, n):
        return f"{k / n:.3%}" if n else "-"

    def rate(c, key):
        return _number((c.get(key) or {}).get("rate"), ".3%")

    print(
        "반장별 MSE 차이(후보−현역, 천점²)  2표준오차 초과 개선 시 채택 검토  동일 구조에서 3연속 악화 시 현역 복귀"
    )
    print(
        "1천·4천·1만2천점 이동  받고 하락·내고 상승 합산  한도는 현역 위반률 ×1.5와 0.5% 중 큰 값"
    )
    display.print_table(
        "저장",
        {
            str(step): {
                "MSE 차이": _number(c["paired_mse_delta"], "+.3f"),
                "±2SE": _number(
                    2 * c["paired_mse_se"] if c["paired_mse_se"] is not None else None
                ),
                "현역 위반": rate(c, "previous_probe"),
                "후보 위반": rate(c, "candidate_probe"),
                "한도": _number(c["violation_limit"], ".3%"),
                "연속 악화": str(c["worse_streak"]),
                "판정": _grp_result(c),
            }
            for step, c in checks
        },
    )
    if not detail:
        return
    table = {}
    for step, c in checks:
        for label, key in (("현역", "previous_probe"), ("후보", "candidate_probe")):
            for points, t in (c.get(key) or {}).get("by_points", {}).items():
                n = t["n"]
                table[f"{step} {label} {int(points):,}점"] = {
                    "이동": f"{n:,}",
                    "받고 하락": display_rate(t["drops"], n),
                    "내고 상승": display_rate(t["rises"], n),
                    "순위 상승": f"{t['climbs']:,}",
                    "순위 상승 중 하락": display_rate(t["climb_drops"], t["climbs"]),
                }
    if table:
        print("금액별 진단  합산 위반률만 채택에 사용")
        display.print_table("저장·모델·이동액", table)


def training(rows, info, section, detail, last, *, compact=False):
    from experiments import mahjong_wu as wu

    if not rows:
        print("첫 저장 대기")
        return
    normal = [
        r
        for r in rows
        if r.get("start") == "normal" and not r.get("metrics_incomplete")
    ]
    window = last or 5
    if section == "actor":
        display.show_selfplay(normal[-window:], compact=compact)
        if not compact:
            display.show_kan(normal[-window:], detail=detail)
        return
    if section == "kan":
        return display.show_kan(normal[-window:], detail=detail)
    if section == "riichi":
        return display.show_riichi_choices(rows, window)
    if section in ("response", "defense"):
        if info.get("public_interaction"):
            start = info.get("fork", {}).get("step", 0)
            if section == "response":
                print(
                    "네 좌석·12방향 공개 예측  실제 선택 기준  방출은 현재 보유한 실물 패 기준"
                )
            return predictions(
                [r for r in normal if r["iteration"] > start], section, detail
            )
        if section == "response":
            display.show_responses(rows, window, choices=False, compact=compact)
        return predictions(rows, section if detail else "defense", detail)
    if section == "practice":
        if detail or not normal:
            display.show_practice_riichi(rows)
        else:
            practice = review.totals([r for r in rows if r.get("start") != "normal"])
            print(
                f"누적 {practice['practice_rounds']:,}국  화료 {_number(practice['win_rate'], '.2%')}  "
                f"방총 {_number(practice['deal_in_rate'], '.2%')}  유국 텐파이 {_number(practice['draw_tenpai_rate'], '.2%')}"
            )
        return
    if section == "prism":
        prism.show(
            normal, last or 10, effect="compare" if detail else "brief", compact=compact
        )
        if detail and normal:
            prism.show(normal, last or 10)
            recent = normal[-(last or 10):]
            if any("kan.hands" in row for row in recent):
                display.show_kan(recent, detail=True)
            prism.show(normal, last or 10, effect="공수")
            if normal[-1].get("standing.nominated"):
                prism.show(normal, last or 10, effect="순위")
            prism.show(normal, last or 10, effect="kinds")
            prism.history(rows)
        return
    if section == "grp":
        current = next(
            (
                r["placement_source"]
                for r in reversed(rows)
                if r.get("placement_source")
            ),
            None,
        )
        checks = [
            (r["iteration"], r["grp_validation"])
            for r in rows
            if r.get("grp_validation")
        ]
        if checks:
            _grp_summary(checks, normal, current, window)
        measured = [r for r in normal[-window:] if r.get("west_sample")]
        if measured:
            games = sum(r["west_sample"] for r in measured)
            west = sum(r["west_matches"] for r in measured)
            hands = sum(r["west_hands"] for r in measured)
            print(
                f"서입  일반 {len(measured)}갱신  {west:,}/{games:,}반장 ({west / games:.2%})  연장 포함 {hands:,}국"
            )
        draws = [
            r
            for r in normal[-window:]
            if r.get("rounds") and ("draws.exhaustive" in r or "draws.nm" in r)
        ]
        if draws:
            print(
                f"유국만관 정산  일반 {len(draws)}갱신  {sum(r.get('draws.nm', 0) for r in draws):,}/{sum(r['rounds'] for r in draws):,}국"
            )
        print(
            "GRP 순위 보상 검증  현재",
            current["file"] if isinstance(current, dict) else current or "-",
            "  RMSE(점)는 낮을수록 좋음",
        )
        if not checks:
            print("저장된 GRP 검증 없음")
            return
        if compact:
            checks = checks[-1:]
        elif not detail or last:
            checks = checks[-window:]
        continual = [(step, c) for step, c in checks if "candidate_trained" in c]
        if continual:
            latest = continual[-1][1]
            models = {
                "rank": "기존 순위",
                "gaps": "점수차·남은 친 32×1",
                "global": "글로벌+4좌석 64×2",
                "progress": "진행도",
            }
            source = (
                current.get("inputs", "rank")
                if isinstance(current, dict)
                else "progress"
            )
            candidate = latest.get("candidate_inputs", "gaps")
            print(
                f"보상용 {models[source]}  후보 {models[candidate]}  지속 학습 누적 {latest['candidate_trained'] + latest['train_matches']:,}반장"
                f"  연속 미채택 {latest['rejected']}회"
            )
            if candidate == "global" and source != candidate:
                print(
                    "새 구조 첫 채택 대기  기존 보상 유지  후보 초기화 없이 계속 학습"
                )
            if "decision" not in latest:
                print(
                    "새 반장 전체 검증 후 같은 표본 학습  후보 RMSE < 현역이면 교체  미채택 시에도 학습 유지"
                )
            if missing := sum(c.get("unavailable_matches", 0) for _, c in continual):
                print(f"이전 저장본에 남지 않은 {missing:,}반장은 제외")
        display.print_table(
            "저장",
            {
                str(step): {
                    "일정": str(c["iteration"]),
                    "일반 반장": f"{c['normal_matches']:,}",
                    "학습": f"{c['train_matches']:,}",
                    "검증": f"{c['held_matches']:,}",
                    "점수판": f"{c['held_boards']:,}",
                    "진행도": f"{c['progress_rmse']:,.1f}",
                    "현역": f"{c['previous_rmse']:,.1f}",
                    "후보": _number(c["candidate_rmse"], ",.1f"),
                    "결과": _grp_result(c),
                }
                for step, c in checks
            },
        )
        if gated := [(s, c) for s, c in continual if "decision" in c]:
            _grp_decisions(gated, detail)
        continual = [(s, c) for s, c in continual if "decision" not in c]
        if continual:
            print("반장별 MSE 차이(후보−현역, 천점²)와 표준오차  음수면 후보 우세")
            print("타가에게서 1,000점 받아 순위 상승 시 기대 보상 하락률  네 좌석 기준")

            def rate(c, key):
                return (
                    f"{c[key] / c['climbs']:.2%}"
                    if c["climbs"] and c[key] is not None
                    else "-"
                )

            display.print_table(
                "저장",
                {
                    str(step): {
                        "학습 전 누적": f"{c['candidate_trained']:,}",
                        "MSE 차이": _number(c.get("paired_mse_delta"), "+.3f"),
                        "표준오차": _number(c.get("paired_mse_se"), ".3f"),
                        "순위 상승": f"{c['climbs']:,}",
                        "이전 하락": rate(c, "previous_drops"),
                        "후보 하락": rate(c, "candidate_drops"),
                    }
                    for step, c in continual
                },
            )
        return
    if section in ("learning", "q", "rank"):
        keys = {
            "learning": {
                "actor": "Actor",
                "critic": "Critic",
                "approx_kl": "KL",
                "entropy": "엔트로피",
                "grad_norm": "기울기",
                "lr": "Actor LR",
                "critic_lr": "Critic LR",
                "predictor_lr": "예측 LR",
            },
            "q": {
                "vrpo_own_mse": "내 Q MSE",
                "vrpo_other_mse": "타가 Q MSE",
                "q_loss": "Q 손실",
                "q_gap_loss": "Q 격차 손실",
                "q_policy_v_mse": "Q·V MSE",
                "value_explained_variance": "설명분산",
            },
            "rank": {
                "final_rank_nll": "반장 최종 NLL",
                "hand_rank_nll": "국 정산 NLL",
                "aux_rank_nll": "순위 손실",
            },
        }[section]
        recent = (rows if section == "learning" else normal)[-window:]
        if section == "rank":
            if info.get("actor_placement"):
                start = info.get("fork", {}).get("step", 0)
                recent = [r for r in recent if r["iteration"] > start]
                print("Actor 끝단 순위 보조  순위 확률 입력 끔  분기 이후 일반 갱신")
                if info.get("all_seat_ranks") or any(
                    "rival_final_rank_nll" in r for r in recent
                ):
                    keys = {
                        "final_rank_nll": "내 최종 NLL",
                        "hand_rank_nll": "내 정산 NLL",
                        "rival_final_rank_nll": "상대 최종 NLL",
                        "rival_hand_rank_nll": "상대 정산 NLL",
                        "aux_rank_nll": "순위 손실",
                    }
                    if any("order_final_rank_nll" in r for r in recent):
                        keys.update(
                            order_final_rank_nll="24조합 최종",
                            order_hand_rank_nll="24조합 정산",
                        )
                        print(
                            "24조합 행은 조합 NLL 두 시점의 평균으로 학습  내·상대 NLL은 좌석별 확률 기준"
                        )
            print(
                "실제 행동과 PRISM 순위 표본의 학습 손실. 실전 확률 검증은 arena rank."
            )
        display.print_table(
            "저장",
            {
                str(r["iteration"]): {
                    title: _number(r.get(k), ".5g") for k, title in keys.items()
                }
                for r in recent
            },
        )
        if not any(r.get(k) is not None for r in recent for k in keys):
            print("해당 학습 지표 없음")
        if (
            section == "rank"
            and detail
            and any("seat1_final_rank_nll" in r for r in recent)
        ):
            display.print_table(
                "저장·NLL",
                {
                    f"{r['iteration']} {title}": {
                        seat: _number(r.get(f"{prefix}{head}_rank_nll"), ".5g")
                        for seat, prefix in (
                            ("본인", ""),
                            ("하가", "seat1_"),
                            ("대면", "seat2_"),
                            ("상가", "seat3_"),
                        )
                    }
                    for r in recent
                    if "seat1_final_rank_nll" in r
                    for head, title in (("hand", "국 정산"), ("final", "반장 최종"))
                },
            )
        if section == "learning" and detail:
            wu.show_stats(rows, info)
        if section == "q":
            prism.show(normal, last or 10, effect="q", compact=compact)
        return
    predictions(rows, section, detail, info=info)


def speed(out, section, detail, last, cache):
    from experiments import mahjong_wu as wu
    from experiments import mahjong_wu_benchmark as benchmark

    if section == "gpu":
        return wu.status(out, detail=detail, saved_cache=cache.setdefault("gpu", {}))
    pointer = review.latest(out)
    stamp = (pointer, pointer.stat().st_mtime_ns, detail) if pointer else None
    if stamp is None:
        print("첫 저장 대기")
        return
    if cache.get("stamp") != stamp:
        cache["rows"] = profile.read(out, samples=detail)
        cache["stamp"] = stamp
    if section == "profile":
        return profile.show(out, last or 3, False, brief=not detail, rows=cache["rows"])
    options = argparse.Namespace(
        last=last or 3, matches_per_update=None, baseline_update=None, baseline_last=1
    )
    benchmark.restart_summary(
        cache["rows"], review.read(out / "run.json"), options, brief=not detail
    )


def arena(args, section, cache):
    options = {
        "opponent": args.opponent,
        "last": None if args.history else (args.last or 1),
    }
    compact = getattr(args, "grouped", False) and not args.detail and not args.history
    if compact and section in ("match", "riichi", "predictor"):
        if section == "match":
            options["last"] = args.last
        evaluation.show_results(
            args.out,
            summary=section == "match",
            predictor=section != "match",
            watch_section=section,
            **options,
        )
        if section != "predictor":
            return
    if section in ("match", "timing", "riichi"):
        if section == "timing":
            return evaluation.show_results(args.out, timing=True, **options)
        if section == "match":
            if not args.history and not args.last:
                options["last"] = 3
            return evaluation.show_results(
                args.out, summary=not args.detail, detail=args.detail, **options
            )
        if args.history:
            options["last"] = len(analysis.completed(args.out)[0]) or 1
        return evaluation.show_results(args.out, predictor=True, **options)
    # The completed journal is stable between appends. Read compact reports
    # anew so a running backfill appears even when training is stopped.
    journal = args.out / "arena.jsonl"
    stamp = (
        review.latest(args.out),
        journal.stat().st_mtime_ns if journal.exists() else None,
    )
    if cache.get("journal") != stamp:
        cache["games"] = analysis.completed(args.out)[0]
        cache["journal"] = stamp
    if section == "grp" and not args.opponent:
        snapshot = args.out / "grp-eval.json"
        if snapshot.is_file():
            data = review.read(snapshot)
            analysis.grp_eval(data, detail=args.detail)
            if stamp[0] and int(stamp[0].stem[7:]) != data["step"]:
                print("저장 회차가 달라짐  고정 대조 갱신은 arena-backfill --grp-eval")
            print("\n대결 당시 GRP 분석")
    grp_blocked = []
    rows, waiting = analysis.records(
        args.out,
        section=section,
        games=cache["games"],
        grp_blocked=grp_blocked,
        **options,
    )
    if section == "inputs":
        analysis.pair_results(args.out, **options)
    if section in ("inputs", "response") and not waiting and not rows:
        print("해당 공개 예측 실험 기록 없음")
        return
    if waiting:
        print(
            f"백필 대기 {len(waiting)}건  "
            + "  ".join(waiting[:5])
            + (" …" if len(waiting) > 5 else "")
        )
    if grp_blocked:
        print(f"당시 GRP 확인 필요 {len(grp_blocked)}건")
        analysis.show_missing(grp_blocked, grp_only=True)
        if not rows:
            return
    if compact and section == "predictor":
        return analysis.show_waits(rows)
    analysis.render(rows, section, args.detail, grouped=compact)


def read_section(args, section, cache):
    cache = cache.setdefault(args.view, {})
    if args.view == "speed":
        return speed(args.out, section, args.detail, args.last, cache)
    if args.view == "arena":
        return arena(args, section, cache)
    pointer = review.latest(args.out)
    step = review.read(pointer)["step"] if pointer else 0
    if section == "settings":
        # A restart updates run.json before the next checkpoint. Reuse only
        # committed metrics, even if the learner is appending another update.
        if cache.get("step") == step:
            rows = cache["rows"]
        else:
            if cache.get("settings_step") != step:
                cache["settings_rows"] = (
                    review.recent_normal(args.out, step, 1)
                    if pointer
                    else profile.read(args.out, samples=False)
                )
                cache["settings_step"] = step
            rows = cache["settings_rows"]
        row = next(
            (
                r
                for r in reversed(rows)
                if r.get("start") == "normal" and not r.get("metrics_incomplete")
            ),
            {},
        )
        return settings(args.out, review.read(args.out / "run.json"), row, args.detail)
    if cache.get("step") != step:
        cache["rows"] = profile.read(args.out, samples=False)
        cache["info"] = review.read(args.out / "run.json")
        cache["step"] = step
    training(
        cache["rows"],
        cache["info"],
        section,
        args.detail,
        args.last,
        compact=not args.detail
        and (
            getattr(args, "grouped", False)
            or (section == "actor" and getattr(args, "watch", False))
        ),
    )
    if section == "response" and args.detail and (args.out / "tenhou.json").is_file():
        display.show_tenhou(review.read(args.out / "tenhou.json")["checks"])


def wrap(line, width):
    """Wrap in terminal cells, including labels mixing Hangul and ASCII."""
    buf, size = "", 0
    for char in line.expandtabs():
        if not char.isprintable():
            continue
        cells = display.cells(char)
        if size + cells > width:
            yield buf
            buf, size = "", 0
        buf += char
        size += cells
    if buf:
        yield buf


def pages(text, columns, lines):
    width, height = max(2, columns - 1), max(1, lines - 2)
    result = []
    page = []
    header = None
    for line in text.splitlines():
        if not line.strip():
            header = None
            continue
        if " | " not in line:
            header = None
        elif line.split(" | ", 1)[0].strip() in (
            "항목",
            "설정",
            "대상",
            "회차",
            "회차 상대",
            "슬롯",
            "선택",
            "저장",
            "점수",
            "리치 기회",
            "AUC/표본",
            "깡",
            "포착 조건",
            "선언 후",
            "보류 후",
        ):
            header = line if display.cells(line) <= width else None
        for part in wrap(line, width):
            if len(page) == height or (
                height >= 2 and len(page) == height - 1 and part == header
            ):
                result.append(page)
                page = []
                if header and header != part and height >= 3:
                    page.append(header)
            page.append(part)
    return [*result, page] if page else result or [["측정 대기"]]


@contextmanager
def terminal():
    import termios
    import tty

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        print("\033[?1049h\033[?25l", end="", flush=True)
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        print("\033[?25h\033[?1049l", end="", flush=True)


def snapshot(args, section, cache):
    with redirect_stdout(StringIO()) as stream:
        read_section(args, section, cache)
        if getattr(args, "grouped", False):
            extra = WATCH_GROUPS[args.view][section]
            if not args.detail:
                extra = ("grp",) if (args.view, section) == ("train", "rank") else ()
            for child in extra:
                print(f"\n[{args.view} / {child}]")
                read_section(args, child, cache)
    return stream.getvalue()


def rotate(args, sections, cache):
    index = page = 0
    paused = False
    content = None
    with terminal() as fd:
        while True:
            size = shutil.get_terminal_size()
            args.view, section = sections[index]
            if content is None:
                try:
                    content = snapshot(args, section, cache)
                except (ValueError, OSError, KeyError, SystemExit) as exc:
                    content = f"조회 실패  {exc}"
                stamp = time.strftime("%H:%M:%S")
            parts = pages(content, *size)
            page = min(page, len(parts) - 1)
            mode = "상세" if args.detail else "요약"
            title = f"{args.view}  {section}  {page + 1}/{len(parts)}  {mode}  {index + 1}/{len(sections)}  {stamp}"
            hint = f"{'정지' if paused else str(args.watch) + '초'}  n/p 페이지  ]/[ 섹션  Space 정지  d 상세  q 종료"
            if display.cells(hint) >= size.columns:
                hint = f"{'정지' if paused else str(args.watch) + '초'} q 종료 d 상세 n/p 페이지 [/] 섹션 Space"
            output = [next(wrap(title, max(2, size.columns - 1))), *parts[page]]
            output.extend([""] * max(0, size.lines - len(output) - 1))
            output.append(next(wrap(hint, max(2, size.columns - 1))))
            print("\033[H\033[2J" + "\n".join(output[: size.lines]), end="", flush=True)
            deadline = time.monotonic() + args.watch
            while True:
                if shutil.get_terminal_size() != size:
                    content = None
                    key = ""
                    break
                remaining = deadline - time.monotonic()
                if not paused and remaining <= 0:
                    key = "n"
                    break
                if select.select([fd], [], [], 0.5 if paused else min(0.5, remaining))[
                    0
                ]:
                    data = os.read(fd, 1)
                    if not data:
                        return
                    key = data.decode("ascii", "ignore")
                    break
            if key == "q":
                return
            if key == " ":
                paused = not paused
            elif key == "d":
                args.detail = not args.detail
                content = None
                page = 0
            elif key == "n" and page + 1 < len(parts):
                page += 1
            elif key == "p" and page:
                page -= 1
            elif key in ("n", "p", "[", "]"):
                index = (index + (-1 if key in ("p", "[") else 1)) % len(sections)
                page = sys.maxsize if key == "p" else 0
                content = None


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="기본 watch 순환 (d로 관련 상세 보기)\n"
        + "\n".join(f"{v}  {' '.join(names)}" for v, names in WATCH_GROUPS.items())
        + "\n\n--section 개별 선택\n"
        + "\n".join(f"{v}  {' '.join(names)}" for v, names in SECTIONS.items()),
    )
    p.add_argument("view", choices=(*SECTIONS, "all"))
    p.add_argument("--out", required=True)
    p.add_argument(
        "--section",
        nargs="+",
        help="섹션 이름을 지정하거나 all로 전체 개별 섹션을 순환합니다.",
    )
    p.add_argument("--detail", action="store_true")
    p.add_argument(
        "--watch",
        "--interval",
        type=int,
        nargs="?",
        const=10,
        help="Rotate pages every N seconds (default 10)",
    )
    p.add_argument("--opponent")
    span = p.add_mutually_exclusive_group()
    span.add_argument("--last", type=int)
    span.add_argument("--history", action="store_true")
    args = p.parse_args(argv)
    if not args.out.strip():
        p.error(
            "--out 값이 비어 있습니다. $out 변수를 확인하거나 --out runs/wu-ftt-192-placement 처럼 경로를 직접 지정하세요."
        )
    args.out = Path(args.out)
    if args.view not in ("all", "arena") and (args.opponent or args.history):
        p.error("--opponent and --history apply to arena")
    if any(n is not None and n < 1 for n in (args.last, args.watch)):
        p.error("--watch and --last must be positive")
    views = SECTIONS if args.view == "all" else (args.view,)
    args.grouped = bool(args.watch and not args.section and not args.history)
    args.section = args.section or ["all"]
    names = [key for view in views for key in SECTIONS[view]]
    if set(args.section) - set(names) - {"all"}:
        p.error(f"{args.view} --section  " + " ".join(names))
    sections = []
    for view in views:
        if args.grouped:
            keys = WATCH_GROUPS[view]
        elif "all" in args.section:
            keys = SECTIONS[view]
        else:
            keys = dict.fromkeys(args.section)
        for key in keys:
            if key not in SECTIONS[view]:
                continue
            if view == "train" and TRAIN_SUBSECTIONS.get(key) in keys:
                continue
            sections.append((view, key))
    cache = {}
    if args.watch and sys.stdout.isatty() and sys.stdin.isatty():
        try:
            return rotate(args, sections, cache)
        except KeyboardInterrupt:
            return
    failures = 0
    for args.view, section in sections:
        try:
            print(f"\n[{args.view} / {section}]")
            print(snapshot(args, section, cache).rstrip() or "측정 대기")
        except BrokenPipeError:
            return
        except (OSError, ValueError, KeyError, SystemExit) as exc:
            print(f"조회 실패  {exc}")
            failures += 1
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
