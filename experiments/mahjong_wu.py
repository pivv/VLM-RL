"""WU training on a Linux server, upload from a second PC, review on a third."""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

from experiments import mahjong_wu_args as options
from experiments import mahjong_wu_display as display
from experiments import mahjong_wu_prism as prism
from experiments import mahjong_wu_progress as progress
from experiments import mahjong_wu_review as review
from experiments import mahjong_wu_scale as scale
from experiments.run_storage import write_json

DEFAULT = Path("runs/wu-01")


def now():
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def gpu_indices(cuda, count):
    """Match local CUDA ordinals to nvidia-smi, even with reordered visibility."""
    try:
        rows = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            capture_output=True,
            check=True,
            text=True,
            timeout=4,
        ).stdout.splitlines()
        ids = {
            uuid.strip().removeprefix("GPU-").lower(): int(i)
            for i, uuid in (line.split(",", 1) for line in rows)
        }
        return [
            ids[str(cuda.get_device_properties(i).uuid).removeprefix("GPU-").lower()]
            for i in range(count)
        ]
    except (OSError, subprocess.SubprocessError, AttributeError, ValueError, KeyError):
        return []


def _check_vrpo_isolation(model, inputs, hidden):
    """Vary only the critic's access to private hands, never the observer batch."""
    import torch

    # Unpacking (*inputs, hidden) drops the one-shot preview predictions.
    # Recompute the same full observer batch on both sides. The separate
    # compatibility check exercises prediction reuse with matching batches.
    public = tuple(inputs)
    outputs = model(public, action_values=True)
    result = model((*public, hidden), action_values=True, vector_q=True)
    torch.testing.assert_close(
        outputs[0],
        result[0],
        msg=lambda detail: f"VRPO actor isolation (full observer batch) {detail}",
    )
    if (
        result[-1].shape != (*outputs[0].shape, 4)
        or not torch.isfinite(result[-1]).all()
    ):
        raise ValueError("invalid VRPO Q")
    return outputs


def model_widths(config):
    arch = config["arch"]
    widths = [
        arch[key + "_width"] for key in ("actor", "critic", "predictor", "reader")
    ]
    if not config.get("reader_ffn"):
        widths.pop()
    if len(set(widths)) == 1:
        widths = widths[:1]
    attention = "/".join(map(str, widths))
    ffn = "/".join(str(2 * width) for width in widths)
    return f"입력 {config['input_width']}  Transformer {attention}  FFN {ffn}"


def preflight(args, mark=print):
    import numpy as np
    import torch

    from experiments import mahjong_ppo as ppo
    from experiments import mahjong_recipe as recipe
    from vlm_rl.envs.mahjong import wu_fast

    if not shutil.which(os.environ.get("CXX", "c++")):
        raise SystemExit("C++17 compiler required. Install g++ or set CXX.")
    device = args.device
    meta = args.out / "run.json"
    saved = review.read(meta) if meta.exists() else {}
    available = 1 if device == "cpu" else torch.cuda.device_count()
    legacy = (
        args.profile or saved.get("profile", "small" if saved else "large")
    ) == "small"
    count = args.gpus or min(saved.get("shards", 2 if legacy else 8), available)
    if count > available:
        raise SystemExit(f"requested {count} devices, only {available} available")
    if device == "cpu" and args.gpus:
        raise SystemExit("--gpus requires --device cuda")
    if count == 0:
        raise SystemExit(
            f"CUDA unavailable in {sys.executable} (torch {torch.__version__}). Check nvidia-smi and CUDA_VISIBLE_DEVICES."
        )
    pointer = review.latest(args.out)
    completed = review.read(pointer)["step"] if pointer else 0
    config = options.settings(args, count, saved, completed=completed)
    features = args.features or saved.get("features", device)
    if device == "cpu" and features != "cpu":
        raise SystemExit("--features cuda requires CUDA training")
    config["features"] = features
    verbose = getattr(args, "verbose", True)
    if verbose:
        print(f"설정 {config}")
    gpus = []

    def memory(index):
        if device != "cuda":
            return ""
        free, total = torch.cuda.mem_get_info(index)
        return (
            f"  GPU 전체 {(total - free) / 2**20:.0f}/{total / 2**20:.0f} MiB 사용"
            f"  PID {os.getpid()} PyTorch 할당 {torch.cuda.memory_allocated(index) / 2**20:.0f} MiB"
        )

    if device == "cuda":
        for index in range(count):
            gpus.append(torch.cuda.get_device_name(index))
            if args.skip_checks:
                continue
            mark(f"GPU {index + 1}/{count}  cuda:{index}  행렬 연산 확인")
            x = torch.ones((64, 64), device=f"cuda:{index}")
            if (x @ x)[0, 0].item() != 64:
                raise RuntimeError("GPU matrix test failed")
    if verbose:
        print(
            f"Python {sys.version.split()[0]}  Torch {torch.__version__}  CUDA {torch.version.cuda}  {gpus or 'CPU'}"
        )
    command = recipe.command(
        "public_players_forecast_critic",
        "train",
        experiment="WU",
        device=device,
        workers=1,
        batch_features=features,
    )
    plan = ppo.parse_args(command[4:] + options.flags(config))[1]
    print("모델 폭  " + model_widths(config))
    if plan.wu_tables and plan.self_grp:
        print(
            "GRP 후보  글로벌 1·좌석 4  입력 2단 MLP  64×2층  좌석별 출력  "
            "새 일반 반장 전체 검증 후 지속 학습  채택 2SE·점수 단조성  동일 구조에서 3연속 악화 시 복귀"
        )
    print(
        f"순위 보상  1~4위 {scale.rank_points(plan.rank_utility)}천점  순점수 가중치 0"
    )
    print(
        f"Critic {plan.critic_mode}  연습 PPO  리그 {plan.league_size}  론 실점 {11 if plan.ron_distribution else 1}개 출력"
    )
    if baseline := saved.get("fork", {}).get("placement"):
        print(
            f"아레나 고정 상대 placement  저장 {baseline['step']}회  {baseline['sha256'][:12]}"
        )
    if plan.wu_predictor_lr_factor == 0:
        print("공개 예측기 고정  Actor 잠재표현 투영과 순위 보조 학습 유지")
    if plan.public_interaction:
        print(
            "공개 상호작용 1층  네 좌석 · 12방향 공수와 방총 · 3타 내 보유패 방출  "
            + (
                "Actor 공개 예측 확률 + 잠재표현 입력"
                if plan.public_hybrid
                else "Actor 공개 토큰 잠재표현 입력  확률 입력 끔"
                if plan.public_latent
                else "Actor 네 좌석 확률 입력"
            )
        )
    if plan.opponent_style:
        print(
            "상대별 공수 · 리치 · 다마 텐파이 예측  보류·울기·리치별 론과 방총 시 역전"
        )
    if plan.rival_shape:
        print(
            "상대 좌석  노텐 샨텐·유효패 장수 / 텐파이 대기패 장수 분류  1~3타 후 텐파이 유지"
        )
    if plan.early_faces:
        print("공개 예측기 첫 층부터 자리별 34패와 버림패·부로 상호 참조")
    if plan.pair_hands:
        print("상대별 손패 3세트  각 14칸과 비교 토큰 1개")
        if plan.early_faces:
            start = max(3, config["arch"]["predictor_layers"] + 1)
            print(
                f"손패 묶음은 첫 층부터 판·해당 상대 좌석 참조  {start}층부터 내 자리와 해당 상대의 34패·버림패·부로 참조"
            )
    if plan.pair_melds:
        print("예측기 상대별 손패  고정 부로 포함 최대 18장")
    if plan.placement_outcomes:
        print("행동별 순위  국 정산·반장 최종 1~4위  PRISM 실측 순위 포함")
    if plan.pair_input_mlp:
        print("예측기 상대별 손패·비교 토큰  첫 어텐션 전 2단 MLP")
    if plan.matchup_forecast:
        print(
            "예측기 손패 전망  타패별 역 거리 · 리치/보류 타점 · 다음 쯔모 · 대기 변경 · 후리텐 회피"
        )
    if plan.actor_placement:
        from vlm_rl.envs.mahjong import placement

        target = (
            "네 좌석 24조합"
            if plan.joint_ranks
            else "네 좌석"
            if plan.all_seat_ranks
            else "내 좌석"
        )
        print(
            f"Actor 끝단 순위 보조  {target}  손실 ×{plan.opponent_aux * placement.ACTOR_LOSS_FACTOR:g}  "
            "순위 확률 입력 끔  Actor·Critic 정산 전망 유지"
        )
    elif plan.public_interaction:
        print(
            "Actor·Critic 정산 전망 유지  순위 예측은 계산 전망과 행동별 공개 반응 사용"
        )
    elif plan.rival_settlement:
        print(
            "Actor·Critic·상대별 손패 예측  쯔모 부담액·점수차 개선폭·역전 비중·직격 필수 비중"
        )
    if plan.oracle_draws:
        print(
            "Critic  네 자리 잔여패 기준 다음 쯔모 전망 · 대기 변경 · 후리텐 회피  예측기 입력 없음"
        )
    if plan.action_outcomes:
        print("선택 유형별 론·방총·쯔모 확률과 타점·역전, 상대 리치·다마·부로 반응")
    if plan.meld_visibility and (not plan.public_latent or plan.public_hybrid):
        print("치·퐁 후 공개 텐파이와 대기 예측 사용")
    if plan.canonical_suits:
        print(
            "세 색 정렬  Actor·Critic 손패 우선  예측기 공개 이력 기준  녹일색 구성패 표시"
        )
    source = (
        "자리별 34패·잔여 장수"
        if plan.reader_counts_only
        else "자리별 34패·손패 합류 후"
    )
    reader = (
        f"{source} {plan.reader_layers}층"
        + (" (Transformer · FFN)" if plan.reader_ffn else " (Attention)")
        if plan.reader_layers
        else "기존 34패 1층 · 상대 손패 보정 1회"
    )
    print(
        f"예측기 공개 이력 {config['arch']['predictor_layers']}층 폭 {config['arch']['predictor_width']} · {reader} 폭 {config['arch']['reader_width']}  34패 통과·울기 이력 {plan.reader_passage}  상가·타가 타패 {plan.reader_discard_sources}  마지막 층 전체 버림패 {plan.reader_all_rivers}"
    )
    if plan.wu_tables:
        print(
            f"상대 예측기 LR ×{plan.wu_predictor_lr_factor:g}  비리치 대기·미확인 론 ×{plan.wu_defense_weight or 1:g}  "
            f"손패 내 미확인패 론 순위 손실 ×{plan.wu_ron_pair_weight:g}  손패 토큰 보정 {plan.hand_ron}"
        )
    if plan.public_interaction:
        print(
            "Actor·Critic 34종 쯔모 후 최대 론·쯔모 타점과 상승 장수 비율  적5 실물별 가중"
        )
    if plan.public_hybrid:
        print(
            "Actor prob + latent  기존 확률 입력 모두 유지  공개 토큰마다 잠재표현 합산"
        )
    elif plan.public_latent:
        print(
            "Actor 판·좌석·도라표시패·버림패·부로·34패  사실 2단 + 잠재표현 1단  손패·행동은 사실과 계산 전망"
        )
    else:
        print(
            f"Actor 자리 잠재표현 {plan.actor_seat_latent}  "
            f"버림패 주변 대기 {plan.river_risk}  부로별 역 {plan.meld_yaku}  일색·삼원·사희 계층 예측 {plan.flush_profiles}  "
            f"손패별 이후 울기 {plan.actor_later_calls}"
        )
    if plan.outside_profiles:
        print("공개 좌석 찬타 계열  찬타 / 준짱 / 혼·청노두 예측")
    if plan.detailed_routes:
        print("내 역 거리·34종 쯔모 31경로  혼청일·찬타·이페코·삼원·사희 세분화")
    if plan.dora_profiles:
        print("공개 좌석 숨은 도라·적5 보유 예측")
    if plan.concealed_profiles:
        print("공개 좌석 산안커·이페코·량페코 예측")
    if plan.event_mask or plan.event_noise or plan.event_shuffle:
        print(
            f"일반·PRISM  상대 한 자리 예측 일부 가림 {plan.event_mask:.1%}  확신도 변경 {plan.event_noise:.1%}  대기 교환 시도 {plan.event_shuffle:.1%}"
        )
    else:
        print("일반·PRISM  Actor 예측 교란 끔")
    if plan.critic_mode == "vrpo":
        from vlm_rl.envs.mahjong.vrpo import PRACTICE_LR_FACTOR

        print(
            f"오라클 네 자리 전망 {plan.oracle_forecast}  "
            f"상대 예측기 입력 {plan.oracle_predictor}  직접 대기·방총 예측 입력 {plan.oracle_risk}"
        )

        print(
            f"공통 Q  일반 4명 · 연습 본인 1명  연습 Critic 학습률 ×{PRACTICE_LR_FACTOR:g}"
        )
    print(
        f"일반 PRISM 기본 후보 풀 {plan.branches_per_match}지점  행동당 {plan.branch_repeats}회  같은 국 롤인 {plan.prism_rollin}"
    )
    if plan.no_normal_prism:
        print("일반 대국 PRISM 꺼짐")
    elif plan.prism_step_share:
        print(f"일반 PRISM 목표 {plan.prism_step_share:.1%} (분기 포함 스텝 기준)")
    else:
        print("일반 PRISM  선별 지점 유지 · 분기 스텝 비율 실측")
    schedule = [ppo.scheduled_start(plan, i)[0] for i in range(1, plan.updates + 1)]
    matches, drills = recipe.planned_budget(ppo.training_config(plan), plan.updates, 0)
    goals = {"matches": matches, "practice_rounds": drills}
    target = getattr(args, "until_matches", None)
    if getattr(args, "until_rounds", None) and not plan.wu_tables:
        raise ValueError("--until-rounds requires --profile large")
    if target is not None and not plan.wu_tables:
        raise ValueError("--until-matches requires --profile large")
    pause = None
    if plan.wu_tables:
        from experiments.mahjong_wu_evaluation import long_arena, suite_for

        if long_arena(config.get("wu_matches"), config.get("wu_eval_through")):
            # Only migrate once. This belongs to run.json, not PPO's schedule.
            config["arena_legacy_through"] = saved.get(
                "arena_legacy_through", completed
            )
            print(
                f"trio 대결용 모델  일반 {scale.TRIO_INTERVAL:,}반장마다 직접 저장  "
                "정규 아레나와 겹치면 같은 파일 사용"
            )

        if verbose:
            scale.describe(
                plan.wu_tables,
                plan.wu_drills,
                suite_for(args.out),
                origin=saved.get("fork"),
                legacy_through=config.get("arena_legacy_through", 0),
                **scale.plan_options(config),
            )
            print(
                f"일반 대국 예측기 리플레이 {plan.aux_replay:,}건  갱신당 최대 {min(plan.aux_replay, options.LEGACY_REPLAY):,}건 추가  {plan.replay_batch * plan.replay_steps if plan.aux_replay else 0:,}건 학습  미래 정답 반감기 {plan.replay_half_life}회(0은 감쇠 없음)"
            )
        if plan.wu_curriculum == "spiral":
            print("커리큘럼  5회 순환  후반 조패와 역 연습에 높은 샨텐 포함")
        if plan.wu_lr == "ftt":
            scale.describe_ftt(matches, plan.wu_lr_horizon, plan.wu_predictor_lr_factor)
        elif plan.wu_lr == "matches":
            print(
                f"LR {plan.lr} → {plan.final_lr}  일반 {matches:,}반장 기준 선형 감쇠, 연습 중 유지"
            )
        jobs = scale.from_config(vars(plan))
        if not verbose and plan.wu_riichi_drill in scale.RIICHI_EXTRA:
            scale.describe_riichi(jobs)
        if target is not None:
            args.until, pause = scale.stop_at(jobs, target)
            if completed > args.until:
                raise ValueError(
                    "이미 지난 정지 지점입니다. --until-matches에 더 큰 누적 반장 수를 지정하세요."
                )
            print(f"이번 실행  일반 누적 {pause:,}반장  {args.until:,}회 저장 후 정지")
        peak = max(
            (j.size + j.extra for j in jobs[completed:] if j.task != "normal"),
            default=0,
        )
        cap = config["practice_tables_per_gpu"] or peak
        normal_cap = min(
            config.get("normal_tables_per_gpu") or config["tables_per_gpu"],
            config["tables_per_gpu"],
        )
        print(
            f"일반 수집기당 동시 최대 {normal_cap:,}탁  PRISM 빈자리 보충 "
            + ("요청" if os.getenv("WU_PRISM_OVERLAP", "1") != "0" else "기존 방식")
        )
        print(
            f"연습 수집기당 동시 최대 {min(cap, (peak + config['shards'] - 1) // config['shards']):,}탁  PRISM 분기 상한 연습 {config['practice_prism_batch']:,} · 일반 {config['prism_batch']:,}"
        )
        if plan.wu_packing:
            print(f"수집 설정 이력 {plan.wu_packing}  총 반장·연습 국수 유지")
        print(
            f"일반 최대 {normal_cap * count:,}탁  연습 묶음 최대 {peak}국  순전파당 전체 최대 {config['ppo_microbatch']:,}행  GAE {scale.WINDOW}스텝"
        )
        epochs, batch = scale.optimizer_batch(
            config["normal_ppo"], "normal", plan.epochs, plan.minibatch
        )
        print(
            f"일반 PPO {epochs}회 × {batch:,}행  연습 PPO {plan.epochs}회 × {config['practice_minibatch']:,}행"
        )
        if plan.normal_only_predictors:
            print(
                f"상대 예측기  일반 PPO와 함께 학습  순전파당 전체 최대 {min(batch, config['ppo_microbatch']):,}행  연습은 추론만"
            )
    print(
        "일반 PPO",
        "DDP" if scale.use_ddp(count, "normal", plan.critic_mode) else "기본 학습기",
        "연습 PPO",
        "DDP" if scale.use_ddp(count, "practice", plan.critic_mode) else "기본 학습기",
        "후속 타패 동시 진행",
        "요청" if os.getenv("WU_ROLLING_PREVIEW") == "1" else "끔",
    )
    if device == "cuda" and plan.critic_mode == "vrpo":
        print(
            f"PRISM 사전·사후 평가 최대 {scale.review_batch(config['ppo_microbatch'], count):,}행",
            " 일반 DDP 롤인 합산",
            "요청" if os.getenv("WU_JOIN_ROLLIN") == "1" else "끔",
        )
    print(
        f"WU  {plan.updates}회 갱신  연습 {goals['practice_rounds']}국  일반 {goals['matches']}반장  "
        f"seed {plan.seed}"
    )
    print(
        f"수집 {count}개  학습 장치 {count}개  분할 {config['shards']}개  디스크 여유 {shutil.disk_usage(args.out).free / 2**30:.1f} GiB"
    )
    fast = wu_fast.settings()
    if verbose:
        print(
            f"WU 자체 엔진  상주 탁·패산·화료 정산·관측·피처·즉시 정답·PRISM 후보 및 분기 {features}  샘플 관리·기록 CPU"
        )
        print("WU 학습 최적화", fast)
    else:
        arch = config["arch"]
        print(
            f"모델     Actor {arch['actor_layers']}×{arch['actor_width']}  Critic {arch['critic_layers']}×{arch['critic_width']}  예측기 폭 {arch['predictor_width']}"
        )
        print(
            f"게이트   Actor {arch['draw_gate_layer']}층 뒤  Critic {arch['critic_draw_gate_layer']}층 뒤"
        )
        print(
            f"실행     {device} × {count}  BF16 {fast['bf16']}  Flash {fast['flash']}  FFN 컴파일 {fast['compile']}"
        )
    from experiments.mahjong_wu_graph import enabled

    collection = {
        name: enabled(name.upper())
        for name in (
            "graph",
            "compile",
            "refill",
            "join_prism",
            "live_critic",
            "gc",
            "strict",
        )
    }
    if any(collection.values()):
        print("수집 최적화 ", collection, flush=True)
    if device == "cuda" and fast["bf16"]:
        for gpu in range(count):
            with torch.cuda.device(gpu):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise RuntimeError(f"GPU {gpu} lacks BF16 support. Set WU_BF16=0")
    info = dict(
        collection=collection,
        optimizations=fast,
        revision=review.git("rev-parse", "HEAD"),
        started=now(),
        gpus=gpus,
        gpu_indices=gpu_indices(torch.cuda, count) if device == "cuda" else [],
        device=device,
        python=sys.version.split()[0],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        workers=count,
        **config,
        rank_utility=plan.rank_utility,
        riichi_ankan_prism=bool(
            plan.prism_selection
            and plan.branches_per_match
            and plan.paired_wall_from
            and not plan.no_normal_prism
        ),
        schedule=schedule,
        goals=goals,
        pause_matches=pause,
    )
    if args.skip_checks:
        mark("장치 행렬·입력 대조와 모델 순전파 검사 생략")
        return info

    from experiments.mahjong_call_drills import call_table
    from experiments.mahjong_decision_drills import decision_table
    from experiments.mahjong_mixed import policy_from_config
    from experiments.mahjong_wu_compat import paired_turns, probe_tables
    from play.mahjong.table import Table
    from vlm_rl.envs.mahjong import wt_batch, wt_kernels, wu_resident, wu_table, wu_wall
    from vlm_rl.envs.mahjong.wt_batch import feature_backend

    print("일반 타패와 울기 입력을 원본 계산과 대조하고 모델을 실행합니다.")
    torch.set_num_threads(1)
    mark("검사용 모델과 타패·울기 국면 생성")
    model = policy_from_config(ppo.training_config(plan)).eval()
    with torch.no_grad(), feature_backend(features, check=True):
        opening = [
            Table((), plan.seed, 169),
            call_table(782, 169, 0)[0],
            decision_table(8200, 169, "wait_drill", 8200)[0],
        ]
        for index in range(count):
            target = f"cuda:{index}" if device == "cuda" else "cpu"
            with torch.cuda.device(index if device == "cuda" else -1):
                prefix = f"장치 {index + 1}/{count}  모델 {target}  피처 {features}  "
                mark(prefix + "검사용 모델 이동" + memory(index))
                model.to(target)
                try:
                    mark(prefix + "입력 계산 시작")
                    with wt_kernels.trace(lambda message, p=prefix: mark(p + message)):
                        lanes = [wu_table.Lane.from_table(t) for t in opening]
                        walls = wu_wall.WallPool()
                        walls.reset(lanes, features)
                        wu_table.Engine(lanes, walls)
                        targets = wu_resident.Targets(check=True)
                        dispatch = wu_resident.Dispatch(lanes, targets, prism=True)
                        encoded = wt_batch.encode_batch(
                            model,
                            [t.observation for t in lanes],
                            tables=lanes,
                            targets=targets,
                            dispatch=dispatch,
                        )
                        inputs = model._inputs(encoded)
                        if model.central is not None:
                            from vlm_rl.envs.mahjong import vrpo

                            dispatch.central = True
                            hidden = vrpo.hands(dispatch, model.oracle_forecast)
                        samples = ppo.infer(
                            model,
                            encoded,
                            [0.37] * len(lanes),
                            "defense",
                            dispatch=dispatch,
                        )
                        dispatch.finish(samples)
                        for i, t in enumerate(lanes):
                            if t.choices[0].kind == "discard" and len(t.choices) > 1:
                                targets.discard(i, t)
                            targets.opened(i, t, encoded[i])
                    mark(prefix + "상주 탁 배패·연속 전이·비공개 상태 대조")
                    probe_tables(features, plan.seed)
                    mark(prefix + "PRISM 공통 패산·독립 분기 대조")
                    paired_turns(features, resident=True)
                    mark(prefix + "Actor·Critic 순전파")
                    if model.central is not None:
                        mark(
                            prefix
                            + "VRPO 네 자리 Q와 Actor 정보 분리 검사  양쪽 모두 전체 예측 재계산"
                        )
                        outputs = _check_vrpo_isolation(model, inputs, hidden)
                    else:
                        outputs = model(inputs, action_values=True)
                    if any(torch.isnan(t).any() for t in outputs):
                        raise ValueError("NaN during model check")
                    mark(prefix + "검사 완료" + memory(index))
                except RuntimeError:
                    if features == "cuda":
                        print(
                            "커널 문제라면 --features cpu 로 탁 전이와 피처를 CPU에서 계산하고 모델은 GPU에서 실행할 수 있습니다.",
                            file=sys.stderr,
                        )
                    raise
    print(f"입력 검증 통과  {sum(p.numel() for p in model.parameters()):,} parameters")
    return info


def gpu_line():
    try:
        p = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            capture_output=True,
            timeout=4,
            check=True,
        )
        return "  ".join(
            f"GPU{i} {util}% {used}/{total} MiB {power} W"
            for i, util, used, total, power in (
                line.split(", ") for line in p.stdout.splitlines()
            )
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return "GPU 통계 조회 불가"


def rate(x):
    return "—" if x is None else f"{100 * x:.2f}%"


def show_stats(rows, info):
    n = len(rows)
    schedule = info["schedule"]
    stats = review.summary(rows, len(schedule))
    a = stats["all"]
    goals = info["goals"]
    incomplete = bool(rows and rows[0].get("metrics_incomplete"))
    steps = f"환경 {a['env_steps']:,} + 분기 {a['branch_steps']:,}스텝"
    if incomplete:
        steps = f"2회차부터 {steps}" if n > 1 else "첫 갱신 상세 통계 누락"
    print(
        f"WU  {n}/{len(schedule)} ({100 * n / len(schedule):.1f}%)  연습 {a['practice_rounds']}/{goals['practice_rounds']}국  "
        f"일반 {a['matches']}/{goals['matches']}반장  {steps}"
    )
    if not rows:
        return
    r = rows[-1]
    if r.get("metrics_incomplete"):
        print("  첫 갱신의 대국 수는 GRP 기록에서 복구했습니다.")
        return
    if "prism_step_share" in r and "prism_rollin_share" not in r:
        print(
            f"  PRISM 환경 스텝 비율 {r['prism_step_share']:.2%}  {r.get('branch_steps', 0):,} 분기 스텝  "
            f"{r.get('branch_pairs', 0):,}지점  {r.get('branch_rollouts', 0):,}회 전개  "
            f"우열 반전 {r.get('prism_sign_reversals', 0)}/{r.get('prism_repeated_contrasts', 0)}"
        )
    if "prism_rollin_share" in r:
        print("  직전 " + review.prism_text(review.prism_metrics([r])))
    if "vrpo_other_mse" in r:
        print(
            f"  VRPO Q 평균제곱오차  본인 {r['vrpo_own_mse']:.5f}  상대 {r['vrpo_other_mse']:.5f}"
        )
    for label, key in (
        ("일반 전체", "normal"),
        ("일반 최근 10회 이내", "recent_normal"),
        ("연습", "practice"),
    ):
        s = stats[key]
        if "prism" in s and (key != "recent_normal" or s != stats["normal"]):
            print(f"  {label} " + review.prism_text(s["prism"]))
        if s["seat_rounds"]:
            print(
                f"  {label}  {s['rounds']}국  화료 {rate(s['win_rate'])}  방총 {rate(s['deal_in_rate'])}  "
                f"유국 텐파이 {rate(s['draw_tenpai_rate'])}  학습 좌석 합계 {s['seat_rounds']}"
            )
    print(
        f"  직전 {r['start']}  PRISM 기본 {r.get('branch_pairs', 0)}쌍 중 대안 우세 {r.get('branch_alt_better', 0)}, "
        f"동률 {r.get('branch_ties', 0)}  누적 {a['branch_pairs']}쌍  예측기 갱신 {a['predictor_update']}회"
    )
    if predictor := display.predictor_summary(rows):
        print("  예측기", "  ".join(predictor))
    if r.get("branch_rollouts"):
        unit = "반장" if r["start"] == "normal" else "국"
        games = sum(worker["tables"] for worker in r.get("workers_timing", []))
        per_game = f"  {unit}당 {r['branch_pairs'] / games:.2f}개" if games else ""
        print(
            f"  PRISM 비교 지점 {r['branch_pairs']:,}개{per_game}  실행 {r['branch_rollouts']:,}분기"
            f"  분기 전이 {r['branch_steps']:,}스텝"
            f"  우열 반전 {r.get('prism_sign_reversals', 0)}/{r.get('prism_repeated_contrasts', 0)}"
        )
        if added := r.get("branch_extra_actions"):
            print(
                f"  후보 확장 {r['branch_wide_roots']:,}지점  추가 {added:,}행동  기본 두 수보다 우세 {r.get('branch_extra_best', 0):,}지점"
            )
        if (
            "prism_rollin_share" not in r
            and r.get("ppo_steps")
            and "ppo_prism_pairs" in r
        ):
            print(
                f"  PPO {r['ppo_steps']:,}결정 중 PRISM {r['ppo_prism_pairs']:,}개 ({r['ppo_prism_pairs'] / r['ppo_steps']:.3%})"
            )
    if r.get("device_rows"):
        print(
            f"  학습 장치 입력 {r['device_rows']:,}건  {r['device_mib']:,.1f} MiB  파일은 행동과 PRISM 등 메타데이터"
        )
    if "ppo_device_rows" in r:
        print(
            f"  GPU 미니배치 {r['ppo_device_rows']:,}행  수집 GPU에서 직접 순전파 {r['ppo_local_forward_rows']:,}행  "
            f"GPU 0으로 모으지 않은 압축 입력 {r['ppo_local_peer_input_mib_saved']:,.1f} MiB"
        )
    if "prism_live_steps" in r:
        print(
            f"  대국 진행 중 PRISM {r['prism_live_steps']:,}/{r.get('branch_steps', 0):,}스텝"
            f"  비교 완료 {r['prism_live_pairs']:,}/{r.get('branch_pairs', 0):,}쌍"
        )
    if r.get("prism_overlap_workers"):
        print(
            f"  PRISM  추가 투입 {r['prism_refill_waves']:,}회"
            f"  작은 묶음 조기 투입 {r['prism_early_roots']:,}지점"
            f"  대국 종료 시 미투입 {r['prism_unstarted_pairs']:,}지점"
        )
    if r.get("prefetch_hits"):
        print(
            f"  연습 사전 준비 {r['prefetch_hits']:,}국  CPU 작업자 합산 {r['prefetch_worker_seconds']:.2f}s  수집 요청 이후 남은 준비 최대 {r['prefetch_late_max_seconds']:.3f}s"
        )
    for label, fields in [
        (
            "PPO",
            "lr critic_lr predictor_lr aux_ron_pair ppo_clip entropy_coef actor critic q_loss entropy approx_kl grad_norm value_explained_variance",
        ),
        (
            "예측 손실",
            "aux_tenpai aux_wait aux_ron aux_ron_points forecast_opponent_yaku aux_rank_nll",
        ),
        (
            "실행",
            "shard_mib replay_size replay_inserted replay_draws replay_age_mean replay_future_age_mean replay_prism_stored replay_prism_draws rollout_seconds ppo_seconds replay_seconds env_steps_per_second cuda_peak_mib",
        ),
        (
            "세부 시간(초)",
            "update_seconds collect_seconds grp_refresh_seconds checkpoint_seconds prefetch_max_seconds setup_max_seconds collector_finish_spread_seconds prism_tail_max_seconds shard_wait_seconds shard_load_seconds shard_pack_max_seconds grp_prepare_seconds prism_before_seconds ppo_update_seconds replay_collect_seconds replay_wait_seconds predictor_replay_seconds prism_after_seconds",
        ),
    ]:
        parts = [f"{k}={r[k]:.4g}" for k in fields.split() if r.get(k) is not None]
        if parts:
            print("  " + label + "  " + "  ".join(parts))
    if "prism_tail_steps" in r:
        print(
            f"  PRISM  본 대국 중 {r.get('prism_live_steps', 0):,}스텝  종료 후 {r['prism_tail_steps']:,}스텝"
        )
    for w in r.get("workers_timing", []):
        line = f"  수집 {w['shard'] + 1}  {w['tables']}탁  초기화 {w['init_seconds']:.2f}초"
        if "rollout_mib" in w:
            line += f"  수집 데이터 {w['rollout_mib']:,.1f} MiB (입력 {w['input_mib']:,.1f} MiB)"
        if "peak_mib" in w:
            line += f"  수집 GPU 최대 할당/예약 {w['peak_mib']:,.1f}/{w['peak_reserved_mib']:,.1f} MiB"
        if "handoff_reserved_mib" in w:
            line += (
                f"  전송 전 할당/예약 {w['handoff_allocated_mib']:,.1f}/{w['handoff_reserved_mib']:,.1f} MiB"
                f"  캐시 반환 {1000 * w['handoff_release_seconds']:.1f}ms"
            )
        if w["prefetch"] != "none":
            line += f"  연습 {w['prefetch']} {w['prep_seconds']:.2f}초  지연 {w['prefetch_late_seconds']:.2f}초"
        prep = w.get("prep", {})
        if "gpu_copy_ms" in prep:
            line += f"  연습 GPU 전송 {prep['gpu_copy_ms']:.3f}ms  첫 사용 대기 {prep['gpu_wait_ms']:.3f}ms"
        if w.get("prism_pairs"):
            first = (
                f"{w['prism_first_seconds']:.2f}초 ({w['prism_first_finished']}탁 종료)"
                if "prism_first_seconds" in w
                else "본 대국 후"
            )
            line += f"  첫 PRISM {first}  잔여 {w['prism_tail_steps']:,}스텝 {w['prism_tail_seconds']:.2f}초"
        print(line)
    for i, phases in enumerate(r.get("collector_latency", []), 1):
        for key, row in phases.items():
            if line := progress.timing(row):
                print(f"  수집 {i}  {key}  {row['seconds']:.1f}초  {line}")
    g = stats["last_grp"]
    if g:
        candidate = (
            f"{g['candidate_rmse']:.1f}"
            if g["candidate_rmse"] is not None
            else "첫 학습"
        )
        print(
            f"  GRP {g['normal_matches']}반장 시점  RMSE 기존 {g['previous_rmse']:.1f} / 후보 {candidate}  채택 {g['accepted']}"
        )
    if (
        eta := display.remaining(
            rows, display.session_schedule(info), info.get("wu_packing")
        )
    ) is not None:
        print(
            f"  누적 {rows[-1]['seconds'] / 3600:.2f}h  잔여 약 {eta / 3600:.2f}h (일반·연습별 최근 최대 8회 중앙값)"
        )


def checkpoint_lines(out, info, step, modified, saved_cache):
    """Keep only rendered lines, not the full training history, between polls."""
    panel = display.Panel()
    key = (
        step,
        modified,
        panel.width,
        len(info["schedule"]),
        info.get("wu_packing"),
        info.get("pause_matches"),
    )
    if saved_cache is not None and key in saved_cache:
        return saved_cache[key]
    rows = review.committed(out / "metrics.jsonl", step)
    panel.overall(rows, info)
    split = len(panel.lines)
    panel.saved(rows, info)
    lines = panel.lines[:split], panel.lines[split:]
    if saved_cache is not None:
        saved_cache.clear()
        saved_cache[key] = lines
    return lines


def status(out, *, detail=True, record=False, verbose=False, saved_cache=None):
    from experiments.mahjong_wu_sample import probe_folder, probe_snapshot

    if not record and (scratch := probe_folder(out)):
        _, message = probe_snapshot(scratch)
        print(f"[{now()}] WU E2E  {message}  {scratch / 'probe.log'}")
        return None
    try:
        current = review.read(out / "preflight.json")
    except FileNotFoundError:
        current = None
    if current:
        print(
            f"[{now()}] 학습 전 검사  {progress.describe(current)}  {out / 'preflight.log'}"
        )
        return None
    if not (out / "run.json").exists():
        print(
            f"[{now()}] 아직 학습 설정이 저장되지 않았습니다. 입력 검사 완료 전이거나 실행이 중단된 상태입니다.  {out}"
        )
        return None
    info = review.read(out / "run.json")
    pointer = review.latest(out)
    step = review.read(pointer)["step"] if pointer else 0
    root = out / "rollouts"
    try:
        active = review.read(root / "active.json")
        job = root / active["job"]
        phase = f"수집 완료 {len(list(job.glob('*.ok')))}/{active['count']}조각"
    except FileNotFoundError:
        phase = "수집 외 단계"
    schedule = info["schedule"]
    next_stage = schedule[step] if step < len(schedule) else "완료"
    modified = pointer.stat().st_mtime if pointer else None
    age = f"{time.time() - modified:.0f}s" if modified else "—"
    complete = (out / "complete").is_file()
    try:
        failure = review.read(out / "failed.json")
    except FileNotFoundError:
        failure = None
    except json.JSONDecodeError:
        failure = {}
    # A failed restart under an older launcher can leave failed.json even
    # while the original fleet is still collecting or publishing checkpoints.
    busy = None
    if failure is not None and os.name == "posix" and not complete:
        from experiments.rollout_pool import lock_state

        with suppress(OSError):
            state = lock_state(out / "learner.lock")
            if state.startswith("사용 중"):
                busy = state
    superseded = (
        failure is not None
        and complete
        and review.completed_after_failure(out, pointer)
    )
    failed = failure is not None and not (busy or superseded)
    if complete:
        phase = "중간 저장 후 정지" if step < len(schedule) else "학습 완료"
    if failure is not None:
        reason = failure.get("reason") or progress.last_error(out)
        if failed:
            phase = f"중단됨  {out / 'train.log'} 확인"
    samples = []
    records = []
    started = progress.session_start(info)
    if not failed and not complete:
        records = progress.records(
            out, step, samples=samples if record else None, since=started
        )
        if not records and started is not None and phase == "수집 외 단계":
            phase = "이번 실행 보고 대기"
    if not verbose or not detail:
        overview, details = checkpoint_lines(out, info, step, modified, saved_cache)
    if verbose:
        print(
            f"[{now()}] 저장 {step}/{len(schedule)}  마지막 저장 후 {age}  다음 {next_stage}  {phase}  "
            f"여유 {shutil.disk_usage(out).free / 2**30:.1f} GiB"
        )
        if busy or superseded:
            if busy:
                print("  학습기 잠금", busy)
            print(
                "  이전 실행기 오류", failure.get("time", ""), reason or "원인 미기록"
            )
        elif failed:
            print("  중단", failure.get("time", ""), reason or "원인 미기록")
        if not detail:
            for line in overview:
                print(line)
        for i, row in records:
            label = f"수집 {i + 1}  " if i is not None else ""
            print("  " + label + progress.describe(row))
    else:
        panel = display.Panel()
        state = phase if phase != "수집 외 단계" else ("" if records else "준비 중")
        panel.header(now(), step, schedule, "중단됨" if failed else state)
        panel.lines.extend(overview)
        if busy:
            # The failed launch timestamp is not the running learner's start.
            panel.elapsed(None, modified)
            recent = any(
                time.time() - row["time"] < progress.STALE_SECONDS for _, row in records
            )
            if recent:
                panel.add("상태", "기존 학습 진행 중", "이전 실행기 기록은 --verbose")
            else:
                panel.add("상태", "학습기 잠금 유지", "최근 진행 상황 확인 필요")
        elif failed:
            panel.add("중단", failure.get("time", ""), reason or "원인 미기록")
            panel.add("오류", f"{out / 'train.log'} 확인")
        elif not complete:
            panel.elapsed(started, modified)
        panel.live(records)
    if info["device"] == "cuda":
        gpu = gpu_line()
        if verbose:
            print(gpu)
        else:
            panel.devices(gpu, info.get("gpu_indices"))
        if record:
            with (out / "devices.jsonl").open("a") as f:
                usage = {
                    index: int(util)
                    for index, util in re.findall(r"GPU(\d+) (\d+)%", gpu)
                }
                print(
                    json.dumps(
                        {
                            "time": now(),
                            "unix": time.time(),
                            "step": step,
                            "stage": next_stage,
                            "phase": phase,
                            "progress": samples,
                            "gpu": gpu,
                            "gpu_indices": info.get("gpu_indices"),
                            "util_percent": usage,
                        },
                        ensure_ascii=False,
                    ),
                    file=f,
                )
    if (out / "arena-options.json").exists() or (out / "arena.jsonl").exists():
        from experiments.mahjong_wu_evaluation import arena_lines, arena_status

        # The arena can finish between two saves. Keep its readout separate
        # from the checkpoint cache and tolerate a concurrent append.
        try:
            lines = list(arena_lines(arena_status(out, info, step)))
        except (OSError, ValueError, KeyError, TypeError):
            lines = ["결과 확인 필요  arena.jsonl"]
        for line in lines:
            if verbose:
                print("아레나", line)
            else:
                panel.add("아레나", line)
    if detail and verbose:
        show_stats(review.committed(out / "metrics.jsonl", step), info)
    if not verbose:
        if detail:
            panel.lines.extend(details)
        print(panel, flush=True)
    return step


def fleet_command(args, info, role="train"):
    out = args.out
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "experiments.mahjong_fleet",
        role,
        "--experiment",
        "WU",
        "--out",
        str(out),
        "--device",
        args.device,
        "--workers",
        str(info["workers"]),
        "--learner-gpus",
        str(info["workers"]),
        "--shards",
        str(info["shards"]),
        "--timeout",
        "86400",
        "--features",
        info["features"],
        *options.flags(info),
    ]
    for key in options.LIMITS:
        if key in info:
            cmd.extend(["--" + key.replace("_", "-"), str(info[key])])
    if "ppo_microbatch" in info:
        cmd.extend(
            [
                "--ppo-microbatch",
                str(info["ppo_microbatch"]),
                "--normal-ppo",
                info["normal_ppo"],
                "--practice-minibatch",
                str(info.get("practice_minibatch", scale.PPO_BATCH)),
            ]
        )
    if args.until is not None:
        cmd.extend(["--until", str(args.until)])
    if role == "train" and getattr(args, "until_rounds", None):
        cmd.extend(["--until-rounds", str(args.until_rounds)])
    return cmd


def e2e(args, info):
    if info["profile"] != "large":
        raise ValueError("e2e requires --profile large")
    env = dict(os.environ)
    if args.device == "cpu":
        env.update(WU_DEVICE_MINIBATCH="1", WU_GPU_ROLLOUT="1")
    print(
        "WU E2E  임시 폴더에서 수집기별 1반장 + 역 연습, 학습·저장·복구 검사",
        flush=True,
    )
    progress.probe_status(args.out, "WU E2E  수집기 시작 준비")
    try:
        subprocess.run(fleet_command(args, info, "probe"), check=True, env=env)
    except BaseException as exc:
        progress.probe_status(args.out, f"WU E2E 중단  {type(exc).__name__}")
        raise
    else:
        progress.probe_status(args.out, "WU E2E 통과")
    finally:
        (args.out / "preflight.json").unlink(missing_ok=True)


def watch(args, info):
    from experiments.mahjong_wu_evaluation import refresh

    out = args.out
    cmd = fleet_command(args, info)
    print(f"전체 로그  {out / 'train.log'}")
    with (
        (out / "train.log").open("ab") as log,
        progress.monitor_watchdog(log, args.interval) as mark,
    ):
        log.write(f"\n[{now()}] {info['revision']}\n".encode())
        log.flush()
        session_offset = log.tell()
        # A second launcher can write run.json without acquiring learner.lock.
        # Carry the launch identity in the process that actually commits rows.
        session = info["sessions"][-1]
        fields = (
            "start_unix",
            "gpus",
            "trio_interval",
            "collection",
            "ppo_microbatch",
            "practice_minibatch",
            "practice_ddp",
            "prism_actions",
            "prism_layout",
            "rank_prism",
            "rank_prism_version",
            "prism_response_weight",
            "prism_refill_parts",
            "prism_keep",
            "prediction_prism_rate",
            "pao_prism_rate",
            "rare_prism_version",
            "riichi_ankan_prism",
        )
        stamp = {k: session[k] for k in fields if k in session}
        stamp["revision"] = info["revision"]
        child = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={
                **os.environ,
                "WU_PRISM_ACTIONS": session["prism_actions"],
                "WU_PRISM_REFILL_PARTS": str(session.get("prism_refill_parts", 3)),
                "WU_PRISM_RESPONSE_WEIGHT": str(
                    session.get("prism_response_weight", 0)
                ),
                "WU_PRISM_LAYOUT": session.get("prism_layout", "classic"),
                "WU_RANK_PRISM": str(int(session.get("rank_prism", False))),
                "WU_PRISM_KEEP": prism.describe(session.get("prism_keep", {})),
                "WU_PAO_PRISM_RATE": str(session.get("pao_prism_rate", 1.0)),
                "WU_PREDICTION_PRISM": str(
                    int(session.get("prediction_prism_rate", 0.5) > 0)
                ),
                "WU_PREDICTION_PRISM_RATE": str(
                    session.get("prediction_prism_rate", 0.5)
                ),
                "WU_LEARNER_SESSION": json.dumps(stamp),
            },
        )
        try:
            last = None
            archived = -10
            saved_cache = {}
            while True:
                # A transient monitoring error on the shared volume must not
                # tear down the running learner. Final commit checks stay strict.
                try:
                    mark("진행 파일 조회 및 화면 출력")
                    for_status = review.latest(out)
                    status(
                        out,
                        detail=for_status != last,
                        record=True,
                        verbose=args.verbose,
                        saved_cache=saved_cache,
                    )
                    if for_status != last and for_status:
                        if args.verbose:
                            print(f"저장 완료  {for_status.name}")
                        step = int(for_status.stem[7:])
                        if step >= archived + 10:
                            mark("분석 파일 갱신")
                            refresh(out, wait=False)
                            archived = step
                    last = for_status
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    print(
                        f"[{now()}] 상태 표시 실패  {exc}  {args.interval}초 뒤 다시 확인",
                        flush=True,
                    )
                try:
                    mark("학습 프로세스 대기")
                    child.wait(timeout=args.interval)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        if child.returncode:
            if child.returncode < 0:
                reason = (
                    f"학습 프로세스가 {signal.Signals(-child.returncode).name} 수신"
                )
            else:
                reason = progress.last_error(out, session_offset)
            refresh(out, wait=False)
            print(f"전체 로그  {out / 'train.log'}", flush=True)
            raise SystemExit(
                f"학습 중단 ({child.returncode})  {reason or '오류 메시지 없음'}"
            )
        mark("최종 분석 파일 갱신")
        refresh(out)
    return status(out, record=True, verbose=args.verbose)


def _record_failure(out, exc):
    # The launcher owns the terminal. The learner alone writes train.log
    # during training, so a launcher failure can otherwise leave only the
    # collectors' resource_tracker warnings in the file.
    when = now()
    if isinstance(exc, KeyboardInterrupt):
        reason = "실행기 KeyboardInterrupt (SIGINT)"
    elif isinstance(exc, SystemExit):
        reason = str(exc)
        if exc.code in (128 + signal.SIGTERM, 128 + signal.SIGHUP):
            reason = f"실행기가 {signal.Signals(exc.code - 128).name} 수신 (종료 코드 {exc.code})"
    else:
        reason = f"실행기 {type(exc).__name__} {exc}"
    reason = " ".join(reason.split())[:360]
    # Respect the original failure if one of the two destinations is unavailable.
    with suppress(OSError), (out / "train.log").open("a", encoding="utf-8") as log:
        print(f"\n[{when}] WU 중단  {reason}", file=log)
        if isinstance(exc, Exception):
            traceback.print_exception(exc, file=log)
    try:
        write_json(out / "failed.json", {"time": when, "reason": reason})
    except OSError as error:
        print(f"중단 기록 저장 실패  {error}", file=sys.stderr, flush=True)


def _await_previous_learner(out, timeout=15):
    """The launcher may have exited while its separate learner is shutting down."""
    from experiments.rollout_pool import LockBusy, lock

    path = out / "learner.lock"
    if not path.exists():
        return
    deadline = time.monotonic() + timeout
    announced = False
    while True:
        try:
            with lock(path, wait=False):
                return
        except LockBusy as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            if not announced:
                print(f"이전 학습기 종료 대기  최대 {timeout}초  {exc}", flush=True)
                announced = True
            time.sleep(min(1, remaining))


def train(args):
    from experiments.rollout_pool import lock

    prism_actions = os.getenv("WU_PRISM_ACTIONS", "seven")
    refill_parts = int(os.getenv("WU_PRISM_REFILL_PARTS", "3"))
    if refill_parts not in (3, 4):
        raise ValueError("WU_PRISM_REFILL_PARTS must be 3 or 4")
    if prism_actions not in ("seven", "six", "wide", "pair"):
        raise ValueError("WU_PRISM_ACTIONS must be seven, six, wide or pair")

    out = args.out
    review.name(out.name)
    out.mkdir(parents=True, exist_ok=True)
    with lock(out / "wu.lock", wait=False):
        # Check before preflight and run.json/failed.json changes. The child
        # still acquires the authoritative lock for its entire lifetime.
        _await_previous_learner(out)
        print(f"WU  {out.resolve()}  코드 {review.git('rev-parse', 'HEAD')}")
        meta = out / "run.json"
        old = review.read(meta) if meta.exists() else {}
        previous = (old.get("sessions") or [{}])[-1]
        try:
            sampling = prism.settings(
                args,
                previous,
                vrpo=(args.critic_mode or old.get("critic_mode")) == "vrpo",
            )
        except ValueError as error:
            raise SystemExit(str(error)) from None
        print(
            "PRISM 후보",
            prism_actions,
            " 일반 유지율",
            prism.describe(sampling["prism_keep"]),
        )
        if "prism_layout" in sampling:
            print(
                "일반 PRISM 반장당 상한  " + prism.allocation(sampling["prism_layout"])
            )
        print(
            f"희귀 PRISM v{prism.RARE_VERSION}  {prism.RARE_ORDER}  "
            f"책임지불 대상 반장 중 {sampling['pao_prism_rate']:.1%} 추첨"
        )
        rank_prism = args.rank_prism
        if rank_prism is None:
            rank_prism = previous.get("rank_prism", args.ftt_model)
        if rank_prism and (
            prism_actions not in ("six", "seven")
            or (args.critic_mode or old.get("critic_mode")) != "vrpo"
            or args.device != "cuda"
            or any(
                os.getenv(k, "1") == "0"
                for k in ("WU_SPECIAL_PRISM", "WU_NATIVE_PRISM")
            )
        ):
            if args.rank_prism:
                raise SystemExit(
                    "순위 PRISM은 CUDA VRPO, seven 또는 six 및 native/special PRISM이 필요합니다."
                )
            rank_prism = False
        rank_version = 6 if rank_prism else 0
        if rank_prism:
            print(
                f"순위 PRISM v{rank_version}  일반 수비 시작 후 남3·4국과 서1~4국 통합 반장당 최대 1지점  4위 탈출 40% · 3위 방어 40% · 2위 10% · 1위 10% 우선"
            )
            if prism_actions == "seven":
                print(
                    "순위 PRISM  실제 선택 포함 최대 7행동 · 규칙 대안 2개 · 상위 타패 3개 · 남는 패종 중 무작위 1개"
                )
            print(
                "리치 PRISM  1슬롯 유지  기존 위험·결과 50%  선제 고점·대기·타점 상승·남3/4 순위·보류 후 선언 여부 각 10% 우선"
            )
        if prism_actions in ("six", "seven"):
            limit = 7 if prism_actions == "seven" else 6
            print(
                f"타패 최대 {limit}개  기존 두 수 유지 · 일반 수비 시작 후 내 Q 상위 3개 · 그 외 Actor 상위 3개"
            )
            if limit == 7:
                print(
                    "일반 타패  원래 비교 대안에 규칙 대안 1개 추가 · 중복 시 빈자리 보충"
                )
            print("일반 수비 PRISM 반장당 최대 1지점 추가 · 무작위 타패 1개 10% 추첨")
        if rate := sampling["prism_keep"].get("wait_switch"):
            print(
                f"일반 대국 대기 교체 PRISM  같은 리치 여부 · 다른 론 대기  반장당 최대 1지점 · 유지율 {rate:.1%}"
            )
        if sampling["prediction_prism_rate"]:
            print(
                f"일반 대국 GPU 방어 PRISM 시작 후 오판 검토  반장당 최대 1지점 · {sampling['prediction_prism_rate']:.1%} 추첨 · 그중 대조군 10%"
            )
        else:
            print("일반 대국 PRISM 오판 검토 꺼짐")
        with progress.preflight(out, args.interval, verbose=args.verbose) as mark:
            info = preflight(args, mark)
        if info.get("riichi_ankan_prism"):
            print(
                "일반 PRISM  리치 후 안깡·패스 비교  공통 패산 적용 후 반장당 최대 1지점  "
                f"유지율 {sampling['prism_keep'].get('riichi_ankan', 1):.1%}"
            )
        if info.get("public_interaction"):
            if getattr(args, "prism_response_weight", None):
                raise ValueError(
                    "the private PRISM loss is unavailable in public interaction runs"
                )
            sampling["prism_response_weight"] = 0.0
            print("PRISM 개인 예측 보조 끔  행동별 순위 학습 유지")
        elif info.get("placement_outcomes"):
            weight = getattr(args, "prism_response_weight", None)
            if weight is None:
                weight = previous.get("prism_response_weight")
            sampling["prism_response_weight"] = prism.response_weight(weight)
            print(
                f"일반 PRISM 나 vs 상대 보조 ×{sampling['prism_response_weight']:g}  결과 80% · 차이 20%"
            )
        if meta.exists():
            pointer = review.latest(out)
            done = review.read(pointer)["step"] if pointer else 0
            repacked = scale.collection_changed(old, info)
            if (
                old["device"] != info["device"]
                or (old["schedule"] != info["schedule"] and not repacked)
                or (
                    repacked
                    and (
                        old["schedule"][:done] != info["schedule"][:done]
                        or old["goals"] != info["goals"]
                    )
                )
            ):
                raise ValueError("use the original schedule and device")
            info["started"] = old["started"]
            info["sessions"] = old["sessions"]
            if "fork" in old:
                info["fork"] = old["fork"]
        elif (out / "config.json").exists():
            raise ValueError("choose a dedicated WU output folder")
        if args.recover_unlogged:
            from experiments.mahjong_recovery import recover_first_update

            with lock(out / "learner.lock", wait=False):
                pointer = review.latest(out)
                if pointer is None or review.read(pointer)["step"] == 0:
                    recover_first_update(out)
        skip_e2e = args.skip_checks or args.skip_e2e
        if info["profile"] == "large" and args.until != 0 and not meta.exists():
            if skip_e2e:
                print("WU E2E 생략  본 학습 시작", flush=True)
            else:
                e2e(args, info)
        info["event_history"] = options.event_history(old, info, done if old else 0)
        if info.get("placement_outcomes"):
            rates = tuple(info[k] for k in options.EVENT_RATES)
            print(
                f"예측기 입력  가림 {rates[0]:.1%}  확신도 변경 {rates[1]:.1%}  대기 교환 {rates[2]:.1%}"
            )
        info.setdefault("sessions", []).append(
            {
                "start": now(),
                "start_unix": time.time(),
                "skip_checks": args.skip_checks,
                "skip_e2e": skip_e2e,
                "until": args.until,
                "until_rounds": getattr(args, "until_rounds", None),
                "pause_matches": info.get("pause_matches"),
                "revision": info["revision"],
                "gpus": info["gpus"],
                "trio_interval": scale.TRIO_INTERVAL
                if "arena_legacy_through" in info
                else None,
                "ppo_microbatch": info.get("ppo_microbatch"),
                **{k: info[k] for k in (*options.LIMITS, "wu_packing") if k in info},
                "normal_ppo": info.get("normal_ppo"),
                "practice_minibatch": info.get("practice_minibatch"),
                "practice_ddp": scale.use_ddp(
                    len(info["gpus"]), "practice", info.get("critic_mode")
                ),
                "ddp": os.getenv("WU_DDP") == "1" and len(info["gpus"]) > 1,
                "optimizations": info.get("optimizations"),
                "collection": info.get("collection"),
                "rolling_preview": os.getenv("WU_ROLLING_PREVIEW") == "1",
                "prism_overlap": os.getenv("WU_PRISM_OVERLAP", "1") != "0",
                "prism_refill_parts": refill_parts,
                "prism_actions": prism_actions,
                "rank_utility": info.get("rank_utility"),
                "grp_continual": info["profile"] == "large",
                "grp_inputs": "global" if info["profile"] == "large" else None,
                "grp_paired_gate": info["profile"] == "large",
                "all_seat_ranks": info.get("all_seat_ranks", False),
                "joint_ranks": info.get("joint_ranks", False),
                "outside_profiles": info.get("outside_profiles", False),
                "dora_profiles": info.get("dora_profiles", False),
                "detailed_routes": info.get("detailed_routes", False),
                "concealed_profiles": info.get("concealed_profiles", False),
                "rank_prism": rank_prism,
                "rank_prism_version": rank_version,
                "riichi_ankan_prism": info.get("riichi_ankan_prism", False),
                **sampling,
            }
        )
        write_json(meta, info)
        failed = out / "failed.json"
        failed.unlink(missing_ok=True)
        try:
            step = watch(args, info)
        except BaseException as exc:
            _record_failure(out, exc)
            raise
        if target := getattr(args, "until_rounds", None):
            rows = review.committed(out / "metrics.jsonl", step)
            rounds = sum(r["rounds"] for r in rows)
            if rounds < target:
                raise ValueError(f"학습 일정 종료  원국 {rounds:,}/{target:,}국")
            info["sessions"][-1].update(until=step, rounds_at_stop=rounds)
            write_json(meta, info)
            print(
                f"원국 기준 정지  {step}회  {rounds:,}/{target:,}국  연습 포함  PRISM 분기 제외"
            )
        if step == len(info["schedule"]):
            package(out)
        else:
            print(
                "중간 저장 완료. 같은 폴더에서 정지 옵션을 빼거나 다음 누적 반장 수를 지정해 재개할 수 있습니다."
            )


def package(out):
    folder = review.pack(out)
    review.show(folder)
    print(f"결과 폴더  {folder.resolve()}")
    print(f"bash scripts/mahjong_wu.sh receive 'SERVER:{folder.resolve()}'")
    print(f"bash scripts/mahjong_wu.sh publish runs/incoming/{folder.name}")


def show_locks(out):
    from experiments.rollout_pool import RUN_LOCKS, lock_state

    if not out.is_dir():
        raise SystemExit(f"실행 폴더가 없습니다. {out.resolve()}")
    print("WU 잠금 검사 ", out.resolve())
    for name in RUN_LOCKS:
        path = out / name
        if name in ("compare.lock", "retry.lock") and not path.exists():
            continue
        print(f"{name:20} {lock_state(path)}")
    for folder in ("arena-progress", "arena"):
        for path in sorted((out / folder).rglob("*.lock")):
            if path.name in ("compare.lock", "retry.lock"):
                state = lock_state(path)
                if state.startswith("사용 중"):
                    print(path.relative_to(out), state)
    print("잠금 파일은 삭제하지 마세요. 실행이 끝나면 잠금은 자동 해제됩니다.")


def main():
    try:
        return _main()
    except BlockingIOError as exc:
        # Keep commands for retrieving reports usable without POSIX fcntl.
        if os.name != "posix":
            raise
        from experiments.rollout_pool import LockBusy

        if not isinstance(exc, LockBusy):
            raise
        raise SystemExit(
            f"{exc}\n잠금 파일은 삭제하지 마세요. 실행 종료 후 같은 명령으로 재시도하세요."
        ) from None


def _main():
    p = argparse.ArgumentParser(description=__doc__)
    from experiments import mahjong_wu_compare as arena

    commands = p.add_subparsers(dest="action", required=True)
    branch = commands.add_parser(
        "fork-interaction", help="fork a saved FTT placement run with four public seats"
    )
    branch.add_argument(
        "--actor-placement",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use Actor output tokens for auxiliary ranks (default on new forks)",
    )
    branch.add_argument(
        "--public-latent",
        action="store_true",
        help="replace probability inputs on an existing interaction run",
    )
    branch.add_argument(
        "--hybrid",
        "--prob-latent",
        action="store_true",
        help="fork prob + latent from either an existing prob or latent WU run",
    )
    branch.add_argument(
        "--control-out",
        type=Path,
        help="also fork a probability-input control from the same checkpoint (sibling of --out)",
    )
    branch.add_argument(
        "--placement",
        type=Path,
        help="freeze the last committed placement policy for every interim arena",
    )
    branch.add_argument(
        "--repeat-step",
        type=int,
        help="retain model and optimizer at a saved public checkpoint for a control experiment",
    )
    source = branch.add_mutually_exclusive_group(required=True)
    source.add_argument("--from", dest="source", type=Path)
    source.add_argument(
        "--control-for",
        type=Path,
        help="fork a probability-input control at an existing latent run's original checkpoint",
    )
    branch.add_argument("--out", type=Path, required=True)
    locks = commands.add_parser(
        "locks", help="show shared run locks and owners without changing training"
    )
    locks.add_argument("--out", type=Path, default=DEFAULT)
    arena.options(commands.add_parser("compare"))
    setup = commands.add_parser(
        "prepare-arena", help="prepare and test WU opponents on CPU"
    )
    setup.add_argument(
        "--with-mortal",
        action="store_true",
        help="also build and check the optional Mortal-S42 opponent",
    )
    setup.add_argument(
        "--check-only",
        action="store_true",
        help="test local files and inference without installing or downloading",
    )
    chain = commands.add_parser(
        "train-arena",
        allow_abbrev=False,
        help="train, then play the reference suite",
        description="Forward extra arguments to train. Attach to an active run or evaluate an already finished run.",
    )
    chain.add_argument("--out", type=Path, default=DEFAULT)
    chain.add_argument("--workers", type=int, default=2, help="CPU arena workers")
    arena.resources(chain)
    chain.add_argument(
        "--interim",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="CPU arena during training",
    )
    test = commands.add_parser(
        "arena-test", help="offline model and live table check, no training"
    )
    test.add_argument("--arena-gpus", type=int, default=0)
    test.add_argument("--with-mortal", action="store_true")
    results = commands.add_parser(
        "arena-results", help="Show saved arena ranks and play statistics"
    )
    results.add_argument("--out", type=Path, required=True)
    view = results.add_mutually_exclusive_group()
    view.add_argument("--brief", action="store_true", help="Only show rank comparisons")
    view.add_argument(
        "--summary", action="store_true", help="One row per checkpoint and opponent"
    )
    view.add_argument(
        "--predictor",
        action="store_true",
        help="Compare WU self-play with each arena opponent using saved predictions (default: most recent completed matchup per opponent)",
    )
    view.add_argument(
        "--timing",
        action="store_true",
        help="Interim arena progress and CPU time by opponent",
    )
    view.add_argument(
        "--detail",
        action="store_true",
        help="Show both lineups, settlement and decision statistics",
    )
    results.add_argument("--step", type=int, help="One committed checkpoint")
    results.add_argument(
        "--opponent", help="One opponent, for example mahjax or previous"
    )
    results.add_argument(
        "--last",
        type=int,
        help="Last N matching checkpoints (per opponent for --predictor)",
    )
    monitor = commands.add_parser(
        "arena-watch", help="evaluate missed interim checkpoints"
    )
    monitor.add_argument("--out", type=Path, required=True)
    monitor.add_argument("--workers", type=int, default=2)
    monitor.add_argument("--arena-tables", type=int, default=32)
    monitor.add_argument("--arena-gpus", type=int, choices=[0, 1], default=0)
    monitor.add_argument("--follow", action="store_true")
    monitor.add_argument(
        "--retry",
        nargs=2,
        metavar=("STEP", "OPPONENT"),
        help="resume one scheduled matchup while training continues",
    )
    analysis = commands.add_parser(
        "analysis", help="pack training and evaluation logs without weights"
    )
    analysis.add_argument("--out", type=Path, required=True)
    chain.add_argument(
        "--pairs",
        type=int,
        help="final pairs per opponent (long FTT 10000, otherwise 128)",
    )
    chain.add_argument(
        "--wait-only", action="store_true", help="never start or resume training"
    )
    profile = commands.add_parser(
        "profile", help="compare WU timing by phase and drill on a live or packed run"
    )
    profile.add_argument("--out", type=Path, default=DEFAULT)
    profile.add_argument(
        "--last", type=int, default=0, help="last N committed updates (default all)"
    )
    output = profile.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true")
    output.add_argument(
        "--brief",
        action="store_true",
        help="copyable speed, predictor and arena summary",
    )
    plan = commands.add_parser("plan")
    options.options(plan)
    plan.add_argument("--until-matches", type=int)
    for parser in (chain, plan, setup, test):
        parser.add_argument(
            "--arena-suite",
            choices=arena.SUITES,
            default=None if parser is chain else "standard",
            help="standard includes WH, WT, MahJax and Epsilon. all adds Miai. core uses MahJax and Epsilon.",
        )
    plan.set_defaults(device="cuda")
    probe = commands.add_parser(
        "e2e",
        help="two disposable updates with production collectors, PPO, metrics and recovery",
    )
    options.options(probe)
    probe.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    probe.add_argument(
        "--out",
        type=Path,
        default=Path("runs"),
        help="parent for a private temporary folder",
    )
    probe.set_defaults(profile="large", skip_checks=True, features=None, until=None)
    for action in ("train", "status", "pack"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--out", type=Path, default=DEFAULT)
        if action in ("status", "train"):
            cmd.add_argument(
                "--verbose",
                action="store_true",
                help="show full WU stage timings and checkpoint diagnostics",
            )
        if action == "status":
            cmd.add_argument(
                "--through",
                type=int,
                metavar="STEP",
                help="end the PRISM, self-play or response window at this saved update",
            )
            cmd.add_argument(
                "--effect",
                nargs="?",
                const="slots",
                metavar="SLOT",
                help="with --prism, summarize by slot, use compare for per-step gains vs the base slot and prediction controls, or inspect one slot (공수, 리치, 순위, ... or kinds)",
            )
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument(
                "--prism-history",
                action="store_true",
                help="show PRISM settings and realized shares by committed normal update and cumulative match range",
            )
            mode.add_argument(
                "--prism",
                type=int,
                nargs="?",
                const=10,
                metavar="N",
                help="compare PRISM costs and outcomes for up to N recent normal updates with the same settings",
            )
            mode.add_argument(
                "--watch",
                type=int,
                metavar="SECONDS",
                help="refresh the read-only display, Ctrl+C exits only this monitor",
            )
            mode.add_argument(
                "--practice-riichi",
                action="store_true",
                help="compare riichi opportunities, later deal-ins and wait drill contrasts with normal self-play",
            )
            mode.add_argument(
                "--selfplay",
                type=int,
                nargs="?",
                const=5,
                metavar="N",
                help="watch-friendly behavior and riichi summary for the last N saved normal updates",
            )
            mode.add_argument(
                "--responses",
                type=int,
                nargs="?",
                const=10,
                metavar="N",
                help="compare later ron and deal-in forecasts with observed results by action over N measured normal updates",
            )
            mode.add_argument(
                "--predictor",
                action="store_true",
                help="show only the latest saved normal predictor metrics and previous AUC",
            )
            mode.add_argument(
                "--sample",
                type=int,
                metavar="SECONDS",
                help="sample active collectors and node utilization without touching training",
            )
        if action == "train":
            options.options(cmd)
            cmd.add_argument(
                "--rank-prism",
                action=argparse.BooleanOptionalAction,
                default=None,
                help="review South 3/4 and West 1-4 placement and stratify the existing riichi slot (FTT default, persists on resume)",
            )
            cmd.add_argument(
                "--prism-preset",
                choices=("classic", "q2"),
                help="reset VRPO sampling defaults (classic: 2 base + 1 Q, q2: 1 base + 2 Q). Omit to resume the saved rates",
            )
            cmd.add_argument(
                "--prism-keep",
                help="replace normal PRISM keep rates, e.g. defense_sacrifice=0.5,hand_change=0.5,wait_switch=1 or default",
            )
            cmd.add_argument(
                "--prism-response-weight",
                type=prism.response_weight,
                help="normal placement training only, PRISM personal supervision multiplier (0 disables, default 0.1)",
            )
            cmd.add_argument(
                "--pao-prism-rate",
                type=prism.pao_rate,
                help="probability of using the existing rare slot for a public liability contrast in eligible matches (0..1, default 1)",
            )
            cmd.add_argument(
                "--prediction-prism-rate",
                type=float,
                help="fraction of normal defense matches eligible for one predictor review (0..1, q2: 0.25, classic: 0.5)",
            )
            cmd.add_argument(
                "--recover-unlogged",
                action="store_true",
                help="validate the first WU checkpoint left by a failed metric write and resume from it",
            )
            cmd.add_argument(
                "--skip-checks",
                action="store_true",
                help="skip matrix, input, model and E2E probes, retaining device and run configuration checks",
            )
            cmd.add_argument(
                "--skip-e2e",
                action="store_true",
                help="skip only the disposable two-update run, keeping input and model checks",
            )
            cmd.add_argument(
                "--features",
                choices=("cpu", "cuda"),
                help="WT feature backend, independent of CUDA model training",
            )
            cmd.add_argument(
                "--interval", type=int, default=30, help="seconds between status checks"
            )
            cmd.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
            stop = cmd.add_mutually_exclusive_group()
            stop.add_argument(
                "--until",
                type=int,
                help="stop at a committed update (0 checks initialization)",
            )
            stop.add_argument(
                "--until-rounds",
                type=int,
                help="pause after the first complete update reaching this many hands, including drills and excluding branches",
            )
            stop.add_argument(
                "--until-matches",
                type=int,
                help="pause at the first normal batch reaching this cumulative hanchan count, keeping the full schedule",
            )
    for action in ("publish", "verify"):
        commands.add_parser(action).add_argument("folder", type=Path)
    receive = commands.add_parser("receive")
    receive.add_argument("source", help="user@server:/path/to/review-folder")
    receive.add_argument("-P", "--port", type=int)
    commands.add_parser("pull").add_argument("id")
    commands.add_parser("list")
    if sys.argv[1:2] == ["train-arena"]:
        from experiments.mahjong_wu_pipeline import run

        args, train_flags = p.parse_known_args()
        return run(args, train_flags)
    args = p.parse_args()
    if args.action == "fork-interaction":
        from experiments.mahjong_wu_fork import fork

        return fork(
            args.source,
            args.out,
            actor_placement=args.actor_placement,
            public_latent=args.public_latent,
            hybrid=args.hybrid,
            placement_source=args.placement,
            control_out=args.control_out,
            control_for=args.control_for,
            repeat_step=args.repeat_step,
        )
    if args.action == "locks":
        show_locks(args.out)
    elif args.action == "profile":
        from experiments.mahjong_wu_profile import show

        show(args.out, args.last, args.json, brief=args.brief)
    elif args.action == "compare":
        arena.compare(args)
    elif args.action == "arena-test":
        arena.smoke(args.arena_gpus, args.with_mortal, args.arena_suite)
    elif args.action == "analysis":
        from experiments.mahjong_wu_evaluation import archive

        print(archive(args.out))
    elif args.action == "arena-results":
        from experiments.mahjong_wu_evaluation import show_results

        show_results(
            args.out,
            brief=args.brief,
            summary=args.summary,
            timing=args.timing,
            predictor=args.predictor,
            detail=args.detail,
            only_step=args.step,
            opponent=args.opponent,
            last=args.last,
        )
    elif args.action == "arena-watch":
        from experiments.mahjong_wu_evaluation import watch

        if args.workers < 1 or args.arena_tables < 1:
            p.error("positive worker and table counts are required")
        if args.retry:
            from experiments.mahjong_wu_evaluation import retry

            if args.follow:
                p.error("--retry cannot be combined with --follow")
            try:
                return retry(
                    args.out,
                    int(args.retry[0]),
                    args.retry[1],
                    workers=args.workers,
                    tables=args.arena_tables,
                    devices=args.arena_gpus,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                raise SystemExit(str(exc)) from None
        if watch(
            args.out,
            workers=args.workers,
            tables=args.arena_tables,
            devices=args.arena_gpus,
            follow=args.follow,
        ):
            raise SystemExit("일부 비교 실패. arena.jsonl을 확인한 뒤 다시 실행하세요.")
    elif args.action == "prepare-arena":
        arena.prepare(args.check_only, args.with_mortal, args.arena_suite)
    elif args.action == "plan":
        config = options.settings(args, args.gpus or 2)
        print(config)
        print("모델 폭  " + model_widths(config))
        if config["profile"] == "large":
            print(
                "GRP  점수차·남은 친  새 일반 반장 전체 검증 후 지속 학습  AdamW 상태 유지  채택 2SE·점수 단조성  3연속 악화 시 복귀"
            )
        print(
            f"순위 보상  1~4위 {scale.rank_points(scale.WU_UTILITY)}천점  순점수 가중치 0"
        )
        if config["profile"] == "large":
            if config["wu_lr"] == "ftt":
                scale.describe_ftt(
                    config["wu_matches"],
                    config["wu_lr_horizon"],
                    config["wu_predictor_lr_factor"],
                )
            scale.describe(
                scale.schedule_tables(config),
                config["drill_multiplier"],
                args.arena_suite,
                until_matches=args.until_matches,
                **scale.plan_options(config),
            )
            print(
                f"수집기당 연습 동시 상한 {config['practice_tables_per_gpu'] or '전체'}  PRISM 연습 {config['practice_prism_batch']} · 일반 {config['prism_batch']}"
            )
        else:
            print("388회 갱신  연습 9,120국  일반 1,024반장")
    elif args.action == "e2e":
        from tempfile import TemporaryDirectory

        args.out.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(prefix=".wu-check-", dir=args.out) as scratch:
            args.out = Path(scratch)
            e2e(args, preflight(args))
    elif args.action == "train":
        if args.until_rounds is not None and (
            args.until_rounds < 1 or args.profile == "small"
        ):
            p.error("--until-rounds requires a positive hand count and --profile large")
        if args.interval < 1 or (args.until is not None and args.until < 0):
            p.error("positive interval and nonnegative --until required")

        def stop(signum, frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGHUP, stop)
        train(args)
    elif args.action == "status":
        window = (
            args.prism is not None
            or args.prism_history
            or args.selfplay is not None
            or args.responses is not None
            or args.practice_riichi
        )
        if args.through is not None and not window:
            p.error(
                "--through requires --prism, --prism-history, --selfplay, --responses or --practice-riichi"
            )
        if args.effect is not None and args.prism is None:
            p.error("--effect requires --prism")
        if window:
            if args.selfplay is not None and args.selfplay < 1:
                p.error("positive self-play window required")
            if args.responses is not None and args.responses < 1:
                p.error("positive response window required")
            if args.prism is not None and args.prism < 1:
                p.error("positive PRISM window required")
            pointer = review.latest(args.out)
            step = review.read(pointer)["step"] if pointer else 0
            if args.through is not None:
                if not 1 <= args.through <= step:
                    p.error("--through requires a saved update")
                step = args.through
            if args.selfplay is not None:
                return display.show_selfplay(
                    review.recent_normal(args.out, step, args.selfplay)
                )
            rows = review.committed(args.out / "metrics.jsonl", step)
            if args.prism_history:
                return prism.history(rows)
            if args.practice_riichi:
                return display.show_practice_riichi(rows)
            if args.responses is not None:
                return display.show_responses(rows, args.responses)
            return prism.show(rows, args.prism, effect=args.effect)
        if args.predictor:
            pointer = review.latest(args.out)
            step = review.read(pointer)["step"] if pointer else 0
            return display.show_predictor(
                review.committed(args.out / "metrics.jsonl", step)
            )
        if args.sample is not None:
            if args.sample < 1:
                p.error("positive sampling interval required")
            from experiments.mahjong_wu_sample import sample

            sample(args.out, args.sample)
        if args.watch is not None:
            if args.watch < 1:
                p.error("positive watch interval required")
            saved_cache = {}
            try:
                while True:
                    if sys.stdout.isatty() and os.getenv("TERM") != "dumb":
                        print("\033[2J\033[H", end="")
                    status(args.out, verbose=args.verbose, saved_cache=saved_cache)
                    time.sleep(args.watch)
            except KeyboardInterrupt:
                return
        status(args.out, verbose=args.verbose)
    elif args.action == "pack":
        package(args.out)
    elif args.action == "verify":
        review.show(args.folder)
    elif args.action == "receive":
        review.receive(args.source, args.port, Path("runs/incoming"))
    elif args.action == "publish":
        review.show(args.folder)
        review.publish(args.folder, review.git("remote", "get-url", "--push", "origin"))
    elif args.action == "pull":
        review.pull(
            args.id, review.git("remote", "get-url", "origin"), Path("runs/reviews")
        )
    else:
        print(
            review.git("ls-remote", "--heads", "origin", f"refs/heads/{review.PREFIX}*")
        )


if __name__ == "__main__":
    main()
