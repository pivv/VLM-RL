#!/usr/bin/env bash
# Server training and cross-PC result handoff. Run from anywhere in this checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" == duel ]]; then
    shift
    if [[ ( "${1:-}" == web || "${2:-}" == web ) && " $* " != *" --verify-only "* && " $* " != *" --help "* ]]; then
        bash scripts/mahjong_wu.sh prepare-web --player
    fi
    set -- compare --stage latest --pairs 32 "$@"
fi
if [[ "${1:-}" == prepare-web ]]; then
    install_web_weight() (
        local rel="$1" hash="$2" src="$3" tag="$4"
        local dest="${MAHJONG_MODEL_DIR:-model}/$rel" part
        [[ "$hash" =~ ^[a-f0-9]{64}$ ]] || { echo "Missing SHA-256 for $rel" >&2; exit 1; }
        verify_web_weight() {
            [[ -f "$1" ]] && [[ "$(sha256sum < "$1")" == "$hash  -" ]]
        }
        if ! verify_web_weight "$dest"; then
            if [[ -e "$dest" || -L "$dest" ]]; then
                echo "기존 파일의 SHA-256 불일치  $dest  기존 파일을 보존했습니다." >&2
                exit 1
            fi
            mkdir -p "$(dirname "$dest")"
            part=$(mktemp "$dest.XXXXXXXX")
            trap 'rm -f -- "$part"' EXIT
            if [[ -n "$src" ]]; then
                cp -- "$src" "$part"
            elif [[ "${WU_ARENA_OFFLINE:-0}" != 1 && -n "$tag" ]]; then
                curl -fL --retry 2 --connect-timeout 15 -o "$part" "https://github.com/pivv/VLM-RL/releases/download/$tag/${rel##*/}"
            else
                echo "웹 AI 가중치를 복사한 경로를 지정하세요  $rel" >&2
                exit 1
            fi
            verify_web_weight "$part" || { echo "웹 AI SHA-256 불일치  $rel" >&2; exit 1; }
            mv -nT -- "$part" "$dest"
            verify_web_weight "$dest" || exit 1
        fi
        echo "웹 AI  SHA-256 검증 완료  $dest"
    )
    if [[ "${2:-}" == --player ]]; then
        (( $# <= 3 )) || exit 2
        for manifest in thrown0 player; do
            tag=mahjong-web-thrown0-v2
            if [[ "$manifest" == player ]]; then tag=mahjong-web-player-v1; fi
            while read -r hash rel; do
                install_web_weight "$rel" "$hash" "${3:+$3/$rel}" "$tag"
            done < "docs/mahjong-web-$manifest.sha256"
        done
    else
        if (( $# > 2 )); then echo 'Usage: bash scripts/mahjong_wu.sh prepare-web [FILE | --player [DIR]]' >&2; exit 2; fi
        read -r hash rel < docs/mahjong-web-thrown0.sha256
        install_web_weight "$rel" "$hash" "${2:-}" mahjong-web-thrown0-v2
    fi
    exit 0
fi

export WU_CUBIN_CACHE="${WU_CUBIN_CACHE:-$PWD/.cache/wu-cubin-$UID}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
# One node, eight H100s by default. The stop count never rescales learning rates.
if [[ "${1:-}" == ftt ]]; then
    shift
    target=""
    if [[ "${1:-}" == plan || "${1:-}" =~ ^[1-9][0-9]*$ ]]; then
        target="$1"
        shift
    elif [[ $# -gt 0 && "$1" != --* ]]; then
        echo "Usage: bash scripts/mahjong_wu.sh ftt [plan|CUMULATIVE_MATCHES] [OPTIONS]" >&2
        exit 2
    fi
    preset=(--elastic-gpus --tables-per-gpu 1024 --critic-mode vrpo --ftt-model
        --wu-lr ftt --wu-curriculum spiral --wu-matches 18000000
        --practice-pack 4 --practice-tables-per-gpu 1024 --prism-batch 2048
        --practice-prism-batch 4096 --arena-suite standard)
    if [[ ! " $* " =~ [[:space:]]--gpus[=[:space:]] ]]; then
        preset+=(--gpus 8)
    fi
    if [[ "$target" == plan ]]; then
        exec bash scripts/mahjong_wu.sh plan "${preset[@]}" "$@"
    elif [[ -n "$target" ]]; then
        preset+=(--until-matches "$target")
    fi
    export WU_FAST="${WU_FAST:-1}" WU_COMPILE="${WU_COMPILE:-0}"
    export WU_COLLECT_FAST="${WU_COLLECT_FAST:-1}" WU_COLLECT_GRAPH="${WU_COLLECT_GRAPH:-0}"
    exec bash scripts/mahjong_wu.sh train-arena --out runs/wu-ftt-192-placement \
        "${preset[@]}" --interval 10 "$@"
fi
# Apply the preset only to actual training and the PPO benchmark. Keep
# reference comparisons and arena inference in their original precision.
if [[ ( "${1:-}" == train || "${1:-}" == e2e ) && "${WU_FAST:-0}" == 1 ]]; then
    export WU_DDP="${WU_DDP:-1}" WU_ROLLING_PREVIEW="${WU_ROLLING_PREVIEW:-1}"
elif [[ "${1:-}" == compat || "${1:-}" == compare ]]; then
    export WU_FAST=0 WU_BF16=0 WU_BUCKETS=0
fi
if [[ "${1:-}" == launch ]]; then
    shift
    gpus="${1:-}"
    if [[ ! "$gpus" =~ ^[1-9][0-9]*$ ]]; then
        echo "Usage: bash scripts/mahjong_wu.sh launch GPUS [--arena] --out DIR [TRAIN OPTIONS]" >&2
        exit 2
    fi
    shift
    mode=train
    if [[ "${1:-}" == --arena ]]; then
        mode=train-arena
        shift
    fi
    skip_checks=0
    for arg in "$@"; do
        if [[ "$arg" == --skip-checks ]]; then
            skip_checks=1
        fi
        if [[ "$arg" == --gpus || "$arg" == --gpus=* ]]; then
            echo "Set the GPU count once, immediately after launch." >&2
            exit 2
        fi
    done
    export WU_PRISM_ACTIONS="${WU_PRISM_ACTIONS:-seven}"
    if [[ "$skip_checks" == 1 ]]; then
        echo "WU 호환성 검사 1~3 생략"
        exec bash scripts/mahjong_wu.sh "$mode" --gpus "$gpus" "$@"
    fi
    echo "[1/4] CUDA 입력 및 대국 전이 검사"
    bash scripts/mahjong_wu.sh compat --tables 8 --steps 320
    echo "[2/4] GPU ${gpus}개 수집 및 라벨·정산·커리큘럼 전송 검사"
    bash scripts/mahjong_wu.sh compat --pipeline "$gpus"
    echo "[3/4] PRISM 순차 및 병행 수집 대조"
    bash scripts/mahjong_wu.sh compat --tables 2 --compare-prism
    echo "[4/4] WU 학습 시작 또는 재개"
    exec bash scripts/mahjong_wu.sh "$mode" --gpus "$gpus" "$@"
fi
py="${PYTHON_BIN:-python3}"
if [[ "${1:-}" == paper-study ]]; then
    shift
    if [[ -z "${PYTHON_BIN:-}" && -x .venv-cuda/bin/python ]]; then
        py=.venv-cuda/bin/python
    fi
    export PYTHON_BIN="$py"
    exec "$py" -u -m experiments.mahjong_wu_study "$@"
fi
if [[ "${1:-}" == paper ]]; then
    shift
    exec "$py" -u -m experiments.mahjong_wu_paper "$@"
fi
if [[ "${1:-}" == trio ]]; then
    shift
    if [[ -z "${PYTHON_BIN:-}" && -x .venv-cuda/bin/python && " $* " != *" --status "* ]]; then
        py=.venv-cuda/bin/python
    fi
    exec "$py" -u -m experiments.mahjong_wu_trio "$@"
fi
if [[ ( "${1:-}" == fork-interaction || "${1:-}" == draw-bench || "${1:-}" == tenhou ) && -z "${PYTHON_BIN:-}" ]]; then
    for candidate in .venv-cuda/bin/python .venv/bin/python python3; do
        if "$candidate" -c 'import torch, numpy' 2>/dev/null; then
            py="$candidate"
            break
        fi
    done
fi
if [[ "${1:-}" == draw-bench ]]; then
    shift
    exec "$py" -u -m experiments.mahjong_wu_draw_bench "$@"
fi
if [[ "${1:-}" == tenhou ]]; then
    shift
    exec "$py" -m experiments.mahjong_wu_tenhou "$@"
fi
if [[ "${1:-}" == monitor || "${1:-}" == watch ]]; then
    mode=$1
    shift
    if [[ "$mode" == watch ]]; then
        case " $* " in
            *" --watch "*|*" --watch="*|*" --interval "*|*" --interval="*) ;;
            *) set -- "$@" --watch ;;
        esac
    fi
    exec "$py" -u -m experiments.mahjong_wu_monitor "$@"
fi
if [[ "${1:-}" == arena-audit && "${2:-}" != record && "${2:-}" != summary ]]; then
    shift
    exec "$py" -u -m experiments.mahjong_wu_monitor arena "$@"
fi
if [[ "${1:-}" == pair-audit ]]; then
    if [[ -z "${PYTHON_BIN:-}" && -x .venv-cuda/bin/python ]]; then
        case " $* " in
            *" --device cuda "*|*" --device=cuda "*) export PYTHON_BIN=.venv-cuda/bin/python ;;
        esac
    fi
    exec bash scripts/mahjong_arena.sh "$@"
fi
if [[ "${1:-}" == compare-speed ]]; then
    shift
    exec "$py" -u -m experiments.mahjong_wu_benchmark "$@"
fi
if [[ "${1:-}" == explain || "${1:-}" == arena-defense || "${1:-}" == arena-audit || "${1:-}" == rank-audit || "${1:-}" == arena-backfill || "${1:-}" == web-audit ]]; then
    mode=explain
    if [[ "$1" == arena-defense ]]; then mode=defense; fi
    if [[ "$1" == arena-backfill ]]; then mode=backfill; fi
    if [[ "$1" == web-audit ]]; then mode=web_audit; fi
    if [[ "$1" == arena-audit ]]; then mode=audit; fi
    if [[ "$1" == rank-audit ]]; then mode=rank_audit; fi
    shift
    if [[ "$mode" == audit && ${1:-} == record ]]; then
        echo "패보 분석  Python 환경 확인  PID $$" >&2
    fi
    if [[ -z "${PYTHON_BIN:-}" ]]; then
        cuda=0
        if [[ "$mode" == backfill && " $* " != *" --grp-eval "* && " $* " != *" --light "* && " $* " != *" --device cpu "* && " $* " != *" --device=cpu "* ]]; then
            cuda=1
        fi
        case " $* " in
            *" --device cuda "*|*" --device=cuda "*|*" --gpus "*|*" --gpus="*|*" --web-device cuda "*|*" --web-device=cuda "*) cuda=1 ;;
        esac
        if [[ "$cuda" == 1 && -x .venv-cuda/bin/python ]]; then
            py=.venv-cuda/bin/python
        else
            for candidate in .venv/bin/python .venv-cuda/bin/python python3; do
                if "$candidate" -c 'import torch, numpy' 2>/dev/null; then
                    py="$candidate"
                    break
                fi
            done
        fi
    fi
    if [[ "$mode" == audit && ${1:-} == record ]]; then
        echo "패보 분석  $py  모듈 로드" >&2
    fi
    exec "$py" -u -m "experiments.mahjong_wu_$mode" "$@"
fi
if [[ "${1:-}" == precompile ]]; then
    shift
    export CUDA_VISIBLE_DEVICES=""
    # Run the compiler as a standalone script. Importing MahjongEnv would pull
    # in numpy and torch. A shared venv may point to another node's interpreter.
    compiler=vlm_rl/envs/mahjong/wu_cubin.py
    py=""
    for candidate in "${PYTHON_BIN:-.venv-cuda/bin/python}" python3 python; do
        if "$candidate" -c 'import sys; assert sys.version_info >= (3, 10)' 2>/dev/null; then
            py="$candidate"
            break
        fi
    done
    if [[ -z "$py" ]]; then
        echo "WU precompile requires Python 3.10+. Set PYTHON_BIN to a working Python." >&2
        exit 1
    fi
    if [[ " $* " == *" --help "* || " $* " == *" -h "* ]]; then
        exec "$py" -u "$compiler" "$@"
    fi
    check_nvrtc='from cuda.bindings import nvrtc; from importlib.metadata import version; assert version("nvidia-cuda-cccl")=="13.0.85" and version("nvidia-cuda-nvrtc").startswith("13.") and int(nvrtc.nvrtcVersion()[0])==0'
    if ! "$py" -c "$check_nvrtc" 2>/dev/null; then
        tag=$("$py" -c 'import sys,platform; print(sys.implementation.cache_tag+"-"+platform.machine())')
        "$py" -c 'import runpy,sys; runpy.run_path(sys.argv[1])["cache_dir"]()' "$compiler"
        libs="$WU_CUBIN_CACHE/packages-$tag"
        export PYTHONPATH="$libs${PYTHONPATH:+:$PYTHONPATH}"
        export LD_LIBRARY_PATH="$libs/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        if ! "$py" -c "$check_nvrtc" 2>/dev/null; then
            if [[ " $* " == *" --check-only "* || "${WU_CUBIN_REQUIRED:-0}" == 1 ]]; then
                # A verified CPU-built binary can be checked without NVRTC.
                exec "$py" -u "$compiler" "$@"
            fi
            echo "WU CPU 컴파일 패키지 설치  $py  $libs"
            (umask 077; "$py" -m pip install --target "$libs" --upgrade \
                'cuda-bindings>=13,<14' 'nvidia-cuda-cccl==13.0.85' 'nvidia-cuda-nvrtc==13.0.88')
            "$py" -c "$check_nvrtc"
        fi
    fi
    exec "$py" -u "$compiler" "$@"
fi
if [[ ${1:-} == arena-test ]]; then export WU_ARENA_OFFLINE=1; fi
if [[ ( ${1:-} == compare || ${1:-} == arena-test ) && " $* " =~ [[:space:]]--arena-gpus[=[:space:]][1-9] && " $* " != *" --verify-only "* ]]; then
    if [[ -z "${PYTHON_BIN:-}" && -x .venv-cuda/bin/python ]]; then py=.venv-cuda/bin/python; fi
elif [[ ( "${1:-}" == compare || "${1:-}" == arena-test || "${1:-}" == prepare-arena ) && -z "${PYTHON_BIN:-}" && " $* " != *" --help "* && " $* " != *" -h "* ]]; then
    export CUDA_VISIBLE_DEVICES=""
    for candidate in .venv/bin/python .venv-cuda/bin/python .venv-wu-eval/bin/python python3; do
        if "$candidate" -c 'import torch, numpy' 2>/dev/null; then
            py="$candidate"
            break
        fi
    done
    if ! "$py" -c 'import torch, numpy' 2>/dev/null; then
        if [[ " $* " == *" --check-only "* || "${WU_ARENA_OFFLINE:-0}" == 1 || ( "$1" == compare && -f runs/refs/players/.wu-ready ) ]]; then
            echo "No Python with torch and numpy. Set PYTHON_BIN to the shared environment." >&2
            exit 1
        fi
        python3 -m venv .venv-wu-eval
        py=.venv-wu-eval/bin/python
        "$py" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
        "$py" -m pip install -e .
    fi
fi
if [[ "${1:-}" == e2e && " $* " =~ [[:space:]]--device[=[:space:]]cpu ]]; then
    if [[ -z "${PYTHON_BIN:-}" && -x .venv/bin/python ]]; then py=.venv/bin/python; fi
elif [[ "${1:-}" == e2e || "${1:-}" == train || "${1:-}" == ppo-speed || "${1:-}" == pack || "${1:-}" == compat ]]; then
    if [[ -z "${PYTHON_BIN:-}" && " $* " != *" --help "* && " $* " != *" -h "* ]]; then
        py=.venv-cuda/bin/python
        if [[ "$1" == compat ]]; then echo "[WU +${SECONDS}s] Python 환경 확인  $py"; fi
        if [[ -d .venv-cuda ]] && ! "$py" -c 'import sys; assert sys.version_info >= (3,11)' 2>/dev/null; then
            # Never modify another node's virtual environment via a dangling link.
            if python3 -c 'import torch,numpy,cuda.bindings.nvrtc; from importlib.metadata import version; assert torch.version.cuda.startswith("13.") and version("nvidia-cuda-cccl")=="13.0.85" and version("nvidia-cuda-nvrtc").startswith("13.")' 2>/dev/null; then
                py=python3
            else
                echo "This node cannot use .venv-cuda. Set PYTHON_BIN to its working CUDA 13 training Python." >&2
                exit 1
            fi
        fi
        if [[ "$py" != python3 && ! -x "$py" ]]; then
            python3 -c 'import sys; assert sys.version_info >= (3,11), "Python 3.11+ required"'
            python3 -m venv .venv-cuda
        fi
        if [[ "$1" == compat ]]; then echo "[WU +${SECONDS}s] PyTorch 로드 및 CUDA 버전 확인  $py"; fi
        if ! "$py" -c 'import torch; assert torch.version.cuda and torch.version.cuda.startswith("13.")' 2>/dev/null; then
            echo "[WU +${SECONDS}s] CUDA 13용 PyTorch 설치 중"
            "$py" -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu130
        fi
        if [[ "$1" == compat ]]; then echo "[WU +${SECONDS}s] CUDA 바인딩 및 NVRTC 패키지 확인"; fi
        if ! "$py" -c 'import numpy, cuda.bindings.nvrtc; from importlib.metadata import version; assert version("nvidia-cuda-cccl")=="13.0.85" and version("nvidia-cuda-nvrtc").startswith("13.")' 2>/dev/null; then
            echo "[WU +${SECONDS}s] CUDA 패키지 설치 중"
            "$py" -m pip install -e '.[wt-cuda]'
        fi
    fi
fi
if [[ "${1:-}" == ppo-speed ]]; then
    shift
    exec "$py" -u -m experiments.mahjong_wu_speed "$@"
fi
if [[ "${1:-}" == compat ]]; then
    shift
    echo "[WU +${SECONDS}s] 호환성 검사 모듈 로드  $py  $*"
    exec "$py" -u -m experiments.mahjong_wu_compat "$@"
fi
exec "$py" -u -m experiments.mahjong_wu "$@"
