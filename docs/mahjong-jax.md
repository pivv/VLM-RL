# GPU 병렬 마작과 로컬 환경 대조

[모델 비교](mahjong-methods.md) · [규칙 대조 결과](mahjong-jax-check.json) · [J 실험](mahjong-training.md)

## 공유하는 부분

[MahJax](https://github.com/nissymori/mahjax)의 `red_4p` 0.4.1에서 배패, 관측, 합법 행동, 규칙 전이와 정산을 쓴다. [관측 어댑터](../vlm_rl/parallel/mahjong.py)가 대명깡·가깡 직후 도라 공개 시점을 조정한다. [모델](../vlm_rl/parallel/model.py)과 [PPO](../vlm_rl/parallel/ppo.py)는 이 저장소 구현이다. 외부 체크포인트를 읽지 않는다. 기존 웹과 PyTorch J는 로컬 엔진을 계속 쓴다.

| 처리 | 구현 |
|---|---|
| 병렬화 | [테이블 배치](../vlm_rl/parallel/tables.py)에서 탁별 PRNG를 분리하고 `vmap`으로 전이한다. `lax.scan`으로 시간축을 처리한다. 정산을 수집하고 종료 탁만 새로 시작한다. |
| 관측 | 현재 차례에서 보이는 정보만 모델로 보낸다. 전역 1개, 상대 위치 기준 4좌석, 패종 34개가 입력이다. 행동 87개에 종류와 대상 패를 연결하고 불법 행동을 마스킹한다. |
| 학습 | 네 자리 모두 현재 정책을 쓴다. 좌석별로 자기 차례 사이의 보상도 합친다. 강제 선택에는 손실을 주지 않는다. 국 도중에 수집이 끊겨 다음 관측이 없는 좌석의 마지막 선택은 제외하고 그 가치로 직전 선택을 계산한다. 종료와 시간 제한을 구분한다. |
| 보상 | 반장에서는 매 국 점수 변화와 최종 순위별 +35,000 / +5,000 / −15,000 / −25,000점을 반영한다. 단국에서는 순위 보너스를 끈다. 50,000점이 보상 1이다. |
| 손실 | 고정된 이전 로그 확률로 PPO를 계산한다. 클립 0.2, 정책 λ 0.8, 가치 λ 0.95, γ 1, 193칸 HL-Gauss, Adam을 쓴다. |
| 저장 | [학습 진입점](../experiments/mahjong_jax.py)이 모델, 옵티마이저, 진행 중인 모든 탁과 난수 상태를 함께 저장한다. 같은 설정과 버전으로 재개한다. |

JAX는 단일 장치용이다. PyTorch J의 상대 예측, 내 행동별 전망, v3 배패, 과거 상대, 분기 선호 학습, 평가기와 가중치 형식은 아직 병합하지 않았다. 두 구현의 속도 차이에 모델과 배패 차이도 포함되므로 동일 모델의 가속 배수로 해석하면 안 된다.

## 타패 후보별 병렬 계산

[유효패 계산](../vlm_rl/parallel/ukeire.py)은 자기 손패와 공개된 패의 집계만 사용한다. 최대 14개 타패와 다음 34종을 고정 크기로 처리한다. 무늬별 완성 비용을 재사용해 일반형·치또이·국사의 최저 샨텐을 낮추는 패를 찾는다. `--tile-context`를 켜면 무늬 안의 잔량 5개, 유효패 종류와 장수, 같은 샨텐의 최대 장수 대비 차이 3개를 더해 패종 토큰이 91차원에서 99차원이 된다. PyTorch R의 론·쯔모 구분과 S의 역별 유효패 전체는 이 경로에 구현하지 않았다. 옵션을 끈 저장본은 기존 형식으로 재개한다.

```bash
bash scripts/mahjong_jax.sh cpu features --tables 128 --updates 15
bash scripts/mahjong_jax.sh gpu features --tables 128 --updates 15
```

`features`는 같은 초기 관측으로 토큰 생성만 측정하고 컴파일은 제외한다. CPU 두 논리 코어에 고정해 측정한 128탁 배치 중앙값은 기본 1.31ms, 추가 입력 사용 시 13.88ms였다. [손패 216개 대조](../tests/mahjong/test_jax_ukeire.py)에서 타패별 샨텐, 34종 유효패 마스크, 종류와 장수, 옆패 잔량이 로컬 계산과 일치했다. CPU 2탁·16스텝으로 PPO 한 번과 저장까지 점검했다. CUDA 처리량은 별도 측정이 필요하다.

## 실행

저장소 루트에서 실행한다. CUDA 12용 JAX를 별도 가상환경 `runs/mahjax-cuda`에 설치하는 첫 줄은 새 머신에서 한 번만 필요하다. 이 작업 공간에는 설치했다. GPU를 지정하면 GPU 초기화에 실패할 때 중단한다.

```bash
bash scripts/mahjong_jax.sh setup
bash scripts/mahjong_jax.sh gpu bench --tables 32 --steps 64 --updates 4
bash scripts/mahjong_jax.sh gpu train --tables 32 --steps 64 --updates 128 --minibatch 128 --out runs/mj-jax-gpu-01
```

`bench`는 무작위 합법 행동을 골라 환경 전이만 잰다. 첫 측정은 컴파일을 포함한다. `train`은 기본 반장 모드로 32 × 64 × 128 = 262,144회 전이한다. 반장 수는 매 단계의 `finished`를 더한다. `valid`는 실제 학습에 쓰는 선택 수, `payments`는 정산 등으로 보상이 발생한 전이 수다. `illegal`이 0보다 크거나 손실이 유한하지 않으면 중단한다. 각 단계는 `step-*.json`에 남는다. 중단 후 `train`을 `resume`으로 바꿔 실행한다. `--updates`는 전체 일정이다. 연속된 새 실험에는 새 출력 경로를 쓴다.

### 실행 확인

GPU가 노출되지 않은 개발 환경에서 같은 코드를 **CPU**로 실행했다. 4탁, 32전이씩, 미니배치 32개, 에폭 2회다. 별도 테스트에서 저장 후 다음 업데이트와 탁 상태 복원도 검증했다. 이 횟수로 정책 실력이나 GPU 처리량을 판정할 수 없다.

| 모드 | 업데이트 | 총 전이 | 학습 선택 | 종료 | 불법 / 시간 제한 |
|---|---:|---:|---:|---:|---:|
| 단국 | 16 | 2,048 | 1,798 | 20국 | 0 / 0 |
| 반장 | 36 | 4,608 | 4,033 | 4반장 | 0 / 0 |

## 환경 일치 검사

[기록기](../experiments/mahjong_jax_trace.py)가 패산과 결정을 저장한다. 폐쇄적으로 진행하는 탁과 울기를 자주 하는 탁을 섞고 화료와 리치, 깡을 적극적으로 실행해 규칙 분기를 검사한다. 이 선택 로직은 학습에 사용하지 않는다. [로컬 재생기](../experiments/mahjong_jax_check.py)는 패산과 왕패에서 패를 받는 순서를 맞춰 우리 테이블에서 같은 결정을 실행한다. 두 난수 생성기에 같은 시드를 넣는 방식으로는 같은 패산이 보장되지 않는다.

| 시드와 범위 | 일치 | 비교한 결정 | 론 / 쯔모 / 유국 / 구종구패 | 도라 공개 시점 조정 |
|---|---:|---:|---:|---:|
| 1138 단국 | 128/128 | 9,510 | 61 / 19 / 48 / 0 | 56회 |
| 3729 반장 | 12/12, 총 148국 | 10,609 | 69 / 24 / 51 / 4 | 67회 |

- 매 결정에서 차례, 네 손패의 적패 포함 보유 수, 남은 패 수, 표시패, 합법 행동 집합을 확인한다. 비공개 손패는 대조 전용이다. 로컬의 리치와 타패 결합, 론 우선 처리, 순차 패스와 부로를 MahJax의 행동 단위로 변환한다.
- 국 종료 시 누적 점수와 누적 보상, 종료 상태를 대조한다. 반장에서는 국 번호, 본장, 공탁과 마지막 순위 정산도 확인한다. 리치 지불이 보류된 동안에는 공탁 비교를 다음 일반 타패까지 미룬다.
- 원본 MahJax는 대명깡·가깡 직후 타패를 실행할 때 추가 도라를 연다. 로컬에서는 영상개화와 추가 깡 같은 우선 선택이 끝나 타패를 결정할 때 이미 보인다. 이 시점에 관측의 표시패와 공개 장수만 맞췄다. 우선 선택이 남아 있을 때는 공개하지 않는다. 원본 동작은 학습에 `--native-dora`를 지정해 비교할 수 있다.
- 이 검사는 관측과 정산의 표본 대조다. 반장 표본은 남4국까지 도달했고 서입은 나오지 않았다. 작혼룰, 동풍전, 모든 희귀 역과 동시 화료 조합, 입력 특징 전체의 일치를 보증하지 않는다.

```bash
bash scripts/mahjong_jax.sh cpu trace --mode single --size 128 --steps 160 --seed 1138 --out runs/check-single.npz
.venv/bin/python -m experiments.mahjong_jax_check runs/check-single.npz --out runs/check-single.json
bash scripts/mahjong_jax.sh cpu trace --mode half --size 12 --steps 1600 --seed 3729 --out runs/check-half.npz
.venv/bin/python -m experiments.mahjong_jax_check runs/check-half.npz --out runs/check-half.json
.venv/bin/pytest -q tests/mahjong/test_jax_check.py
```

일치하지 않거나 제한 안에 끝나지 않은 탁은 첫 차이를 기록하고 종료 코드 1을 반환한다. [저장한 예제 8국](../tests/mahjong/test_jax_check.py)은 JAX 없이 검사할 수 있다. [배치·GAE·복원 테스트](../tests/mahjong/test_jax_parallel.py)는 JAX, Flax, Optax, MahJax를 설치한 환경에서 실행한다.

## WT의 일반 대국 연결

WT 기본 경로의 `--device cuda`는 PyTorch 연산을 GPU에 올린다. 새 `--jax-tables gpu`는 별도 프로세스에서 [MahJax](../experiments/mahjong_jax_worker.py)의 초기화·진행·정산을 JIT 컴파일하고 여러 탁에 동시에 적용한다. 탁마다 입력 시드로 난수열을 초기화하므로 다른 탁이 먼저 끝나거나 리치 선언 때문에 대기해도 난수열이 바뀌지 않는다. CUDA 12 JAX와 PyTorch의 런타임은 별도 가상환경에 둔다. GPU 요청 실패 시 CPU로 자동 전환하지 않는다.

현재는 **두 엔진을 대조하는 실험 옵션**이다. [WT 수집기](../experiments/mahjong_jax_wt.py)는 JAX에서 받은 실제 패산으로 로컬 엔진도 함께 실행한다. WT의 물리 패 번호, 순차 울기 제안, 비공개 보조 정답과 분기 복원을 유지하기 위해서다. 리치는 GPU에서 선언과 타패로 나누고 WT의 로그 확률은 한 번만 기록한다. 선택된 행동의 합법성, 현재 좌석, 손패, 남은 장수, 국·본장, 표시패, 정산과 종료 상태가 맞지 않으면 PPO 갱신 전에 실패한다. 일반 대국이 끝나면 새 시드로 시작하므로 업데이트 경계에서 환경 저장은 필요 없다.

[WT 병렬 실행](mahjong-wt-fleet.md)의 `--batch-features cuda`는 거리·역·유효패·다음 쯔모 관련 구조 계산을 GPU로 옮긴다. 연습 생성, 공개 정보와 정답 구성, PRISM 환경 전개는 CPU에 남는다. PRISM은 MahJax 패산에서 아직 공개되지 않고 누구에게도 배분되지 않은 위치만 섞는다. 두 선택에 같은 패산을 주며 이미 뒤집힌 표시패와 이미 받은 영상패도 보존한다. 저수준 JAX 구현의 전 구간 장치 내 처리량은 이 모드의 예상 속도가 아니다. 기본 경로와 패산 생성기가 달라 같은 정수 시드라도 같은 대국을 뜻하지 않는다.

```bash
# 학습을 시작하지 않고 같은 WT로 환경과 모델을 함께 비교한다.
bash scripts/mahjong_arena_speed.sh --experiment WT --jax-tables match --tables 8 --steps 32 --profile
# GPU 없는 호스트에서 같은 경로를 점검한다.
PYTHON_BIN=.venv/bin/python bash scripts/mahjong_arena_speed.sh --experiment WT --jax-tables cpu --device cpu --tables 4 --steps 32
# 별도 실험 폴더를 사용한다. 기존 CPU 학습과 저장본을 공유하지 않는다.
bash scripts/mahjong_cuda.sh public_players_forecast_critic v3 train 128 --experiment WT --jax-tables gpu
```

속도 측정의 `match`는 PyTorch CPU와 JAX CPU, PyTorch CUDA와 JAX GPU를 각각 짝지어 같은 행동으로 비교한다. 환경을 고정하려면 `--jax-tables cpu` 또는 `gpu`를 지정한다. JAX 컴파일은 속도 측정 전 예열 때 끝내며, 실제 학습 로그에서 첫 일반 배치의 `jax_seconds`는 컴파일과 통신을 포함한다. `peak_vram_mib`는 PyTorch만 집계한다. 단일 수집기가 탁을 모으므로 `--workers`는 생략하거나 1로 둔다.

CPU에서 4탁 49국 4,270개 기본 전이를 대조했다. 별도로 WT로 2반장 24국을 진행해 2,138개 JAX 전이, PPO 결정 2,146개, PRISM 추가 621스텝을 얻고 예측기·Actor·Critic을 한 에포크 갱신했다. 두 엔진의 제안 단위와 PPO에서 제외하는 강제 선택 때문에 전이 수와 결정 수는 다를 수 있다. GPU 실측과 모든 희귀 상황의 동치는 아직 검증하지 않았다.
