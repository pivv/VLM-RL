# WT 실행, 장애 복구와 속도 비교

[WT](mahjong-wt.md)의 모델과 PPO 손실은 그대로 사용한다. [실행 모듈](../experiments/mahjong_fleet.py)이 장치 수, 작업 분배와 복구를 맡는다. 기존 단일 프로세스 학습에는 이 모듈이 필요 없다.

## 모델만 이동

학습 중인 디렉터리의 마지막 **완료된** 파일을 지정한다. 실험 168회 저장본은 77.73 MiB이고 설정과 전체 FP32 가중치로 만든 아래 파일은 8.57 MiB였다. 내보낼 때 실제 평가 로더로 열어 모든 텐서의 일치를 확인한다.

```bash
.venv/bin/python -m experiments.mahjong_weights \
  runs/mj-ppo-public_players_forecast_critic-v3-w128-WT/step-0168.pt runs/exports/wt-0168.pt
```

같은 코드와 의존성이 있는 곳에서 `experiments.mahjong_mixed.load(path)`로 연다. 추론에는 리플레이나 과거 리그가 필요 없다. 학습을 이어가려면 **실험 폴더 전체**를 영속 디스크에 보관한다. 이 도구는 이미 있는 파일을 덮어쓰지 않는다.

## 파라미터 수와 대국 비용

| 모델 | 파라미터 | 비교 범위 |
|---|---:|---|
| [Epsilon-Prism v760](mahjong-methods.md) | 1,939,604 | 공개된 후보 평가 모델. 폭 256, 깊이 2, GRP 제외 |
| [WT](mahjong-wt.md) | 2,208,703 | Actor 814,354, Critic 844,243, 상대 예측과 공개 인코더 521,945, 기타 28,161 |
| [MahJax PPO v0](https://huggingface.co/nissymorimori/mahjax-baselines) | 5,604,552 | 공유 ResNet 4,345,776, 정책 헤드 602,199, 가치 헤드 656,577 |
| [Miai / Mikiri v2613](https://github.com/nanomena/mikiri/blob/v2613/spec/format_v1.md) | 24,585,091 | 배포 가중치에서 Actor 19,652,376, 결과 모델 4,932,715 |

WT와 Miai는 로컬 체크포인트를 읽고 MahJax는 공식 모델을 초기화하여 셌다. Miai의 결과 모델과 WT의 PPO Critic은 역할이 다르다. 각 모델의 크기만으로 학습 속도나 대국 실력을 서열화할 수 없다.

WT 배패 8개로 모듈의 입력 크기를 기록했다. 공개 인코더 2회, 상대 예측 2회, Actor 5회, Critic 5회로 한 번의 추론에서 `MultiheadAttention`이 14번 호출됐다. 이 횟수에는 행동 전망을 읽는 호출이 들어간다. 예측기의 첫 입력은 142토큰, Actor와 Critic이 판과 손패를 함께 읽는 두 층은 각각 58토큰이었다. 이후 공개 사건이 늘면 길이도 달라진다.

실제 168회 저장본으로 CPU 2코어에서 별도로 배패 8개를 미리 인코딩한 뒤 두 모드를 교대로 실행했다. 스텝당 중앙값은 정책과 가치 5.95 ms, `actor_only=True` 4.37 ms였다. 이 배치에서 행동별 로짓은 정확히 같았다. 대국 전용 호출에서는 가치를 생략할 수 있다. PPO에서 GAE를 계산하려면 가치는 계속 필요하다.

## 단일 GPU부터 여러 서버까지

CUDA 13 PyTorch를 설치한 Linux 환경에서 실행한다. 모델과 마작 규칙 코드는 모든 호스트에서 같은 버전을 쓴다. CUDA 기능에 필요한 헤더와 바인딩은 아래처럼 설치한다. `--jax-tables gpu`와 MahJax 비교에는 [별도 JAX 환경](mahjong-jax.md)도 필요하다.

```bash
.venv-cuda/bin/python -m pip install -e '.[wt-cuda,test]'
bash scripts/mahjong_jax.sh setup
.venv-cuda/bin/python -m pytest -q tests/mahjong/test_wt_batch.py tests/mahjong/test_wt_fleet.py
```

두 GPU 서버에서 처음에는 한 업데이트만 검증한다. 학습용 GPU 수를 두 개로 지정하면 로컬에서 PPO 미니배치의 forward와 역전파를 DataParallel로 분할한다. 리플레이와 옵티마이저는 학습 노드의 첫 장치에 둔다. 작은 배치에서는 `--learner-gpus 1`이 더 빠를 수 있다.

```bash
bash scripts/mahjong_fleet.sh train --out /mnt/shared/wt01 --workers 2 --learner-gpus 2 --shards 2 --until 1 --check-features
bash scripts/mahjong_fleet.sh train --out /mnt/shared/wt01 --workers 2 --learner-gpus 2 --shards 2
```

같은 작업을 GPU 한 장으로 시작하거나 재개할 때는 `--workers 1 --learner-gpus 1`로 바꾼다. `--until`은 총 업데이트 번호다. 검증 첫 회에 추가한 `--check-features`는 모든 입력을 원본 CPU와 대조하므로 순수 속도 측정에서 뺀다. GPU와 CPU를 서로 바꾸어 재개하는 모드는 지원하지 않는다.

새 실험을 서버 두 대에서 시작한다면 서버 A에서 학습을 실행하고 서버 B에서 수집을 추가한다. 작업 디렉터리는 같은 POSIX 공유 볼륨을 가리켜야 한다. 아래 예시는 각 서버에 GPU 두 장씩을 쓴다.

```bash
# A
bash scripts/mahjong_fleet.sh train --out /mnt/shared/wt02 --workers 2 --learner-gpus 2 --shards 4
# B
bash scripts/mahjong_fleet.sh worker --out /mnt/shared/wt02 --workers 2
```

- 모든 노드는 신뢰하는 전용 공유 경로에 접근해야 한다. 노드 간 `flock`, 원자적 rename, fsync, 일관된 파일 조회가 필요하고 호스트 시각을 동기화한다. 객체 저장소에 직접 쓰는 용도가 아니다.
- `--shards`는 한 업데이트를 분할하는 수다. 첫 실행에서 1~8 사이로 정하고 복구 때 유지한다. 일반 대국은 8반장, 일반 연습은 32국을 나누므로 GPU를 늘려도 학습 표본 수는 같다. 수집 노드는 고정된 정책과 같은 리그 상대를 사용한다. 모든 분할 결과가 모여야 한 번의 PPO 업데이트가 시작된다. 원격 GPU는 대국 수집과 PRISM을 맡는다.
- 수집 프로세스가 사라지면 마지막 갱신 후 기본 120초(`--lease`)가 지나 살아 있는 수집기가 같은 시드를 다시 실행한다. 늦게 도착한 결과는 폐기한다. 규칙이나 입력 불일치는 곧바로 학습을 중지한다. 기본 대기 제한은 7,200초다.
- 학습 노드가 사라지면 같은 `train` 명령을 영속 볼륨이 연결된 한 노드에서 재실행한다. 자동 리더 선출은 없다. [복구 모듈](../experiments/mahjong_recovery.py)은 기록 완료 표시와 SHA-256을 확인하고, 마지막 파일이 불완전하면 이전 온전한 저장본을 선택한다. 손상된 리그 파일을 무시해 리그를 바꾸지 않는다.
- 두 최신 복구 지점과 정규 리그 파일을 유지한다. 정책, 옵티마이저, 난수 상태, 커리큘럼 진행 번호, 역별 진단 이력, GRP의 실제 경기 기록과 활성 모델, 예측기 리플레이의 내용·위치·샘플링 상태를 복원한다. 완료 전의 PRISM과 PPO는 해당 업데이트부터 다시 계산한다. 다른 가속기나 연산 정밀도까지 바뀌면 수치가 완전히 일치한다는 보장은 없다.
- CPU 축소 실험에서는 두 수집기로 일반 2반장을 실행하고, 그 저장본에서 수집기 1개와 2개로 각각 같은 역 연습 6국을 실행했다. 두 결과의 정책·옵티마이저·난수·GRP·역별 이력·리플레이가 정확히 일치했다. 일반 대국 리플레이 2,130건을 유지했고 연습에서는 추가 추출이 없었다. 두 실행에서 PRISM은 각 6쌍, 분기 961스텝이었다. 별도 테스트는 만료된 작업의 늦은 제출, 깨진 저장본과 부분 로그 복구를 검사한다.

## 실행 위치와 검증 범위

| 작업 | 실행 위치 |
|---|---|
| 거리·유효패·역 경로·다음 쯔모와 대기 전환·화료 견적의 구조 계산 | [정수 커널](../vlm_rl/envs/mahjong/native/wt_features.cpp)을 CUDA로 실행. 같은 계산을 C++로 대조 가능 |
| 상대 예측·Actor·Critic·PPO | PyTorch GPU. 일반 대국과 연습 모두 같은 WT 모델을 사용 |
| 일반 대국 엔진 | 기본 로컬 CPU. `train`에 처음부터 `--jax-tables gpu`를 추가하면 GPU의 MahJax와 로컬 규칙을 함께 실행해 비교. 재개할 때 같은 옵션 유지 |
| 나머지 작업 | 공개 사건 정리, 입력 포장과 일부 점수 보정, 커리큘럼 생성, PRISM 상태 복원·환경 전개, 리플레이 저장 및 통신은 CPU에 남는다 |

CPU에서 기존 입력과 새 C++ 경로의 14개 필드를 실제 대국 1,464국면과 별도 연습 384국면에서 대조했다. A100, H100, B300용으로 각각 sm_80, sm_90, sm_103 타깃의 PTX와 장치 코드를 오프라인 컴파일했다. CUDA 실기기상의 값 일치, GPU 처리량과 물리적 서버 간 복구는 별도 검증이 필요하다.

## 속도 재현

```bash
taskset -c 10,11 bash scripts/mahjong_wt_compare.sh cpu 8 32 3
CUDA_VISIBLE_DEVICES=0 bash scripts/mahjong_wt_compare.sh cuda 8 32 3
CUDA_VISIBLE_DEVICES=0 bash scripts/mahjong_wt_compare.sh cuda 64 32 3
```

CPU 번호는 호스트에 맞게 고른다. GPU 명령은 1장 기준이며 먼저 CUDA 입력을 CPU와 대조한다. `--forward-only`와 `--modes forward`는 미리 만든 배패를 사용해 한 호출에서 정책과 가치를 모두 계산한다. 대국 전개는 각각의 엔진으로 측정한다. 두 엔진의 리치·울기 의사결정 단위, 행동 분포, 패산은 다르다. 워밍업을 제외하고 8탁 × 32스텝을 [세 번 측정한 결과](mahjong-wt-cpu.json)의 중앙값이다. 역전파, GRP, PRISM은 제외했다. 다른 학습이 동시에 실행 중이므로 절대 시간에는 변동이 있다.

| CPU 2코어 비교 스크립트 | WT | MahJax PPO |
|---|---:|---:|
| 미리 만든 배패의 FP32 모델 호출, 스텝당 | 5.52 ms | 1.97 ms |
| FP32 대국 전개, 스텝당 | 11.05 ms | 2.21 ms |
| FP32 대국 전개, 초당 스텝 | 90.53 | 453.00 |

WT의 대국 전개 중앙값 중 3.55 ms가 입력 준비, 7.28 ms가 모델 호출과 행동 표본 추출, 0.20 ms가 환경 진행이다. 별도 측정한 배패의 forward 시간은 이 수치에 더하지 않는다. 첫 계측에서 WT 기존 입력 방식은 초당 62.87스텝, 새 입력 방식은 86.06스텝, MahJax FP32는 433.64스텝이었다. MahJax의 규칙과 입력 구성만 실행한 대조군은 초당 3,155스텝이었다. 이 수치를 그대로 뺀 값을 모델의 순수 비용으로 간주하면 JIT 융합과 다른 대국 경로의 영향이 섞인다.

WT는 상대 관점 4개를 처리하고 Actor·Critic이 각자의 가중치로 손패와 판을 읽는다. [MahJax PPO](https://huggingface.co/nissymorimori/mahjax-baselines)는 34패종에 공유 ResNet을 한 번 적용한 뒤 두 헤드로 나눈다. JAX는 대국 진행과 모델 호출까지 scan으로 묶는다. 네트워크의 파라미터 수만으로 연산량과 실행 시간을 비교하기 어렵다.

## 장비 예산

[Lambda 공개 단가](https://lambda.com/pricing)를 2026년 12월 26일 확인했다. 16시간 가정에서 A100 8장 40GB는 254.72달러, 80GB는 408.32달러, H100 SXM 2장은 153.28달러다. 세금, 별도 스토리지 비용과 가용 물량은 포함하지 않았다. B300의 8장 구성 단가를 2장 견적으로 사용하지 않았다. [MahJax의 학습 기록](https://github.com/nissymori/mahjax/blob/main/examples/ppo/README.md)은 WT의 완료 시간 추정에 직접 사용할 수 없다. 장비 대여 전에는 단일 GPU의 순수 전개와 두 GPU로 실행한 일반 대국·연습·PRISM을 포함하는 업데이트 시간을 구분해서 확인한다.
