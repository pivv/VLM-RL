# Value-triggered VLM exploration for PPO

Transformer Actor-Critic을 무작위 초기화한 뒤 환경 보상만으로 학습하는 PPO가 기준선이다. 가이드를 켜면 일부 구간에서만 다른 행동을 실제 환경에 실행한다. 기본 초기 상태에서 가이드 없이 평가한다. [설계 검토](docs/design.md)와 [확장 블랙잭 실험](docs/blackjack/standard.md), [Astra 호출 전 12개 선택 기준 비교](docs/blackjack/selector.md), [120개 분기의 실제 Astra 실험](docs/blackjack/astra/README.md), [주변 관측과 동적 복귀 실험](docs/blackjack/handoff/README.md), [초기 두 행동 실험](docs/blackjack/README.md), [마작 환경](docs/mahjong.md)을 함께 읽을 수 있다.

## 달무티와 친구 대국

[Decoder의 판 정보 활용 실험](docs/dalmuti-decoder.md) · [Astra 검토 후보 선별과 재배분 검사](docs/dalmuti-decoder-review.md)

[달무티 환경과 PPO 리그 실험](docs/dalmuti.md) · [월드 모델의 전략 선택과 단계별 Astra 검토](docs/dalmuti-plans.md) · [두 서버 실행, 초대와 재접속](docs/tables.md) · [달무티 열기](http://localhost:8770)

## 마작 WU 학습

[서버 실행과 두 PC 간 결과 전달](docs/mahjong-wu-server.md) · [행동 후보, 다음 쯔모 게이트와 가치 토큰](docs/mahjong-wu.md) · [실험 자료와 배포 전 점검](docs/mahjong-distribution.md)

서버에서 `bash scripts/mahjong_wu.sh train --gpus 2`으로 학습을 시작하거나 재개한다. 완료 시 출력되는 `receive`와 `publish` 명령은 서버에 접속하는 PC에서 실행한다. 검토 PC에서는 `bash scripts/mahjong_wu.sh list`로 실험을 찾고 `bash scripts/mahjong_wu.sh pull wu-01-1018`처럼 받는다. `bash scripts/mahjong_wu.sh compare runs/wu-01 runs/wu-02`로 두 설정을 128쌍, 총 256반장 비교한다.

## 마작 웹 대국

[WT 모델 구성과 다음 쯔모 계산, Q와 PRISM 학습](docs/mahjong-wt.md)

[WR~WG 모델 구조도와 독립 손패 전망](docs/mahjong-wr.md) · [커리큘럼과 수비·리치·다마·유효패 PRISM 검증](docs/mahjong-wc.md)

[우리 J·JAX / MahJax / Epsilon / Mortal 비교표](docs/mahjong-methods.md) · [GPU 병렬 자기대국과 환경 일치 검사](docs/mahjong-jax.md) · [로컬 장비와 AWS 비용](docs/mahjong-cost.md) · [웹 AI의 상대별 104반장 결과](docs/mahjong-arena.md)

[PPO가 어떻게 변했는지 확인하기](docs/mahjong-learning.md) · [마작 학습 실험 H–J](docs/mahjong-training.md#마작-학습-실험-hj) · [병렬 수집과 HL-Gauss 실험 A–G](docs/mahjong-training.md#병렬-수집과-가치-학습-실험-ag) · [웹 AI와 PPO의 1대3 대국](docs/mahjong-arena.md)

[MahJax 공개 코드와 직접 대국 비교](docs/mahjong-mahjax.md) · [희귀 역 배패 레시피 v2](docs/mahjong-training.md#역별-합성-배패-레시피-v2) · [GPU 실행과 모니터링](docs/mahjong-training.md#gpu-실행과-관측)

[아키텍처 비교용 PPO 레시피](docs/mahjong-training.md#아키텍처-비교용-ppo-레시피-v1)로 1,024반장 학습을 실행하려면 `bash scripts/mahjong_ppo.sh public_players`를 사용한다. 다른 구조는 마지막 이름만 바꾼다.

새 대국과 친구 방에서 천봉룰·작혼룰, 동풍전·반장전을 선택한다. [규칙별 차이와 동시 론](docs/mahjong.md#4인전-규칙과-정산) · [텐파이 훈련과 기존 AI 비교](docs/mahjong-training.md#텐파이부터-시작하는-ppo) · [PPO와 지도학습 AI의 반장전 및 역만 판단](docs/mahjong-ppo-vs-sl.md) · [상대 위험과 부로 후 역 예측](docs/mahjong-opponents.md) · [S 학습 일정](docs/mahjong-s-recipe.md) · [T의 타패별 정보](docs/mahjong-t-inputs.md) · [U의 울기 판단과 웹 AI 비교](docs/mahjong-u-responses.md) · [W의 공통 입력과 보조 Q](docs/mahjong-w.md) · [마작 상대 토큰과 후보별 타점](docs/mahjong-encoder.md#상대-토큰과-행동-후보를-함께-쓰는-실험) · [Astra와 기존 AI의 반장전 기록과 복기](docs/mahjong-astra.md) · [MCTS 5초와 일반 AI 100반장 비교](docs/mahjong-mcts.md)

로컬 체크포인트와 Node.js가 있으면 `bash scripts/mahjong.sh --device auto`로 [대국 화면](http://localhost:8765)을 연다. [혼자 두기, 친구 방, AI 관전과 GPU 점검](docs/mahjong.md#웹-대국) · [화면 예시](docs/mahjong-web.png) · [여러 외부 서비스 연결 설계](integrations/README.md)

## 실행

Python 3.11 이상과 PyTorch가 필요하다. CPU 예시는 다음과 같다.

```bash
python -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e '.[test,astra]'
.venv/bin/python -m pytest -q
mkdir -p runs
.venv/bin/python -m experiments.blackjack --mode ppo --save runs/base.pt
.venv/bin/python -m experiments.wager_codebook runs/base.pt --output runs/base.csv
```

기본 규칙은 복원 추출 블랙잭이며 분할과 더블을 포함한 전체 라운드의 순손익을 보상으로 쓴다. 이전 두 행동 모델과 280칸 기준표는 `--rules basic`과 `experiments.codebook`으로 재현한다. 기본 실행은 학습 12회 × 128판, 자율 평가 2,000판의 동작 확인용이다. 실험에 사용한 설정은 [측정 결과](docs/blackjack/README.md)에 있다. `--architecture causal`로 동일 크기의 causal self-attention을 비교한다. `--metric value|gap|entropy|random`은 개입 위치 선택 방법이다. 핵심 패키지는 `openai`를 import하지 않고도 PPO 학습과 평가가 가능하다.

### GPT-6.3 Astra

아래 명령으로 API 호출 없이 공개된 분할 이력과 실제 전송 형식을 확인할 수 있다.

```bash
.venv/bin/python -m experiments.blackjack_prompt --seed 938 --prefix split
```

아래 명령은 환경변수 `OPENAI_API_KEY`를 사용하며 실제 **유료 요청**을 최대 한 번 보낸다. 키는 소스, 로그, 체크포인트에 넣지 않는다.

```bash
.venv/bin/python -m experiments.blackjack --mode astra --calls 1 --horizon 1 --save runs/guided.pt > runs/live.jsonl
.venv/bin/python -m experiments.wager_codebook runs/guided.pt --output runs/compare.csv
```

[Responses API](https://developers.openai.com/api/docs/models/gpt-6.3-astra)에 현재 관측, 분기 이전 공개 이력, 게임 규칙과 목표를 보낸다. 확장 규칙에서는 전략 효과 한 문장을 함께 받는다. 별도의 배경지식은 보내지 않는다. [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)로 K개의 행동을 받는다. SDK의 자동 재시도를 끄고 `store=False`, 추론 강도 low, 최대 출력 512토큰으로 설정했다. 실패도 호출 한도에 포함한다. 로그의 error와 실제 calls를 확인한다. 거절되거나 형식이 틀리거나 환경에서 무효인 계획은 학습에서 제외한다. 개입 후보가 없으면 호출하지 않는다. `--rules basic --mode replay --replay docs/blackjack/response.jsonl`은 같은 규칙과 프롬프트를 쓴 K=1 응답을 같은 공개 상태에서만 재실행한다. 보상은 매번 새로 얻는다.

`--calls`는 전체 실행의 호출 상한으로 기본 1이다. `--call-interval`은 호출 시도 간 최소 업데이트 간격으로 기본 1이다. 두 번의 PPO 업데이트 후부터 후보가 있으면 업데이트당 한 번까지 호출한다. `--updates 250 --episodes 512 --calls 25 --call-interval 10`을 Astra 모드에 추가하면 128,000판 동안 최대 25회 유료 호출한다. 이 숫자는 실험 예시다.

### CUDA

GPU가 연결된 WSL 셸에서 `bash scripts/blackjack_cuda.sh`로 3개 시드 실험을 실행한다. CUDA 행렬곱이 성공하면 학습을 시작한다. GPU가 없으면 중단한다. 공개 행동표와 정체 분석은 저장한 가중치를 CPU로 다시 읽어 실행한다. `runs/cuda-*`에 매번 별도 결과를 저장한다. Astra를 호출하지 않는다.

이 작업 공간의 `.venv-cuda`에는 CUDA 13.0 빌드를 설치했다. 다른 환경에서는 GPU와 드라이버에 맞는 PyTorch를 먼저 설치한다. 아래 예시는 CUDA 13.0을 지원하는 환경 기준이다.

```bash
python -m venv .venv-cuda
.venv-cuda/bin/python -m pip install 'torch==2.14.1+cu130' --index-url https://download.pytorch.org/whl/cu130
.venv-cuda/bin/python -m pip install numpy -e '.[test,astra]'
nvidia-smi
.venv-cuda/bin/python -m experiments.blackjack --device cuda --updates 3 --episodes 512
```

`--device auto`는 사용 가능한 CUDA 장치를 우선한다. `--device cuda`는 CUDA 초기화 실패 시 학습 전에 중단한다. 환경과 상태 복원은 CPU에서 실행하고 여러 판의 정책 추론과 PPO 역전파를 묶어 장치에서 처리한다. 사용자 WSL 셸에서 RTX 3080 Ti로 PPO 업데이트 3회와 자율 평가가 성공했다. Codex 세션에서는 `/dev/dxg`가 노출되지 않아 CUDA 장치가 0개였다. 같은 머신에서도 실행 환경에 따라 접근이 다르다. [NVIDIA WSL 가이드](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)에 따르면 GPU 드라이버는 Windows에서 관리한다.

## 코드 위치

| 파일 | 역할 |
|---|---|
| [rollout.py](vlm_rl/rollout.py) | 환경·정책 계약, 단일 및 배치 수집, 스냅샷 |
| [intervention.py](vlm_rl/intervention.py) | 구간 선택, 대조군, 계획 검증, 반복 suffix, 수익 비교 |
| [ppo.py](vlm_rl/ppo.py) | 독립적인 GAE와 clipped PPO |
| [training.py](vlm_rl/training.py) | 분기별 정규화, 모방 손실, 업데이트 순서 |
| [transformer.py](vlm_rl/transformer.py) | 공통 Transformer와 영상 패치 입력 |
| [astra.py](vlm_rl/astra.py) | 선택적 OpenAI 어댑터 |
| [환경](vlm_rl/envs/blackjack.py), [실험](experiments/blackjack.py), [policy.py](experiments/policy.py) | 환경 규칙, 공개 입력, 모델 설정, 실험 실행 |
| [codebook.py](experiments/codebook.py), [counting_probe.py](experiments/counting_probe.py) | 학습과 분리한 최적 전략 계산 및 유한 덱 진단 |
