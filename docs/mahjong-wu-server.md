# WU 한 번 학습하고 다른 PC에서 검토하기

서버는 학습과 결과 생성을 맡는다. 서버에 접속할 수 있는 PC에서 결과만 받아 Git에 올린다. 검토 PC는 Git만 통해 결과를 받는다. 두 PC 사이에 공유 디스크나 SSH 연결이 필요하지 않다.

| 위치 | 준비 | 명령 |
|---|---|---|
| GPU 서버 | Linux, Python 3.11 이상과 venv, C++17 컴파일러, CUDA 13을 실행할 수 있는 NVIDIA 드라이버 | `train`, `train-arena`, `compare`, `status`, `pack` |
| 서버 접속 PC | Git 쓰기 권한, Python 3.11 이상, 서버 연결용 scp 또는 별도 파일 전송 수단 | `receive`, `verify`, `publish` |
| 검토 PC | Git 읽기 권한과 Python 3.11 이상 | `list`, `pull`, `verify` |

세 곳 모두 이 저장소의 master에서 실행한다. 새로 받는 경우 아래처럼 코드 브랜치만 받는다. 기존 사본에서는 master에서 `git pull --ff-only origin master`를 쓴다. 아래 명령의 경로는 저장소 루트 기준이다. Windows에서는 WSL을 쓰거나 두 PC에서 `bash scripts/mahjong_wu.sh`를 `py -3.11 -m experiments.mahjong_wu`로 바꿀 수 있다. 결과를 옮기거나 요약을 보는 PC에는 PyTorch가 필요 없다.

```bash
git clone --single-branch -b master https://github.com/pivv/VLM-RL.git
cd VLM-RL
```

## 1. 서버에서 시작 또는 재개

새 CUDA 실행은 무작위 초기화로 시작한다. `--out`은 실험별로 다른 영속 경로를 쓴다. API 키와 기존 모델은 필요 없다. 첫 실행은 `.venv-cuda`를 만들고 PyTorch CUDA 13 및 `.[wt-cuda]`를 설치한다. Linux에서 `git`, Python 3.11 이상, `venv`, C++17 컴파일러, 호환 드라이버와 패키지 다운로드 경로를 준비한다. `PYTHON_BIN`을 지정하면 설치는 직접 관리한다. `plan`은 Python 표준 라이브러리만 필요하다.

```bash
git pull --ff-only origin master
nvidia-smi -L
bash scripts/mahjong_wu.sh plan --gpus 2
bash scripts/mahjong_wu.sh train --gpus 2 --out /workspace/runs/wu-01
```

설치와 초기 저장만 먼저 확인하려면 위 학습 명령 끝에 `--until 0`을 추가한다. 이후 같은 명령에서 이 옵션을 빼면 계속된다. `--until 1`은 일반 대국 첫 묶음 전체를 수집하고 학습한다. 긴 실행은 tmux 안에서 시작하고 로그는 같은 폴더에서 확인한다.

| 새 실행 | 장당 최대 일반 탁 | 장당 최대 연습 탁 | 단일 국 연습 | 일반 반장 |
|---|---:|---:|---:|---:|
| `--gpus 2` | 1,024 | 512 | 912,000 | 204,800 |
| `--gpus 8` | 256 | 128 | 912,000 | 204,800 |
| `--gpus 8 --tables-per-gpu 1024 --drill-multiplier 10` | 1,024 | 512 | 9,120,000 | 204,800 |

장치 수를 생략하면 보이는 GPU 중 최대 8장을 사용한다. 위 첫 두 설정은 같은 갱신 일정으로 비교한다. `--tables-per-gpu`는 256, 512, 1,024 중 선택한다. 동시 탁을 늘리면 호스트 RAM과 디스크 요구량이 커지고 한 정책으로 수집하는 양과 갱신 간격도 달라진다. H100의 처리량과 메모리 상한은 실측이 필요하다. `--profile small`은 기존 388회 갱신 설정(연습 9,120국, 일반 1,024반장, 최대 두 장)이다.

### 학습률과 CUDA 사전 검사

새 대규모 WU는 첫 묶음에서 학습률 0.0003으로 시작한다. 이후 일반 반장 누계에 따라 선형으로 낮추고 연습 동안은 직전 값을 유지한다. 연습 종료 시 0.00022828125, 일반 102,400반장에서 0.000165, 204,800반장에서 0.00003이다. 엔트로피 일정은 그대로 유지한다. 이전 버전에서 이미 한 번 이상 학습한 폴더는 재개 시 기존 학습률 일정을 유지한다.

입력 검사에서 CUDA 오류 222를 만났다면 코드를 갱신하고 같은 명령을 다시 실행한다. WU는 각 GPU에 맞는 CUBIN을 만들어 로드하고, 시작할 때 GPU별로 일반 타패, 울기와 대기 변화 국면의 입력을 원본 인코더와 대조한다. 검사 도중 실패하면 학습을 시작하지 않는다. 피처 커널에 문제가 남으면 아래처럼 모델은 GPU에 두고 피처 계산만 CPU로 전환할 수 있다. 이 설정은 재개 시 유지되며 `--features cuda`로 복원한다.

```bash
bash scripts/mahjong_wu.sh train --gpus 2 --out /workspace/runs/wu-01 --features cpu
```

### 아키텍처 비교

```bash
bash scripts/mahjong_wu.sh train --gpus 2 --out /workspace/runs/wu-02 \
  --actor-width 128 --actor-layers 4 --critic-width 128 --critic-layers 4 \
  --predictor-width 128 --predictor-layers 2 --reader-width 32 \
  --draw-width 24 --draw-gate-layer 2
```

이 예시는 기본값에서 다음 쯔모 게이트만 1층 뒤에서 2층 뒤로 옮긴다. `--critic-draw-gate-layer`는 Critic만 따로 지정한다. 각 게이트 뒤에는 최소 한 층이 남아야 한다. 폭은 4헤드에 맞게 4의 배수로 지정한다. Actor와 Critic은 각자 전체 Transformer 층수와 폭을 지정하고, 입출력 피처와 헤드는 128차원이다. 예측기는 공개 인코더의 폭과 깊이, 34패종 판독기의 폭(`--reader-width`)을 바꿀 수 있다. 다음 쯔모별 내부 표현 폭(`--draw-width`)은 별도다.

재개할 때 `--out`만 지정하면 기존 설정을 읽는다. 수집 분할 수는 고정하며 GPU가 적어져도 이어서 수집할 수 있다. 저장이 끝나지 않은 갱신은 다시 수집한다. 저장한 가중치, 옵티마이저, 리그, 리플레이, GRP, 난수 상태와 희귀 역 통계가 복구된다. 코드와 레시피를 실행 중에 변경하지 않는다. [여러 노드와 복구](mahjong-wt-fleet.md)

### 일정과 저장

| 순서 | 1배 기준 연습 국 | 일반 반장 | 누적 일반 반장 |
|---|---:|---:|---:|
| 역과 텐파이 | 240,000 | 9,600 | 9,600 |
| 조패와 다면대기 | 208,000 | 9,600 | 19,200 |
| 울기와 구종구패 | 208,000 | 9,600 | 28,800 |
| 점수와 연장 | 128,000 | 12,800 | 41,600 |
| 공수와 도라 | 128,000 | 12,800 | 54,400 |
| 일반 대국 전환 | 0 | 48,000 | 102,400 |
| 추가 자기대국 | 0 | 102,400 | 204,800 |

큰 단계 순서를 유지하고 단계 안에서 과제별 묶음을 교대로 배치한다. 역별 지정 연습 8만 국은 56개 항목에 1,428~1,429회씩 배정한다. 이는 제시 횟수이며 실제 선택이나 성공 횟수는 로그에서 따로 확인한다. 합성 연습은 한 국 정산으로 끝낸다. 상대 예측기와 GRP에는 일반 대국만 사용한다. `--drill-multiplier 10`은 연습량만 늘린다. 일반 대국 사이의 연습 갱신도 늘어나므로 기본 실험과 구분한다.

GPU당 수집기 하나를 두고 단일 학습기가 PPO 순전파와 역전파를 여러 GPU로 분산한다. 256스텝마다 좌석별 GAE를 나누고 다음 같은 좌석 가치로 부트스트랩한다. 수집 정책은 반장과 PRISM 분기 평가가 끝날 때까지 고정한다. PPO는 최대 2,048개 단위로 섞고 최대 256개씩 기울기를 누적한다. PRISM은 수집기별 최대 1,024개 분기를 한 묶음으로 평가한다. 대국 진행과 PRISM 상태 복제는 기본 CPU이며, 피처와 모델은 CUDA를 사용한다. 선택 사항인 `--jax-tables gpu`는 별도 JAX 환경을 설치해 일반 대국을 MahJax와 함께 실행하고 규칙 일치를 검사한다. 합성 연습과 PRISM 환경은 여전히 로컬 엔진이다.

세 시점의 독립 평가 모델을 `<out>/models/`와 최종 전송 폴더에 저장한다. 각각 `curriculum.pt`, `hanchan-102400.pt`, `model.pt`다.

### 인터넷이 되는 CPU 노드에서 미리 준비하기

CPU 노드와 GPU 노드에서 동일한 공유 볼륨의 저장소를 사용한다. 같은 Linux x86_64 환경과 Python 주·부 버전을 권장한다. 두 노드에서 같은 가상환경을 쓰려면 `PYTHON_BIN="$PWD/.venv-cuda/bin/python"`을 명령 앞에 붙인다. 아레나 준비와 대결에는 GPU가 필요 없다.

CPU 노드에서 한 번 실행한다. curl, tar와 C++ 컴파일러가 필요하다.

```bash
git pull --ff-only origin master
bash scripts/mahjong_wu.sh prepare-arena
```

WH와 WT는 Git에서 받은 파일을 사용한다. MahJax, Epsilon, Miai의 가중치와 CPU 의존성은 `runs/refs/players`와 `runs/mahjax-weights`에 준비한다. 다섯 모델이 각자 합법적인 첫 수를 실행하면 `runs/refs/players/.wu-ready`를 기록한다. 이후 WU 대결에서 파일이 누락되면 CPU 노드에서 다시 준비하라는 안내를 출력한다.

GPU 노드에서는 다음 명령으로 설치나 다운로드 없이 같은 검사를 실행할 수 있다.

```bash
bash scripts/mahjong_wu.sh prepare-arena --check-only
```

이미 학습 중이면 그대로 둔다. 학습 종료 후 대결을 CPU 노드에서 수행하려면 공유 볼륨에서 학습 출력 폴더도 보이고 노드 간 파일 잠금이 작동해야 한다. 아래의 `train-arena --wait-only`를 CPU 노드에서 한 번 실행한다. 이미 `train-arena`를 시작했다면 추가 대기 프로세스는 필요 없다.

### 학습 완료 후 자동 대결

새 실험은 아래 한 줄로 시작하거나 재개한다. `train-arena`는 먼저 `train`을 실행하고 정상 종료된 최종 저장본으로 `compare ... all`을 실행한다. 학습 프로세스가 끝난 후 CPU에서 대결한다. 두 단계가 끝날 때까지 터미널을 유지하거나 tmux에서 실행한다.

```bash
bash scripts/mahjong_wu.sh train-arena --gpus 2 --out /workspace/runs/wu-01
```

기존 `train`이 이미 실행 중이면 같은 서버에서 다른 터미널을 열고 아래 명령으로 대결만 예약할 수 있다. 학습을 재시작하지 않으며 기존 실행이 끝나면 자동으로 대결한다. 학습이 끝난 뒤 실행해도 된다.

```bash
git pull --ff-only origin master
bash scripts/mahjong_wu.sh train-arena --wait-only --out /workspace/runs/wu-01
```

- 실행 중인 학습이 있으면 해당 실험의 잠금이 풀릴 때까지 기다린다. 중단, 오류 또는 `--until` 중간 저장만 확인되면 대결을 시작하지 않는다. 정상 종료한 실험에서는 대결만 진행한다.
- 기본값은 WH, WT, MahJax, Epsilon, Miai 각각 128쌍이다. `--pairs`와 `--workers`는 대결에 적용한다. 외부 모델을 처음 사용하면 다운로드와 설치가 필요하다.
- 각 상대의 진행 상황과 재개용 대국 기록은 `<out>/arena/<상대>/`에 남긴다. 대결 중단 시 같은 명령을 다시 실행하면 완료한 대국 기록을 재검증하고 남은 대국을 치른다.
- 최종 전달용 폴더에는 학습 결과와 상대별 요약 `arena.json`을 함께 담는다. 기본 설정은 `/workspace/runs/wu-01/review/wu-01-arena128-1018`이다. 두 단계를 모두 검토하려면 대결이 끝난 뒤 마지막에 출력되는 `receive`와 `publish` 명령을 사용한다. 학습 직후 생성한 최초 폴더도 그대로 보존한다.

### 이전 모델과 외부 AI에 바로 붙이기

학습 중인 서버에서도 별도 터미널에서 실행할 수 있다. `--stage latest`는 시작할 때 가장 최근에 저장이 끝난 갱신을 한 번 내보내 고정한다. 학습이 아직 시작되지 않았다면 0회 모델일 수 있으므로 출력한 경로의 갱신 번호를 확인한다. 대결이 중단된 사이 학습이 진행됐다면 출력에 표시된 `review/<실험명>-<번호>/model.pt`를 A로 지정하면 동일한 가중치로 이어진다.

```bash
git pull --ff-only origin master
bash scripts/mahjong_wu.sh compare /workspace/runs/wu-01 wh --stage latest
bash scripts/mahjong_wu.sh compare /workspace/runs/wu-01 wt --stage latest
bash scripts/mahjong_wu.sh compare /workspace/runs/wu-01 mahjax --stage latest
bash scripts/mahjong_wu.sh compare /workspace/runs/wu-01 epsilon --stage latest
bash scripts/mahjong_wu.sh compare /workspace/runs/wu-01 all --stage latest --pairs 4
```

`wh` 또는 `best`는 이전 비교 기준인 WH 388회 최종 모델이고 `wt`는 WT 264회 중간 저장본이다. 두 모델을 A나 B 자리에 바로 지정할 수 있다. Git에 추론용 가중치와 설정만 포함하며 로드 전에 SHA-256을 검증한다. WU 학습은 계속 무작위 초기화로 시작한다. 웹 AI 파일은 필요 없다.

`all`은 WH, WT, MahJax, Epsilon, Miai 차례로 동일한 A를 평가한다. 기본값은 상대당 128쌍 256반장, 다섯 상대 합계 1,280반장이다. 마지막 예시의 4쌍은 상대당 8반장이다. 한 상대씩 실행할 때도 학습 시점을 동일하게 유지하려면 A에 같은 파일을 지정한다.

외부 AI는 Linux x86_64에서 첫 실행 시 [대결 환경](mahjong-arena.md)에 명시한 공개 모델과 의존성을 내려받아 캐시한다. 인터넷, curl, tar, Python 3.11 이상이 필요하다. Epsilon은 C++ 컴파일러가 필요하며 준비된 JDK 21이 없으면 내려받고 CPU용 JNI를 빌드한다. 대결은 CPU에서 수행하며 학습과 동시에 실행하면 CPU와 RAM을 공유한다. 추가로 `mortal`은 Rust와 Cargo가 있을 때 개별 실행할 수 있다. `--verify-only`는 외부 모델을 설치하지 않는다.

### 두 WU 설정 비교하기

```bash
bash scripts/mahjong_wu.sh compare /workspace/runs/wu-01 /workspace/runs/wu-02
bash scripts/mahjong_wu.sh compare /workspace/runs/wu-01 /workspace/runs/wu-02 --stage 102400
```

두 경로는 실험 폴더, 받은 검토 폴더 또는 개별 .pt 파일이다. `--stage curriculum`, `--stage 102400`, `--stage final` 중 기본은 final이다. CPU에서 각 모델의 설정을 읽고 최대 확률 행동으로 진행한다. 첫 모델 A 한 명 대 B 세 명, B 한 명 대 A 세 명을 같은 시드와 단독 좌석으로 묶는다. 기본 `--pairs 128`은 총 256반장이고 단독 좌석은 방향당 각 바람 32회다. `--workers` 기본값은 2다. 같은 명령을 다시 실행하면 끝난 대국의 행동 기록을 검증하고 이어서 진행한다. `--verify-only`는 재검증만 수행한다. 결과는 `runs/wu-arena/` 아래 또는 지정한 `--out`의 `comparison.json`에서 확인한다. 전체 좌석별 순위 비율과 국별 화료율·방총률을 집계하고, 평균 순위 차이의 신뢰구간은 시드 쌍 단위로 재표집한다.

### 진행 확인

`입력 검증 통과` 전에는 자기대국이 시작되지 않는다. 시작 단계에서는 장치별 피처 컴파일·로드·실행, 원본 대조와 모델 순전파를 구분해 출력한다. `preflight.log`에 단계와 경과 시간을 남기고 한 단계가 120초를 넘기면 Python 호출 위치를 기록한다. 장치 전체의 메모리 사용량에는 다른 프로세스도 포함된다. PID 옆의 PyTorch 할당량은 해당 프로세스에서 PyTorch가 관리하는 텐서 기준이다.

학습이 시작되면 저장 전에도 수집 조각별로 완료된 반장이나 연습 국 수, 정산한 국 수, 환경 스텝과 최근 보고 시간을 표시한다. PRISM은 평가한 후보 수, PPO는 전체 에포크를 합친 샘플 수가 기준이다. 진행 기록은 임시 상태이며 복구와 평가 통계는 저장을 마친 갱신만 사용한다. 출력 간격은 학습 명령 끝에 `--interval 10` 등을 붙여 조절한다.

기본 30초마다 갱신 번호, 마지막 저장 후 경과 시간, 다음 단계, 완료된 수집 조각 수, 디스크 여유, GPU 사용률·메모리·전력을 표시한다. 새 갱신이 저장되면 다음 항목을 추가로 표시한다.

- 일반 대국 전체 및 최근 최대 10회 갱신, 연습 국면별 화료율·방총률·유국 텐파이율. 학습 좌석의 국 수로 나누며 유국 텐파이는 해당 유국 좌석 수로 나눈다. 같은 조건에서 외부 모델과 비교하려면 별도의 대국 평가가 필요하다.
- PPO Actor·Critic 손실, Q 보조 손실, 엔트로피, KL, 기울기 크기, 예측기 손실 및 갱신 횟수, GRP 검증 RMSE와 채택 여부, PRISM 비교와 대안 우세 수.
- 수집·PPO·리플레이 시간과 환경 처리량. 남은 종류별 갱신이 각각 두 번 이상 관측되면 일반과 연습의 최근 최대 8회 소요 시간 중앙값으로 잔여 시간을 추정한다.

실행 중인 작업의 처리량은 GPU 노드에서 아래 명령으로 측정한다. 학습을 중지하거나 체크포인트를 복사할 필요가 없다. 실행 중인 작업과 동일한 출력 경로를 지정한다.

```bash
bash scripts/mahjong_wu.sh status --out runs/wu-01 --sample 30
```

- 시작과 끝에 같은 수집기가 같은 작업을 수행하고 있으면 두 진행 보고의 스텝 차이를 보고 시각 차이로 나눈다. 자기대국·연습에서 활성 탁 수가 일정하면 전체 탁을 한 번씩 진행하는 데 걸린 시간도 표시한다. 작업 재배정과 단계 전환을 가로질러 속도를 계산하지 않는다.
- Linux에서는 같은 출력 경로를 쓰는 로컬 수집기 PID별 CPU 사용률을 논리 코어 한 개 기준으로 표시한다. GPU 값은 `nvidia-smi`에서 약 1초 간격으로 관측한 장치 전체의 평균·최대 사용률과 처음·마지막 메모리 사용량이다. CPU가 코어 하나를 계속 쓰고 GPU 사용률이 낮으면 입력 준비·환경·라벨 처리 시간을 먼저 확인한다.
- 세부 시간은 새 코드로 기동한 수집기에서 자동으로 기록한다. 이전 버전으로 실행 중인 프로세스는 해당 시점까지의 세부 시간을 복원할 수 없다. 다음 정상 재개부터 자동으로 적용된다.

#### 단계별 시간 읽기

각 수집기는 자기대국·연습과 PRISM을 따로 집계한다. 수집 중 표시는 해당 단계 시작부터의 누적 통계다. 갱신이 끝나면 `metrics.jsonl`의 `collector_latency`에 조각별로 보존한다. 여러 조각은 병렬로 진행되므로 소요 시간을 합산하지 않는다.

- 배치 하나는 활성 탁을 한 번 진행하는 단위다. 같은 배치에 여러 상대 모델 호출이나 후속 타패 검토가 포함될 수 있다. p50과 p95는 배치 경과 시간의 중앙값과 95백분위수다. 첫 컴파일과 후반의 작은 배치도 포함한다.
- `wall`은 단계별 경과 시간(초)이다. 배치당 평균 밀리초와 전체 시간에서 차지하는 비율을 긴 순서대로 표시한다. 계산 요청, 피처 커널과 전송, 복원, 토큰화, 후속 타패 추론, 텐서 준비, 본 추론과 샘플링, 라벨과 후보 관리, 환경 진행, 정산과 기타 시간을 구분한다. 내부 단계의 시간은 바깥 단계에서 뺀다.
- `--features cuda`에서 샨텐과 역 거리, 34종 쯔모 후 대기 변화와 후속 타패 집계, 상대별 안전패와 타패 후 잔여 안전패 수, 일반 타패의 구조적 입력을 GPU에서 계산한다. 대기 변화에 쓰는 34×105 중간 표는 GPU에 남고 집계값과 점수 보정용 정보만 다른 피처와 함께 한 번에 호스트로 복사한다. 리치·다마와 울기 후보를 손패 토큰에 연결하는 연산은 모델 장치에서 수행한다.
- 물리 패와 공개 이력 수집, 합법 행동 생성, 룰 진행·정산, 특수 행동의 세부 점수 보정, 일부 토큰 조립, 라벨·PRISM 후보 관리와 리플레이 직렬화는 CPU에 남는다. 수집과 학습을 맡는 별도 프로세스가 GPU를 공유하므로 작업 인계 시 사용하지 않는 PyTorch 캐시를 반환한다.
- `towers`의 CUDA 피처 내역은 입력 전송, 샨텐·쯔모 계산, 안전패·토큰 집계, 결과 전송 구간을 표시한다. 전송 구간에는 호스트 준비와 스트림 대기도 포함될 수 있다. 추론 내역은 후속 타패 검토를 포함한 예측기·Actor·Critic의 주요 순전파 구간이다. CPU는 경과 시간, CUDA는 같은 스트림의 이벤트 사이 시간을 쓴다. CUDA에는 실행 대기가 포함될 수 있고 일부 구간은 CPU와 겹친다. 별도 동기화는 하지 않는다. 이 수치는 `wall`에 더하지 않는다. PRISM이 Actor만 호출하면 Critic 값은 없다.
- 수집기별 PyTorch 할당량은 살아 있는 텐서, 예약량은 할당량과 재사용 캐시를 포함한다. 갱신별 `shard_wait_seconds`는 조각을 기다린 시간이고 `shard_load_seconds`는 결과를 읽고 합치는 시간이다. PPO와 리플레이 세부 시간은 기존 합계에 포함되며 GRP 준비, PRISM 사전·사후 평가, PPO 갱신, 예측기 리플레이를 구분한다.

다른 터미널에서 확인할 때도 같은 `--out`을 쓴다. 원본 학습 로그는 서버에 남긴다.

```bash
bash scripts/mahjong_wu.sh status --out /workspace/runs/wu-01
tail -f /workspace/runs/wu-01/train.log
```

## 2. 서버 접속 PC에서 폴더를 받고 올리기

마지막 갱신이 저장되면 서버가 자동으로 결과 폴더를 만들고 전송 명령을 출력한다. 예시는 기본 실험의 최종 결과다. `user@host`와 폴더 경로는 서버에 맞춰 바꾼다. SSH 포트가 다르면 `receive`에 `-P 2222` 등을 추가한다.

```bash
bash scripts/mahjong_wu.sh receive user@host:/workspace/runs/wu-01/review/wu-01-1018
bash scripts/mahjong_wu.sh publish runs/incoming/wu-01-1018
```

서버 관리 화면으로 다운로드해도 된다. 이 경우 `publish` 뒤에 다운로드한 결과 폴더 경로를 지정한다. 폴더를 확인만 하려면 `verify`를 쓴다. 중간 저장본도 보내고 싶다면 서버에서 `bash scripts/mahjong_wu.sh pack`으로 해당 시점의 결과 폴더를 만든다.

업로드 시 SHA-256, 파일 목록, 갱신 순서, 로그 행 수, 재계산한 요약을 확인한다. 업로드 PC의 Git 이름·이메일과 origin 쓰기 권한을 사용한다. 임시 저장소에서 결과만 커밋해서 `results/wu/wu-01-1018`에 푸시한다. master와 작업 중인 변경은 그대로 유지되며 기존 결과를 강제로 덮어쓰지 않는다. 저장소를 볼 수 있는 모든 사람에게 이 결과가 공개된다.

## 3. 검토 PC에서 결과 받기

```bash
bash scripts/mahjong_wu.sh list
bash scripts/mahjong_wu.sh pull wu-01-1018
bash scripts/mahjong_wu.sh verify runs/reviews/wu-01-1018
```

`pull`은 해당 결과 브랜치만 임시로 복제하고 검증을 거쳐 `runs/reviews/<ID>`에 둔다. 작업 사본의 브랜치와 인덱스를 유지한다. 이미 받은 결과는 다시 검증한다. `run.json`의 revision으로 학습 당시 코드 버전을 확인할 수 있다.

| 파일 | 용도 |
|---|---|
| `model.pt` | 설정과 추론 가중치. 내보낼 때 평가 로더로 다시 열어 모든 텐서가 일치하는지 확인한다. |
| `grp.pt` | 검증에서 채택된 GRP가 있을 때만 포함한다. |
| `config.json`, `run.json` | 레시피, 시드, 일정, 코드 커밋, 라이브러리 버전과 재개 이력 |
| `summary.json`, `metrics.jsonl` | 단계별 요약과 저장이 끝난 갱신의 상세 로그. 대규모 설정은 `metrics.jsonl.gz`로 압축하고 PRISM 개별 사례는 갱신당 최대 8건을 남긴다. PRISM과 예측기 지표도 포함한다. |
| `devices.jsonl` | GPU에서 수집한 장치 측정값 |
| `manifest.json` | ID, 갱신 번호, 파라미터 수, 원본 체크포인트 및 각 파일의 SHA-256 |

**학습을 계속할 계획이면 서버의 실험 폴더 전체를 보존한다.** 검토 폴더에는 옵티마이저, 과거 리그, 리플레이, 복구 파일을 넣지 않는다. 서버를 반납하기 전에 필요한 경우 실험 폴더 전체를 영속 스토리지에 백업한다. SHA-256은 전송 중 파일 손상을 검사한다. 모델은 신뢰하는 출처에서 받은 것만 로드한다.
