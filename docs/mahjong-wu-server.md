# WU 한 번 학습하고 다른 PC에서 검토하기

[VRPO·PPO 비교 실행과 PRISM 데이터 비율 확인](mahjong-wu-vrpo.md)

대규모 WU의 [장치 간 전달, 커리큘럼 준비, 리플레이, 처리량 검증](mahjong-wu-pipeline.md)을 먼저 확인한다.

서버는 학습과 결과 생성을 맡는다. 서버에 접속할 수 있는 PC에서 결과만 받아 Git에 올린다. 검토 PC는 Git만 통해 결과를 받는다. 두 PC 사이에 공유 디스크나 SSH 연결이 필요하지 않다.

| 위치 | 준비 | 명령 |
|---|---|---|
| GPU 서버 | Linux, Python 3.11 이상과 venv, C++17 컴파일러, CUDA 13을 실행할 수 있는 NVIDIA 드라이버 | `launch`, `compat`, `train`, `train-arena`, `compare`, `status`, `pack` |
| 서버 접속 PC | Git 쓰기 권한, Python 3.11 이상, 서버 연결용 scp 또는 별도 파일 전송 수단 | `receive`, `verify`, `publish` |
| 검토 PC | Git 읽기 권한과 Python 3.11 이상 | `list`, `pull`, `verify` |

세 곳 모두 이 저장소의 master에서 실행한다. 새로 받는 경우 아래처럼 코드 브랜치만 받는다. 기존 사본에서는 master에서 `git pull --ff-only origin master`를 쓴다. 아래 명령의 경로는 저장소 루트 기준이다. Windows에서는 WSL을 쓰거나 두 PC에서 `bash scripts/mahjong_wu.sh`를 `py -3.11 -m experiments.mahjong_wu`로 바꿀 수 있다. 결과를 옮기거나 요약을 보는 PC에는 PyTorch가 필요 없다.

```bash
git clone --single-branch -b master https://github.com/pivv/VLM-RL.git
cd VLM-RL
```

## 선택 사항 · CPU 노드에서 H100용 커널 미리 컴파일

CPU와 GPU 노드가 같은 사용자로 저장소를 공유한다면 CPU 노드에서 먼저 실행한다. GPU나 드라이버 없이 NVRTC로 H100용 바이너리를 만든다. 이 명령은 Python 3.10 이상에서 실행되며 PyTorch를 가져오지 않는다. 학습용 가상환경 경로가 끊겼다면 노드의 Python을 찾는다. CUDA 패키지가 없는 경우 pip로 전용 캐시 하위 디렉터리에 설치한다. `--check-only`는 설치를 건너뛴다.

```bash
git pull --ff-only origin master
bash scripts/mahjong_wu.sh precompile --arch 90
```

GPU 노드에서 캐시만 검증한 뒤 실행한다. 커널 소스나 컴파일 옵션이 바뀌면 다시 빌드한다. 아래 두 명령에 쓰는 캐시는 같은 위치여야 한다. 캐시가 없으면 학습을 시작하지 않는다.

```bash
bash scripts/mahjong_wu.sh precompile --arch 90 --check-only &&
WU_CUBIN_REQUIRED=1 bash scripts/mahjong_wu.sh launch 2 --arena --out /workspace/runs/wu-01
```

기본 경로는 저장소의 `.cache/wu-cubin-$UID`다. 체크아웃이 분리되어 있다면 양쪽에서 `WU_CUBIN_CACHE`를 같은 개인 전용 공유 디렉터리로 설정한다. 두 노드에서 출력된 UID와 캐시 경로, `sm90-*.cubin` 파일명을 비교한다. 같은 경로라도 노드별 로컬 디스크라면 파일이 공유되지 않는다. 셸과 Python 직접 실행이 같은 기본 디렉터리를 사용한다. CPU 설치 스크립트가 고정한 CCCL 13.0.85와 NVRTC 13.0.88 빌드는 GPU 노드의 NVRTC 설치 여부에 관계없이 먼저 검사한다. 다른 컴파일러를 쓴 경우에도 CPU 노드에서 `precompile --arch 90`을 다시 실행하면 기존 파일을 검증한 뒤 `*.build.json`에 빌드 버전과 체크섬을 기록한다. 기존 빌드만 허용하려면 CPU 명령 앞에 `WU_CUBIN_REQUIRED=1`을 붙인다. GPU에서는 이 기록으로 키를 재구성해 현재 소스와 옵션, 대상 아키텍처, 파일 체크섬을 모두 검사한다. 디렉터리를 옮길 때는 `.cubin`과 `.build.json`을 함께 복사한다. 같은 아키텍처의 임의 바이너리를 읽지 않는다. 패키지 설치를 별도로 관리한다면 양쪽에 `PYTHON_BIN`을 설정한다. 첫 컴파일 도중에는 10초마다 경과 시간과 PID를 표시한다. 대기 제한은 `WU_NVRTC_TIMEOUT`으로 설정하며 기본값은 900초다. 환경 변수를 지정하지 않으면 캐시가 없을 때 첫 프로세스가 한 번 컴파일한다. 캐시 검증은 실제 장치에서 실행하는 호환성 검사를 대체하지 않는다.

## 수집 최적화와 H100 두 장 속도 비교

학습 중에는 아래 명령으로 최근 저장이 끝난 일반 갱신 두 번과 아레나를 확인한다. 연습 갱신과 저장 중인 행은 집계에서 빠진다. GPU를 사용하지 않으며 출력 파일은 기본으로 `runs/wu-speed-시각.json`이다.

```bash
out=runs/wu-vrpo-6x128
bash scripts/mahjong_wu.sh compare-speed --out "$out" --wu-only --last 2
```

인터넷이 되는 CPU 노드에서 다음 명령을 한 번 실행한다. 학습 환경과 분리된 `runs/mahjax-cuda`에 의존성을 준비하고, [MahJax PPO 예제](https://github.com/nissymori/mahjax/blob/f4f1b8003878abdcd7ba842c568b557aa7ecb7e1/examples/ppo/ppo.py)의 소스 3개를 `runs/refs` 아래에 받아 체크섬을 확인한다. 별도 경로를 쓸 때는 두 노드 모두 `MAHJONG_JAX_VENV`를 동일하게 설정한다.

```bash
bash scripts/mahjong_wu.sh compare-speed --prepare --python-version 3.12
```

`--python-version`에는 GPU 노드의 Python 버전을 지정한다. 위 예시는 GPU 노드가 Python 3.12일 때 사용한다. 기존 가상환경이 있으면 Python 버전과 패키지 임포트를 확인한다. 설치가 필요하면 학습용 PyTorch와 분리된 `runs/mahjax-cuda/packages/python3.12`에 준비한다. CPU 노드에서 GPU 노드와 같은 버전의 Python을 실행할 수 없으면 대상 버전용 패키지만 설치한다. GPU 노드는 같은 버전의 인터프리터로 실행하며 `WU_JAX_PYTHON`으로 먼저 시도할 경로를 줄 수 있다. GPU 노드에서 `bash scripts/mahjong_wu.sh compare-speed --check-only --gpus 2`로 실제 JAX 임포트와 두 장치 인식을 검사할 수 있다.

학습이 멈춘 시점이나 빈 GPU 두 장에서 다음 명령을 실행한다. WU 학습 프로세스가 이미 두 장을 점유한 상태에서는 메모리 부족과 측정 간섭이 생길 수 있다. GPU 노드는 준비된 파일만 읽는다.

```bash
out=runs/wu-vrpo-6x128
bash scripts/mahjong_wu.sh compare-speed --out "$out" --gpus 2 --last 2 \
    --probe --report runs/wu-speed-before.json
```

빈 GPU 노드가 두 대 있고 각각 GPU가 두 장이라면 아래 세 명령으로 나눌 수 있다. 첫 두 명령은 동시에 실행할 수 있다. 같은 저장소와 `runs`를 공유하는 경우다. 같은 이름의 보고서가 있으면 기존 파일을 보존하고 새 이름에 `-2`, `-3`을 붙인다. 합칠 때는 각 실행 마지막에 출력된 파일명을 쓴다.

```bash
# 노드 A에서 MahJax 실행과 WU 저장 기록 비교
bash scripts/mahjong_wu.sh compare-speed --out runs/wu-vrpo-6x128 --gpus 2 --report runs/speed-jax.json

# 노드 B에서 WU 추론과 탁 배정만 측정
bash scripts/mahjong_wu.sh compare-speed --out runs/wu-vrpo-6x128 --gpus 2 --wu-only --probe --report runs/speed-wu.json

# 두 명령 완료 후 한 곳에서 GPU를 쓰지 않고 결과 합치기
bash scripts/mahjong_wu.sh compare-speed --out runs/wu-vrpo-6x128 --gpus 2 \
  --jax-result runs/speed-jax.json --probe-result runs/speed-wu.json --report runs/speed-combined.json
```

합칠 때 전체 시간의 기준은 그 시점에 저장된 최근 WU 일반 갱신이다. 각 노드의 원본 보고서에는 측정 시작 시점의 WU 갱신 번호와 설정이 남는다. 두 측정은 독립적이다. 한쪽이 실패해도 다른 쪽을 마저 실행하고 부분 결과를 남긴 뒤 종료 코드 1을 반환한다. `mahjax_error`와 `graph_probe_error`로 실패한 항목을 구별한다. 학습 폴더는 읽기만 한다.

WU 그래프 측정에 실패한 파일은 `--probe-result`에 사용할 수 없다. MahJax가 이미 성공했으면 빈 GPU 노드에서 아래 명령으로 WU 그래프만 다시 측정한다. 두 결과를 함께 담은 보고서가 자동으로 생성된다. `--report`를 생략하면 실행 시각을 파일명에 넣는다.

```bash
bash scripts/mahjong_wu.sh compare-speed --out runs/wu-vrpo-6x128 --gpus 2 --jax-result runs/speed-jax.json --probe
```

학습이 더 진행돼도 같은 구간을 다시 볼 수 있다. 아래 명령은 146회까지 저장된 마지막 일반 갱신 한 번을 기존 MahJax 결과와 비교한다. GPU를 사용하지 않는다. WU만 볼 때는 `--jax-result runs/speed-jax.json` 자리에 `--wu-only`를 쓴다.

```bash
bash scripts/mahjong_wu.sh compare-speed --out runs/wu-vrpo-6x128 \
    --through 146 --last 1 --jax-result runs/speed-jax.json
```

- WU는 기본적으로 완료된 최근 일반 갱신 두 번의 반장 수 합계를 두 갱신의 전체 시간 합계로 나눈다. 연습과 저장 전 갱신은 제외한다. 각 갱신의 화료·방총·유국 텐파이 비율은 해당 회차에서만 계산한다. 대국 종료 후 남은 PRISM 시간은 수집 시간에 포함된다.
- `학습기 기록`은 갱신을 저장한 학습기가 실행 시작 시 전달받은 커밋이다. 이 기록이 없는 과거 로그는 `run.json`의 실행 시각으로 추정한다. `train.log`에서 학습기 잠금 획득에 실패한 실행을 확인하면 추정 후보에서 제외한다. 학습 중 소스만 갱신해도 실행 중인 프로세스에 적용되지는 않는다. 그래프 사용 횟수는 실제 수집 계측값이며, 기록이 없으면 적용 여부를 확정할 수 없다.
- 대기열 가동률은 대기 지점이 남은 배정 시점마다 사용 중인 분기 슬롯 수를 합해 같은 시점의 전체 슬롯 수 합계로 나눈 값이다. 대국 종료 시 미투입 지점은 이후 PRISM에서 계속 처리한다. JSON에서 각 갱신의 장치, 최적화 설정, 본 대국·분기 스텝, PPO·롤인 행 수와 시간, 후속 타패, 메모리도 볼 수 있다.
- MahJax는 두 장에서 장치당 1,024탁, 256스텝, 전체 미니배치 2,048행으로 시작한다. `--tables`, `--steps`, `--minibatch`, `--repeats`로 바꿀 수 있다. 전체 갱신과 분리 실행은 동일한 초기 상태, 가중치와 난수에서 시작한다. 각 항목은 첫 실행을 따로 기록하고 이후 네 번의 중앙값을 표시한다. 환경은 원래 행동과 난수를 재사용해 보상과 종료를 대조한다. 추론은 저장된 관측을 사용해 행동 일치율을 기록한다. 분리 실행 시간은 각각 독립적으로 해석한다.
- 전체는 본 대국 100만 스텝당 시간으로 맞춘다. 수집은 분기 포함 100만 스텝당 시간도, 학습은 롤인을 포함한 100만 처리 행당 시간도 제공한다. MahJax의 단일 스텝과 WU의 의사결정·강제 행동 처리, 보조 목표, 완주 조건은 서로 다르다. 이 차이를 순수 구현 속도 차이로 해석하면 안 된다.
- `--probe`는 MahJax 프로세스가 종료된 뒤 두 GPU에서 각각 별도 WU 모델을 만든다. 같은 특수 행동 입력을 반복해 일반·연습·분기별 기존 추론과 CUDA Graph를 대조하고, 입력 순서를 바꿔 재사용 결과도 확인한다. 합성 탁 데이터로 배정 연산의 컴파일 전후 결과와 시간도 비교한다. 이 검사는 저장된 가중치나 실제 학습 진행도에 영향을 주지 않는다. `--wu-only --probe`로 따로 실행할 수 있다. `--probe-rows` 기본값은 512다.
- BF16에서는 공개 이력과 특수 행동의 토큰 수를 유지한다. 같은 행 구간에서 행동 목록, 점수 후보, 쯔모 전망의 폭은 달라도 최근 요청이 한 버퍼에 들어가면 캡처한다. 입력이 작아지면 남는 열을 비우고 실제 행동 수만큼만 반환한다. 계획한 버퍼가 기존 최대 행 수와 필드 폭을 곱한 한도를 넘으면 원본으로 추론한다. 이때 화면과 `compare-speed`에 한도를 먼저 초과한 항목을 표시한다. 선택지와 점수 후보를 잘라내지 않는다.
- 캡처할 때 원본과 모든 출력을 대조한다. BF16 패딩 오차가 크면 결과를 버리고 같은 묶음에서 이후 캡처는 원본 크기로만 시도한다. `--probe`는 같은 패딩 입력의 재생도 대조하고, 여유 열이 있는 그래프는 실제 선택지를 보존한 채 폭을 바꿔 다시 검증한다. 보고서의 `mode`는 측정 방식(`exact` 또는 `padded`), `verified_reuse_shape`는 폭을 바꿔 확인한 크기(미실시 시 null), `padding_rejection`은 패딩 제외 원인, `normal.q_max_abs_error`는 순서를 바꾼 입력의 Q 최대 절대 오차다. `compare-speed`와 `profile`은 최초 캡처와 후속 재사용을 구분하고, 패딩 제외와 반복 횟수 부족, 슬롯 및 메모리 부족을 표시한다.

별도 GPU 노드에서 아래 명령으로 가장 최근에 저장된 VRPO 가중치를 검사한다. 체크포인트를 임시 폴더에 복사하고 SHA-256을 대조한다. 기존 특수 행동 예제에 여섯 국의 중후반을 포함한 국면을 섞어 반복한다. 아래 1,041행은 수집 중 관측한 입력 크기로 1,280행까지 패딩한다. 실제 대국 중 그래프 재사용률과 속도는 학습 로그에서 따로 본다.

```bash
bash scripts/mahjong_wu.sh compare-speed --out runs/wu-vrpo-6x128 \
    --wu-only --gpus 2 --probe-latest --probe-rows 1041
```

검사에는 쯔모 확률을 5개 구간에 더하던 기존 방식과 35개 배분에서 직접 합산하는 방식이 모두 들어 있다. `쯔모 합산 기존`과 `쯔모 합산 고정`에서 같은 크기의 기본 추론 두 번, 그래프 두 번, 두 방식 간 차이를 각각 확인한다. 각 GPU의 `draw_comparison`에 쯔모 전망과 Actor의 최대 차이와 불일치 수가 남는다. 기존 방식에서도 차이가 재현되지 않으면 이 검사만으로 원인을 확정할 수 없다.

수집기에서는 새 그래프를 채택하기 전에 같은 크기에서 모든 출력을 대조한다. 불일치하면 기본 추론과 그래프를 각각 한 번 더 실행한 결과를 기록하고, 해당 수집이 끝날 때까지 기본 GPU 추론을 사용한다. `그래프 해제 후 기본 추론`은 전환 이후의 호출 수다. 패딩 검사를 통과하지 못한 그래프는 원본 크기로 재캡처하기 전에 해제한다. 캡처 중에만 파이썬의 순환 참조 수집을 잠시 멈춘다. 검사 도중 오류가 나면 속도 보고서의 `graph_probe_partial`에 GPU별로 완료한 항목과 확인된 첫 오류를 보존한다. 부분 결과는 `--probe-result`로 재사용할 수 없다.

`패딩 대조`는 그래프 없이 이전과 현재 행렬곱 설정에서 각각 원본과 패딩 결과를 비교한다. 그래프 수집기와 검사는 FP32 행렬곱에 최고 정밀도를 사용하고 BF16 행렬곱의 중간 합산 정밀도 축소를 끈다. BF16 Flash와 PPO 설정은 유지한다. `가변 입력 … 재사용 대조 통과`를 확인한다. `exact`만 나오면 원본 크기에서만 검증된 것이다. 실전 로그에서 `패딩 제외 후 원본 크기 대기`는 해당 묶음이나 같은 추론 모드의 패딩 시도가 제한돼 원본과 정확히 일치하는 크기를 기다린 횟수다. 본 대국과 Actor 단독 분기 추론의 패딩 실패 제한은 별도로 센다. `train.log`에 `WU BF16 패딩 결과 제외`와 함께 원본 크기, 캡처 크기, 첫 불일치 출력, 오차가 남는다.

기존 학습 명령 앞에 `WU_COLLECT_FAST=1`을 붙이면 수집 최적화를 적용한다. 아래 예시는 H100 두 장에서 VRPO를 재개하는 경우다. 1,041행 실측에서 패딩을 쓴 그래프가 일반 추론보다 느려서 그래프만 끈다. 저장된 학습 배치와 커리큘럼을 유지한다. 기존 CUDA 커널 소스가 같아도 PyTorch가 첫 사용 때 별도로 컴파일하는 시간이 든다.

기존 학습은 저장 직후 종료하고 `locks`에서 학습기 잠금 해제를 확인한다. 잠금 파일을 삭제하지 않는다. 아래 첫 명령은 학습과 저장 없이 두 반장에서 GPU 분기 진행과 롤인 로그확률을 대조한다. `compat`은 FP32를 사용하므로 BF16 처리량은 학습 중에 측정한다.

```bash
WU_CUBIN_REQUIRED=1 WU_COLLECT_JOIN_PRISM=1 WU_COLLECT_LIVE_CRITIC=1 \
    WU_COMPACT_VISIBILITY=1 WU_SHARED_MASK=1 WU_ROLLING_PREVIEW=1 \
    bash scripts/mahjong_wu.sh compat --tables 2 --rollin

WU_FAST=1 WU_COMPILE=0 WU_COLLECT_FAST=1 WU_COLLECT_GRAPH=0 WU_CUBIN_REQUIRED=1 \
    bash scripts/mahjong_wu.sh train-arena --gpus 2 --skip-checks --critic-mode vrpo \
    --ppo-microbatch 4096 --prism-batch 2048 --practice-prism-batch 4096 \
    --interval 10 --out runs/wu-vrpo-6x128
```

| 개별 설정 | 동작 |
|---|---|
| `WU_COLLECT_JOIN_PRISM` | 같은 정책으로 진행 중인 PRISM 묶음의 배정과 전이를 GPU에서 합친다. 각 지점의 반복별 패산을 행동 간에 공유하고 난수 상태와 정산은 분리한다. CPU는 묶음별 진행 수와 입력 크기를 받는다. 리그 상대가 있거나 장치 난수·후속 타패 동시 진행·입력 사전 준비가 꺼져 있으면 기존 경로를 쓴다. |
| `WU_COLLECT_LIVE_CRITIC` | VRPO 수집에서 본 대국, 분기, 후속 타패가 Actor를 공유할 때 본 대국 행만 Critic에 보낸다. 연습에도 적용한다. `WU_COLLECT_GRAPH=0`일 때 동작한다. |
| `WU_COLLECT_REFILL` | PRISM은 기본적으로 처음 두 묶음을 예산의 절반씩 시작한다. 본 대국 중 그다음 네 묶음은 1/4씩, 이후에는 약 1/3씩 채운다. 본 대국 종료 후 아직 시작하지 않은 지점만 남은 패산이 긴 순으로 묶는다. 후보·반복·패산·지점별 난수는 유지하며 배치와 롤인 저장 순서는 바뀔 수 있다. 분기 전용 추론은 기본 최대 2,048행까지 합친다. `분기 묶음 처리`는 추론을 함께 한 경우에도 독립적으로 진행한 묶음마다 한 번씩 센다. |
| `WU_COLLECT_GRAPH` | 반복된 입력 크기만 고정 슬롯에 복사해 추론을 재사용한다. 공개 재평가와 샘플링은 별도로 실행한다. 기본 4회 관찰 후 최대 4개를 보관한다. 본 대국 종료 시 Critic을 포함한 슬롯을 해제해 PRISM 추론에 공간을 내주고, 수집 종료 시 나머지를 해제한다. 크기 초과 시 기존 추론을 사용한다. |
| `WU_COLLECT_COMPILE` | 일반 탁 갱신, 분기 종료 판정, 후속 타패 배정의 텐서 연산을 각각 컴파일한다. 가변 배치 조립, 호스트 보고와 루프 제어는 그대로 유지한다. |
| `WU_COLLECT_GC` | 전용 수집기에서 시작 전 오래된 순환 참조를 정리하고 수집 중 GC 빈도를 낮춘다. 수집이 끝나면 원래 임계값으로 복구한다. |

개별 설정에 0 또는 1을 지정하면 묶음 설정보다 먼저 적용된다. 기본은 모두 끔이다. `WU_COLLECT_STRICT=1`은 캡처 실패나 대조 불일치, 컴파일 실패를 오류로 보고한다. 일반 모드에서는 지원하지 않는 경로를 원래 연산으로 전환하고 횟수를 남긴다. `--probe`는 엄격한 검사를 사용한다.

`WU_FAST=1`은 공개 정보 재평가의 두 입력 개수를 예측기 실행과 겹쳐 받는 `WU_COMPACT_VISIBILITY`, QKV를 함께 처리하는 `WU_PACKED_QKV`, 어텐션 헤드 간 마스크 공유를 쓰는 `WU_SHARED_MASK`, 손실 기여가 0인 동률 롤인 행의 재계산을 건너뛰는 `WU_SKIP_TIES`를 켠다. 각 항목에 0을 지정해 따로 끌 수 있다. 동률 행도 롤인 보관, 통계, 정규화와 갱신별 원래 분모에 포함한다. 배치 구성과 부동소수점 연산 순서가 바뀌므로 BF16에서 매 선택이 같다는 보장은 없다.

`PRISM …묶음 → …회 배정`은 여러 묶음을 한꺼번에 처리한 횟수다. 전이 보고 절감량은 분기별로 전송하던 원본 보고 크기이며 별도의 배정 요약과 정산 전송은 포함하지 않는다. 이 경로의 `native.prism_device_steps`는 분기의 실제 전이 수다. `native.draws` 등 개별 전이 디버그 카운터는 CPU에서 보고를 풀어 보는 행만 센다.

새 버전으로 일반 갱신 두 번을 저장한 뒤 310회와 비교한다. GPU를 점유하지 않는다. 다른 실험에서는 이전 일반 갱신 번호로 바꾼다. 갱신 번호, 버전과 반장 수를 함께 확인하고 분기 포함 스텝당 수집 속도와 롤인 포함 행당 PPO 속도도 비교한다. 기존 MahJax 실측을 함께 보려면 `--wu-only` 자리에 `--jax-result runs/speed-jax.json`을 넣는다.

```bash
bash scripts/mahjong_wu.sh compare-speed --out runs/wu-vrpo-6x128 \
    --baseline-update 310 --last 2 --wu-only
```

## 1. 서버에서 시작 또는 재개

새 CUDA 실행은 무작위 초기화로 시작한다. `--out`은 실험별로 다른 영속 경로를 쓴다. API 키와 기존 모델은 필요 없다. 첫 실행은 `.venv-cuda`를 만들고 PyTorch CUDA 13 및 `.[wt-cuda]`를 설치한다. Linux에서 `git`, Python 3.11 이상, `venv`, C++17 컴파일러, 호환 드라이버와 패키지 다운로드 경로를 준비한다. `PYTHON_BIN`을 지정하면 설치는 직접 관리한다. `plan`은 Python 표준 라이브러리만 필요하다.

```bash
git pull --ff-only origin master
nvidia-smi -L
bash scripts/mahjong_wu.sh plan --gpus 2
bash scripts/mahjong_wu.sh launch 2 --out /workspace/runs/wu-01
```

`launch 2`는 먼저 CUDA에서 8탁 320턴을 대조하고 GPU 2장으로 수집·보상·예측 정답과 연습 전송을 검사한다. 이어 두 반장으로 PRISM 순차 실행과 병행 실행을 대조한다. 세 검사를 모두 통과해야 같은 GPU 수로 학습을 시작하거나 재개한다. 검사에는 기본 WU 모델을 사용하며 학습 경로에서 지정한 모델 설정을 다시 검사한다. 8장을 쓸 때는 `launch 8`을 쓴다. 최종 대결도 원하면 상대를 미리 준비한 뒤 `launch 2 --arena --out /workspace/runs/wu-01`을 쓴다. 기존 `train`은 이 세 단계의 추가 검사 없이 기본 사전 검사부터 시작한다.

`[1/4]`에서 오래 걸리면 마지막 단계명을 확인한다. Python 환경과 패키지 검사, 모듈 로드, CUDA 장치 확인, 모델 배치, 커널 준비, 특수 행동 검사, 대국 전이 순으로 진행한다. 장치 확인부터 한 단계가 90초 이상 걸리면 표준 오류에 Python 호출 위치를 한 번 출력한다. 프로세스는 계속 실행된다. 이미 호환성 검사를 통과한 환경에서 학습 전 입력 검사와 새 실행의 E2E 검사를 유지하려면 `launch 2 --arena` 대신 `train-arena --gpus 2`를 쓴다.

이미 검사를 마친 환경에서 다시 시작할 때는 `--skip-checks`로 1~3단계와 학습 직전의 행렬 연산, 입력 대조, 모델 순전파 검사를 한 번 생략할 수 있다. GPU 수와 저장된 설정의 일치 여부는 계속 확인한다. `train`과 `train-arena`에서도 같은 옵션을 쓸 수 있다. 다음 실행에는 이 옵션을 다시 지정하지 않으면 기본 검사를 수행한다.

```bash
WU_CUBIN_REQUIRED=1 WU_DDP=1 WU_ROLLING_PREVIEW=1 \
  bash scripts/mahjong_wu.sh launch 2 --arena --skip-checks \
  --critic-mode vrpo --ppo-microbatch 2048 --out runs/wu-vrpo-01
```

초기 커밋 `a2710ab`에 머물러 있고 이미 채워진 로컬 파일 때문에 pull이 멈췄다면 로컬에서 `bash scripts/mahjong_wu_sync.sh`를 한 번 실행한다. 임시 Git 인덱스로 원격 버전의 모든 추적 파일이 일치하는지 검사한다. 일치할 때만 작업 파일은 그대로 두고 인덱스와 브랜치를 맞춘다. 다른 파일이 있으면 목록을 출력하고 중단한다.

설치와 초기 저장만 먼저 확인하려면 위 학습 명령 끝에 `--until 0`을 추가한다. 이후 같은 명령에서 이 옵션을 빼면 계속된다. `--until 1`은 일반 대국 첫 묶음 전체를 수집하고 학습한다. 긴 실행은 tmux 안에서 시작하고 로그는 같은 폴더에서 확인한다.

| 새 실행 | 장당 최대 일반 탁 | 장당 최대 연습 탁 | 단일 국 연습 | 일반 반장 |
|---|---:|---:|---:|---:|
| `--gpus 2` | 1,024 | 512 | 912,000 | 204,800 |
| `--gpus 8` | 256 | 128 | 912,000 | 204,800 |
| `--gpus 8 --tables-per-gpu 1024 --drill-multiplier 10` | 1,024 | 512 | 9,120,000 | 204,800 |

장치 수를 생략하면 보이는 GPU 중 최대 8장을 사용한다. 위 첫 두 설정은 같은 갱신 일정으로 비교한다. `--tables-per-gpu`는 256, 512, 1,024 중 선택한다. 동시 탁을 늘리면 호스트 RAM과 디스크 요구량이 커지고 한 정책으로 수집하는 양과 갱신 간격도 달라진다. H100의 처리량과 메모리 상한은 실측이 필요하다. `--profile small`은 기존 388회 갱신 설정(연습 9,120국, 일반 1,024반장, 최대 두 장)이다.

### 진행 중인 실험에서 연습과 PRISM 병렬도 조절

H100 두 장으로 이미 검사를 통과한 실험을 재개하는 예시다. 실행 중인 프로세스에는 적용되지 않는다. 동일한 출력 폴더에서 마지막으로 저장된 갱신 다음부터 적용한다.

```bash
WU_FAST=1 WU_COMPILE=0 WU_CUBIN_REQUIRED=1 WU_PRISM_OVERLAP=1 \
bash scripts/mahjong_wu.sh train-arena --gpus 2 --skip-checks \
  --critic-mode vrpo --interval 10 --practice-prism-batch 4096 \
  --out runs/wu-vrpo-6x128
```

- `--practice-pack 4`는 같은 단계의 일반 대국 사이에서 같은 종류의 연습을 최대 4묶음까지 한 정책으로 수집한다. 연습 912,000국과 일반 204,800반장, 일반 대국 시드, 일반 반장 기준 학습률과 평가 시점을 유지한다. 남은 연습의 순서와 시드 배정은 달라질 수 있고, 새 정책으로 수집하기까지의 간격이 길어져 전체 저장 횟수가 줄어든다. 최초 기본값은 1이다. 저장된 설정은 다음 재개 때도 유지된다.
- `--practice-tables-per-gpu 1024`는 GPU마다 최대 1,024국을 진행한다. 예를 들어 역 480국을 네 번 모으면 1,920국 중 1,024국을 시작한 뒤 정산된 수만큼 GPU에서 새 국을 투입한다. 대기 중인 배패와 수집한 학습 데이터도 메모리를 쓴다. 0은 해당 묶음 전체를 시작한다.
- `--normal-tables-per-gpu`는 이미 정해진 일반 반장 수 안에서 동시에 진행할 상한이다. 0이면 전부 시작한다. 1,024반장 중 896탁으로 시작하면 반장이 끝날 때마다 대기 중인 반장을 넣는다. 갱신별 반장 수와 시드는 유지한다.
- `--practice-prism-batch`는 연습, `--prism-batch`는 일반 대국의 GPU당 동시 분기 한도다. 기본은 각각 1,024다. 행동 세 가지를 두 번씩 비교하면 한 지점이 여섯 분기를 쓴다. 위 예시는 저장된 PPO와 일반 대국 설정을 유지하며 연습의 한도만 늘린다. 연습 중 메모리나 시간이 늘면 2,048로 되돌릴 수 있다.
- `WU_PRISM_OVERLAP=1`이 기본이다. 동시 추론 시 같은 정책으로 수집하는 동안 먼저 끝난 반장의 분기를 진행 중인 다른 반장과 함께 추론한다. 첫 두 묶음은 각각 동시 분기 한도의 절반, 이후에는 약 1/3을 목표로 빈자리를 채운다. 종료 직전에는 작은 묶음도 투입한다. 정산 대기 상태까지 최대 8묶음, 분기 한도의 두 배까지 보관한다. 비교 행동과 반복 횟수, 공통 패산, 해당 국 한정 롤인은 유지한다.
- 본 대국 종료 후 남은 분기를 진행하면서 별도 CUDA 스트림에서 본 대국 보상과 VRPO 목표값, 상대 예측 라벨을 준비한다. 분기와 목표값 준비가 모두 끝나야 정책을 갱신한다. `WU_PRISM_OVERLAP=0`으로 이전 배정 방식을 비교할 수 있다.

화면에서 `분기 배정`과 `직전 분기`로 대기 중 가동률과 대국 종료 후 소요 시간을 확인한다. `추론/배치`는 수집 단계의 예측기와 Actor, Critic 시간을 보여준다. DDP의 `학습 표본`은 첫 optimizer 갱신부터 16회 간격으로 기본 순전파 내부와 예측 손실 계산을 잰다. 이 시간은 기존 순전파와 손실에 이미 포함된다. 예측 손실에는 진단 계산이 포함되며 역전파와 DDP 통신은 함께 표시한다. 완료된 이벤트만 읽으므로 표본을 기다리기 위한 동기화는 없다. `bash scripts/mahjong_wu.sh profile --out runs/wu-vrpo-6x128 --last 20`으로 저장된 구간을 비교한다.

### H100 8장으로 FTT를 시작하고 2장에서 이어서 학습하기

새 `ftt`의 기본 폴더는 `runs/wu-ftt-192-ron`이다. 기존 `runs/wu-ftt-events`를 지정하면 저장된 구조와 학습 설정을 이어 쓴다. 새 구조를 실험할 때는 별도 폴더를 쓴다.

Actor는 6층·폭 192에 2층 뒤 게이트, 중앙 Critic은 4층·폭 192에 1층 뒤 게이트를 쓴다. 상대 예측기는 공개 이력 1층(폭 192) 뒤에 자리별 34종과 공개 이력을 결합해 3층(폭 32)을 더 통과한다. 쯔모 표현 폭은 24다. 총 파라미터는 4,464,046개다.

- Actor와 예측기는 자리별로 각 패종이 상가에서 나왔는지, 다른 두 사람에게서 나왔는지 본다. 누가 가져간 패도 타패 이력에 남는다. 해당 자리의 리치 전에 아무도 가져가지 않고 통과한 이력은 출처별로 따로 표시한다. 자패도 포함한다. 실제로 울 수 있었는지는 입력하지 않는다.
- 상대 세 자리의 패종별 잔여 장수는 공개된 패와 내 손패를 모두 뺀다. 공개 관점의 내 자리에는 공개된 패만 뺀다. 예측기에는 손패 토큰을 별도로 넣지 않고 타패 후보별 론·울기 점수는 해당 상대의 패종 표현에서 읽는다. 적5와 일반 5는 대기와 론 가능성을 공유하고 타점 계산에서는 구별한다. Actor는 계속 내 손패를 본다.
- 일반 대국의 비리치 텐파이 상대에 대한 미확인패 대기와, 리치 여부에 관계없이 미확인 타패 후보의 론 손실에 각각 상대 가중치 1.5를 준다. 항목별 가중치 합으로 나눈다. 텐파이 여부의 손실은 유지한다. 같은 상대에게 론 가능한 패와 피할 수 있는 패가 모두 있을 때 미확인 후보끼리 비교하는 순위 손실을 0.2배 더한다. 연습 중에는 예측기를 고정한다.
- `status --predictor`는 비리치 텐파이와 미확인패 성능을 분리한다. 손패 내 AUC는 같은 국면과 상대에서 론 가능패와 회피패를 구별한 정도다. 최저 위험 선택 시 론 가능률은 미확인 후보가 두 개 이상인 경우를 세고 동률은 균등 분배한다. 훈련 중 표본이므로 외부 상대 평가는 아레나 기록을 사용한다.
- 비교 실험마다 새 폴더를 사용한다. `--no-reader-counts-only`는 손패 토큰을 다시 넣고, `--hand-ron`은 손패 토큰과 상대 패종을 결합해 론 점수를 추가 보정한다. `--wu-defense-weight 1 --wu-ron-pair-weight 0`은 두 손실 변경을 끈다. `--wu-predictor-lr-factor 0.5`는 상대 예측기의 초기 학습률만 0.0002에서 0.0001로 낮춘다.

FTT는 시드별로 약 절반의 반장에서 만수와 통수를 교환한다. 적5와 도라 표시패를 포함한 물리 패산 전체에 배패 전에 적용한다. 녹일색에는 삭수 2·3·4·6·8과 발만 쓸 수 있으므로 삭수는 고정한다. PPO에는 실제로 플레이한 버전만 들어간다.

일반 대국 다섯 번째 갱신부터 수비 PRISM과 내 자리 Q 순위를 사용한다. 8장으로 시작하면 일반 19,200반장 이후 43회차부터다. 연습은 이 횟수에서 제외한다. 타패 후보 확장 시 최초 비교 두 행동을 유지하고 Q 상위 세 패종에서 중복을 빼고 추가한다. Q가 없으면 Actor 순위를 쓴다. 빈자리는 손패 변화 규칙 또는 일부 국면에서 오라클 회피패로 채우고 여분이 있으면 10% 확률로 한 패를 더 뽑는다. 아레나와 연습에서는 일반 학습용 예측 가림·확신도 변경·대기 교환을 끈다.

일반 대국은 GPU당 최대 1,024탁이다. 일반 PPO는 최대 8,192행으로 갱신하며 순전파 한 번에 GPU당 평균 최대 1,024행을 처리한다. 8장에서는 합계 최대 8,192행, 2장에서는 최대 2,048행씩 처리하고 기울기를 누적한다.

```bash
bash scripts/mahjong_wu.sh ftt plan --gpus 8
bash scripts/mahjong_wu.sh ftt 204800 --gpus 8 --out runs/wu-ftt-192-ron --skip-e2e
```

`--skip-e2e`는 임시 폴더 학습을 생략하고 입력과 모델 순전파는 검사한다. 첫 목표는 기본 204,800반장이다. 계속 8장을 쓰면 105회(54,400반장), 111회(102,400반장), 124회(204,800반장)에 MahJax와 각각 64반장씩 대결한다. 111회에서 계속 학습하고 124회에서 저장 후 정지한다.

진행 화면의 2,297회는 8장으로 시작한 1,800만 반장 전체 계획의 갱신 수다. 회복용 저장은 최근 두 갱신을 남기고 아레나 시점에는 별도 가중치도 보관한다. `bash scripts/mahjong_wu.sh profile --out runs/wu-ftt-192-ron --last 20`의 ‘모델 저장’은 시간 기록이 있는 갱신끼리 저장 시간의 합을 갱신 시간의 합으로 나눈다. 가중치 내보내기와 복구 파일 쓰기·해시를 포함하며 이후의 지표·매니페스트 게시와 과거 파일 정리는 제외한다.

이 버전의 `ftt`로 새로 시작한 실행은 마지막 확정 저장부터 GPU 수를 바꿀 수 있다. Adam, 난수 상태와 진행 위치가 있는 **실행 폴더 전체**를 유지한다. 기존 실행을 종료하고 `locks`로 잠금 해제를 확인한 뒤 같은 명령에서 `--gpus`만 바꾼다. 완료한 구간은 유지하고 남은 묶음을 다시 나누므로 이후 저장 번호와 학습 결과는 달라질 수 있다. 이전 고정 구성으로 만든 실행은 원래 GPU 수를 유지한다.

```bash
bash scripts/mahjong_wu.sh locks --out runs/wu-ftt-192-ron
bash scripts/mahjong_wu.sh ftt 204800 --gpus 2 --out runs/wu-ftt-192-ron --skip-e2e
bash scripts/mahjong_wu.sh status --out runs/wu-ftt-192-ron --predictor
```

`ftt` 뒤 숫자는 이번 실행에서 도달할 누적 일반 반장 수다. 묶음 중간의 목표는 해당 묶음을 마치고 정지한다. `ftt 18000000`으로 전체 계획을 마칠 수 있다. 직접 `train` 또는 `train-arena`를 쓸 때는 첫 실행부터 전체 길이를 `--wu-matches 18000000`으로 지정하고, 실행마다 `--until-matches`만 변경한다. 기본 전체 길이는 204,800반장이다. 정지 지점을 바꿔도 학습률 시계와 연습 순서는 유지된다.

### 학습률과 CUDA 사전 검사

새 대규모 VRPO는 `--wu-lr ftt`를 기본으로 쓴다. [Mikiri 공개 설명](https://github.com/nanomena/mikiri/blob/v2613/README.md#L15-L19)은 마작 학습이 FTT 기본 설정과 유사하다고 밝힌다. WU는 [FTT 부록 C의 식 C.3](https://arxiv.org/pdf/2611.35759#page=19)을 누적 일반 반장 수에 적용한다. [MahJax 공개 모델의 약 1,800만 대국](https://huggingface.co/nissymorimori/mahjax-baselines)을 참고해 기준 길이 `--wu-lr-horizon`을 18,000,000으로 두었다.

일반 450만 반장까지 학습률은 0.0002, PPO 클립은 0.2다. 그 뒤에는 `f = 4,500,000 / 누적 일반 반장`으로 두고 Actor와 예측기 학습률, 클립에 f를 곱한다. Critic 학습률에는 √f를 곱한다. 연습은 시계를 진행시키지 않고 VRPO Critic 학습률에 0.1을 추가로 곱한다. WU의 Adam과 PRISM을 유지하고 엔트로피 계수는 기준 길이 동안 0.03에서 0.005로 선형 감소한다. 기존 실행은 저장된 일정을 따른다. `--wu-lr matches`는 일반 반장 기준으로 0.0003에서 0.00003까지 선형 감소한다.

입력 검사에서 CUDA 오류 222를 만났다면 코드를 갱신하고 같은 명령을 다시 실행한다. WU는 각 GPU에 맞는 CUBIN을 만들어 로드하고, 시작할 때 GPU별로 일반 타패, 울기와 대기 변화 국면의 입력을 원본 인코더와 대조한다. 검사 도중 실패하면 학습을 시작하지 않는다. 피처 커널에 문제가 남으면 아래처럼 모델은 GPU에 두고 피처 계산과 탁 전이를 CPU용 C++ 커널로 전환할 수 있다. 이 설정은 재개 시 유지되며 `--features cuda`로 복원한다.

```bash
bash scripts/mahjong_wu.sh train --gpus 2 --out /workspace/runs/wu-01 --features cpu
```

### 첫 갱신의 지표 기록 실패 복구

첫 PPO 갱신이 끝난 뒤 `metrics.jsonl`에 쓰는 도중 중단되어 `commit-0000.json`과 `recovery-0001.pt`만 있고 `commit-0001.json`이 없다면, 같은 실행 명령에 `--recover-unlogged`를 추가한다. 원래의 `--out`을 유지한다. 이 옵션은 보조 리플레이가 꺼진 대규모 WU의 첫 갱신에 한해 사용한다. 일반적인 재시작에서는 완료 표시가 있는 저장만 사용한다.

복구 과정은 저장 파일의 CRC와 초기 설정, 모델 구성, 옵티마이저, GRP 대국 수를 확인한다. 기존 가중치를 다시 쓰지 않는다. 첫 갱신의 대국 수는 GRP에서 가져오고 경과 시간은 파일 시간 차이로 추정한다. 손실과 상세 통계는 `metrics_incomplete`로 누락을 표시한다. 검증 실패 시 해당 파일을 덮어쓰지 않고 중단한다.

### 시작 전 작은 학습 검사

새 대규모 실행은 입력 검사를 통과한 뒤 본 학습을 시작하기 전에 E2E 검사를 자동으로 실행한다. 기존 실행 재개, `--until 0`, `--skip-checks`, `--skip-e2e`에서는 생략한다. `--skip-e2e`는 장치·입력·순전파 검사를 유지하고 임시 학습과 저장·복구 검사만 생략한다. `launch` 앞 세 검사는 그대로 실행된다. `train-arena`로 바로 시작하는 예시는 아래와 같다.

```bash
WU_FAST=1 WU_CUBIN_REQUIRED=1 bash scripts/mahjong_wu.sh train-arena --gpus 2 \
  --skip-e2e --critic-mode vrpo --ppo-microbatch 4096 --interval 10 --out runs/wu-vrpo-6x128
```

프로세스 목록에 `experiments.mahjong_fleet train`이 보이면 이미 본 학습에 들어간 상태다. 이때는 `status --out runs/wu-vrpo-6x128 --sample 15`와 `train.log`에서 PPO 진행을 확인한다. 새 실행에서 첫 그래프 컴파일을 제외하고 싶으면 `WU_COMPILE=0`을 함께 지정한다. BF16, FlashAttention, DDP 설정은 유지된다.

아래 명령으로 검사만 실행할 수도 있다. 실제 사용할 모델 옵션과 최적화 환경 변수를 그대로 준다.

```bash
WU_FAST=1 WU_CUBIN_REQUIRED=1 bash scripts/mahjong_wu.sh e2e --gpus 2 --critic-mode vrpo --ppo-microbatch 2048
bash scripts/mahjong_wu.sh e2e --device cpu --critic-mode vrpo --ppo-microbatch 128
```

수집기마다 일반 1반장, 전체 역 연습 12국을 진행한다. 후반 PRISM 선별과 TEMPO를 첫 갱신부터 켜서 분기와 Q 기록도 검사한다. 일반·연습 각각의 실제 PPO 갱신과 JSONL 기록을 마친 뒤 체크포인트에서 모델과 Adam을 다시 읽고 유한성을 검사한다. 마지막으로 압축 분석 파일의 두 기록과 원본을 대조한다. 임시 폴더는 종료할 때 지운다. 15초마다 진행 단계를 표시한다. 검사 중에는 본 학습 데이터와 가중치를 사용하지 않는다. 큰 배치의 메모리 한계, 장기 GRP 전환, 전체 상대 대결은 이 검사 범위 밖이다.

### 아키텍처 비교

```bash
bash scripts/mahjong_wu.sh train --gpus 2 --out /workspace/runs/wu-02 \
  --actor-width 128 --actor-layers 6 --critic-width 128 --critic-layers 6 \
  --predictor-width 128 --predictor-layers 2 --reader-width 32 --reader-layers 2 \
  --draw-width 24 --draw-gate-layer 2
```

이 예시는 새 기본값인 6층과 2층 직후 게이트를 명시한다. `--critic-draw-gate-layer`는 Critic만 따로 지정한다. 각 게이트 뒤에는 최소 한 층이 남아야 한다. 폭은 4헤드에 맞게 4의 배수로 지정한다. Actor와 Critic은 각자 전체 Transformer 층수와 폭을 지정하고, 입출력 피처와 헤드는 128차원이다. 예측기는 공개 인코더의 폭과 깊이, 34패종과 손패를 함께 읽는 층의 폭(`--reader-width`)과 깊이(`--reader-layers`)를 바꿀 수 있다. 다음 쯔모별 내부 표현 폭(`--draw-width`)은 별도다.

재개할 때 `--out`만 지정하면 기존 설정을 읽는다. 수집 분할 수는 고정하며 GPU가 적어져도 이어서 수집할 수 있다. 저장이 끝나지 않은 갱신은 다시 수집한다. 저장한 가중치, 옵티마이저, 리그, 리플레이, GRP, 난수 상태와 희귀 역 통계가 복구된다. 코드와 레시피를 실행 중에 변경하지 않는다. [여러 노드와 복구](mahjong-wt-fleet.md)

### 일정과 저장

새 FTT 계획의 `--wu-curriculum spiral`은 처음 다섯 구간마다 모든 과제를 섞어 182,400국씩 연습한다. 일반 반장 수와 연습 총량은 아래의 기존 `--wu-curriculum phased`와 같다. 54,400반장 이후에는 일반 대국만 진행한다.

텐파이·1샨텐 연습과 일부 역만을 포함한 텐파이 형태의 역 연습은 후반으로 갈수록 시작 샨텐을 높인다. 첫 순환은 원래 난이도로 시작한다. 마지막 순환은 원래 난이도 25%, +1샨텐 25%, +2샨텐 50%를 목표로 무작위 추출한다. 형태를 유지할 수 없으면 원래 패를 사용한다. 울기 제시와 지정 역 목록은 유지한다. 실제 시작 분포는 `practice_start.shanten_N`에 기록한다.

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

학습을 실행하기 전에 다음 명령으로 PPO만 비교할 수 있다.

```bash
bash scripts/mahjong_wu.sh ppo-speed --gpus 2 --microbatches 256 512 1024
```

CPU에서 시드 1222로 동풍전 한 판을 생성하고 실제 입력과 라벨을 반복한다. 각 설정에서 예열 후 초기 가중치와 Adam을 재설정하고, GAE부터 역전파와 갱신까지 측정한다. 기본 비교는 기존 복제 방식, GPU 한 장, GPU 두 장에 복제본을 누적하는 방식 순이다. `--steps 3`으로 측정 갱신 횟수를 늘릴 수 있다. `--skip-baseline`은 앞의 두 비교를 건너뛴다. 결과나 체크포인트를 쓰지 않는다. PRISM 쌍과 전체 수집 데이터의 메모리를 제외하며 입력 패딩도 실제 대규모 학습과 다르므로 최대 배치를 결정할 때 여유를 둔다.

두 장에서 반장과 PRISM 라벨을 포함하고 GPU별로 24 GiB를 점유한 상태에서 두 가지 학습 방식을 비교할 수 있다.

```bash
bash scripts/mahjong_wu.sh ppo-speed --gpus 2 --matches 1 --resident-mib 24576 --ddp --skip-baseline --microbatches 2048 4096 --steps 3
```

CPU가 생성한 실제 반장을 양쪽에 같은 길이로 반복한다. 최대 할당량에 지정한 점유분이 포함된다. 전체 수집의 입력 폭, 단편화, 타 프로세스와 실제 IPC 비용은 별도로 확인한다. DDP는 GPU별 독립 프로세스와 NCCL을 사용하고 누적 중에는 마지막 역전파에서 기울기를 통합한다. 프로세스 시작과 예열은 시간에서 제외하고 가장 늦은 프로세스를 기준으로 처리량을 계산한다. 이 비교에서 각 프로세스는 자체 라벨 마스크로 보조 손실을 정규화한다. 실제 학습기의 불균등한 자료 분배까지 검증하는 실험은 아니다.

GPU당 수집기 하나를 두고 단일 학습기가 PPO 순전파와 역전파를 여러 GPU로 분산한다. 256스텝마다 좌석별 GAE를 나누고 다음 같은 좌석 가치로 부트스트랩한다. 수집 정책은 반장과 PRISM 분기 평가가 끝날 때까지 고정한다. 새 대규모 실행의 일반 PPO는 최대 8,192행씩 한 번, 연습은 최대 2,048행씩 두 번 학습한다. 순전파 한 번의 전체 행 수는 별도로 제한한다. PRISM은 수집기별 최대 1,024개 분기를 한 묶음으로 평가한다.

### 자체 마작 엔진과 CUDA 처리 범위

WU 서버 학습은 자체 엔진을 사용한다. 일반 대국, 합성 연습, PRISM 모두 같은 타패 처리 코드를 쓴다. MahJax와의 비교는 별도 [실험 경로](mahjong-jax.md)에서만 실행한다. 과거에 명시적으로 `--jax-tables`를 사용했던 실행은 그 당시 리비전에서 재개한다. 기본 설정으로 시작한 기존 WU 실행은 같은 폴더에서 재개한다.

| 작업 | CUDA 학습에서의 위치 |
|---|---|
| 일반 타패 및 울기 후 타패 | 공개 이력, 손패, 물리 행동, 샨텐, 안전패, 역 경로와 34종 쯔모를 CUDA에서 조립한다. 장치 IPC를 쓰면 PPO 입력은 수집 장치에 보관한다. 비교·기록에 필요한 일부 사본과 전이 보고는 호스트에서도 읽는다. |
| 치·펑·깡과 패스 | 치·펑은 합법적인 후속 타패별로 계산한다. 기존 Actor의 탐욕 선택으로 해당 행만 가져온다. 타가 타패에 패스하면 현재 손패를 유지한다. 안깡·가깡·대명깡은 타패 없이 영상패를 고려한다. 같은 종류의 실물 사본은 중복 선택을 막고 적도라는 구분한다. |
| 텐파이·리치·화료 등 | 가변 길이 후보만 모아 CUDA에서 론·쯔모, 적도라, 대기 형태, 일발·영상개화, 리치·다마의 점수 및 순위 차이를 계산한다. 장치 수집 경로에서 GPU가 선택한 후속 타패의 계산 결과를 본 추론 입력에 직접 연결한다. CPU는 보고 수신 후 기록용 식별자를 연결한다. 공개 정보가 불완전한 외부 국면은 원본 계산을 쓸 수 있다. |
| 패산과 배패 | CUDA에서 탁별로 패산을 섞고 NumPy와 같은 난수 상태로 전진한다. CPU는 복원용 패산 사본을 유지하고 특수 연습의 시작 국면과 배패 변환을 만든다. 일반 대국은 배패부터, 연습은 첫 학습 결정부터 새 탁을 쓴다. |
| 탁 전이 | CUDA의 `wu_tables`가 손패·부로·대기·후리텐, 응답 큐, 리치 공탁, 쯔모와 도라 위치, 점수, 연장과 종국을 관리한다. 한 탁에 한 워프를 할당한다. 행동을 적용한 뒤 다음 합법 행동 목록이나 국 종료까지 진행한다. |
| 화료와 정산 | 화료 제안에는 공개 도라와 단독 화료 시 지급액을 쓴다. CUDA에서 모든 론 응답을 받은 뒤 복수 론, 우라도라, 책임지불 및 실제 지급액을 확정한다. 유국도 같은 탁에서 정산한다. |
| 관측과 학습 정답 | `wu_count_jobs`와 `wu_expand_jobs`가 각 탁의 상태를 읽어 합법 행동, 후속 타패와 중복 패를 처리한다. `wu_price_jobs`가 채점할 행을 만든다. `wu_public`과 `wu_forms`가 현재 좌석의 패와 공개 기록에서 입력을 만든다. 같은 물리 패가 버림패에서 부로로 이동해도 잔여 장수에서 한 번만 뺀다. `wu_labels`는 별도 출력에 상대의 실제 패, 텐파이·대기, 방총 가능 여부, 지급액과 순위 변화, 열린 손패의 역 가능 여부를 기록한다. 장치 IPC를 쓰면 일반 대국의 wu_record와 wu_resolve가 후속 타패, 울기와 국 종료에 확정되는 예측 정답도 장치에서 연결한다. 집중 연습과 분기에서는 상대 손패 정답을 만들지 않는다. |
| PRISM | `wu_prism`이 타패·리치·울기 비교, 수비와 위험도 오판, 유효패 차이, 역 접근, 텐파이 해제와 대기 변화 후보를 만든다. 일반 대국은 `wu_select_roots`가 탁별 난수와 우선순위를 유지해 후보를 추첨·교체하고 마지막 국의 화료 기회를 별도 보존한다. `wu_special_step`이 수비·리치·희귀역·대기 변화 후보를 유지하고 `wu_special_close`가 정산을 반영해 추가 후보를 확정하고 중복을 제거한다. 선택 직전의 탁을 장치에 복제하고 미공개 패산을 시행별로 섞는다. 한 쌍은 같은 패산을 독립적인 커서로 읽는다. 일반 대국과 같은 커널이 각 분기를 진행한다. |
| 기록 | 새 대규모 WU에서는 예측기 장기 리플레이를 기본으로 끈다. 선택적으로 켜면 일반 대국의 라벨을 CPU에서 모아 PPO와 겹쳐 압축하고 추출·저장 전에 갱신을 완료한다. 체크포인트와 복구 기록은 CPU가 관리한다. |
| 추론 및 학습 | GPU에서 예측기, Actor, Critic, 행동 샘플링, 좌석·분기별 GAE, PPO 및 보조 손실을 계산한다. 로컬 장치 IPC에서는 수집 시 입력과 정답을 GPU에 유지하고 섞인 미니배치의 행을 학습 장치로 모은다. 다른 경로는 CPU에 보관한 입력을 미니배치별로 전송한다. |

`상주 탁`은 배패를 포함한 누적 전이 수다. 국당 최대 128개 공개 이벤트를 포함하는 탁 상태는 32비트 정수 800개다. 선택 직전의 원본과 행동을 실행한 사본, 패산을 합쳐 탁당 6,944바이트로 1,024탁에 약 6.78 MiB가 든다. 모델, 피처, 리플레이, 분기 사본과 임시 공간은 별도다.

`GPU 행동 직접 전달`은 기본 CUDA 수집기에서 행동 인덱스를 장치에서 바로 `wu_tables`에 넘긴 횟수다. 강제 행동이나 분기 첫 행동, 배패에는 호스트가 전이 인덱스 16바이트를 보낼 수 있다. 관측과 손패 계산용 인덱스, 탁 결과(전이당 1,224바이트), 학습 정답, 피처 보관 사본은 로그에서 구분한다. 로그에 모든 CUDA 전송이 집계되지는 않는다. 예를 들어 특수 행동용 작업 인덱스, 모델 출력과 이벤트 연결 정보는 별도다. 직접 전이 시간은 추론 종료 전까지의 경과 시간에 포함된다.

CUDA 기본 경로에서 탁 순서와 패산 인덱스, 일반 대국의 GRP 보상 및 PRISM의 선별은 장치에서 계산한다. Python은 작업을 제출하고 가변 배열의 크기와 결과를 읽어 선택한 후속 타패, 기록 및 스냅샷을 연결한다. 연습 시작 국면 생성, 선택적 장기 리플레이, 미니배치 관리 및 저장도 CPU에 남는다. 일반 수집은 매 턴 Python `Observation`을 재구성하지 않는다. 입력 대조나 불완전한 외부 국면 복원 시에만 원본 형식이 필요하다. 네이티브 조립 재시도는 `resident_retry`로 집계한다. 같은 탁의 다음 결정을 위해 전이 보고를 기다리는 시간은 별도로 측정한다.

웹 대국과 검증용 기준 탁은 기존 엔진을 유지한다. 체크포인트는 갱신 경계에서 복구하며 진행 중인 탁은 해당 갱신의 시작부터 다시 수집한다.

### 로컬에서 학습 없이 호환성 확인하기

```bash
bash scripts/mahjong_wu.sh compat
```

기본값은 CUDA 장치 한 개, 8탁, 최대 320번의 전이, 시드 1222다. 매 배패의 패산과 난수 상태, PRISM의 두 시드와 두 행동 조합, 원본 탁 보존, 특수 국면 및 실제 대국의 울기 후보도 검사한다. 표본 국면의 원본 피처, 후속 타패, 21개 입력 텐서와 모델 출력을 대조하고 매 전이의 비공개 상태와 관측, 합법 행동, 점수 및 정산 결과를 확인한다. 원본 피처와 새 피처는 같은 장치에서 같은 모델로 평가한다. 학습, 체크포인트 변경, 외부 상대 다운로드가 없다. 최초 실행은 의존성 설치와 컴파일 시간이 든다.

`"result": "PASS"`와 `"device": "cuda"`를 모두 확인한다. `native`의 `resident_views`, `label_rows`, `prism_rows`, `sampled_steps`가 양수여야 한다. 모든 턴의 탁 전이를 대조하고 일부 시점과 특수 국면에서 입력, 예측기 정답, PRISM 대안 및 모델 출력을 점검한다. CUDA가 없으면 기본 명령은 실패한다. CPU에서 같은 규칙 코드를 확인하려면 기존 CPU 가상환경으로 `PYTHON_BIN=.venv/bin/python bash scripts/mahjong_wu.sh compat --device cpu`를 실행한다. 이 검사는 CUDA 실행을 검증하지 않는다. 속도는 원본 대조를 하지 않는 서버 학습 로그의 수집·PRISM·학습 구간별로 비교한다. [실험 자료와 배포 전 점검](mahjong-distribution.md)도 참고할 수 있다.

### 같은 학습에서 PRISM 조정하기

모델과 옵티마이저, 누적 반장 수, 학습률 계획을 마지막 저장 시점부터 이어간다. 변경은 다음 실행의 일반 대국부터 적용한다. 실행 중인 수집기에 적용하려면 저장이 끝난 직후 학습을 중단하고 `locks`에서 학습기와 실행기 종료를 확인한 뒤 같은 출력 폴더를 사용한다. 미저장 갱신은 다시 수집한다.

```bash
out=runs/wu-ftt-events
bash scripts/mahjong_wu.sh status --out "$out" --prism 10
bash scripts/mahjong_wu.sh locks --out "$out"
bash scripts/mahjong_wu.sh ftt 204800 --gpus 8 --out "$out" --skip-e2e
```

일반 대국에서 방어 검토가 활성화되면 GPU 수집기가 반장의 50%를 시드로 추첨해 최대 한 지점을 추가한다. 그중 10%는 같은 예측 항목의 적중 사례를 찾는다. 기존 지점과 겹치거나 조건에 맞는 후보가 없으면 건너뛴다. 실제 선정 비율은 표본에 따라 달라진다. `prediction_ready_low/high`와 `prediction_call_low/high`는 텐파이와 울기를 과소·과대평가한 상황이다. `prediction_ron_low/high`는 실제 론 가능패와 회피패의 위험 순위가 뒤집힌 상황이다. `prediction_price_low`는 고액 실점을 낮게 예측한 경우, `prediction_yaku_low`는 상대가 화료한 역을 낮게 예측한 경우다. 대조군은 같은 이름의 `control_` 접두어를 쓴다. 확률이 낮은 사건도 일어날 수 있으므로 개별 사례만으로 예측 오류를 단정할 수 없다. 정답은 지점 선별에 쓰고, 비교 행동은 공개 정보와 자신의 손패로 정한다. 학습에 쓰는 우열은 기존 분기 정산으로 계산한다.

- `--prediction-prism-rate 0.5`는 추가 슬롯의 반장 추첨률이다. 0은 끄고 1은 모든 대상 반장에서 찾는다.
- `--prism-keep discard=0.5,pressure=0`은 일반 타패 후보를 절반 확률로 유지하고 압박 후보를 제외하는 실험 예시다. `status --prism`에 표시된 유형 이름을 사용한다. 지점 단위로 걸러 동일 국면의 여러 행동과 반복을 함께 보존한다. 일반 대국의 종국 화료 검토와 연습 국은 보호한다. 오판 유형의 유지율은 대응하는 대조군에도 적용한다. 제외한 슬롯은 다른 유형으로 채우지 않는다.
- 두 옵션 모두 생략하면 직전 설정을 유지한다. 유지율 목록을 지정하면 기존 목록 전체를 대체한다. `--prism-keep default --prediction-prism-rate 0.5`로 초기값을 복구한다. 설정은 `run.json`의 `sessions`와 각 확정 갱신의 `learner_session`에 기록된다.
- 수비 전용 지점 수에는 위험도 역전(`defense_ron_error`)이 위협의 일부로 들어간다. 별도 오판 슬롯의 집계와 구분한다. 기본 수비를 포함한 지점 비율도 함께 출력한다. 일부 갱신에 비용 기록이 없으면 해당 유형의 스텝 비율은 표시하지 않는다.
- `status --prism 10`은 최근 동일 설정의 일반 갱신을 최대 10개 합친다. `--through 100`을 추가하면 100번째 저장까지의 기록을 조회한다. 비용은 분기 전이 수 기준이다. 같은 행동을 여러 대안과 비교한 경우 공통 행동의 전이를 한 번만 센다. 교정은 사후 평가 표본의 첫 비교에서, 갱신 전 최우선 수가 열세였다가 갱신 후 우세한 수로 바뀐 건수다. 표본이 작거나 반복에서 우열이 자주 바뀌면 여러 갱신을 더 모은다. 한 번에 한 설정씩 바꾸고 같은 상대의 아레나 결과로 개선 여부를 확인한다.

#### 수비 후보와 내 Q 확인

`WU_PRISM_ACTIONS=six`가 기본값이다. 실행 중인 수집기는 시작할 때 읽은 설정을 유지한다. 마지막 저장 후 학습을 멈추고 같은 실행 폴더와 같은 모델 옵션으로 재개하면 다음 수집부터 적용된다. 별도 가중치 변환은 필요 없다.

```bash
out=runs/wu-ftt-events
bash scripts/mahjong_wu.sh locks --out "$out"
WU_PRISM_ACTIONS=six bash scripts/mahjong_wu.sh ftt 204800 --out "$out" --gpus 8 --skip-e2e
```

FTT는 다섯 번째 일반 갱신부터 수비 검토를 켠다. 행동자 Q 상위 세 패종, 원래 비교 쌍, 빈자리의 손패 변화 또는 오라클 회피패, 무작위 한 수로 최대 여섯 타패를 비교한다. [후보 선정과 중복 처리](mahjong-wu-pipeline.md#prism에서-같은-국면의-여러-행동-비교)를 참고한다.

`bash scripts/mahjong_wu.sh status --out "$out" --prism 10`에서 최근 동일 설정의 **일반 갱신**을 확인한다.

- 수비 혼합은 반장당 최대 한 지점을 추가한다. 각 조건이 있었던 반장 수와 실제 분기 지점 수를 함께 본다. 한 지점이 여러 조건에 포함될 수 있다.
- 실제로 론이 가능한 패와 모두에게 통과하는 패가 모두 있을 때 Q 1위의 론 노출과 Q 상위 세 수의 회피 가능 비율을 확인한다. Q와 Actor의 1순위가 다르고 둘 다 분기했다면 같은 패산에서의 평균 정산을 비교한다. 이 표본에는 후보 선정 편향이 있다.
- `hand`, `safe1`, `safe2`는 빈자리에 각각 손패 변화, 실제로 통과하는 수 한 개 또는 두 개를 우선 검토하는 방식이다. 실제 추가 수는 중복과 남은 자리에 따라 달라진다. `--prediction-prism-rate`는 별도 오판 검토만 조절한다. `WU_PRISM_ACTIONS=wide`와 `pair`는 수비 혼합 추가 지점과 Q 세 수 확장을 끈다.

### PRISM 선별 비용 비교

CUDA 수집기는 학습 정답과 PRISM 후보를 별도 스트림에서 호스트로 전송한다. GPU에 남긴 행동 직전 탁은 복수 후보가 공유한다. 최종 후보에서 탈락하고 참조도 모두 사라진 슬롯은 재사용한다. 1,024탁일 때 첫 저장 공간은 12.5 MiB이며 유지할 후보 수에 맞춰 같은 단위로 늘어난다. 수집기마다 단일 CPU 스레드가 제출 순서대로 장치가 선택한 행과 원본 롤아웃을 연결한다. 대기열에 실행 중인 작업까지 두 묶음이 차면 가장 오래된 작업부터 기다린다. 대규모 CUDA 학습에서는 반장이 끝난 순서대로 검토를 마친 후보의 분기를 남은 대국과 겹쳐 실행한다. [측정 방법과 CPU 병렬 준비 설정](mahjong-wu-pipeline.md)을 참고한다. 작업자 오류는 학습기로 전파되며 불완전한 데이터를 게시하지 않는다.

다음 명령으로 호환성 확인 후 같은 초기 정책과 패산으로 네 번 비교한다. `--steps`는 앞의 호환성 검사만 제한한다. 비교는 매번 `--tables`만큼 반장을 끝까지 진행하고 실제 분기도 평가한다. PPO 갱신이나 체크포인트 저장은 수행하지 않는다. 큰 탁 수로 시작하면 오래 걸릴 수 있다.

```bash
bash scripts/mahjong_wu.sh compat --device cuda --tables 2 --steps 32 --compare-reviews
```

| 모드 | 일반 후보 추첨·교체 | 추가 후보와 결과 연결 |
|---|---|---|
| `serial` | Python | 수집기에서 순서대로 처리 |
| `worker` | Python | 별도 CPU 스레드 |
| `native_worker` | CUDA에서 실행하며 CPU 호환 검사에서는 같은 C++ 코드 사용 | 추가 후보도 장치에서 선택하고 별도 CPU 스레드가 결과를 연결 |
| `interleaved` | `native_worker`와 같은 후보 선별 | 먼저 끝난 대국부터 분기를 교차 실행 |

네 모드 모두 대안 행동과 위험 신호는 기존 네이티브 커널에서 계산한다. 모드마다 PPO 행동·보상·로그 확률·가치와 라벨 및 분기 결과를 대조한다. 하나라도 다르면 실패로 처리한다. `normal_steps_s`와 `p95_ms`는 일반 수집, `prism_seconds`는 선정한 후보의 실제 분기 실행 구간이다. `wait_percent`는 작업자를 기다린 시간이 일반 수집에서 차지하는 비율이다. `selector_cpu_ms`는 일반 후보 처리, `special_cpu_ms`는 추가 후보 및 관련 예측기 검토, `finalize_cpu_ms`는 정산 후 결과 연결에 쓴 스레드 CPU 시간의 합이다. 원본 경로 및 대조 검사에서는 CPU 선별 시간도 포함된다. GPU 실행과 겹칠 수 있으므로 벽시계 시간에 더하지 않는다.

대규모 CUDA 학습 기본은 `interleaved`이며 `WU_PRISM_PIPELINE=0`을 붙이면 `native_worker`다. 순차 분기 실행에서 `WU_NATIVE_PRISM=0`을 추가하면 `worker`, 여기에 `WU_ASYNC_REVIEW=0`까지 추가하면 `serial`이다. CPU 호환 학습 기본은 `serial`이다. 학습기의 리플레이 압축은 독립적으로 `WU_ASYNC_REPLAY=0`으로 동기 처리할 수 있다. 분기에서 얻은 비교 결과는 해당 정책 갱신에 사용하므로 작업자를 다음 정책 버전까지 넘기지 않는다.

### 입력과 추론 처리량

서버에서 학습 없이 새 탁과 WU 입력·추론의 처리량을 함께 재려면 아래 명령을 쓴다. `resident_tables`가 `true`이면 학습과 같은 상주 탁이 동작한다. 일반 대국과 달리 정해진 스텝 동안만 측정하며 PPO 갱신, 라벨 수집과 PRISM은 포함하지 않는다.

```bash
bash scripts/mahjong_arena_speed.sh --experiment WU --device cuda --batch-features match --tables 1024 --steps 64 --warmup 8
```

세 시점의 독립 평가 모델을 `<out>/models/`와 최종 전송 폴더에 저장한다. 각각 `curriculum.pt`, `hanchan-102400.pt`, `model.pt`다.

### 인터넷이 되는 CPU 노드에서 미리 준비하기

CPU 노드와 GPU 노드에서 동일한 공유 볼륨의 저장소를 사용한다. 같은 Linux x86_64 환경과 Python 주·부 버전을 권장한다. 두 노드에서 같은 가상환경을 쓰려면 `PYTHON_BIN="$PWD/.venv-cuda/bin/python"`을 명령 앞에 붙인다. 아레나 준비와 대결에는 GPU가 필요 없다.

CPU 노드에서 한 번 실행한다. curl, tar와 C++ 컴파일러가 필요하다.

```bash
git pull --ff-only origin master
bash scripts/mahjong_wu.sh prepare-arena
```

WH와 WT는 Git에서 받은 파일을 사용한다. 기본 평가용 MahJax, Epsilon의 가중치와 CPU 의존성은 `runs/refs/players`와 `runs/mahjax-weights`에 준비한다. 기본 네 상대가 각자 합법적인 첫 수를 실행하면 `runs/refs/players/.wu-core-ready`를 기록한다. `--arena-suite all`은 Miai까지 검사하고 `.wu-ready`를 기록한다. 이후 WU 대결에서 파일이 누락되면 CPU 노드에서 다시 준비하라는 안내를 출력한다.

GPU 노드에서는 다음 명령으로 설치나 다운로드 없이 같은 검사를 실행할 수 있다.

```bash
bash scripts/mahjong_wu.sh prepare-arena --check-only
```

공유 폴더에서 재시작 시 `BlockingIOError`가 발생하면 학습 노드에서 아래 명령으로 실제 잠금을 확인한다. 새 실행은 노드 이름과 PID를 기록한다. 이전 버전은 같은 노드의 운영체제에서 보이는 PID만 확인할 수 있다.

```bash
bash scripts/mahjong_wu.sh locks --out runs/wu-vrpo-6x128
```

`train-arena.lock`은 전체 실행과 최종 대결, `wu.lock`은 학습 실행기, `learner.lock`은 학습기, `arena-progress.lock`은 중간 대결 관리를 나타낸다. `learner.lock`이 남아 있으면 실행기는 시작 전에 최대 15초 기다린다. 계속 `사용 중`이면 기존 프로세스가 종료되는지 확인한다. 파일을 지우면 두 프로세스가 같은 폴더에 쓰게 될 수 있다. `비어 있음`은 잠금이 해제된 상태다. 속도 비교는 이 잠금을 획득하지 않는다.

이미 학습 중이면 그대로 둔다. 학습 종료 후 대결을 CPU 노드에서 수행하려면 공유 볼륨에서 학습 출력 폴더도 보이고 노드 간 파일 잠금이 작동해야 한다. 아래의 `train-arena --wait-only`를 CPU 노드에서 한 번 실행한다. 이미 `train-arena`를 시작했다면 추가 대기 프로세스는 필요 없다.

### 상대별 설치와 오프라인 확인

[Miai v2613](https://github.com/nanomena/mikiri/releases/tag/v2613)의 A·B·C는 같은 파일로 서로 다른 순위 설정을 쓴다. H는 별도 51,487,700바이트 파일이다. `miai`는 B다. 원격에서 H를 준비하고 캐시된 파일까지 SHA-256으로 검증하려면 CPU 노드에서 다음 명령을 쓴다.

```bash
WU_ARENA_OFFLINE=0 bash scripts/mahjong_opponents.sh miai-h
bash scripts/mahjong_wu.sh prepare-arena --arena-suite all --with-mortal
bash scripts/mahjong_wu.sh arena-test --arena-suite all --with-mortal
```

`--with-mortal`은 선택이다. [Mortal-S42](https://huggingface.co/haor/Mortal-S42) 빌드에는 C/C++ 도구와 네트워크가 필요하다. 시스템 Rust가 없으면 고정한 Rust 1.90.0 도구를 임시 경로에 설치해서 쓴다. 체크섬을 확인한 다운로드 파일은 보관한다. Python 버전이 다르면 각 버전으로 준비한다. GPU 노드에서 `WU_CUBIN_REQUIRED=1 bash scripts/mahjong_wu.sh arena-test --arena-gpus 2`로 학습 없이 WU·WH·WT의 4탁 추론과 전이, 필수 외부 모델들의 첫 행동을 검사할 수 있다.

### MahJax와 Epsilon만 평가하기

`--arena-suite core`는 일반 대국 54,400반장과 102,400반장에 두 상대와 각각 32반장, 최종 204,800반장에 각각 256반장을 둔다. 총 640반장이다. 중간 평가는 CPU에서 학습과 병행한다. `--no-interim`은 최종 평가만 남기고 `--pairs 32`는 최종 평가를 상대당 64반장으로 줄인다. 기본 전체 평가와 동일하게 `analysis.jsonl.gz`에 결과를 기록한다.

이미 두 상대가 준비되어 있다면 다운로드를 건너뛴다. 새 환경에서는 인터넷이 되는 CPU 노드에서 먼저 준비한다.

```bash
bash scripts/mahjong_wu.sh prepare-arena --arena-suite core
bash scripts/mahjong_wu.sh arena-test --arena-suite core
bash scripts/mahjong_wu.sh plan --gpus 2 --arena-suite core
```

GPU 노드에서 시작하는 예시는 다음과 같다.

```bash
WU_FAST=1 WU_CUBIN_REQUIRED=1 bash scripts/mahjong_wu.sh launch 2 --arena \
  --arena-suite core --critic-mode vrpo --ppo-microbatch 4096 --out runs/wu-vrpo-6x128
```

재개하거나 `arena-watch`를 따로 실행할 때는 실행 폴더의 `arena-options.json`에서 상대 목록 설정을 읽는다. 새 실행의 기본값은 `standard`다. `ftt`로 재개할 때도 기본 네 상대를 쓴다. Miai를 포함하려면 `--arena-suite all`을 붙인다. 학습이 끝난 모델은 `bash scripts/mahjong_wu.sh compare runs/wu-vrpo-6x128 core --arena-gpus 2`로 따로 평가할 수 있다.

### 중간 아레나와 분석 파일

`launch 2 --arena` 또는 `train-arena --gpus 2`에서 별도 CPU 작업이 저장 확정된 모델을 평가한다. 표는 기본 2,048탁 기준이며 첫 열은 연습 국을 제외한 누적 일반 반장 수다. 중간 대결은 같은 패산 시드 묶음을 쓴다. 직전 WU는 직전 **평가 시점**의 모델이다.

| 일반 반장 | 상대 | 상대당 반장 |
|---|---|---:|
| 9,600 | WH | 32 |
| 19,200 · 28,800 · 41,600 | WH, 직전 WU | 32 |
| 54,400 · 102,400 | WH, 직전 WU, WT, MahJax, Epsilon | 64 |
| 83,072 · 122,880 · 143,360 · 163,840 · 184,320 | WH, 직전 WU | 32 |
| 전체 계획 종료 (기본 204,800) | WH, WT, MahJax, Epsilon, 별도 시드 | 256 |

`ftt` 장기 계획의 기본 전체 평가에서는 204,800반장과 이후 약 1,024,000반장마다 54,400반장 시점과 같은 다섯 상대를 평가한다. `--arena-suite all`에서는 이때 Miai C, 최종 대결에는 Miai A/B/C/H가 추가된다. 중간 정지 시 최종 대결은 전체 계획 종료까지 미룬다. 기존 425회 일정에서 빠진 MahJax 대결은 해당 시점의 모델 파일이 있으면 별도로 실행할 수 있다.

```bash
out=runs/wu-vrpo-6x128
bash scripts/mahjong_wu.sh arena-watch --out "$out" --retry 351 mahjax
bash scripts/mahjong_wu.sh arena-watch --out "$out" --retry 375 mahjax
bash scripts/mahjong_wu.sh arena-results --out "$out"
```

WU 아레나는 개별 대국의 패보 검증이나 행동 통계 집계가 실패하면 같은 시드의 두 반장을 모두 제외한다. 유효 쌍만 순위, 화료, 방총, 행동 통계와 신뢰구간에 넣는다. `comparison.json`의 `requested_pairs`, `pairs`, `excluded_pairs`가 요청, 유효, 제외 쌍 수다. `excluded.json`에 시드와 사유를 남긴다. 역만 화료는 그대로 포함하고 판수 합계의 분모는 `wins_with_han`으로 둔다. 유효 쌍이 없거나 장치나 모델 로드가 실패하면 대결 오류로 보고한다. `--verify-only`는 계속 엄격하게 검사한다.

저장된 중간·최종 대결 결과는 `bash scripts/mahjong_wu.sh arena-results --out runs/wu-vrpo-6x128`로 조회한다. 대국을 시작하지 않는다. 같은 시점과 상대에 대한 중복 시도는 성공한 결과를 우선해 한 번만 표시한다. 평균 순위 차이가 음수면 WU 쪽 평균 순위가 더 높다. 양쪽 모델의 1~4위율은 검증된 모든 좌석, 화료율·방총률·리치율·부로율은 좌석별 참여 국수를 기준으로 한다. 이전 기록에서 빠진 값은 `-`로 표시한다. `--brief`를 붙이면 순위 비교만 나온다.

중간 대결은 같은 시점의 상대를 한 명씩 순서대로 평가한다. `arena-results`와 `status`는 진행 중인 대결의 `match.log`에서 최근 완료 반장 수와 마지막 로그 갱신 시점을 읽는다. 배치 진행 보고에는 정산 국수와 진행 중인 탁 수도 나온다. 여러 탁이 함께 시작하면 완료가 0반장인 동안에도 정산 국수가 늘어난다. 재개 후 `이번 실행`은 남아 있던 반장만 센다. `대결 잠금 없음`이 계속 보이면 `locks`로 자동 평가가 실행 중인지 확인한다.

다음 두 조회는 저장된 로그를 읽으므로 GPU와 대국 재실행이 필요 없다.

```bash
out=runs/wu-vrpo-6x128
bash scripts/mahjong_wu.sh status --out "$out" --predictor
bash scripts/mahjong_wu.sh arena-results --out "$out"
```

`status`는 최근 측정한 일반 대국 갱신 번호와 텐파이·대기·론 AUC, 상대 화료 타점 MAE를 함께 표시한다. `--predictor`는 직전 측정과의 비교, Brier 점수, 양성 및 전체 표본 수도 표시한다. 대기와 론은 실제 텐파이인 상대를 대상으로 한다. 대기는 안전이 확인된 패를 제외한다. ‘내 텐파이’와 ‘내 대기’는 공개 정보만으로 나를 예측한 결과다. 일반 대국의 학습 도중 측정한 표본이라 상대와 분포가 달라질 수 있다. 연습 중에는 직전 측정값을 유지한다.

#### 아레나 방총과 예측 오판 확인

[소규모 예측기 평가](mahjong-wu-discard-audit.md)에서 패보 분할, 모델별 위험 순서 적중률과 스지·자패 기준 비교를 볼 수 있다.

```bash
out=runs/wu-vrpo-6x128
bash scripts/mahjong_wu.sh arena-defense --out "$out"
bash scripts/mahjong_wu.sh arena-defense --out "$out" --discards
bash scripts/mahjong_wu.sh arena-defense --out "$out" --discards 8 --probe-pairs 8 --device cuda --report runs/defense-8.json
```

첫 명령은 최종 MahJax와 Epsilon 대결의 검증된 시드 쌍에서 리치·다마·부로·복수 론별 실점과 방총자의 상태를 집계한다. `--step 21 --opponents wh`처럼 지정하면 해당 저장 시점의 중간 대결을 읽는다. 대결 폴더에 개별 패보가 남아 있어야 한다.

`--probe-pairs N`은 상대별 앞 N쌍을 대결 당시와 해시가 같은 모델로 재생한다. 입력은 CPU에서 구성하고 모델 추론 장치는 `--device`로 선택한다. 리치 후 고정 타패와 강제 수를 빼고, 상대 리치가 없는 상황과 리치자 전원에게 안전한 패의 유무를 나눈다. 실제 론이 가능한 패와 회피패가 모두 있을 때 예측 위험 최저 패의 정오, 선택률과 실제 방총을 비교한다. 같은 샨텐의 후보만으로도 계산한다. 패종 균등 선택은 단순 비교 기준이다. 공격 가치와 모델의 판단이 함께 작용하므로 최저 위험 선택률만으로 인과관계는 확인할 수 없다. `--report`는 지정한 새 파일에 집계만 저장한다.

`--discards`는 모델 없이 양쪽의 패보를 전부 재생한다. 뒤에 숫자를 붙이면 상대별 앞 N쌍만 본다. 리치자 모두에게 안전한 패가 없을 때와 있어도 미확인패를 고른 때를 구분하고, 자패 공개 여부·스지·숫자·선택 패종과 해당 리치자에게 방총한 비율을 비교한다. 여러 명에게 동시에 방총해도 리치자가 포함되면 리치자 방총 한 건이다. 타가만 화료한 경우는 따로 센다. 비리치 상대에게는 동순 통과와 전순 통과 후 쯔모기리·테다시를 구분한다. 타패가 같아도 대상 자리마다 안전 근거가 다르므로 비리치 통계는 상대 자리별로 센다. 같은 패의 적패와 일반패는 한 종류로 묶는다.

`--probe-pairs`는 WU가 보는 각 상대 자리에 실제로 앉은 모델별로도 집계한다. 미확인 후보에 한해 텐파이 확률과 조건부 론 확률의 곱을 실제 론 가능 여부와 비교한다. 순서 적중률은 같은 국면과 같은 상대에 대해 론 가능한 패와 불가능한 패를 한 쌍씩 비교한 결과다. 미확인 후보가 두 종류 이상이면 같은 국면에서 균등 선택, 스지·자패 우선 선택, 예측 최저 위험 선택의 론 가능 비율을 비교한다. 단순 스지 기준은 자패와 양쪽 모두 확인된 스지 또는 한쪽만 있는 바깥 스지를 같은 순위로 두고 반스지와 무스지를 차례로 둔다. 동률이면 균등하게 나눈다. 이 값은 공격 가치와 실제 론 여부를 반영하지 않는다. 실제 방총은 따로 집계하며, 다른 미확인패로 그 자리의 론을 피할 수 있었을 때 예측 위험이 더 낮은 대안이 있었는지도 보여준다.

#### 기존 모델로 예측과 방총을 한 번 기록하고 반복해서 분석하기

기존 FTT 8장 실행과 새 모델을 비교할 때는 같은 누적 반장 수, 상대, 시드, 규칙을 맞춘다. 기존 중간 아레나가 완료됐으면 해당 경로를 재사용한다. 아래 예시는 중간 저장 124회(204,800반장) 기준이다. 102,400반장에 비교하려면 0111을 쓴다. GPU 개수를 바꾼 경우 `arena-results`에서 저장 번호를 확인한다.

```bash
out=runs/wu-ftt-events
bash scripts/mahjong_wu.sh analysis --out "$out"
bash scripts/mahjong_wu.sh arena-results --out "$out"
stage=0124
audit="$out/audit-$stage"
bash scripts/mahjong_wu.sh arena-audit record --arena "$out/arena-progress/$stage" --out "$audit" --device cuda --oracle
bash scripts/mahjong_wu.sh arena-audit summary --out "$audit" --section all --target rival --report "$audit/summary.json"
```

같은 `--out`으로 `record`를 다시 실행하면 완료된 각 반장의 메타데이터와 원본 패보·모델 지문을 확인한 후 빠진 반장부터 처리한다. 복수 론의 수락이 진행 중인 순간에도 오라클은 정산 전 각 자리의 상태만 읽는다. 한 상대만 완료됐으면 `record`에 `--opponents mahjax` 또는 `--opponents epsilon`을 붙인다. 요약 파일은 새 이름으로 지정한다. 공유할 파일은 실행 폴더의 `analysis.jsonl.gz`와 분석 폴더의 `summary.json`이다.

기본 `defense`의 전 국 통계에서 선언패·리치 후·선택 타패별 방총률 차이는 각 모델의 전체 좌석·국을 분모로 쓴다. `situations`에서는 자발적 타패 중 선제 리치와 추격 리치 선언패를 나눈다. `--group declare`는 내 선언패 전체, `first_riichi`와 `chase`는 그 두 하위 집단, `dama_choice`는 실제로 낸 패로 리치할 수도 있었던 일반 타패다. 추격 리치는 상대 리치에 대한 대응에도 포함된다. 선언 유무를 바꿔 이후 국을 재실행한 결과로 해석하지 않는다.

`arena-audit`는 대결 패보를 CPU에서 검증하고 예측을 묶어서 실행한다. 예시는 일반 102,400반장 저장본과 MahJax·Epsilon을 각각 128쌍씩 대결시킨다. 이미 대결한 기록이 있으면 첫 명령 대신 `games`에 상대별 폴더의 상위 경로를 지정한다. 폴더에는 각 대결의 `config.json`, `paired.json`, `comparison.json`과 시드별 패보가 필요하다.

```bash
out=runs/wu-ftt-events
games="$out/audit-games-102400"
audit="$out/audit-102400"
bash scripts/mahjong_wu.sh compare "$out" core --stage 102400 --pairs 128 --arena-gpus 2 --out "$games"
bash scripts/mahjong_wu.sh arena-audit record --arena "$games" --out "$audit" --device cuda --oracle
bash scripts/mahjong_wu.sh arena-audit summary --out "$audit" --group no_safe --section defense situations predictor --target rival
bash scripts/mahjong_wu.sh arena-audit summary --out "$audit" --section all --report "$out/audit-102400.json"
```

- `record --pairs 4`로 상대별 네 쌍을 먼저 기록해 시간과 용량을 볼 수 있다. 같은 옵션에서 쌍 수 제한만 빼면 이어서 기록한다. `--opponents mahjax` 등으로 상대를 한정할 수 있다. 가중치 경로가 바뀌었으면 `--model`에 대결 당시와 해시가 같은 체크포인트를 지정한다. `--oracle`은 VRPO 모델의 네 자리 Q와 가치를 추가한다. 옵션이나 모델을 바꿀 때는 다른 출력 폴더를 쓴다.
- 검증된 반장마다 압축 NPZ 한 개에 패보, 의사결정 당시 손패와 합법 행동, WU의 출력, 상대별 대기·론 가능 여부와 예상 실점 정답, 화료·역·점수 결과를 저장한다. 타 모델 차례의 추론은 그 자리에서 WU가 본 값이다. 타 모델의 내부 예측은 얻을 수 없다. 예전 모델에 없는 출력은 사용할 수 없다. 공유할 때는 요약 JSON만 전달하면 된다.
- `summary`는 좌석을 바꾼 두 반장이 모두 끝난 시드 쌍만 읽는다. `--group unconfirmed`는 리치자 모두에 대해 안전이 확인되지 않은 패를 낸 경우다. `no_safe`는 공통 안전패 자체가 없는 경우, `bypass`는 있었지만 다른 패를 고른 경우다. `quiet`는 리치자가 없는 경우다. `--target`은 예측 대상 필터다. 수비 지표에는 세 상대의 위험을 모두 반영한다.
- 동일 샨텐 회피 분석은 실제 방총 중 타패 후 샨텐을 유지하면서 세 상대 모두에게 즉시 론이 불가능한 대안이 있던 횟수를 센다. ‘더 낮게 예측’은 그 대안 중 하나 이상을 원래 타패보다 낮은 합산 위험으로 평가한 횟수다. 동률은 더 낮은 회피패 없이 원래 타패와 같은 위험으로 본 대안이 있는 경우다. ‘최저로 회피’는 같은 샨텐 후보 중 위험 최저를 실제로 고르는 규칙으로 회피한 횟수다. ‘신규 노출’은 원래 론 불가인 타패를 바꿔 새로 론이 가능해진 횟수다. ‘샨텐 악화 필수’는 즉시 론을 피하려면 샨텐이 반드시 늘어나는 방총이다. 회피패를 고르는 것이 최종 순위에 유리한지는 별도 검증이 필요하다.
- `defense`는 실제 방총과 즉시 론 가능을 구분한다. 위험 합계 최소, 같은 샨텐에서 위험 최소, 예상 실점 최소를 고르면 기존 방총 중 얼마나 피하고 새로 얼마나 노출되는지 본다. `--oracle`로 기록하면 같은 타패 기회에서 Q와 Actor 상위 세 패종에 회피패가 있었는지도 비교한다. 론 가능한 타패가 세 종류 이상인 국면과 최소 샨텐을 유지하는 회피가 가능한 국면은 따로 비교한다. 이후 국 진행이나 최종 순위까지 다시 시뮬레이션한 결과로 해석할 수 없다.
- `situations`는 타점·역·손패 진행도 등 조건을, `safety`는 전체 대국의 첫 리치 대응과 안전패 확보를 본다. `predictor river meld yaku`로 상대 예측과 버림패·부로·역별 연관성을 본다. 기존 출력에 없는 일부 무늬와 찬타 정보는 실제 화료 결과를 이용한 통계다.

#### 같은 손패에서 WU·웹 예측과 실제 수비 비교

기록된 NPZ를 그대로 쓴다. 학습 재시작이나 오라클 Q가 필요 없다.

```bash
out=runs/wu-vrpo-6x128
bash scripts/mahjong_wu.sh arena-audit summary --out "$out/audit" \
  --group no_safe --section diagnosis --target rival \
  --report "$out/no-safe-$(date +%Y%m%d-%H%M%S).json"
```

웹 예측까지 비교하려면 인터넷에 연결된 노드에서 `prepare-web`을 한 번 실행한다. [공개 릴리스](https://github.com/pivv/VLM-RL/releases/tag/mahjong-web-thrown0-v2)에서 Thrown 0 가중치 한 개(약 191 MiB)를 받아 [SHA-256 목록](mahjong-web-thrown0.sha256)과 대조한다. 이미 검증을 통과한 파일이 있으면 오프라인에서도 재사용한다. 웹 AI로 대국을 진행하려면 추가 가중치가 필요하다.

```bash
bash scripts/mahjong_wu.sh prepare-web
out=runs/wu-ftt-events
bash scripts/mahjong_wu.sh arena-audit record --arena "$out/arena-progress/0124" \
  --out "$out/audit-0124" --gpus 8 --oracle --opponents mahjax epsilon
bash scripts/mahjong_wu.sh arena-audit summary --out "$out/audit-0124" \
  --group no_safe --section diagnosis predictor --target rival --web-device cuda
```

상대가 내린 것으로 추정되는 국면만 보려면 위 `summary` 명령에서 `--group fold`를 쓴다. 상대 리치 중 실제 타패가 합법 후보의 최선 샨텐보다 나빠진 경우를 고른다. `--group no_safe_fold`는 리치자 전원에게 안전한 패가 없었던 경우로 더 좁힌다. 각 모델이 실제로 둔 국면에 같은 예측기를 적용한다. ‘제한’ 행은 실제 선택보다 샨텐이 나빠지는 후보를 제외한다. 내림 의도와 유효패·타점 손실까지 일치시키지는 못한다.

이 예시는 124회 중간 아레나에서 두 상대의 대결이 끝난 뒤 실행한다. `record --gpus 8`은 보이는 GPU마다 작업자를 하나씩 띄워 128반장을 나눠 처리한다. GPU 두 장에서는 `--gpus 2`, CPU 작업자 네 개로 실행할 때는 `--device cpu --workers 4`를 쓴다. 기존 `--device cuda`는 한 장을 쓴다. 한 반장씩 저장하고 같은 체크포인트·패보·오라클 설정을 검증해 재사용한다. 작업자 수를 바꿔 이어갈 때는 기존 `record`를 먼저 종료한다. 결과 집계는 양쪽 반장이 모두 저장된 시드만 사용한다.

처음에는 Python 로드, 입력 확인, 첫 반장 재생과 CPU 피처 컴파일, 추론, 압축 단계를 출력한다. 이후에는 저장된 반장 수와 예상 잔여 시간을 표시한다. 첫 실행에는 준비 시간이 포함되므로 예상치는 여러 반장이 끝난 뒤 확인한다. 이미 같은 설정으로 기록했다면 `record`는 생략한다. CPU에서 웹 예측을 실행하려면 `--web-device cpu`를 쓴다. 웹 AI 입력을 재구성할 때 해당 국면까지 패보를 재생하고 손패와 종국 정산 점수를 대조한다.

기존 v1 가중치(`.pth`)를 설치한 서버도 `prepare-web`을 다시 실행하면 PyTorch ZIP 형식의 v2(`.pt`)가 별도로 설치된다. 분석 시 v2를 먼저 읽는다. 189개 텐서의 값은 같으며 `weights_only=True`를 유지한다. 기존 패보와 NPZ는 그대로 쓴다.

서버에서 다운로드가 막히면 릴리스의 `netThrown_epoch_25_single.pt`를 옮긴 뒤 `bash scripts/mahjong_wu.sh prepare-web /경로/netThrown_epoch_25_single.pt`로 설치한다. 기본 경로는 `model/thrown_model/0/netThrown_epoch_25_single.pt`다. 다른 위치를 쓸 때는 설치와 분석 모두 `MAHJONG_MODEL_DIR`을 `thrown_model`의 상위 디렉터리로 지정한다.

- `predictor`와 `diagnosis` 모두 WU 차례의 주요 항목에 전체 표본 AUC, Brier, BSS를 표시한다. BSS는 해당 표본의 양성률을 매번 예측했을 때보다 Brier가 얼마나 줄었는지 나타낸다. 양성이나 음성이 한 건도 없으면 AUC와 BSS를 생략한다. 학습 중 표본과 아레나의 국면 분포가 다르므로 수치를 직접 빼서 일반화 손실로 해석하기 어렵다.
- `diagnosis`는 WU 차례에 다른 WU 좌석과 외부 모델을 각각 리치·비리치로 나눠 보여 준다. `--target`은 선택 대상의 예측과 타점 집계에만 적용한다. **손패 내 AUC**는 한 상대에게 미확인인 합법 타패 중 론 가능패와 회피패가 모두 있는 국면마다 순서를 채점한 평균이다. 각 국면·상대에 같은 가중치를 두고 동률에 0.5점을 준다. 상대 한 명에 대한 최저 선택은 동률을 균등 분배한다.
- **같은 손패에서의 비교**는 WU 차례와 상대 차례 각각에서 실제 타패와 예측만으로 고른 타패를 대조한다. 세 상대의 확정 안전패는 해당 상대 위험만 0으로 둔다. 각각의 위험 합계가 최소인 패를 고르며 동률이면 실제 타패를 우선한다. 노출은 한 명 이상에게 론 기회가 생긴 타패를 한 건으로 센다. 차이가 음수이면 실제 타패보다 노출이 적다. 95% 구간은 좌석을 교대한 두 반장을 묶어 시드 단위로 5,000회 재표집한다. 시드가 적을 때 구간은 불안정하다.
- WU 대기는 텐파이 확률과 34종 대기 예측을, WU 론은 텐파이 확률과 손패별 조건부 론 예측을 곱한다. 웹은 Thrown 0의 텐파이와 대기를 쓴다. 리치 확정은 선언자의 텐파이만 1로 둔다. 실제 텐파이는 오차의 원인을 분리하기 위한 정답 대입 실험이다. 대기에는 역과 후리텐을 포함한 론 정답과 차이가 있을 수 있다.
- JSON의 `forecast_scores`에는 대상별 정확도, `matched`에는 두 모델의 차례별 시드 쌍 집계와 구간, `profiles.diagnosis`와 `opponent_turn_diagnosis`에는 각각 WU와 상대 차례의 세부 결과가 있다. `--group bypass`로 안전패를 보유하고도 쓰지 않은 국면을 따로 확인한다. [기존 패보의 웹 AI 실험](mahjong-wu-discard-audit.md#웹-ai의-대기-예측과-실제-타패)도 참고할 수 있다.

#### 새 실행에서 통과 이력과 전체 버림패 읽기 비교

- `--reader-passage`를 켜면 자리별 34패 예측 입력, Actor 손패와 34패 토큰, 쯔모 전망 게이트에 현물·리치 후 통과·동순 통과·이전 통과 뒤 한 번 또는 연속 쯔모기리·해당 패로 성립한 치·퐁·대명깡을 넣는다. 상대의 숨은 패스 선택은 쓰지 않는다. 리치 후 통과는 이후에도 유지하며 동순 안전은 해당 자리의 다음 차례에 만료된다. 쯔모기리 전의 통과 이력은 단서로만 쓴다. 기존 실행도 현재 확인된 안전패는 해당 상대의 즉시 론 위험이 0이다.
- `--reader-all-rivers`를 켜면 자리와 34패를 합친 마지막 층에서 각 자리의 요약과 34패가 타가의 공개 타패·리치 선언패까지 읽는다. 앞 층과 타가의 34패·손패 간 마스크는 유지한다. FFN을 쓰는 합류 층이 두 층 이상이어야 한다.
- 두 옵션의 기본값은 꺼짐이다. 각각 새 실행에서 독립적으로 선택하고 재개하면 기존 설정을 유지한다. 패보 분석에는 이 옵션들이 필요하지 않다.

#### 새 VRPO 실행의 공개 예측과 교란 실험

새 VRPO 실행에서는 Actor 자리 입력에서 예측기의 잠재표현을 빼고 예측값을 직접 받는다. 기존 체크포인트는 저장 당시의 입력과 설정을 유지한다. 변경된 정산 라벨을 사용하려면 서버에서 `bash scripts/mahjong_wu.sh precompile --arch 90`으로 H100용 커널을 다시 준비한다.

중앙 Critic은 네 손패와 공개 상태로 각 행동의 네 자리 Q를 계산한다. 34패 토큰에는 패 종류·도라·공개 안전 정보, 실제 보유 및 잔여 장수와 손패로 계산한 전망을 넣는다. 유효패를 1~3회 안에 쯔모할 확률은 네 손패와 공개패를 제외한 나머지에서 순서 없이 뽑는다고 가정한다. 실제 패산 순서는 읽지 않는다. 상대 예측기의 자리·패·행동 추정과 신경망으로 보정한 타점·순위는 Critic에 전달하지 않는다. 국면과 후속 타패가 같아도 Actor의 선택 확률이 달라지면 정책 기댓값 V는 달라질 수 있다. 이전 방식과 비교하려면 새 실행에 `--oracle-predictor`를 붙인다.

- 버림패마다 같은 수트의 한 칸·두 칸 옆을 본다. 숫자 범위를 벗어난 패와 자패에는 이웃을 두지 않는다. 위험도는 텐파이 확률과 텐파이일 때의 구조적 대기 확률을 곱한 값이다. 현재 안전이 확인된 패는 위험도를 0으로 두고 안전 표시를 따로 제공한다. 실제 론에는 역과 후리텐 등 다른 조건도 필요하다.
- 새 VRPO 실행은 `--flush-profiles`가 기본이다. 화료 시 혼일·청일 계열을 먼저 예측하고, 계열에 해당하는 경우에만 청일 여부와 무늬를 학습한다. 삼원·사희도 각각 계열 여부와 계열 내 대삼원·대사희 여부를 분리한다. 자리당 한 번만 학습하고 소·대의 확률 합은 계열 확률이다. 공개 부로로 확정되거나 불가능한 결과는 보정하고 조건부 학습에서 제외한다. 같은 자리의 여러 부로가 같은 역에 관련돼도 중복 학습하지 않는다.
- 공개된 역패·무늬·자패와 고정된 삼원패·풍패 묶음 수를 예측기와 Actor, Critic이 공유한다. Actor는 자기 손패 집계와 공개 예측을 받는다. 기본 VRPO Critic은 네 자리 실제 손패 집계와 계산된 전망을 사용한다. 이전 체크포인트를 재개하면 이전 구조가 유지된다. 새 구조는 별도 실행 폴더로 시작한다.
- 부로는 패별 토큰을 유지하면서 같은 묶음의 예측값을 공유한다. 가깡은 원래 퐁과 연결한다. 역패·탕야오·또이또이·혼일색·청일색은 성립에 관련될 수 있는 묶음에만 붙인다. 소삼원·대삼원과 소사희·대사희는 자리별로 추정하고 해당 삼원패·풍패에 연결한다. 삼색동순·삼색동각·일기통관은 숫자 또는 수트가 맞는 묶음에 연결한다.
- 역 지표는 해당 자리가 **화료한 경우**에 정산에 기록된 역을 기준으로 한다. 역만으로 정산되면 일반 역은 빠질 수 있다. 자기 버림패·부로에는 상대에게도 보이는 공개 정보만으로 추정한 값을 쓴다. 드문 역은 `status --predictor`에서 양성 수를 먼저 확인한다. 양성 또는 음성이 없으면 AUC를 계산할 수 없다.
- `public_yaku_given_win`의 부로별 `related`는 해당 자리가 화료했을 때 그 역이 성립하고 이 묶음이 역의 구성에 맞을 확률이다. 예를 들어 123만 치에는 123 삼색동순만 연결한다. 상대 세 자리는 공개 화료 확률 `p_win`과 이를 곱한 `p_win_and_related`도 함께 보여 준다. 내 자리의 공개 화료 확률은 따로 추정하지 않아 `p_win`이 null이고 곱한 값도 생략한다.
- `explain` 보고서에는 `public_yaku_given_win`, `river_neighbors`와 후보별 상대의 텐파이·론·울기 확률이 들어간다. 울기 확률은 실제로 받아들여질 치·퐁·대명깡을 합친 값이다. 나머지 확률에는 론과 아무도 울지 않는 경우가 포함된다.
- Actor의 손패 토큰은 상대별 즉시 울기와 이후 울기를 구분한다. `p_call`은 지금 버릴 때, `p_call_if_discarded_later`는 같은 국에서 내가 그 종류를 나중에 버렸을 때 해당 상대가 한 번이라도 우는 확률이다. 후자는 실제로 나중에 버린 패만 학습·집계하며, 여러 번 버릴 수 있으므로 세 상대의 확률 합은 1을 넘을 수 있다. 두 수치의 차이로 선타의 인과 효과를 추정할 수는 없다. 이후 울기 입력의 가중치는 0에서 시작한다. 새 실행에서 `--no-actor-later-calls`로 이 입력을 제외해 비교할 수 있다.

일반 자기대국과 같은 국 PRISM에서만 Actor 입력을 바꾼다. 첫 도라 표시패, 국 번호, 남은 패산 네 장 단위 구간과 수집 시드를 써서 분기 비교와 PPO 재평가 때 같은 조건이 재현된다. 매번 상대 한 자리에서 한 종류만 고른다. 예측기 정답과 중앙 Critic의 입력은 그대로 유지하며 연습과 아레나에서는 교란을 끈다.

| 기본 설정 | 적용 범위 |
| --- | --- |
| 원본 유지 92% | 어떤 예측도 바꾸지 않는다. |
| `--event-noise 0.05` | 텐파이와 주변 대기, 울기, 역 중 한 종류의 예측 오즈에 0.5 또는 2를 곱한다. 텐파이와 울기는 최대 5%포인트만 움직인다. 리치 및 5% 이하·95% 이상 텐파이 예측은 보존한다. 울기는 다른 두 상대와 치·퐁·깡 비율을 유지하고 아무도 울지 않는 확률과만 교환한다. |
| `--event-shuffle 0.02` | 같은 수트의 인접한 두 패 대기 위험도만 교환해 본다. 안전패, 보이는 패가 네 장인 경우, 두 추정값이 두 배 넘게 차이 나는 경우는 제외한다. |
| `--event-mask 0.01` | 한 상대의 주변 위험도 또는 역 신호를 가린다. 이미 세 묶음이 보이는 대삼원 등 확정된 정보와 텐파이·울기 예측은 유지한다. |

위 확률은 시도 비율이다. 적용 가능한 후보가 없으면 실제로 바뀌는 비율은 더 낮다. 세 옵션을 모두 0으로 지정한 별도 실행과 동일한 상대·패산으로 비교할 수 있다. 효과를 비교할 때는 동일 반장 수의 아레나 성적, 방총률, 부로율 및 예측기 Brier 점수를 함께 본다.

학습 중에도 다음 명령으로 특정 중간 대결을 다시 실행할 수 있다. 기존 패보는 재검증하고 없는 대국을 진행한다. 모든 쌍의 결과가 있으면 중복 대결을 피한다.

```bash
bash scripts/mahjong_wu.sh arena-watch --out runs/wu-vrpo-6x128 --retry 119 wh
```

중간 평가 실패는 `arena.jsonl`에 남기고 다음 상대와 학습을 계속한다. `--no-interim`으로 자동 평가를 끄고 별도 CPU 노드에서 `bash scripts/mahjong_wu.sh arena-watch --follow --out runs/wu-vrpo-6x128`로 대신할 수 있다. 종료 후 빠진 중간 대결은 같은 명령에서 `--follow`를 빼고 다시 수집한다. 최종 대결의 `--arena-gpus 2`는 상대 두 종류를 병렬 처리하고 종류마다 GPU 한 장을 쓴다. `--arena-tables` 기본값은 GPU 256탁, CPU 32탁이다. 외부 모델의 추론은 CPU에서 진행한다. `timing.json`에서 실제 소요 시간과 처리량을 확인한다.

분석만 하려면 실행 폴더의 **`analysis.jsonl.gz` 한 파일**을 복사한다. 약 10회 갱신마다, 아레나 결과 기록 후, 학습 프로세스 종료 때 교체한다. 최신 확정 상태까지 다시 만들려면 `bash scripts/mahjong_wu.sh analysis --out runs/wu-vrpo-6x128`을 쓴다. 이 파일은 가중치와 전체 패보를 담지 않는다.

- `run`에 모델·학습 설정, 일정과 누적 통계가 들어간다. `update`는 확정한 갱신별 손실, GRP, 학습 및 수집 시간, PRISM 분기·롤인 비중과 사례를 담는다.
- `predictor_metrics`는 일반 대국 첫 에포크에 여덟 미니배치마다 최대 256행을 갱신 직전에 표집한다. 1,024구간 근사 AUC(낮은 확률 구간을 더 세밀하게 구분), Brier, 정답 수, 양성 수, 16구간 히스토그램과 화료 점수 오차를 담는다. 독립 검증셋 성적과 구분한다. 양성 또는 음성이 없으면 AUC는 null이다.
- TEMPO 적용 중 `decision_q.*`는 정책과 Q의 최선 행동이 달랐는지 기록한다. 양쪽 행동 모두 분기 결과가 있을 때만 우열을 센다. `branch_reviews`는 갱신당 최대 12건으로 의견이 갈린 사례를 우선 보존한다.
- `arena`에 상대별 1~4위율·평균 순위·화료율·방총률·점수, 시드 쌍과 신뢰구간, 리치·울기·안전패 선택 기회와 실제 행동이 들어간다. 현물과 안전 미확정 패를 모두 버릴 수 있었을 때의 선택을 분리한다. `arena_error`는 실패한 시점과 상대, 오류를 남긴다.

### 학습 완료 후 자동 대결

새 실험은 아래 한 줄로 시작하거나 재개한다. `train-arena`는 먼저 `train`을 실행하고 정상 종료된 최종 저장본으로 `compare ... all`을 실행한다. 중간 대결은 CPU에서 실행하고 최종 대결은 학습이 끝난 뒤 지정한 GPU를 재사용한다. 두 단계가 끝날 때까지 터미널을 유지하거나 tmux에서 실행한다.

```bash
bash scripts/mahjong_wu.sh train-arena --gpus 2 --out /workspace/runs/wu-01
```

기존 `train`이 이미 실행 중이면 같은 서버에서 다른 터미널을 열고 아래 명령으로 대결만 예약할 수 있다. 학습을 재시작하지 않으며 기존 실행이 끝나면 자동으로 대결한다. 학습이 끝난 뒤 실행해도 된다.

```bash
git pull --ff-only origin master
bash scripts/mahjong_wu.sh train-arena --wait-only --out /workspace/runs/wu-01
```

- 실행 중인 학습이 있으면 해당 실험의 잠금이 풀릴 때까지 기다린다. 중단, 오류 또는 `--until` 중간 저장만 확인되면 대결을 시작하지 않는다. 정상 종료한 실험에서는 대결만 진행한다.
- 중복 재개가 실패한 뒤에도 기존 학습기가 보고하면 기본 화면에는 기존 학습 상태를 표시한다. 이전 오류는 `status --verbose`에서 확인한다. `status --sample 15`는 15초 동안 실제 스텝이나 학습행이 늘어나는지 확인한다.
- 실행기만 종료되고 학습기만 남았다면 `locks`에서 `train-arena.lock`이 비어 있는지 확인한 뒤 `train-arena --wait-only`로 대결을 이어받을 수 있다. 이 명령은 학습기가 종료되고 마지막 갱신과 완료 표시가 모두 확인된 경우에만 누락된 결과 폴더를 생성한다. 기존 오류 기록이 있다면 마지막 갱신과 완료 표시가 모두 오류보다 나중이어야 한다. 같은 GPU 서버에서 최종 대결에 두 장을 쓰려면 `--arena-gpus 2`를 추가한다.
- 기본값은 WH, WT, MahJax, Epsilon 각각 128쌍이다. `--pairs`와 `--workers`는 대결에 적용한다. 외부 모델을 처음 사용하면 다운로드와 설치가 필요하다.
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

`all`은 WH, WT, MahJax, Epsilon, Miai A/B/C/H에 대해 동일한 A를 평가한다. 기본값은 상대당 128쌍 256반장, 여덟 상대 합계 2,048반장이다. 마지막 예시의 4쌍은 상대당 8반장이다. 한 상대씩 실행할 때도 학습 시점을 동일하게 유지하려면 A에 같은 파일을 지정한다.

외부 AI는 Linux x86_64에서 첫 실행 시 [대결 환경](mahjong-arena.md)에 명시한 공개 모델과 의존성을 내려받아 캐시한다. 인터넷, curl, tar, Python 3.11 이상이 필요하다. Epsilon은 C++ 컴파일러가 필요하며 준비된 JDK 21이 없으면 내려받고 CPU용 JNI를 빌드한다. 외부 상대는 CPU로 추론하며 학습과 동시에 실행하면 CPU와 RAM을 공유한다. `mortal`은 별도로 준비해 개별 실행할 수 있다. `--verify-only`는 외부 모델을 설치하지 않는다.

### 두 WU 설정 비교하기

```bash
bash scripts/mahjong_wu.sh compare /workspace/runs/wu-01 /workspace/runs/wu-02
bash scripts/mahjong_wu.sh compare /workspace/runs/wu-01 /workspace/runs/wu-02 --stage 102400
```

두 경로는 실험 폴더, 받은 검토 폴더 또는 개별 .pt 파일이다. `--stage curriculum`, `--stage 102400`, `--stage final` 중 기본은 final이다. 각 모델의 설정을 읽고 최대 확률 행동으로 진행한다. 첫 모델 A 한 명 대 B 세 명, B 한 명 대 A 세 명을 같은 시드와 단독 좌석으로 묶는다. 기본 `--pairs 128`은 총 256반장이고 단독 좌석은 방향당 각 바람 32회다. `--workers` 기본값은 2다. 같은 명령을 다시 실행하면 끝난 대국의 행동 기록을 검증하고 이어서 진행한다. `--verify-only`는 재검증만 수행한다. 결과는 `runs/wu-arena/` 아래 또는 지정한 `--out`의 `comparison.json`에서 확인한다. 전체 좌석별 순위 비율과 국별 화료율·방총률을 집계하고, 평균 순위 차이의 신뢰구간은 시드 쌍 단위로 재표집한다.

### 진행 확인

`입력 검증 통과` 전에는 자기대국이 시작되지 않는다. 시작 단계에서는 장치별 피처 컴파일·로드·실행, 원본 대조와 모델 순전파를 구분해 출력한다. `preflight.log`에 단계와 경과 시간을 남기고 한 단계가 120초를 넘기면 Python 호출 위치를 기록한다. 장치 전체의 메모리 사용량에는 다른 프로세스도 포함된다. PID 옆의 PyTorch 할당량은 해당 프로세스에서 PyTorch가 관리하는 텐서 기준이다.

학습이 시작되면 저장 전에도 수집 조각별로 완료된 반장이나 연습 국 수, 정산한 국 수, 환경 스텝과 최근 보고 시간을 표시한다. PRISM은 평가한 후보 수, PPO는 전체 에포크를 합친 샘플 수가 기준이다. 진행 기록은 임시 상태이며 복구와 평가 통계는 저장을 마친 갱신만 사용한다. 출력 간격은 학습 명령 끝에 `--interval 10` 등을 붙여 조절한다.

최근 20회 갱신의 병목은 `bash scripts/mahjong_wu.sh profile --out /workspace/runs/wu-01 --last 20`으로 확인한다. 같은 명령을 내려받은 결과 폴더에서도 사용할 수 있다. [커리큘럼 준비, PRISM 잔여 시간과 GPU 표본 해석](mahjong-wu-pipeline.md#실제-실험에서-병목-찾기)을 참고한다.

기본 화면은 30초마다 구분선 아래에 한 번씩 출력한다. 매번 상단에 마지막 저장 기준 일반 반장과 연습 국의 누적 수, 목표, 달성률을 각각 표시한다. 남은 단계의 시간 표본이 충분하면 같은 기준의 학습 잔여 시간도 표시한다. 최종 아레나 시간은 제외한다. 수집 중인 대국은 저장이 완료되면 누적 수에 포함된다. 같은 체크포인트에서는 화면에 표시할 문구를 재사용한다.

수집 중에는 수집기별 한 줄과 같은 단계의 합산 속도, 배치 평균, 수집기별 p95 중 최대값, 시간이 가장 많이 든 항목 3개를 표시한다. GC 시간은 각 항목에 이미 포함된다. PPO 중에는 현재 진행률, 처리 속도, 해당 PPO의 남은 시간, 최적화 1회당 주요 시간과 PRISM 학습행 비중을 표시한다. 최근 일반 대국 통계는 최대 10회 갱신 기준이다.

재개해도 기본 화면에 현재 UTC 시각과 경과 시간이 표시된다. ‘이번 실행’은 이번에 학습을 시작한 시점부터, ‘마지막 저장 후’는 가장 최근 체크포인트가 확정된 시점부터 잰다. 중단된 시간은 ‘마지막 저장 후’에만 포함된다.

이전 실행의 PPO 진행률은 무시한다. 이번 실행에서 받은 마지막 보고가 60초 이상 지연되면 화면에 ‘보고 지연’을 표시하고 해당 속도로 잔여 시간을 계산하지 않는다. UTC 시각까지 멈추면 별도 터미널에서 `tail -n 30 runs/wu-vrpo-6x128/train.log`로 확인한다. 화면 갱신 단계가 60초와 출력 간격의 두 배 중 더 긴 시간 이상 걸리면 ‘화면 갱신 지연’과 해당 위치를 로그에 기록한다.

‘중단됨’이 표시되면 재개 전에 `status`로 중단 시각과 원인을 확인한다. 중단 시각만 저장한 이전 버전은 `train.log` 끝의 128 KiB에서 마지막 실행의 오류를 찾는다. Ctrl+C 등으로 실행을 중단했을 때도 중단 표시가 남을 수 있다. 새로 실행하면 같은 폴더에서 마지막으로 확정된 체크포인트를 검증한 뒤 이어간다.

‘순전파’는 전체 GPU를 합한 PPO 배치의 행 수 범위다. `--ppo-microbatch 4096`은 한 번에 처리할 상한이며 입력을 균등하게 나누므로 실제 크기는 더 작을 수 있다. 일반 자기대국에서는 상대 예측기를 같은 배치로 함께 학습한다. 연습은 최적화 한 번에 최대 2,048행을 쓰고 상대 예측기를 고정한다. 예를 들어 6,807행이면 에포크마다 1,701~1,702행씩 네 번 처리한다.

진행 중인 학습은 새 터미널에서 같은 출력 폴더를 지정해 확인한다. `--watch 10`은 10초마다 화면을 갱신한다. 이 터미널에서 Ctrl+C를 누르면 조회만 끝난다. `--watch`를 생략하면 한 번만 표시한다.

```bash
bash scripts/mahjong_wu.sh status --out runs/wu-vrpo-6x128 --watch 10
bash scripts/mahjong_wu.sh status --out runs/wu-vrpo-6x128 --verbose
```

`train`, `train-arena`, `status`에 `--verbose`를 붙이면 상세 시간과 저장 후 통계 전체를 출력한다. 화면 설정은 `devices.jsonl`, `metrics.jsonl`, `train.log`, `preflight.log`에 기록하는 내용을 바꾸지 않는다. 상세 화면에는 다음 내용이 포함된다.

- 일반 대국 전체 및 최근 최대 10회 갱신, 연습 국면별 화료율·방총률·유국 텐파이율. 학습 좌석의 국 수로 나누며 유국 텐파이는 해당 유국 좌석 수로 나눈다. 같은 조건에서 외부 모델과 비교하려면 별도의 대국 평가가 필요하다.
- PPO Actor·Critic 손실, Q 보조 손실, 엔트로피, KL, 기울기 크기, 예측기 손실 및 갱신 횟수, GRP 검증 RMSE와 채택 여부, PRISM 비교와 대안 우세 수.
- 수집·PPO·리플레이 시간과 환경 처리량. 남은 종류별 갱신이 각각 두 번 이상 관측되면 일반과 연습의 최근 최대 8회 소요 시간 중앙값으로 잔여 시간을 추정한다.

실행 중인 작업의 처리량은 GPU 노드에서 아래 명령으로 측정한다. 학습을 중지하거나 체크포인트를 복사할 필요가 없다. 실행 중인 작업과 동일한 출력 경로를 지정한다.

```bash
bash scripts/mahjong_wu.sh status --out runs/wu-01 --sample 30
```

- E2E 중에는 같은 출력 경로로 임시 폴더의 수집기별 진행을 조회한다. E2E에서 120초간 단계와 처리 건수가 바뀌지 않으면 검사 프로세스의 Python 호출 위치를 `preflight.log`에 남긴다. 본 학습 PPO 구간에서는 측정 중 증가한 학습 행 수를 확인한다.
- 시작과 끝에 같은 수집기가 같은 작업을 수행하고 있으면 두 진행 보고의 스텝 차이를 보고 시각 차이로 나눈다. 자기대국·연습에서 활성 탁 수가 일정하면 전체 탁을 한 번씩 진행하는 데 걸린 시간도 표시한다. 작업 재배정과 단계 전환을 가로질러 속도를 계산하지 않는다.
- Linux에서는 같은 출력 경로를 쓰는 로컬 수집기 PID별 CPU 사용률을 논리 코어 한 개 기준으로 표시한다. GPU 값은 `nvidia-smi`에서 약 1초 간격으로 관측한 장치 전체의 평균·최대 사용률과 처음·마지막 메모리 사용량이다. CPU가 코어 하나를 계속 쓰고 GPU 사용률이 낮으면 입력 준비·환경·라벨 처리 시간을 먼저 확인한다.
- 세부 시간은 새 코드로 기동한 수집기에서 자동으로 기록한다. 이전 버전으로 실행 중인 프로세스는 해당 시점까지의 세부 시간을 복원할 수 없다. 다음 정상 재개부터 자동으로 적용된다.

#### GPU 메모리와 동시 분기 읽기

장치별 줄은 최근 보고 단계, 장치 사용률, 장치 전체 사용량과 용량, 전력을 보여준다. 수집 중에는 해당 프로세스가 PyTorch에서 할당하고 예약한 용량도 표시한다. 예약량에는 할당량이 포함된다. 장치 전체에는 다른 프로세스와 CUDA 런타임도 들어간다. 전체 사용량이 95% 이상이면 경고한다. 할당 최대치는 단계별로 따로 기록한다. 수집과 PRISM이 겹친 구간은 수집 단계에 포함한다. 장치 순서가 바뀌었다면 화면의 물리 GPU 번호 옆에 CUDA 번호가 붙는다. 저장된 할당 최대와 단계별 메모리 통계는 CUDA 번호 기준이다.

`분기` 줄은 최근 배정된 동시 분기 수와 설정 상한, 최대 수, 아직 시작하지 않은 대기열의 지점 수, 추가 투입 횟수를 표시한다. 비교 지점은 그 지점이 포함된 묶음의 정산이 끝나야 완료로 잡힌다. 후속 타패를 검토하는 분기도 동시 수에 포함하므로 한 배치에서 진행한 스텝 수와 다를 수 있다.

`직전 분기`에서 ‘종료 후’는 같은 노드의 마지막 수집기가 본 대국을 마치고 잔여 PRISM 단계에 들어간 시점부터 모든 분기 평가가 끝날 때까지다. 이 시간을 저장 한 번에 걸린 전체 시간으로 나눠 표시한다. 앞서 본 대국과 같이 진행한 분기의 연산 비용은 따로 분리되지 않는다. `profile --last 20`은 단계와 연습 종류별로 기록이 있는 갱신의 시간을 합산하고, 장치 사용량 표본과 프로세스 최대 할당량을 구분한다. 짧은 단계는 장치 표본 사이에 끝날 수 있다.

#### 단계별 시간 읽기

각 수집기는 자기대국·연습과 PRISM을 따로 집계한다. 수집 중 표시는 해당 단계 시작부터의 누적 통계다. 갱신이 끝나면 `metrics.jsonl`의 `collector_latency`에 조각별로 보존한다. 여러 조각은 병렬로 진행되므로 소요 시간을 합산하지 않는다.

- 배치 하나는 활성 탁을 한 번 진행하는 단위다. 같은 배치에 여러 상대 모델 호출이나 후속 타패 검토가 포함될 수 있다. p50과 p95는 배치 경과 시간의 중앙값과 95백분위수다. 첫 컴파일과 후반의 작은 배치도 포함한다.
- `wall`은 단계별 경과 시간(초)이다. 배치당 평균 밀리초와 전체 시간에서 차지하는 비율을 긴 순서대로 표시한다. 계산 요청, 피처 커널과 전송, 복원, 토큰화, 후속 타패 추론, 텐서 준비, 본 추론과 샘플링, 라벨과 후보 관리, 환경 진행, 정산과 기타 시간을 구분한다. 내부 단계의 시간은 바깥 단계에서 뺀다.
- `--features cuda`에서 샨텐과 역 거리, 34종 쯔모 후 대기 변화와 후속 타패 집계, 상대별 안전패와 타패 후 잔여 안전패 수, 일반 타패의 구조적 입력을 GPU에서 계산한다. 대기 변화에 쓰는 34×105 중간 표는 GPU에 남고 집계값과 점수 보정용 정보만 다른 피처와 함께 한 번에 호스트로 복사한다. 리치·다마와 울기 후보를 손패 토큰에 연결하는 연산은 모델 장치에서 수행한다.
- CUDA 수집에서는 상주 탁에서 공개 이력과 손패를 직접 읽어 입력을 구성한다. 정답과 PRISM 후보는 정책 입력과 별도 버퍼에서 처리한다. 수집과 학습을 맡는 별도 프로세스가 GPU를 공유하므로 작업 인계 시 사용하지 않는 PyTorch 캐시를 반환한다.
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

### H100 두 장에서 WU 가속 설정 비교

기존 모델 구조와 가중치 형식은 유지한다. 다음 명령은 학습 결과를 저장하지 않는다. 같은 폭, 같은 시드로 첫 줄의 `WU_FAST=1`을 `WU_FAST=0`으로 바꾸면 기존 연산 경로를 측정한다.

```bash
WU_FAST=1 bash scripts/mahjong_wu.sh ppo-speed --gpus 2 --ddp-only \
  --critic-mode vrpo --matches 1 --resident-mib 30720 \
  --microbatches 2048 4096 --steps 3
```

- 한 반장의 원본 결정과 PRISM 비교 라벨을 반복하고 GPU별 30 GiB를 잡아 둔다. 실제 수집기의 메모리 변동, PRISM 롤인, 수집, 저장과 아레나는 이 측정에 포함되지 않는다. DDP는 각 시험에서 새로 시작하고 준비 실행 후 시간을 잰다.
- 폭과 깊이를 비교할 때 학습과 같은 `--actor-width`, `--critic-width`, `--predictor-width`, `--reader-width`, `--actor-layers`, `--critic-layers`, `--predictor-layers`, `--reader-layers` 등을 지정한다. 모델이 달라지면 같은 시드에서도 결정 수와 최대 입력 길이가 달라질 수 있다.
- `4096`은 두 장의 합계다. 수집기마다 결정 수가 달라 GPU별 행 수는 정확히 같지 않을 수 있다. 실제 최대 메모리는 긴 이력과 선택지 수, 외부 프로세스에 따라 달라진다. 여유가 부족하면 `--ppo-microbatch 2048`로 재개한다. 일반 대국의 논리 배치 8192와 연습 일정은 그대로다.

이미 호환성 검사를 마친 같은 모델과 장치에서 학습과 아레나를 이어가는 예시다. 새 장치나 새 구조에서는 `--skip-checks`를 생략한다.

```bash
WU_FAST=1 WU_CUBIN_REQUIRED=1 bash scripts/mahjong_wu.sh launch 2 --arena \
  --skip-checks --critic-mode vrpo --ppo-microbatch 4096 --out runs/wu-vrpo-01
bash scripts/mahjong_wu.sh profile --out runs/wu-vrpo-01 --last 20
```

`WU_FAST=1`은 학습 스크립트에서 `WU_DDP=1`과 `WU_ROLLING_PREVIEW=1`을 기본으로 적용한다. 재시작할 때도 지정한다. 각 최적화는 해당 변수를 0으로 설정해 분리할 수 있다.

| 변수 | 적용 범위 |
|---|---|
| `WU_BF16` | 수집과 학습에서 Actor·Critic, 상대 예측기의 공개 인코더와 패종·손패 통합층의 행렬 연산에 BF16을 적용한다. 가중치 원본, 잔차, 정책·가치 출력, PPO 손실과 Adam은 FP32를 유지한다. |
| `WU_FLASH` | BF16에서 위 세 인코더와 패종 예측에 PyTorch의 Flash 연산을 직접 호출한다. 좌석 정보 차단과 후보 연결, 토큰 그룹별 가중치를 Q와 K의 추가 좌표에 넣는다. 다른 GPU 스레드가 행동별 결과를 읽을 때 마스크를 지원하는 커널을 선택할 수 있도록 프로세스의 SDPA 백엔드 설정을 유지한다. |
| `WU_COMPILE` | Flash 경로로 학습할 때 Actor·Critic과 상대 예측기의 공개 인코더 및 통합층에서 잔차, 정규화와 FFN을 가변 길이 그래프로 컴파일한다. 처음에는 그래프 준비 시간이 든다. 마작 CUDA 커널의 사전 컴파일과 별개다. |
| `WU_BUCKETS` | 이력 포함 토큰 길이를 16개 단위로 묶는다. 묶음 내부와 미니배치 순서를 섞고 마지막 행까지 보존한다. PPO와 롤인에 적용한다. 데이터 순서와 반올림 차이로 학습 궤적이 달라질 수 있다. |
| `WU_PERSIST_DDP` | 일반 갱신 사이에 DDP 프로세스, 모델 객체와 컴파일 캐시를 유지한다. 직전 연습의 변경 사항을 반영하기 위해 매번 모델과 Adam 상태를 다시 받는다. 수집 뱅크와 연산 그래프는 갱신 종료 시 해제한다. |

기본값 `WU_FLASH_IMPL=native`는 PyTorch에 포함된 Flash 커널을 사용한다. 별도 구현을 설치하고 호환성을 확인한 환경에서는 `WU_FLASH_IMPL=FA3` 또는 `FA4`를 지정할 수 있다. 요청한 구현을 사용할 수 없으면 오류를 표시한다.

`ppo_timing`에서 `flash_calls`, `compiled_ffn_calls`, `token_slots`, `token_capacity`, `observer_rows`, `public_extra_rows`와 `reused_ranks`를 확인한다. DDP 진행 표시는 첫 프로세스의 수치이고 저장한 갱신의 행 수와 호출 수는 장치 합계다. 공개 정보 재평가는 리치 선언과 텐파이 타패 이후의 관측을 포함한다. 연습의 `prefetch_max_seconds`는 전체 준비 시간, `prefetch_late_max_seconds`는 배정 시각을 넘긴 시간이다. GPU 전송 시간과 주 스트림이 전송 완료를 기다린 시간은 각각 `prefetch_gpu_copy_ms`와 `prefetch_gpu_wait_ms`에서 확인한다. 이 구간은 서로 겹칠 수 있다.

### WU 일반 대국 DDP 실행

`WU_DDP=1`은 단일 노드에서 수집기와 학습 GPU가 일대일이고 장치 IPC가 활성일 때 일반 대국의 PPO를 장치별 프로세스에서 실행한다. 연습은 기존 경로다. 재시작할 때도 같은 환경 변수를 지정한다. `WU_ROLLING_PREVIEW=1`은 별개로 조절할 수 있다. 처음에는 새 출력 폴더에서 일반 갱신 한 번을 측정한다.

```bash
export WU_DDP=1 WU_ROLLING_PREVIEW=1 WU_CUBIN_REQUIRED=1 WU_PRISM_ACTIONS=six
bash scripts/mahjong_wu.sh launch 2 --out runs/wu-ddp-test --until 1 --normal-ppo mahjax --ppo-microbatch 4096
bash scripts/mahjong_wu.sh profile --out runs/wu-ddp-test --last 1
```

두 번째 검사에서 각 GPU의 실제 수집 데이터를 임시 모델에 전달해 DDP 역전파와 학습률 0에서의 가중치 보존을 확인한다. 전체 학습과 아레나를 이어가려면 같은 환경 설정과 출력 폴더에서 `--until 1`을 제거하고 `launch 2` 다음에 `--arena`를 넣는다.

- 수집기별 실제 결정 수에 비례해 각 미니배치에 행을 배분한다. 뒤쪽 행을 버리거나 반복하지 않는다. 한 미니배치의 마지막 역전파에서만 기울기를 동기화한다. GAE와 정책 이점은 분배 전에 계산하며 PRISM 분모도 전체 기준이다. 예측기 등의 마스킹된 보조 손실은 장치별 유효 라벨 평균을 행 수로 가중하므로 단일 학습기와 차이가 날 수 있다.
- 기본 설정에서는 매 일반 갱신에서 프로세스를 시작한다. 프로세스 재사용 여부와 관계없이 임시 디렉터리로 모델과 Adam 상태를 인계한다. 모든 프로세스가 성공한 뒤 갱신 결과를 반영한다. `ppo_ddp_seconds`에는 이 비용이 포함된다. 큰 수집 뱅크는 GPU에 남는다. 진행 중 최대 할당은 첫 장치 수치이며 최종 기록은 전 장치를 포함한다.
- H100 두 장에서 한 반장 반복과 GPU당 24 GiB 모사 점유분으로 측정한 4,096행 DDP는 11,631행/초, 최대 예약 60,900 MiB였다. 실제 전체 수집에서는 입력 폭과 사용 중인 메모리가 달라진다. 메모리가 부족하면 `--ppo-microbatch 2048`로 시작할 수 있다.

속도 비교 시 수집 단계와 PPO 단계를 구분한다. 같은 시드와 새 폴더로 `WU_ROLLING_PREVIEW=0`과 1을 비교하고, 같은 수집 설정에서 `WU_DDP=0`과 1을 비교한다. PRISM의 여러 행동을 평가하는 비용까지 분리하려면 `WU_PRISM_ACTIONS=pair`, `wide`, `six`를 비교한다. [후보 선택 방식과 측정 지표](mahjong-wu-pipeline.md#prism에서-같은-국면의-여러-행동-비교)를 참고한다. 각 실행의 요청 설정은 `run.json`의 `sessions`에 남는다.
