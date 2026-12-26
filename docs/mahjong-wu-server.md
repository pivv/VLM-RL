# WU 한 번 학습하고 다른 PC에서 검토하기

서버는 학습과 결과 생성을 맡는다. 서버에 접속할 수 있는 PC에서 결과만 받아 Git에 올린다. 검토 PC는 Git만 통해 결과를 받는다. 두 PC 사이에 공유 디스크나 SSH 연결이 필요하지 않다.

| 위치 | 준비 | 명령 |
|---|---|---|
| GPU 서버 | Linux, Python 3.11 이상과 venv, C++17 컴파일러, CUDA 13을 실행할 수 있는 NVIDIA 드라이버 | `train`, `status`, `pack` |
| 서버 접속 PC | Git 쓰기 권한, Python 3.11 이상, 서버 연결용 scp 또는 별도 파일 전송 수단 | `receive`, `verify`, `publish` |
| 검토 PC | Git 읽기 권한과 Python 3.11 이상 | `list`, `pull`, `verify` |

세 곳 모두 이 저장소의 master에서 실행한다. 새로 받는 경우 아래처럼 코드 브랜치만 받는다. 기존 사본에서는 master에서 `git pull --ff-only origin master`를 쓴다. 아래 명령의 경로는 저장소 루트 기준이다. Windows에서는 WSL을 쓰거나 두 PC에서 `bash scripts/mahjong_wu.sh`를 `py -3.11 -m experiments.mahjong_wu`로 바꿀 수 있다. 결과를 옮기거나 요약을 보는 PC에는 PyTorch가 필요 없다.

```bash
git clone --single-branch -b master https://github.com/pivv/VLM-RL.git
cd VLM-RL
```

## 1. 서버에서 시작 또는 재개

```bash
git pull --ff-only origin master
bash scripts/mahjong_wu.sh train
```

전용 경로는 `runs/wu-01`이다. 서버가 교체될 수 있다면 처음부터 영속 볼륨을 쓰고 아래처럼 지정한다. 별도 실험마다 마지막 폴더 이름을 바꾼다. 영문, 숫자, 하이픈과 밑줄을 쓸 수 있다. SSH를 끊어도 실행을 유지하려면 tmux 세션 안에서 시작한다.

```bash
bash scripts/mahjong_wu.sh train --out /workspace/runs/wu-01 --interval 30
```

- 처음에는 `.venv-cuda`가 없으면 만들고 CUDA 13 PyTorch 및 `.[wt-cuda]` 의존성이 없으면 설치한다. 설치를 직접 관리한다면 `PYTHON_BIN=/path/to/python`을 지정한다. CUDA 오류가 나면 실행을 중단한다.
- 보이는 GPU 중 최대 두 개를 쓴다. `CUDA_VISIBLE_DEVICES=0`으로 한 장만 쓸 수 있다. 모델과 배치 피처 계산에는 GPU를 쓰고 대국 진행은 CPU에서 처리한다. 기본 설정은 수집 분할 두 개로 고정하며 재개 시 장치 수도 한 장과 두 장 사이에서 바꿀 수 있다. [멀티노드와 복구 세부 사항](mahjong-wt-fleet.md)
- 실행 전에 GPU별 행렬 연산, 일반 타패와 울기의 입력 일치, WU 순전파를 검사한다. WU는 무작위 초기화로 시작한다. 기본 일정은 388회 갱신, 연습 9,120국, 일반 1,024반장이다. 모델 또는 API 키를 따로 가져올 필요가 없다.
- `--until 0`은 초기화와 저장, `--until 1`은 첫 갱신까지만 실행한다. 이후 같은 폴더에서 `--until`을 빼고 실행하면 재개된다. 중단 시 마지막 정상 저장본의 가중치, 옵티마이저, 리플레이, GRP, 난수 상태, 희귀 역 집계와 갱신 번호를 복원한다. 저장이 끝나지 않은 갱신은 다시 수집한다. 실험 중에는 코드와 레시피를 고정한다.

### 진행 확인

기본 30초마다 갱신 번호, 마지막 저장 후 경과 시간, 다음 단계, 완료된 수집 조각 수, 디스크 여유, GPU 사용률·메모리·전력을 표시한다. 새 갱신이 저장되면 다음 항목을 추가로 표시한다.

- 일반 대국 전체 및 최근 최대 10회 갱신, 연습 국면별 화료율·방총률·유국 텐파이율. 학습 좌석의 국 수로 나누며 유국 텐파이는 해당 유국 좌석 수로 나눈다. 같은 조건에서 외부 모델과 비교하려면 별도의 대국 평가가 필요하다.
- PPO Actor·Critic 손실, Q 보조 손실, 엔트로피, KL, 기울기 크기, 예측기 손실 및 갱신 횟수, GRP 검증 RMSE와 채택 여부, PRISM 비교와 대안 우세 수.
- 수집·PPO·리플레이 시간과 환경 처리량. 남은 종류별 갱신이 각각 두 번 이상 관측되면 일반과 연습의 최근 최대 8회 소요 시간 중앙값으로 잔여 시간을 추정한다.

다른 터미널에서 확인할 때도 같은 `--out`을 쓴다. 원본 학습 로그는 서버에 남긴다.

```bash
bash scripts/mahjong_wu.sh status
tail -f runs/wu-01/train.log
```

## 2. 서버 접속 PC에서 폴더를 받고 올리기

마지막 갱신이 저장되면 서버가 자동으로 결과 폴더를 만들고 전송 명령을 출력한다. 예시는 기본 실험의 최종 결과다. `user@host`와 폴더 경로는 서버에 맞춰 바꾼다. SSH 포트가 다르면 `receive`에 `-P 2222` 등을 추가한다.

```bash
bash scripts/mahjong_wu.sh receive user@host:/workspace/runs/wu-01/review/wu-01-0388
bash scripts/mahjong_wu.sh publish runs/incoming/wu-01-0388
```

서버 관리 화면으로 다운로드해도 된다. 이 경우 `publish` 뒤에 다운로드한 결과 폴더 경로를 지정한다. 폴더를 확인만 하려면 `verify`를 쓴다. 중간 저장본도 보내고 싶다면 서버에서 `bash scripts/mahjong_wu.sh pack`으로 해당 시점의 결과 폴더를 만든다.

업로드 시 SHA-256, 파일 목록, 갱신 순서, 로그 행 수, 재계산한 요약을 확인한다. 업로드 PC의 Git 이름·이메일과 origin 쓰기 권한을 사용한다. 임시 저장소에서 결과만 커밋해서 `results/wu/wu-01-0388`에 푸시한다. master와 작업 중인 변경은 그대로 유지되며 기존 결과를 강제로 덮어쓰지 않는다. 저장소를 볼 수 있는 모든 사람에게 이 결과가 공개된다.

## 3. 검토 PC에서 결과 받기

```bash
bash scripts/mahjong_wu.sh list
bash scripts/mahjong_wu.sh pull wu-01-0388
bash scripts/mahjong_wu.sh verify runs/reviews/wu-01-0388
```

`pull`은 해당 결과 브랜치만 임시로 복제하고 검증을 거쳐 `runs/reviews/<ID>`에 둔다. 작업 사본의 브랜치와 인덱스를 유지한다. 이미 받은 결과는 다시 검증한다. `run.json`의 revision으로 학습 당시 코드 버전을 확인할 수 있다.

| 파일 | 용도 |
|---|---|
| `model.pt` | 설정과 추론 가중치. 내보낼 때 평가 로더로 다시 열어 모든 텐서가 일치하는지 확인한다. |
| `grp.pt` | 검증에서 채택된 GRP가 있을 때만 포함한다. |
| `config.json`, `run.json` | 레시피, 시드, 일정, 코드 커밋, 라이브러리 버전과 재개 이력 |
| `summary.json`, `metrics.jsonl` | 단계별 요약과 저장이 끝난 갱신의 상세 로그. PRISM과 예측기 지표도 포함한다. |
| `devices.jsonl` | GPU에서 수집한 장치 측정값 |
| `manifest.json` | ID, 갱신 번호, 파라미터 수, 원본 체크포인트 및 각 파일의 SHA-256 |

**학습을 계속할 계획이면 서버의 실험 폴더 전체를 보존한다.** 검토 폴더에는 옵티마이저, 과거 리그, 리플레이, 복구 파일을 넣지 않는다. 서버를 반납하기 전에 필요한 경우 실험 폴더 전체를 영속 스토리지에 백업한다. SHA-256은 전송 중 파일 손상을 검사한다. 모델은 신뢰하는 출처에서 받은 것만 로드한다.
