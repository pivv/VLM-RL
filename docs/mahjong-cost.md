# 마작 자기대국 장비와 비용

2026년 12월 23일 · [구현 비교](mahjong-methods.md) · [병렬 환경 실행](mahjong-jax.md)

## 로컬

현재 WSL에서 Ryzen 7 5800X(8코어 16스레드), 사용 가능 총 메모리 약 31GiB가 잡힌다. 이전 사용자 셸의 GPU 모니터링 기록은 RTX 3080 Ti 12GB다. 현재 Codex에서는 운영체제가 GPU 접근을 막아 두고 있어 새 모델의 VRAM 최고치와 처리량은 확인하지 못했다. 다음 수치는 실행을 시작할 때의 권장 사양이다.

| 용도 | CPU | RAM | GPU | 비고 |
|---|---|---|---|---|
| 기존 장비로 구조 비교 | 현재 8코어 | 32GB 가용 환경 | 현재 12GB | 한 실험씩. J는 CPU 워커 2개, JAX는 32탁·64스텝·미니배치 128부터 측정 |
| 별도 연구 워크스테이션 | 12~16코어 | 64GB | NVIDIA 24GB 한 장 | 1TB 이상 NVMe 권장. J의 CPU 수집과 리플레이 및 반복 평가 여유 확보 |
| 다른 서비스와 여러 실험 병행 | 16코어 이상 | 96~128GB | 실측 후 결정 | 메모리 경합과 스왑을 먼저 확인. JAX 학습은 실행당 GPU 한 장 사용 |

J의 128만 파라미터는 FP32 가중치만 약 4.9MiB다. 기울기, Adam 모멘트 두 개를 더하면 약 19.5MiB다. 실제 필요 VRAM은 이보다 크다. 주된 변수는 배치·시퀀스 길이, 역전파용 중간값, 시뮬레이터 배열, JAX 컴파일과 런타임이다.

[축소된 J 실험](mahjong-learning.md)에서 CPU 1스레드와 워커 1개로 16반장에 누적 1,145초가 걸렸다. 수집과 분기 약 455초, PPO 약 666초, 보조 리플레이 약 23초다. 다른 작업과 동시 실행했다. 같은 속도를 단순 연장하면 1,024반장에 약 20.4시간이다. 정규 8탁 설정과 GPU 성능 추정에는 별도 측정이 필요하다.

[별도 JAX 경로](mahjong-jax.md)는 CPU 논리 코어 4개, 4탁에서 반장 모드 36회 업데이트 중 첫 회가 약 62초, 나머지 35회가 합계 약 23.3초였다. 첫 회를 빼면 초당 약 192회 전이다. 종료한 반장은 4개라 장기 반장 처리량을 추정하기에 짧다. J와 JAX는 학습하는 구성도 다르다.

## EC2 온디맨드

[AWS 공식 가격 파일](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/using-the-aws-price-list-bulk-api-fetching-price-list-files-manually.html)의 20261223191750 버전에서 Linux, Shared, Used, OnDemand, 사전 설치 소프트웨어 NA, 시간 요금을 추렸다. [서울 가격 CSV](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/20261223191750/ap-northeast-2/index.csv)와 [버지니아 북부 가격 CSV](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/20261223191750/us-east-1/index.csv)는 각각 200MB 이상이다. [AWS 장비 사양](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html)과 [과금 기준](https://aws.amazon.com/ec2/pricing/on-demand/)을 함께 확인한다.

| EC2 | GPU | vCPU / RAM | 서울 USD/시간 | 서울 24시간 | 버지니아 USD/시간 |
|---|---|---|---:|---:|---:|
| g6.xlarge | L4 × 1 | 4 / 16GiB | 0.98960 | 23.75 | 0.80480 |
| g6.2xlarge | L4 × 1 | 8 / 32GiB | 1.20208 | 28.85 | 0.97760 |
| g6.4xlarge | L4 × 1 | 16 / 64GiB | 1.62704 | 39.05 | 1.32320 |
| g5.2xlarge | A10G × 1 | 8 / 32GiB | 1.49030 | 35.77 | 1.21200 |
| p4d.24xlarge | A100 × 8 | 96 / 1,152GiB | 30.41028 | 729.85 | 21.95764 |

세금, 별도 디스크, 공인 IPv4, 네트워크, 외부 API 등은 제외했다. 실제 가용량과 계정별 할당량도 확인해야 한다. 같은 L4를 쓰는 g6.4xlarge는 g6.2xlarge보다 처리량이 약 35.4% 이상 늘 때 반장당 비용이 유리하다. GPU 내부에서 전이하는 JAX라면 먼저 g6.2xlarge를 측정한다. CPU 수집이 있는 J는 두 크기에서 각각 같은 설정으로 비교한다.

[공식 MahJax](https://github.com/nissymori/mahjax/blob/f4f1b8003878abdcd7ba842c568b557aa7ecb7e1/examples/ppo/README.md)가 보고한 A100 8장으로 약 1,800만 반장에 16시간이라는 수치를 p4d.24xlarge 16시간으로 환산하면 서울 486.56달러, 버지니아 351.32달러다. 같은 실행 시간을 가정한 비용 예시다. 공개 코드의 GPU 메모리 요구량, 배치 구성과 클라우드에서의 처리량 일치는 검증하지 않았다. 우리 JAX는 아직 단일 장치만 사용한다.

## 실측 후 예산 결정

예상 계산 비용은 `목표 반장 수 ÷ 실측 초당 완료 반장 수 ÷ 3600 × 시간당 단가`다. 서울 g6.2xlarge에서의 **가정별 계산**이다. 초당 1, 10, 30반장은 가정이며 이 장비에서의 실측값이 아니다.

| 가정한 초당 반장 | 10만 반장 | 100만 반장 | 1,800만 반장 소요 | 1,800만 반장 |
|---:|---:|---:|---:|---:|
| 1 | $33.39 | $333.91 | 208.3일 | $6,010.40 |
| 10 | $3.34 | $33.39 | 20.8일 | $601.04 |
| 30 | $1.11 | $11.13 | 6.9일 | $200.35 |

GPU가 보이는 셸에서 [JAX 환경 설치](mahjong-jax.md)를 마친 뒤 아래 명령으로 실제 PPO를 측정한다. `bench`는 환경 전용이다. `train`은 정책 추론과 최적화까지 포함한다. 동일 패치에서 설정별 새 폴더를 사용한다.

```bash
time bash scripts/mahjong_jax.sh gpu train --tables 32 --steps 64 --updates 128 --minibatch 128 --out runs/mj-jax-gpu-01
```

완료한 반장 수는 아래와 같이 집계한다. 첫 업데이트의 컴파일을 포함하며 초기화와 체크포인트 저장 등은 단계별 시간에서 빠져 있다. 실제 과금 추정에는 위 명령에서 나온 전체 경과 시간과 EC2 준비·대기 시간도 포함한다. 표본이 작은 경우 미완료 탁의 영향이 커진다.

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
rows = [json.loads(p.read_text()) for p in sorted(Path('runs/mj-jax-gpu-01').glob('step-*.json'))]
seconds = sum(r['seconds'] for r in rows)
games = sum(r['finished'] for r in rows)
print('finished', games, 'update_seconds', seconds)
if games:
    print('hanchan/s', games/seconds, 'USD per million at Seoul g6.2xlarge rate', 1.20208*seconds*1e6/(3600*games))
PY
```
