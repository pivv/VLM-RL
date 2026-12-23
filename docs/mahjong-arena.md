# 마작 1대3 평가

2026년 12월 23일 · [집계와 시드별 순위](mahjong-arena.json) · [새 훈련 실험](mahjong-training.md#병렬-수집과-가치-학습-실험-ag) · [이전 2대2 비교](mahjong-mahjax.md)

## 평가 대상과 결과

**현 시점의 PPO는 외부 세 모델 모두에 크게 밀렸다.** 우리 쪽 한 자리가 같은 상대 셋과 대전한 24반장씩을 합치면 웹 AI는 1위 5회, 4위 8회, 평균 2.625위였다. PPO는 1위 0회, 4위 16회, 평균 3.542위였다. 세 상대를 같은 시드에 묶어서 비교하면 8개 시드 중 7개에서 웹 AI의 평균 순위가 앞섰다. 평균 격차는 0.917위, 시드 단위 표준오차는 0.265위다. 24개 결과가 모두 독립이라고 가정하지 않았다.

- 웹 AI는 [기존 지도학습 체크포인트](mahjong-checkpoints.sha256) 중 손패 5에폭과 상대 예측 25·20에폭이다. 별도 순위 모델과 MCTS는 쓰지 않았다.
- PPO는 `public_players_forecast_critic` 폭 32의 v1 step 96, 자기대국 768반장 시점이다. 초기화부터 학습했고 표준 MSE Critic을 썼다. 새 A–G의 성능과 구분한다.
- 비교 상대는 [MahJax red_4p_ppo_v0](https://huggingface.co/nissymorimori/mahjax-baselines), [Mortal-S42](https://huggingface.co/haor/Mortal-S42), [Epsilon-Prism v760](https://github.com/KoutaChan/Epsilon/releases/tag/epsilon-prism-v760)이다. 원본 Mortal 가중치는 공개되지 않아 MahJax 저자들이 사용한 제3자 공개본 S42를 썼다.

각 행에서 왼쪽 한 자리의 결과만 기록했다. 8반장씩 12행으로 총 96반장이다. 순위 열은 1위부터 4위까지 횟수다. 승점은 각자의 25,000점 대비 증감에 순위별 +35,000 / +5,000 / −15,000 / −25,000점과 남은 공탁 처리를 반영한 대국당 평균이다. 단위점은 천봉 7단 기준 +90 / +45 / 0 / −135를 적용한 평균이다. 마지막 두 열의 분모는 실제 국 수다.

| 한 자리 | 상대 세 자리 | 순위 횟수 | 평균 순위 ± 표준오차 | 승점 | 단위점 | 화료 | 방총 |
|---|---|---|---:|---:|---:|---:|---:|
| 웹 AI | MahJax | 2 / 5 / 0 / 1 | 2.000 ± 0.327 | +10,825 | +33.75 | 22/73 | 7/73 |
| MahJax | 웹 AI | 1 / 2 / 1 / 4 | 3.000 ± 0.423 | −18,687.5 | −45 | 17/75 | 16/75 |
| 웹 AI | Mortal | 3 / 1 / 2 / 2 | 2.375 ± 0.460 | +2,025 | +5.625 | 20/86 | 10/86 |
| Mortal | 웹 AI | 3 / 1 / 0 / 4 | 2.625 ± 0.532 | −2,850 | −28.125 | 20/81 | 14/81 |
| 웹 AI | Epsilon | 0 / 1 / 2 / 5 | 3.500 ± 0.267 | −35,950 | −78.75 | 13/72 | 16/72 |
| Epsilon | 웹 AI | 3 / 4 / 0 / 1 | 1.875 ± 0.350 | +17,225 | +39.375 | 21/79 | 7/79 |
| PPO | MahJax | 0 / 1 / 1 / 6 | 3.625 ± 0.263 | −35,825 | −95.625 | 9/67 | 20/67 |
| MahJax | PPO | 7 / 0 / 1 / 0 | 1.250 ± 0.250 | +58,687.5 | +78.75 | 35/87 | 4/87 |
| PPO | Mortal | 0 / 1 / 3 / 4 | 3.375 ± 0.263 | −29,900 | −61.875 | 7/76 | 16/76 |
| Mortal | PPO | 5 / 2 / 1 / 0 | 1.500 ± 0.267 | +47,837.5 | +67.5 | 30/67 | 5/67 |
| PPO | Epsilon | 0 / 1 / 1 / 6 | 3.625 ± 0.263 | −38,262.5 | −95.625 | 8/82 | 25/82 |
| Epsilon | PPO | 7 / 0 / 1 / 0 | 1.250 ± 0.250 | +46,175 | +78.75 | 26/82 | 2/82 |

웹 AI는 231국 중 55화료·33방총, PPO는 225국 중 24화료·61방총이었다. 공격과 방어 모두 개선 여지가 있다. Epsilon 상대에서 두 모델 모두 부진했다. 상대당 8개 시드로 웹 AI가 MahJax나 Mortal보다 강하다고 결론 내리기 어렵다. 이 시드로 설정을 고른 뒤에는 새 시드로 최종 평가한다.

## 두 평가 방식의 차이

[2026년 5월 논문 §IV.B](https://arxiv.org/pdf/2605.20577#page=3)는 적패 없는 단국으로 규칙 봇을 행동복제한 고정 모델 3개와 1,000국을 두고 독립 학습 3회 결과를 보고했다. 해당 BC 가중치는 확인한 공개 배포 목록에 없다. 아래 단국 실험은 상대를 명시적으로 교체한 별도 검사다.

적패 없는 동1국에서 PPO 한 자리와 고정 웹 AI 세 자리가 64국을 두었다. 시드 1000200000–1000200063에서 매번 좌석을 돌리고 동점은 초기 좌석 순으로 처리했다. PPO의 1~4위 횟수는 5 / 21 / 10 / 28회, 평균 2.953 ± 0.131위, 국당 순점 변화는 -1,534.4점이었다. 화료는 4회, 방총은 16회다. 동1국 뒤 바로 멈추므로 반장 순위 보정과 단위점을 쓰지 않았다.

[후속 공개 평가](https://github.com/nissymori/mahjax/blob/f4f1b8003878abdcd7ba842c568b557aa7ecb7e1/examples/ppo/README.md)는 적패 4인 반장, 고정 상대 3자리, 최대 점수 행동, 역배치, 행당 20,000반장이다. 여기서는 로컬 천봉 규칙에서 두 방향을 각각 8반장씩 시범 실행했다. 1000190000부터 1000190007까지 시드 하나당 비교할 한 자리를 동남서북 순으로 바꾸고 배치만 뒤집었다. 두 배치의 점수를 서로 빼서 승점으로 쓰지 않는다. 네 자리는 각자의 순위를 최적화한다. 같은 초기 패산이어도 울기, 연장, 종료 조건으로 이후 진행이 달라진다.

[대국 실행기](../experiments/mahjong_arena.py)는 초기 패산 해시, 좌석, 강제 여부, 선택, 국별 정산을 저장한다. 매 판 정책 없이 재생해 모두 일치한 결과만 집계한다. 상대 손패와 비공개 쯔모는 [MJAI 변환](../experiments/mahjong_external.py) 시 숨긴다. MahJax에는 [공개 정보 기반 입력](../experiments/mahjong_mahjax.py)을 전달한다. 로컬 엔진은 리치와 타패를 묶고 론·울기를 순서대로 제안한다. 같은 종류가 제안되지 않은 단계에선 패스한다. PPO는 타패의 물리 패별 확률을 먼저 합산하고 그 안에서 리치를 고른다. Prism은 명깡·가깡 뒤 다음 타패나 깡 이전에는 추가 도라를 입력할 수 없어 해당 표시를 그 시점까지 보류한다. 환경 정산은 그대로다. 재생 검사만으로 각 모델 원본 엔진과 입력·행동의 완전한 일치를 증명할 수는 없다.

## 실행 방법

로컬 Linux x86-64 CPU 평가용이다. 외부 플랫폼에 접속하지 않는다. 최초 설치에만 인터넷을 쓴다. 프로젝트 가상환경과 모델을 갖춘 뒤 [설치 스크립트](../scripts/mahjong_opponents.sh)를 사용한다. 모델별로 `all` 대신 `mahjax`, `mortal`, `epsilon`을 줄 수 있다. 배포처의 라이선스와 이용 조건을 따른다. 파일은 Git에서 제외한 `runs/refs/players`와 `runs/mahjax-weights`에 보관한다.

- MahJax는 공식 Python 0.4.1과 JAX 0.6.2, Flax 0.10.7 조합을 쓴다.
- Mortal은 Rust 1.93으로 CPU용 libriichi를 빌드했다. 배포본에 없는 exe-wrapper는 임시 빌드 복사본에서만 제외했다.
- Prism은 JDK 21, CMake, Ninja, clang++, unzip이 필요하다. JAVA_HOME을 JDK 21 경로로 둔다. 공식 리뷰 JAR와 가중치를 쓰고 [DJL 포크](https://github.com/KoutaChan/djl-rocm/tree/44249bdaf5b4b223508abe49035fb1b92e9f3b4b)의 Linux CPU JNI만 별도로 빌드한다. 현재 머신에서는 로컬 JDK도 준비했다.

```bash
bash scripts/mahjong_opponents.sh all
bash scripts/mahjong_arena.sh epsilon --games 8 --workers 2 --out runs/mj-arena-epsilon
ckpt=runs/mj-ppo-public_players_forecast_critic-v1/step-0096.pt
bash scripts/mahjong_arena.sh mahjax --checkpoint "$ckpt" --games 8 --out runs/mj-arena-ppo96-mahjax
bash scripts/mahjong_arena.sh mortal --checkpoint "$ckpt" --games 8 --out runs/mj-arena-ppo96-mortal --verify-only
bash scripts/mahjong_arena.sh web --single-no-red --checkpoint "$ckpt" --start 1000200000 --games 64 --out runs/mj-arena-ppo96-single
```

같은 설정과 출력 경로로 재실행하면 완료한 판은 재생하고 남은 판만 진행한다. `--games`는 배치별 판수다. 비교 상대를 고정한 새 모델의 평가 예시는 아래와 같다. 훈련 완료 후 같은 시드로 웹 AI와 과거 모델을 각각 상대한다. 업데이트 64와 128은 사전에 정한 예시다.

```bash
run=runs/mj-ppo-public_players_forecast_critic-v3-w96-cuda-G
bash scripts/mahjong_arena.sh web --checkpoint "$run/step-0128.pt" --start 1000210000 --games 8 --out "$run/vs-web"
bash scripts/mahjong_arena.sh past --checkpoint "$run/step-0128.pt" --previous "$run/step-0064.pt" --start 1000210000 --games 8 --out "$run/vs-past"
```

## 천봉 기록을 읽는 법

[천봉 공식 단위표](https://tenhou.net/man/index.html)에서 십단과 천봉위는 서로 다른 등급이다. [Suphx 논문](https://arxiv.org/pdf/2003.13590#page=18), [NAGA 공식 서비스](https://naga.dmv.nico/naga_report/top/), [LuckyJ 연구자 기록](https://haobofu.github.io/)에서 확인한 최고 도달 기록은 각각 십단이다. LuckyJ의 10.68은 대전 성적에서 추정한 안정단이다. 세 모델의 천봉위 취득 기록이나 해당 실전 모델을 이 평가기에 넣을 수 있는 공식 가중치 공개본은 확인하지 못했다. NAGA의 천봉 개인방 초대 기능은 별도 서비스다. 이번 실험은 온라인 대국이나 유료 호출을 사용하지 않았다.
