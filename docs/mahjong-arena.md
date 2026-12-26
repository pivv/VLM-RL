# 마작 1대3 평가

2026년 12월 24일 · [집계와 시드별 순위](mahjong-arena.json) · [새 훈련 실험](mahjong-training.md#병렬-수집과-가치-학습-실험-ag) · [이전 2대2 비교](mahjong-mahjax.md)

## 웹 AI와 외부 네 모델의 416반장

[첫 100반장과 좌석을 균등 배분한 104반장 집계](mahjong-arena-104.json) · [각 모델의 구조와 학습법](mahjong-methods.md)

기존 지도학습 웹 AI와 각 상대가 52개 시작 패산에서 한 번씩 한 자리와 세 자리를 바꿔 가며 두었다. 총 104반장씩이고, 각 방향에서 한 자리의 최초 동·남·서·북을 13번씩 배정했다. 기존 세 상대는 첫 100반장에 4반장을 더했다. Miai B는 104반장을 새로 진행했다. 아래 예비 실험의 웹 AI 대국도 포함한다. MCTS와 Astra는 껐다. **신규 PPO L과 S는 이 대국에 참가하지 않았다.**

| 대결 | 모델 | 평균 순위 | 1위율 | 2위율 | 3위율 | 4위율 | 화료율 | 방총률 | 참여 국 수 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MahJax | 웹 AI | 2.428 | 27.40% | 24.52% | 25.96% | 22.12% | 22.43% | 13.05% | 2,153 |
| MahJax | MahJax PPO v0 | 2.572 | 22.60% | 25.48% | 24.04% | 27.88% | 20.79% | 12.57% | 2,179 |
| Mortal-S42 | 웹 AI | 2.567 | 23.08% | 24.52% | 25.00% | 27.40% | 21.50% | 14.11% | 2,233 |
| Mortal-S42 | Mortal-S42 | 2.433 | 26.92% | 25.48% | 25.00% | 22.60% | 22.06% | 12.62% | 2,235 |
| Epsilon-Prism | 웹 AI | 2.620 | 23.56% | 18.75% | 29.81% | 27.88% | 21.62% | 13.25% | 2,280 |
| Epsilon-Prism | Epsilon-Prism v760 | 2.380 | 26.44% | 31.25% | 20.19% | 22.12% | 20.68% | 10.75% | 2,224 |
| Miai | 웹 AI | 2.558 | 24.04% | 23.56% | 25.00% | 27.40% | 21.94% | 12.99% | 2,224 |
| Miai | Miai B v2613 | 2.442 | 25.96% | 26.44% | 25.00% | 22.60% | 21.10% | 12.41% | 2,256 |

| 상대 | 웹 AI − 상대 평균 순위 | 95% 구간 |
|---|---:|---:|
| MahJax PPO v0 | -0.144 | [-0.356, +0.067] |
| Mortal-S42 | +0.135 | [-0.058, +0.337] |
| Epsilon-Prism v760 | +0.240 | [+0.019, +0.452] |
| Miai B v2613 | +0.115 | [-0.106, +0.346] |

순위율은 상대별로 모델이 맡은 208자리를 기준으로 계산했다. 참여 국 수는 모델이 맡은 각 자리에서 진행한 국 수의 합이다. 화료율과 방총률의 분모는 이 참여 국 수다. 더블 론의 경우 두 승자의 화료를 각각 세고 방총한 사람은 한 번만 센다. 유국만관 정산은 화료 횟수에서 제외했다. 대국 도중 울기와 연장 여부 등에 따라 이후 패산의 소비와 참여 국 수가 달라진다.

평균 순위 차이가 음수이면 웹 AI가 앞선다. 같은 패산의 두 대국을 묶어 5,000회 복원 추출했다. 다중 검정 보정 전 Epsilon과의 차이만 구간 전체가 양수다. 웹 AI는 Epsilon전에서 화료율이 0.94%p 높았고 방총률도 2.50%p 높았다. 2위율은 12.50%p 낮았다. Miai전은 웹 AI의 4위율이 4.80%p 높았으나 평균 순위 차이의 구간에는 0이 포함된다. 모든 대국의 첫 패산과 정산을 다시 검증했다. 외부 모델 간 직접 대결은 포함하지 않는다.

실행기는 `summary.json`에 한 자리씩 맡은 결과를, `all_seats.json`에 양쪽 배치의 모든 자리 통계를, `paired.json`에 같은 패산을 묶은 평균 순위 차이와 구간을 저장한다. 시드별로 양쪽 배치가 모두 재생을 통과한 뒤에 집계에 포함한다. [저장된 집계](mahjong-arena-104.json)에서는 `all_seats`에 위 표의 원자료가 있다.

## 예비 실험과 구형 PPO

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

로컬 Linux x86-64 CPU 평가용이다. 외부 플랫폼에 접속하지 않는다. 최초 설치에만 인터넷을 쓴다. 프로젝트 가상환경과 모델을 갖춘 뒤 [설치 스크립트](../scripts/mahjong_opponents.sh)를 사용한다. 모델별로 `all` 대신 `mahjax`, `mortal`, `epsilon`, `miai`를 줄 수 있다. 배포처의 라이선스와 이용 조건을 따른다. 파일은 Git에서 제외한 `runs/refs/players`와 `runs/mahjax-weights`에 보관한다.

- MahJax는 공식 Python 0.4.1과 JAX 0.6.2, Flax 0.10.7 조합을 쓴다.
- Mortal은 Rust 1.93으로 CPU용 libriichi를 빌드했다. 배포본에 없는 exe-wrapper는 임시 빌드 복사본에서만 제외했다.
- [Miai Mahjong by nanomena](https://riichi.miai.moe/)는 [Mikiri v2613](https://github.com/nanomena/mikiri/releases/tag/v2613) 4인 가중치와 B 설정을 쓴다. B의 순위 가산점은 +45 / +15 / −15 / −45로 순위 사이 간격이 같다. 점수 차이도 반영한다. 각 국, 테이블, 좌석별로 독립된 MJAI 세션에 해당 좌석이 볼 수 있는 이벤트만 보낸다. 엔진과 가중치의 라이선스가 다르며 가중치에는 배포본의 `MODEL-LICENSE.txt`가 적용된다.
- Prism은 C++ 컴파일러가 필요하다. 스크립트가 CMake, Ninja 및 JDK 21을 찾지 못하면 별도로 설치한다. 기존 JDK 21을 사용하려면 JAVA_HOME을 지정한다. 공식 리뷰 JAR와 가중치를 쓰고 [DJL 포크](https://github.com/KoutaChan/djl-rocm/tree/44249bdaf5b4b223508abe49035fb1b92e9f3b4b)의 Linux CPU JNI만 별도로 빌드한다. 현재 머신에서는 로컬 JDK도 준비했다.

```bash
bash scripts/mahjong_opponents.sh all
bash scripts/mahjong_arena.sh miai --start 1000190000 --games 52 --workers 3 --out runs/mj-arena-miai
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
