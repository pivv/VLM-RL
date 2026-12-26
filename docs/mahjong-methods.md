# 마작 모델과 학습 방법 비교

2026년 12월 24일 기준 · [실험별 설정](mahjong-training.md) · [학습 진단](mahjong-learning.md) · [GPU 병렬 실행과 환경 검증](mahjong-jax.md) · [장비와 AWS 비용](mahjong-cost.md) · [기존 웹 AI 대국](mahjong-arena.md) · [예측기 의존도와 순위 실험](mahjong-prediction.md)

## WC와 공개 모델

[WC 학습 레시피](mahjong-wc.md)와 [모델 흐름](mahjong-wr.md)을 기준으로 비교한다. ✓는 구현 확인, △는 일부 차용, —는 해당 공개 실행 경로에서 사용하지 않는 기능, ?는 공개 자료로 확인하기 어려운 부분이다. 파라미터 수의 집계 범위는 다르다. WC는 학습용 헤드를 포함하고, Epsilon은 GRP를 제외하며, Miai는 배포된 Actor와 결과 모델의 합이다.

| 항목 | 우리 WC | [MahJax PPO v0](https://huggingface.co/nissymorimori/mahjax-baselines) | [Epsilon-Prism v760](https://qiita.com/KoutaChan/items/859a9df2c26f3c911a45) | [Miai / Mikiri v2613](https://github.com/nanomena/mikiri/blob/v2613/spec/format_v1.md) | [Mortal-S42](https://huggingface.co/haor/Mortal-S42) |
|---|---|---|---|---| --- |
| 파라미터 | 1,417,837 | 5,604,552 | 1,939,604 | 24,585,091 | 10,835,631 |
| 본체 | 손패와 판을 연결하는 Transformer | 공유 ResNet | 후보별 가치 Transformer | 패종·좌석·시간 Transformer | ResNet·Dueling DQN |
| 백본이 분리된 PPO Actor와 Critic | ✓ | — 공유 | — 후보 가치 학습 | ? | — |
| 상대 위험과 내 전망을 행동 결정에 명시적 재입력 | ✓ 가치 쪽도 사용 | — | — 배포 시 보조 헤드 제외 | — 배포판은 정책에서 결과 모델 방향 | — |
| HL-Gauss 상태가치 | ✓ | ✓ | — | ? | — |
| GRP 국말 순위 효용 | ✓ 일반 자기대국 | — | ✓ | ? | ✓ 학습용 |
| 같은 국면의 행동을 바꿔 국말까지 비교 | △ 두 후보, 각 2번 | — | ✓ 다후보 | ? | — |
| 운에 따른 결과 편차 완화 | △ 두 시드의 미사용 패산 비교 | — | ✓ 사건별 보정 | ? | — |
| TEMPO | △ 25회부터 보조 Q 차이만 | — | ✓ | ? | — |
| 역·울기·종반·수비별 1국 연습 | ✓ 8,320국 | — | ? | ? | — |
| 규칙과 학습 모두 GPU에서 병렬 처리 | — CPU 워커 | ✓ | ? | ? | — 오프라인 |

- **WC**는 정확한 계산, 불확실한 예측, 전략 선택을 구분한다. 한 패의 위험과 전망을 정책·가치에 함께 넣어 각각의 기여도를 제거 실험으로 확인할 수 있다. 잘못된 예측이 양쪽에 동시에 영향을 줄 수 있고 계산 비용도 든다. WR 대비 구조와 레시피가 동시에 바뀌어 대국 결과로 각각의 기여도를 분리할 수 없다.
- **MahJax**는 [GPU 병렬화와 1,800만 반장 학습](https://github.com/nissymori/mahjax/tree/f4f1b8003878abdcd7ba842c568b557aa7ecb7e1/examples/ppo)이 강점이다. WC는 별도의 JAX 실험 경로에 있는 장치 내 환경 전이를 쓰지 않는다.
- **Epsilon**은 [공개 학습 방식](https://qiita.com/KoutaChan/items/859a9df2c26f3c911a45)에서 약 4,860만 반장과 운 보정을 보고한다. WC는 PPO를 유지하며 연습 국면의 대안을 비교한다. 같은 패산을 써도 울기 후 쯔모 순서가 바뀐다. Epsilon처럼 좌석별로 쯔모를 대응시키지 않는다.
- **Miai**는 [공개 추론 명세](https://github.com/nanomena/mikiri/blob/v2613/spec/format_v1.md)에서 시간과 공간을 분리해 읽는다. WC의 공개 이력은 사건 단위이고 좌석마다 패종 쿼리 34개가 이력을 읽는다. Miai의 학습 커리큘럼은 단정할 수 없다.

- **Mortal-S42**는 [공개 훈련 설정](https://huggingface.co/haor/Mortal-S42/blob/main/training_config.json)상 기보 기반 오프라인 학습이다. 이 공개판의 특징을 다른 Mortal 버전에 일반화할 수 없다.
- **기존 웹 AI**도 [손패 모델](../legacy/mahjong/inference/hand_network.py)에 상대 예측을 주입한다. WC에서는 예측기, 정책과 가치가 자기대국에서 함께 학습한다. [웹 AI의 외부 상대별 104반장](mahjong-arena.md)은 WC가 참여하지 않은 별도 실험이다.

위 표는 구현 비교다. WC의 실전 우열은 검증 전이다. 아래는 이전 S와 J 실험 당시의 구성이다.

## S와 외부 모델

| 항목 | 우리 S | MahJax PPO v0 | Epsilon-Prism v760 | Miai / Mikiri v2613 |
|---|---|---|---|---|
| 공개 가중치 또는 실험 파라미터 | 1,373,692 | 5,604,552 | 1,939,604 | 24,585,091 |
| 본체 | 독립 Actor·Critic, 별도 공개 Transformer | 잔차 합성곱, 정책·가치 공유 | Transformer와 행동 후보별 가치 | 패종·좌석·레지스터의 공간·시간 어텐션 |
| 행동별 역 거리와 선택 후 전망 | 규칙 함수 11경로, 선택별 미래 전망 | 별도 전망 재입력 없음 | 후보 점수와 보조 타깃 | 16계열 거리, 선택별 별도 결과 모델 |
| 상대 예측을 정책에 재입력 | ✓ 상대별 위험·0~4장 분포, 공개로 본 내 손패 포함 | — | — 배포 시 보조 헤드 제외 | — 공개 추론에서는 결과 모델이 정책 표현을 읽음 |
| 학습 | PPO, 두 후보 국말 비교와 예측 보조 손실 | 대규모 병렬 PPO | PRISM + TEMPO | FTT·VRPO 응용, 세부 설정 미공개 |
| GRP | ✓ 국 경계 예상 순위 효용 변화 | — | ✓ | ? |
| 운 보정·후보 평가 | 같은 패산의 두 행동 | 별도 분기 없음 | 쯔모·깡도라·우라도라 보정과 다후보 비교 | ? |
| 시작 국면 연습 | 전원 텐파이·혼합·역·방어·남4국 | 해당 공개 PPO에는 없음 | 동일 레시피 확인 안 됨 | ? |
| 전체 환경 GPU 실행 | 별도 JAX 경로. S는 CPU 규칙 워커 | ✓ | ? | ? |

- [MahJax 훈련 코드](https://github.com/nissymori/mahjax/blob/f4f1b8003878abdcd7ba842c568b557aa7ecb7e1/examples/ppo/ppo.py)에서 참고한 항목은 분포형 가치 손실과 정책·가치 GAE의 분리다. S는 193칸 HL-Gauss를 쓰고 λ를 0.8과 0.95로 정했다. [공개 PPO 저장본](https://huggingface.co/nissymorimori/mahjax-baselines)은 0.5와 0.8을 쓴다. 장치 내 환경 벡터화는 S에 통합하지 않았다.
- [Epsilon 개발자 설명](https://qiita.com/KoutaChan/items/859a9df2c26f3c911a45)과 비교하면 S는 GRP, 분기 비교, 모델 자신의 일반 대국으로 순위 신호를 학습하는 경로가 있다. 여러 후보를 한 번에 평가하거나 운을 별도 보정하고 과거 표적을 TEMPO로 누적하는 부분과 리치·다마 차이 전용 헤드는 들어가지 않았다. S의 보조 라벨 리플레이는 TEMPO와 목적이 다르다.
- [Mikiri 공개판](https://github.com/nanomena/mikiri/releases/tag/v2613)의 내보낸 가중치는 로컬에서 Actor 19,652,376개와 결과 모델 4,932,715개로 계산했다. [입력 명세](https://github.com/nanomena/mikiri/blob/v2613/spec/format_v1.md)와 [변환 코드](https://github.com/nanomena/mikiri/blob/v2613/src/mikiri/riichi/projection.cpp)를 보면 폭 512, 6블록의 Actor가 34종·4좌석·1레지스터를 128시점에 걸쳐 읽는다. 보상 방식 A/B/C도 입력한다. 별도 폭 256 결과 모델은 Actor의 키·값을 받아 행동 결과와 위험도 등을 예측한다. [역 거리 계산](https://github.com/nanomena/mikiri/blob/v2613/src/mikiri/riichi/dp_distance.hpp)에서 평화·삼색동순·일기통관·삼암각·찬타 계열과 유국만관 유지 여부 등은 S의 추가 검토 항목이다. S에는 직격·타가 론·쯔모별 역전 기준을 추가했다.
- [개발자 설명](https://x.com/nanomena0/status/2133470810471825531)은 최종 대국 보상으로 학습하며 [FTT](https://arxiv.org/abs/2611.35759)와 [VRPO](https://arxiv.org/abs/2605.19235)를 응용했다고 밝힌다. VRPO 논문은 PPO 계열의 업데이트에 중앙집중식 Q 추정과 분산 감소를 활용한다. [공개 저장소](https://github.com/nanomena/mikiri)는 추론 중심이다. 논문의 세부 하이퍼파라미터나 별도 울기 연습 사용 여부를 공개 모델 설정으로 단정할 수 없다.

## 기존 J와 JAX 비교

비교 범위는 실제 사용한 버전이다. ✓는 해당 경로에 구현, △는 일부 구현 또는 실행 검증 전, —는 해당 학습 경로에서 사용하지 않음, ?는 공개 근거 부족을 뜻한다. 체크 개수로 강함을 평가할 수 없다.

## 모델

| 항목 | 우리 J | 우리 JAX | MahJax PPO v0 | Epsilon-Prism v760 | Mortal-S42 |
|---|---|---|---|---|---|
| 파라미터 | 1,280,461 | 1,019,970 | 5,604,552 | 1,939,604 | 10,835,631 |
| 주 구조 | Transformer | Transformer | 1D ResNet | Transformer | 1D ResNet |
| 폭 × 깊이 | 96 × 공개 2, 정책 4, 가치 3 | 128 × 정책 4, 가치 3 | 256 × 9블록 | 256 × 2층 + 후보층 | 192 × 40블록 |
| 주요 입력 | 물리 패, 행동, 공개 사건, 좌석 | 판, 좌석 4, 패종 34 | 34종 × 889 | 패종 34, 관계, 행동 후보 | 1,012 × 34 |
| 출력 | 합법 후보 및 조건부 리치 확률 | 87행동 로짓 | 87행동 로짓 | 후보별 상대가치 | 46행동 Q값 |
| 정책과 상태가치의 독립 백본 | ✓ | ✓ | — 공유 | — 후보 가치 | — Dueling DQN |
| 상대별 텐파이·대기·위험 보조 예측 | ✓ | — | — | ✓ | — |
| 내 선택별 텐파이·역·타점 전망 학습 | ✓ | — | — | ✓ | — |
| 위 예측값을 추론 시 행동 결정에 재입력 | ✓ | — | — | — | — |
| 위 예측값을 별도 Critic에 입력 | ✓ | — | — | — | — |
| 상대별 위험을 내 손패에 직접 결합 | ✓ | — | — | — | — |
| 확정 안전패 정보를 명시적으로 입력 | ✓ 근거별 구분 | ✓ 통합 표시 | ✓ 현물·리치 후 통과 | ? | ? |
| 리치와 다마의 가치 차이를 전용 헤드로 학습 | — 조건부 확률 | — | — | ✓ | — |

우리와 Epsilon은 학습용 헤드까지 포함한다. Epsilon의 별도 최종 순위 예측기(GRP)는 제외했다. S42는 공개 추론 모델 기준이다. J와 JAX는 모두 헤드 4개, FFN 폭은 각각 192와 256이다. J의 공개·정책·가치 깊이는 세 경로별 값이다. 고정 행동 수와 한 시점의 합법 후보 수는 구분한다.

- [우리 J의 정책](../vlm_rl/envs/mahjong/policy.py)에서 좌석별 쿼리는 공개 이력을 읽고 셀프 어텐션을 거친다. 내 공개 정보로 상대에게 어떻게 보일지도 예측한다. 상대 셋의 추정은 내 손패로 보정한다. Actor는 한 층 인코딩한 뒤 디코더 세 층에서 상대 정보와 크로스 어텐션을 한다. 첫 디코더 층 뒤에 내 행동별 전망을 합친다. Critic으로 전달할 때 예측의 기울기를 끊는다. 전략 슬롯 g는 J에 쓰지 않는다.
- [우리 JAX 모델](../vlm_rl/parallel/model.py)은 게임에서 받은 전역·좌석·객체·행동 특징을 인코딩한다. 대상 패와 행동 종류를 결합한다. [마작 입력 변환](../vlm_rl/parallel/mahjong.py)은 샨텐과 대기, 보이는 장수, 버림패 이력 요약을 계산한다. 현재 두 번째 게임으로의 이식 실험은 남아 있다.
- [MahJax의 공개 PPO](https://github.com/nissymori/mahjax/tree/f4f1b8003878abdcd7ba842c568b557aa7ecb7e1/examples/ppo)는 잔차 블록과 채널 어텐션을 거쳐 정책과 가치로 나뉜다. [공식 체크포인트](https://huggingface.co/nissymorimori/mahjax-baselines)는 `red_4p_ppo_v0`이다. 초기 논문의 단국 행동복제 실험과 학습 방식이 다르다.
- [Epsilon-Prism의 네트워크](https://github.com/KoutaChan/Epsilon/blob/epsilon-prism-v760/epsilon-prism/src/main/java/com/epsilon/prism/model/PrismNetwork.java)는 후보가 상태를 크로스 어텐션으로 읽는다. 상대와 내 전망을 예측하는 보조 헤드는 학습 시 표현을 개선하며 배포 추론에서는 빠진다. [가치 헤드](https://github.com/KoutaChan/Epsilon/blob/epsilon-prism-v760/epsilon-prism/src/main/java/com/epsilon/prism/model/ValueGraphHead.java)는 리치의 추가 가치와 패스 기준 부로 가치를 구한다.
- [Mortal-S42](https://huggingface.co/haor/Mortal-S42)는 제3자가 공개한 Mortal v4 계열 체크포인트다. 원 개발자의 비공개 정책이나 다른 Mortal 버전에 대한 비교로 확대할 수 없다.

## 학습

| 항목 | 우리 J | 우리 JAX | MahJax PPO v0 | Epsilon-Prism v760 | Mortal-S42 |
|---|---|---|---|---|---|
| 주 학습법 | PPO + 쌍별 선호 손실 | PPO | PPO | PRISM + TEMPO | 오프라인 CQL |
| 사람의 행동 기보 없이 정책을 처음부터 학습 | ✓ | ✓ | ✓ | ✓ 정책 | — |
| 현재 모델 자기대국 | ✓ | ✓ | ✓ | ✓ | — |
| 과거 자기 모델을 상대에 섞음 | ✓ 최대 4개 | — | — | — | — |
| 텐파이·희귀 역·방어 합성 배패 | ✓ v3 | — | — | — | — |
| 보조 예측 라벨 전용 리플레이 | ✓ 최대 32,768개 | — | — | — | — |
| HL-Gauss 상태 가치 | ✓ 193칸 | ✓ 193칸 | ✓ 193칸 | — | — |
| 정책 / 가치 GAE λ | 0.8 / 0.95 | 0.8 / 0.95 | 0.5 / 0.8 | — | — |
| 실제 점수 증감과 반장 순위 보너스로 PPO | ✓ | ✓ 반장 | ✓ | — | — |
| 같은 패산에서 대안 행동을 국 끝까지 실행 | ✓ 두 후보 | — | — | ✓ 국면에 따라 합법 전부 또는 선별한 후보 | — |
| GRP로 국 종료 시 최종 순위 효용 평가 | — | — | — | ✓ | ✓ 학습용 |
| 쯔모·깡도라·우라도라 운 보정 | — | — | — | ✓ | — |
| TEMPO로 과거 표적 누적 | — | — | — | ✓ | — |
| GPU 안에서 규칙 전이와 모델 계산 | — 환경 CPU | △ 단일 GPU 코드 | ✓ 여러 GPU | ? | — 오프라인 |
| Astra 등 외부 조언으로 정책 강화 | — | — | — | — | — |

- [J 레시피](../experiments/mahjong_recipe.py)는 8탁 × 128회, 총 1,024반장의 초기 비교용이다. 배우는 도중 상대를 갱신하고 만수·통수 교환을 적용한다. 과거 데이터는 예측기 보조 학습에만 쓴다. PPO에는 해당 회차에 수집한 데이터와 고정된 이전 로그 확률을 쓴다.
- [J의 분기 실험](../experiments/mahjong_counterfactual.py)은 반장당 최대 두 지점에서 실제 행동과 대안을 각각 두 번씩 동결 정책으로 진행한다. 평균 국 점수가 높은 쪽을 보조 손실로 강화하고 동점은 기울기를 주지 않는다. 양쪽의 원래 패산과 상대 손패를 고정한다. 다른 숨은 패에서도 유리한지는 별도 문제다. 분기 결과는 원본 PPO와 가치 표적에 섞지 않는다. 오라스의 순위 보존과 국 점수 극대화가 충돌할 수 있다.
- [MahJax 공개 레시피](https://github.com/nissymori/mahjax/blob/f4f1b8003878abdcd7ba842c568b557aa7ecb7e1/examples/ppo/README.md)는 A100 8장으로 약 1,800만 반장이다. [공개 코드](https://github.com/nissymori/mahjax/blob/f4f1b8003878abdcd7ba842c568b557aa7ecb7e1/examples/ppo/ppo.py)의 8,192탁 병렬 처리량이나 학습량은 우리 1,024반장 실험과 큰 차이가 있다.
- [Epsilon 개발자 설명](https://qiita.com/KoutaChan/items/859a9df2c26f3c911a45)은 약 4,860만 반장 자기대국을 보고한다. [학습 코드 안내](https://github.com/KoutaChan/Epsilon/blob/epsilon-prism-v760/epsilon-prism/README.md)는 정책을 무작위 초기화하고, 별도의 GRP는 기보로 사전학습할 수 있게 한다. [Mortal-S42 학습 설정](https://huggingface.co/haor/Mortal-S42/blob/main/training_config.json)은 GRP와 다음 순위 보조 손실을 쓴다. S 단계는 천봉과 작혼의 기보 총 268,994반장을 사용했다. 이전 단계와 중복이 있어 단순 합산할 수 없다.

## 세 가지 연구 목표의 현재 상태

| 목표 | 확인한 부분 | 남은 검증 |
|---|---|---|
| 비대칭 정보 게임에 공통으로 쓸 구조 | 공개 정보와 내 비공개 정보를 구분하고 추정 결과를 행동에 연결했다. JAX의 테이블 배치와 PPO는 마작 입력에서 분리했다. | 같은 예측 구조를 달무티에서도 검증하고 두 학습 경로의 입력과 행동 표현을 맞춘다. |
| 빠르게 개선되는 학습 레시피 | [축소 실험](mahjong-learning.md)에서 J의 최고 확률 타패가 텐파이를 유지한 비율이 22/125에서 125/125로 올랐다. 텐파이를 유지하는 모든 행동의 확률 합은 16.4%에서 19.2%가 됐다. | 치·퐁을 255회 모두 수락하는 편향이 있다. 정규 I와 J를 같은 환경 전이 수 및 시간으로 비교하고, 방어와 일반 배패의 자율 성적을 검증한다. |
| 외부 AI로 놓친 기회 보완 | 같은 패산 분기, 실제 정산과 보조 손실 분리가 동작한다. [웹 AI와 Astra 대국](mahjong-astra.md)은 별도 실험이다. | 공개 정보에서 드문 기회와 전망 불일치를 선별하고, 먼저 웹 AI가 낸 대안을 같은 조건에서 평가한다. 무작위 분기 및 동일 비용 PPO 대비 효과가 있어야 Astra로 확대한다. |

[기존 웹 AI의 416반장](mahjong-arena.md)은 지도학습 정책의 외부 대국이다. J와 JAX에 대한 외부 강도 평가는 아직 없다.

## S에서 선택한 방법과 남은 차이

| 질문 | S | Epsilon-Prism v760 | MahJax PPO v0 | Miai B v2613 |
|---|---|---|---|---|
| 다른 행동도 실제 환경에서 끝까지 두는가 | 선정한 두 후보를 국말까지 각 2회 | 평시 타패는 전부, 울기 등은 최대 6개 후보 | 공개 기준 모델은 별도 탐색 없음 | PRISM과 같은 분기를 하는지는 미공개 |
| 정책을 갱신하는 신호 | PPO에 두 행동의 선호 손실을 더함 | 운 보정 후 TEMPO로 과거 표적을 누적 | 단일 네트워크가 네 자리를 맡아 PPO | 개발자가 VRPO 응용을 명시. 세부 손실 미공개 |
| 순위 신호 | 초기 진행도, 검증된 자체 GRP, 종료 시 실제 순위 효용 | 국말 GRP | 점수 변화와 순위점 | 대국 전체 종료 보상. 국별 보상 없음 |
| 특수 배패 | 역·조패·울기·남4국·방어에서 일반 대국으로 이행 | 같은 배패 연습을 확인하지 못함 | 공개 기본 설정에 별도 연습 단계 없음 | 같은 배패 연습을 확인하지 못함 |

[Epsilon의 공개 학습 절차](https://github.com/KoutaChan/Epsilon/blob/epsilon-prism-v760/epsilon-prism/README.md)는 선택된 국면에서 패산을 공유한다. S도 같은 국면과 난수를 공유하되 한 번의 분기에서 재귀적으로 다시 분기하지 않는다. 연습을 포함한 1,024반장에 최대 2,048개 지점, 8,192개 국말 연속 진행이 추가된다. 반장 수에 포함되지 않는 시뮬레이션 비용은 따로 기록한다. [MahJax의 공개 PPO](https://huggingface.co/nissymorimori/mahjax-baselines)는 무작위 초기화한 단일 모델로 약 1,800만 대국을 학습했다. 이 규모에서 S의 필요 학습량을 선형으로 추정하기는 어렵다.

### Miai에서 실제로 가져갈 부분

- [입력 변환](https://github.com/nanomena/mikiri/blob/v2613/src/mikiri/riichi/projection.cpp)과 [가중치 명세](https://github.com/nanomena/mikiri/blob/v2613/spec/format_v1.md)에서 확인한 특징은 패종·좌석 관계와 시간축을 나누는 어텐션이다. S는 공개 이력의 개별 사건을 시간순으로 인코딩하고, 34종 쿼리로 손패를 추정한다. 패별 위험과 조건부 실점은 이미 분리돼 있다. Miai의 결과 디코더가 읽은 정보를 정책이 다시 사용하는지는 추론 명세만으로 확인할 수 없다.
- S에는 공개 점수에서 계산한 상대별 역전 필요점을 넣었다. 공개 예측기가 상대의 손패를 추론하는 회로와 분리해 Actor와 Critic의 상대 토큰에 독립적으로 투영한다. 내 행동에 대한 확정 정산은 각 행동에 유지한다. [구현과 가정](mahjong-s-recipe.md)을 참조한다.
- [패종별 시간 정보 실험](mahjong-face-probe.json)은 웹 AI와 L의 마지막 10개 패산 쌍을 5개 묶음으로 나눠 한 묶음씩 검증했다. 20반장 2,447개 타패 국면에서 상대가 각 패를 보유했는지 릿지 회귀로 예측했다. 미확인 장수·좌석별 타패·부로 집계 등 11개 특징에 패별 마지막 손출·쯔모기리·부로 시점 등을 더하면 Brier는 0.17086에서 0.17066, 보유 패 상위 5종 정밀도는 44.55%에서 44.53%로 변했다. 직접적인 비교 대상은 두 소형 회귀식이다. 동일 예산의 FTT와 S를 비교하는 실험은 아직 남아 있다. 현재 결과로는 S의 백본을 바꿀 근거가 약하다.
- 재현하려면 [동일 국면 평가](mahjong-beliefs.md)의 웹 예측 캐시를 만든 뒤 `.venv/bin/python -m experiments.mahjong_face_probe runs/mj-lq-1024/L-vs-web-0768`을 실행한다.
