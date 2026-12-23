# 달무티 실험과 웹 대국

[달무티 열기](http://localhost:8770) · [마작 열기](http://localhost:8765) · [친구와 연결하기](tables.md)

[카드 단위 Transformer 두 구조의 PPO 비교와 승급 실험](dalmuti-attention.md) · [한 판에 전략 벡터 하나를 쓰는 PPO](dalmuti-goals.md) · [Astra 조언 100건의 분기 검증과 추가 학습](dalmuti-astra.md)

[묶음 어텐션](dalmuti-groups.md) · [숫자와 장수 선택 순서 비교](dalmuti-conditional.md) · [실험 순위표](../runs/dalmuti-conditional-scratch/standings.html)

[Backbone A 전체를 읽는 제출 토큰 Decoder](dalmuti-decoder.md) · [Decoder와 Sampling 비교 순위표](../runs/dalmuti-decoder/decoder.html)

## 플레이

`bash scripts/dalmuti.sh`로 시작한다. 기존 Solver에 카드 그림과 학습 가중치가 없어 웹에서는 새로 그린 SVG 문양과 CSS 카드를 쓴다. 서버가 시작할 때 `runs/dalmuti-web.pt`가 있으면 Transformer PPO를 불러오며, 없으면 합법 수에서 균등하게 고른다. 상단에 실제 상대 종류를 표시한다. 별도 가중치는 `--model runs/dalmuti-league48.pt`로 지정한다. 웹에서 AI 좌석은 한 체크포인트를 공유한다.

* 새 대국에서 4~8명과 판 수를 정한다. 혼자 두기, 친구 방, AI 관전을 지원한다. 관전에서는 전체 손패를 보고 일시정지, 한 수 진행, 속도 변경을 할 수 있다.
* 아래쪽이 내 손패다. 위쪽은 다음 사람부터 진행 순서대로 표시한다. 숫자를 한 번 누르면 낼 패가 올라온다. 같은 숫자를 다시 누르거나 내기 버튼 또는 Enter로 확정한다. 다른 숫자를 누르면 선택이 바뀐다. ×와 Esc는 취소다.
* 선공은 해당 숫자의 일반 카드를 전부 선택한다. 일부만 내거나 광대를 추가하려면 장수를 바꾼다. 선택지가 다섯 개 이상이면 목록을 쓴다. 후공은 테이블의 장수에 맞춰 일반 카드부터 채운다. 광대 사용량을 바꿀 수 있을 때는 J 옆의 ↻를 누른다. 광대만 따로 내고 싶으면 광대를 먼저 선택한다.
* 세금 교환은 서로 다른 숫자를 고를 수 있어 한 장씩 선택하고 교환하기로 확정한다. 패스와 혁명도 각각 확정 버튼이 있다.

## 규칙과 이전 코드의 차이

[공식 규칙서](https://media.wizards.com/2015/downloads/ah/great_dalmuti_rules.pdf)의 기본 규칙과 선택 점수제를 적용했다. 비교 기준은 형제 폴더 DalmutiSolver의 main.py와 dalmuti.py다. 새 엔진은 이 폴더를 import하지 않는다.

| 항목 | 적용 방식 |
|---|---|
| 인원과 카드 | 옛 실행 예시는 6명이며 엔진은 인원 인자를 받는다. 새 구현은 4~8명과 80장을 기본으로 한다. 1~12는 숫자만큼, 광대는 2장이다. 4인 57장과 5인 68장은 학습 옵션 `--stripped`로 켠다. |
| 신분 | 첫 순서는 균등 순열로 추첨한다. 이후에는 직전 판에서 다 낸 순서가 신분이 된다. 고정된 참가자 ID와 현재 순서를 구분한다. 대달무티부터 한 장씩 돌린다. |
| 세금 | 하위 두 명은 가장 좋은 2장과 1장을 각각 내고 상위 두 명은 임의의 2장과 1장을 고른다. 기존 상위의 자동 선택을 없앴다. 양측 선택이 끝나면 동시에 교환하며 교환 내용은 당사자에게만 보인다. |
| 혁명 | 광대 2장을 받은 사람이 자발적으로 세금을 면제한다. 대빈민이 선언하면 신분 순서도 뒤집는다. 숫자의 우열은 그대로다. 첫 판 자동 면세 옵션은 `--first-revolution`이다. |
| 패스 | 패스한 사람도 차례가 돌아오면 참여한다. 마지막으로 낸 사람이 손을 비운 경우에도 남은 모든 사람이 한 번씩 응답한다. 전원 패스 시 그 다음 생존자가 선공한다. |
| 광대 | 일반 카드와 함께 내면 그 숫자가 된다. 단독은 13이다. 광대 두 장만 함께 내는 경우는 규칙서의 표현이 모호해 기존 Solver처럼 13 두 장으로 처리한다. |
| 보상 | 각 판에서 나보다 늦게 나간 인원 수로 정산한다. 기존 신분 유지·상승 여부와 별개로 1위율과 평균 순위를 기록한다. 추가 변형 규칙과 9인 이상은 구현 범위에서 제외했다. |

## 학습과 검증

```bash
.venv/bin/python -m experiments.dalmuti --players 6 --updates 48 --episodes 32 --seed 128 --device cpu --save runs/dalmuti-web.pt --replay runs/dalmuti.html
.venv/bin/python -m experiments.dalmuti --players 6 --updates 48 --episodes 32 --seed 128 --device cpu --opponents league --snapshot-every 4 --pool-size 8 --save runs/dalmuti-league48.pt
.venv-cuda/bin/python -m experiments.dalmuti --device cuda --players 6 --updates 2 --episodes 16
```

[환경](../vlm_rl/envs/dalmuti.py)의 한 스텝은 본인 결정부터 다음 본인 차례나 종료까지다. [Transformer](../experiments/dalmuti.py)는 내 패, 테이블, 준 패, 받은 패 및 신분순으로 정렬한 최대 8명의 공개 정보로 [B, 12, 18]을 만든다. 각 행은 13개 카드 빈도와 문맥 5개로 구성한다. 다른 사람의 손패와 미공개 교환은 입력에서 제외한다. 공용 행동 어휘를 현재 합법 수 순서로 모아 [B, A_max]를 만들고 패딩은 음의 무한대로 가린다. 가치 출력은 [B]다. 기본 설정은 무작위 초기화, 할인율 1, 업데이트당 PPO 2 epoch, 에피소드당 한 판이다. 여러 판에 걸친 신분 변화는 `--hands 3` 등으로 학습한다. HTML 리플레이는 별도 시드에서 무작위 상대와 둔 판을 기록한다.

[AlphaStar](https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/)에서는 지도학습으로 시작한 여러 정책을 리그에서 경쟁시켰다. [이번 리그](../experiments/dalmuti_league.py)는 한 학습자의 고정된 과거 정책을 상대 풀로 쓴다. 가장 최근 공개 세대 한 명을 포함하고 가능한 한 서로 다른 세대를 골라 좌석에 섞는다. 세대가 모자라면 반복 배치한다. 경기 중 신분이 바뀌어도 상대 정책은 참가자를 따라간다. 분기 평가 시 동일한 상대 구성과 숨은 패를 복원한다. 새 시드는 앞으로 일어나는 추첨과 상대의 행동 난수만 변경한다. 모델은 업데이트 사이에만 추가하고 최대 개수를 넘기면 가장 오래된 세대부터 뺀다. 기본 실험인 `experiments.dalmuti`는 학습자만 저장한다. 카드 단위 실험인 `experiments.dalmuti_compare`는 학습자와 전체 리그, Adam, 난수 상태를 함께 저장한다. 사람 기보, 전용 약점 공략 정책, 승률 기반 매칭은 도입하지 않았다.

### CPU 예비 결과

6인 단판, 동일 초기화와 학습 시드 128, 학습 방식별 1,536판. 학습과 별도의 딜 시드 1,000,000,000부터 1,024판에서 균등 무작위 상대 5명과 평가했다. 각 조건에서 정책 표본 난수 시드를 912345로 맞추고 64판씩 묶었다. CLI 기본 평가는 이와 별도로 학습 전후 32판이다.

| 학습 상대 | 평균 순위 | 1위율 |
|---|---:|---:|
| 초기 정책 | 3.487 | 17.09% |
| 무작위 | 3.130 | 22.66% |
| 과거 정책 리그 | 3.134 | 22.85% |

한 학습 시드에서 리그와 무작위 상대 학습의 순위 차이는 0.004등이었다. 이 결과만으로 리그의 우위를 판단하기 어렵다. 여러 학습 시드와 고정된 강한 상대 풀로 재검증이 필요하다. 실제 Astra 호출은 이 실험에 포함하지 않았다. 분기 테스트에서는 결정론적 가이드를 사용해 기존 수집기와의 연동을 확인한다.
