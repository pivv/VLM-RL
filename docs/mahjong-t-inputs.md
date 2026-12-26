# 마작 T의 입력과 부로 처리

[다음 실험 U의 손패별 부로·울기 후보와 웹 AI 비교](mahjong-u-responses.md) · [내 손패 전망 측정](mahjong-beliefs.md)

T는 [S의 1,024반장 일정](mahjong-s-recipe.md)과 순위 효용, 자체 GRP, 후보 두 개의 국말 분기 비교를 유지한다. `--defense-targets`와 `--extended-plans`를 켜고 S와 다른 경로에 저장한다. S의 1,373,692개에서 T의 1,378,108개로 파라미터 4,416개가 늘어난다. 검증용 2반장에서 PPO 1회와 저장본 재로딩을 확인했다. 승률 개선은 아직 평가하지 않았다.

## 5통 퐁은 어디에 남나

퐁을 제안받으면 행동 토큰이 손에 있는 두 장을 인덱스로 읽고, 가져올 한 장의 패종과 출처를 읽는다. 치·퐁 직후에 버릴 수 있는 패마다 손패의 샨텐과 역 거리를 계산한다. 행동 토큰은 이 후보에 속하는 결과만 교차 어텐션으로 읽는다.

퐁을 실행한 뒤에는 사용한 두 장이 손패에서 빠진다. 세 장의 패 임베딩을 합치고 퐁, 행위자, 출처, 가져온 위치, 시간 임베딩을 더한 공개 사건 토큰 **하나**가 남는다. Actor는 손패·사건·도라 표시패와 판 토큰을 함께 인코딩한다. 5통이 한 장 더 남아 있으면 그 한 장은 여전히 버릴 수 있다. 가깡은 새 사건으로 남고, 확정 부로를 셀 때는 앞선 퐁을 대체한다. [토큰화](../vlm_rl/envs/mahjong/policy.py)와 [실제 대국 검증](../tests/mahjong/test_t_inputs.py)을 참조한다.

| 공개 모델 | 부로 표현 | 형태를 읽는 방법 |
|---|---|---|
| [MahJax PPO](https://github.com/nissymori/mahjax/blob/f4f1b8003878abdcd7ba842c568b557aa7ecb7e1/mahjax/baselines/ppo_feature.py) | 34개 패종 행에 손패와 4인 × 4부로의 별도 채널 | 치의 3개 패종에 같은 부로 번호를 쓴다. |
| [Miai의 Mikiri v2613](https://github.com/nanomena/mikiri/blob/v2613/src/mikiri/riichi/projection.cpp) | 각 패종에 손패 장수와 좌석별 부로 슬롯을 따로 둔다. | 치면 세 행, 퐁이면 한 행에 종류를 표시하고 16계열 구조 거리를 계산한다. |
| [Epsilon-Prism v760](https://github.com/KoutaChan/Epsilon/blob/epsilon-prism-v760/epsilon-prism/src/main/java/com/epsilon/prism/input/EventTable.java) | 34개 패종과 별도 사건 토큰에 패종 ID를 쓴다. | [관계 정보](https://github.com/KoutaChan/Epsilon/blob/epsilon-prism-v760/epsilon-prism/src/main/java/com/epsilon/prism/model/RelationClass.java)로 패종 간 관계와 사건 간 연결을 구별한다. 치의 기준 패와 실제 울린 패는 별도다. 퐁은 원래 타패, 가깡은 앞선 퐁에 연결한다. |
| 우리 T | 남은 손패는 1장당 1개, 부로는 사건당 1개 | 이력에서 부로를 읽고, 실제 확정 부로를 포함한 역 거리를 후보에 넣는다. |

예를 들어 123통·12삭·동동동·북북에 123만 치가 있으면 3삭으로 삼색동순이 완성된다. 같은 손에서 치만 456만으로 바꾸면 삼색동순까지 거리가 늘어나는지 검사한다. 멘젠·부로가 섞인 단순 장수 합산으로는 치의 숫자 구성을 바꿀 수 없다는 제약을 잃는다.

## 정보가 들어가는 위치

| 경로 | 계산과 한계 |
|---|---|
| 내 비공개 판 토큰 | 현재 내 후리텐과 일시 후리텐. 론을 제안받은 시점에 아직 거절하지 않은 것을 반영한다. 공개 예측기의 입력에는 넣지 않는다. |
| 네 좌석 토큰 | 나·하가·대면·상가가 같은 3개 항목을 사용한다. 유국만관 유지 여부, 공개 역패 판수, 공개 도라 수다. 연풍패는 2판이고 가깡은 물리 패를 한 번씩만 센다. 아직 공개되지 않은 우라도라는 제외한다. |
| 상대 3명 토큰 | 직접 론·제3자 론·쯔모로 내가 추월할 필요점에 더해, 상대가 나를 직격하거나 쯔모해 역전할 최소 타점을 넣는다. [점수 계산](../vlm_rl/envs/mahjong/placement.py)은 동점 순서, 친자, 본장, 공탁을 반영한다. 이미 앞선 상대는 0이고 일반 단독 화료 점수표 기준이다. |
| 타패와 울기 후속 선택 | 최저 샨텐에 일반형 샨텐을 별도로 추가한다. 고정 부로를 반영한 핑후·바깥패 계열·일기통관·삼색동순·삼색동각·이페코 계열·산안커·소삼원·역만 계열의 구조적 거리와 불가능 여부를 넣는다. 7 이상은 묶는다. 유국만관이 타패 직후 유지되는지도 알려 준다. 타인이 이후에 그 패를 우는지는 별도 예측이다. |
| 향후 1~3쯔모 | 미확인 N장, 현재 유효패 U장일 때 k회 내 적중을 1 − C(N−U,k)/C(N,k)로 계산한다. 텐파이 전에도 적용한다. 유효패가 바뀌지 않고 미확인 위치가 균등하다는 가정이다. 실제 남은 턴이나 상대의 행동을 시뮬레이션한 결과로 해석할 수 없다. |
| 리치 선언 후보 | 동일한 물리 패를 다마로 버리는 경우와 비교한다. 론·쯔모별로 반장 종료 비율, 현재 순위 효용 변화, 반장 종료 시 효용 기여분, 순수령점 차이를 넣는다. 공개된 도라와 미확인 대기 장수로 가중하고 론 출처 3명은 균등하다. 단독 화료 가정이며 일발·우라·책임지불·대기별 실제 출현률은 반영하지 않는다. |

[결과 행](../vlm_rl/envs/mahjong/yaku_distance.py)에서 대응하는 타패·후속 타패와 함께 계산한다. 리치의 8개 차이는 해당 리치 선택에만 넣는다. Actor와 Critic의 판·좌석 투영은 가중치를 공유하지 않는다. 패별 마지막 행동 시점은 따로 추가하지 않았다.

**구조적 거리와 화료 확률의 구분**이 중요하다. T도 내 손패 전망 예측기는 [기존 10개 표적](../vlm_rl/envs/mahjong/hand_forecast.py)을 유지한다. 삼색동순에 가까워지는 타패를 식별할 수 있어도 삼색동순 화료 확률을 별도로 출력하지는 않는다. 핑후의 대기 형태와 산안커의 론·쯔모 차이 등 실제 역 성립 여부는 규칙 엔진이 판정한다.

## 실행과 의존성

저장소 루트에서 실행한다. T는 각 인코딩 프로세스에서 최초 사용 시 C++17 컴파일러(`CXX` 또는 `c++`)로 임시 공유 라이브러리를 만든다. [Mikiri v2613 거리 계산](https://github.com/nanomena/mikiri/blob/v2613/src/mikiri/riichi/dp_distance.hpp)의 두 소스 파일과 [MIT 고지](../vlm_rl/envs/mahjong/native/mikiri/LICENSE)를 패키지에 포함했다. Miai 모델이나 학습 데이터, 외부 서버는 필요 없다.

```bash
bash scripts/mahjong_ppo.sh public_players_forecast_critic train --experiment T --workers 2 --dry-run
PYTHON_BIN=.venv/bin/python bash scripts/mahjong_arena_speed.sh --device cpu --experiment T --tables 8 --workers 2 --steps 32
.venv/bin/python -m pytest -q tests/mahjong/test_t_inputs.py
```

학습은 첫 명령에서 `--dry-run`을 빼면 된다. S와 T의 같은 연습 국면 24개를 캐시 예열 후 한 스레드에서 번갈아 6회 인코딩했다. 회차별 평균의 중앙값은 S 15.80ms, T 17.21ms였다. 실제 대국에서는 같은 패가 반복되는 빈도와 처리 비용이 달라질 수 있다.
