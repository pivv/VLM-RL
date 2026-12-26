# WU 학습과 대결 자료의 배포 범위

이 문서는 현재 저장소에서 확인한 파일 목록과 출처를 기록한다. 최종 배포 시 파일별 권리를 확인해야 한다.

## 학습

- `bash scripts/mahjong_wu.sh train`은 이 저장소의 마작 엔진으로 학습한다. JAX, MahJax 환경, 웹 AI 가중치, 기보 또는 외부 대결 상대가 없어도 실행된다. `train-arena`에서는 학습이 끝난 뒤 대결용 프로그램을 별도로 실행한다.
- 저장소 루트의 [Apache-2.0](../LICENSE)과 각 외부 자료의 고지를 함께 확인한다. [Mikiri v2613 거리 계산](https://github.com/nanomena/mikiri/tree/v2613/src/mikiri/riichi)은 WU에서 실제 사용하는 소스다. `native/mikiri/riichi/dp_distance.cpp`와 `.hpp` 두 파일 및 [원저작권·MIT 허가 고지](../vlm_rl/envs/mahjong/native/mikiri/LICENSE)를 보관한다. 배포 시 소스와 함께 고지를 포함한다. CUDA 컴파일 시에는 메모리와 표준 라이브러리 호출을 장치용으로 변환한다.
- `checkpoints/mahjong/wh-0388.pt`와 `wt-0264.pt`는 이 프로젝트의 비교용 체크포인트다. 둘 다 초기 WU 학습에 필요하지 않다.

## 실험 자료

- 대결용 외부 프로그램과 모델은 [대결 가이드](mahjong-arena.md)의 설치 절차로 로컬 `runs/`에 둔다. 최종 배포본에 이 폴더와 `model/`, 가상환경, 실행 파일, 다운로드 캐시, 원본 기보를 포함하지 않는다. Git의 무시 규칙은 디렉터리 전체를 압축할 때는 적용되지 않는다.
- Miai의 [배포본](https://github.com/nanomena/mikiri/releases/tag/v2613)에는 엔진과 별도의 `MODEL-LICENSE.txt`가 있다. 대전 평가와 상대 출력을 교사로 쓰는 증류를 구분한다. 증류, 미세 조정, 병합 등을 한 모델을 공개할 때는 해당 조건을 별도로 검토한다.
- MahJax 실험용 모듈, Epsilon과 Mortal 어댑터, 대결 스크립트와 관련 테스트는 실험 재현을 위해 남겨둔다. 배포본에서 필요한 범위와 각 배포처의 소스·가중치 조건을 별도로 확인한다.

## 공개 전 확인 항목

| 대상 | 확인할 내용 |
|---|---|
| `legacy/mahjong/`, `vlm_rl/envs/mahjong/`의 이식 파일 | [원본 기록](../legacy/mahjong/README.md)에 적힌 과거 프로젝트의 저작권자, 기여자 및 외부 구현의 이용 허락을 확인한다. 현재 엔진에도 이식 코드가 포함된다. |
| `vlm_rl/envs/dalmuti.py` | 과거 DalmutiSolver에서 가져온 부분의 권리와 별도 고지가 필요한지 확인한다. |
| `web/mahjong/public/tiles/` 및 이를 포함한 화면 이미지 | 패 그림 37개와 스크린샷의 출처 및 재배포 허락을 확인한다. |
| 배포용 아카이브 | 실제 파일 목록을 확인한다. 외부 코드·가중치와 사용 조건이 미확인된 자료는 정리한 뒤 공개한다. |

참고할 기준은 [Apache-2.0 제4조](https://www.apache.org/licenses/LICENSE-2.0), [MIT 고지 조건](https://opensource.org/license/mit), [라이선스 미표시 저장소에 대한 GitHub 안내](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)다.
