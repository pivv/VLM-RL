# 비교용 원본

로컬 `japanese-mahjong-ai`의 커밋 `268cf7af18963997d1e2ebb3ff6c9007ea3f2998`에서 `src/core/game` 아래 환경 파일 네 개를 그대로 보관했다. 원본 저장소에서 별도 라이선스 파일은 확인하지 못했다. 여기의 파일은 패키지 배포에 포함하지 않는다.

테스트는 임시 디렉터리의 복사본에서만 Cython 후보 배열 크기를 13에서 34로 늘린다. 원본은 후보 수가 13을 넘을 수 있으므로 직접 컴파일해 실행하는 것을 피한다. [비교 범위와 차이](../../docs/mahjong.md)를 참고한다.

## 추론용 호환 코드

`inference/`에는 같은 저장소에서 Hand, Thrown, Rank 네트워크와 Transformer 계층, `SimpleDeepAIPlayer`에 필요한 추론 부분을 가져왔다. 현재 PyTorch용 불리언 마스크와 이 저장소의 마작 상수를 사용한다. 원본 비교용 파일 네 개와 분리해 두었다. 웹의 타일 그림 37개는 원본 `image/tiles`에서 가져왔고 가중치 네 개는 [목록](../../docs/mahjong-checkpoints.sha256)에 기록했다. 런타임은 인접한 원본 저장소를 읽지 않는다.
