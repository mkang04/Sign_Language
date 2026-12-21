# KSL CNN 기준 실험

기존 `CNNNet(ch=32)`에 DTW 특징을 넣는 5단어 분류 실험입니다.
앱·DTW·자세 피드백·원본 데이터는 변경하지 않습니다. 속도 입력, 증강,
ASL 전이학습은 이 기준 실험과 비교할 다음 단계입니다.

프로젝트 루트에서 필요한 패키지가 설치된 Python으로 실행합니다.
현재 `.venv`는 원래 Python 경로가 없어 실행되지 않습니다.

```powershell
& C:/Users/user/anaconda3/envs/kn/python.exe -m tools.ksl.cnn_baseline train
& C:/Users/user/anaconda3/envs/kn/python.exe -m tools.ksl.cnn_baseline predict recording.json --trimmed
& C:/Users/user/anaconda3/envs/kn/python.exe -m unittest tools.ksl.test_cnn_baseline
```

기본 결과: `output/check/ksl_cnn_baseline/model.pt`, `metrics.json`.
재실행은 빈 폴더를 `--output`으로 지정합니다. 기본 100에폭, 시드 0입니다.

입력은 32프레임 × 46차원입니다. 왼손·오른손 순서로 손목 2, 검지 끝 2,
관절 각도 10, 손 방향 2, 엄지 방향 2를 이어 붙인 36차원에,
손별 특징 종류의 유효 여부 10차원을 붙입니다. 각도는 pi로 나누고,
누락된 특징은 값과 유효 여부를 모두 0으로 둡니다. 나머지 전처리는
기존 DTW 특징 추출(어깨 기준 정규화·짧은 누락 보간·시간 재표본화)과 같습니다.
DTW 객체를 생성하거나 가중치 파일을 수정하지 않습니다.

평가는 REAL 수어자별로 분리합니다. 자체 촬영은 수어자 정보가 없으므로
모든 OWN 자료를 하나의 그룹으로 묶습니다. 이 그룹이 NIA 수어자와 다르다는
가정이 필요합니다. 학습 쪽에서 단어가 빠지는 분할은 평가 불가로 기록합니다.
특히 현재 ‘아니’는 OWN에만 있어 OWN 제외 분할은 평가할 수 없습니다.
단어별 support가 0이면 해당 단어 성능을 측정하지 못한 것입니다.

고정 에폭의 탐색용 교차검증이며 별도 최종 테스트가 아닙니다.
최종 모델은 전체 기준 영상으로 학습합니다. `none` 학습과 신뢰도 임계값
보정이 없으므로 추론 결과를 앱의 정답 판정에 직접 사용하지 않습니다.
추론은 실험용 단어·점수만 반환하며 `recognized`를 제공하지 않습니다.
새 촬영자와 비수어 평가 후 앱 연결과 기존 자세 피드백 결합을 진행해야 합니다.
