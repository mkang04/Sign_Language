# KSL CNN 기준 실험

기존 `CNNNet(ch=32)`에 DTW 특징을 넣는 5단어 분류 실험입니다.
앱·DTW·자세 피드백·원본 데이터는 변경하지 않습니다. 속도 입력, 증강,
ASL 전이학습은 이 기준 실험과 비교할 다음 단계입니다.

프로젝트 루트에서 `.venv`의 Python으로 실행합니다.
`.venv`는 설치된 Python 3.12(`anaconda3/envs/vision312`)를 기반으로 하며,
패키지는 프로젝트 `.venv`에 설치된 것을 사용합니다.

```powershell
.\.venv\Scripts\python.exe -m tools.ksl.cnn_baseline train
.\.venv\Scripts\python.exe -m tools.ksl.cnn_baseline predict recording.json --trimmed
.\.venv\Scripts\python.exe -m unittest tools.ksl.test_cnn_baseline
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

## 새로 학습한 모델을 live_demo에서 쓰기

`output/`은 git에 올라가지 않으므로, 팀과 나눌 모델은 `models/ksl_<이름>/`에 저장합니다.
실행할 때마다 새 이름을 쓰면 이전 모델과 비교할 수 있습니다.

```powershell
.\.venv\Scripts\python.exe -m tools.ksl.cnn_baseline train --output models/ksl_cnn_v1
.\.venv\Scripts\python.exe tools\asl\live_demo.py --ksl-model ksl_cnn_v1
```

live_demo는 `models/ksl_*/model.pt`와 `output/check/*cnn*/model.pt`를 자동으로 찾습니다.
실행 중에는 `V`나 패널 클릭으로 DTW와 학습한 모델을 바꿉니다. 결과는 `output/live/<시각>/log.csv`의
`model` 열에 모델 이름과 함께 남고, 정답을 숫자 키로 기록하면 모델별 웹캠 인식률을 비교할 수 있습니다.
점수 기준 0.5는 임시값이며, 보정된 거절 기준이 아닙니다.
