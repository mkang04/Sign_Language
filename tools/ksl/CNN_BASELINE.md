# KSL CNN 기준 실험

기존 `CNNNet(ch=32)`에 DTW 특징을 넣는 5단어 분류 실험입니다.
앱·DTW·자세 피드백·원본 데이터는 변경하지 않습니다. 속도 입력, 증강,
ASL 전이학습은 이 기준 실험과 비교할 다음 단계입니다.

프로젝트 루트에서 `.venv`의 Python으로 실행합니다.
`.venv`는 설치된 Python 3.12(`anaconda3/envs/vision312`)를 기반으로 하며,
패키지는 프로젝트 `.venv`에 설치된 것을 사용합니다.

```powershell
.\.venv\Scripts\python.exe -m tools.ksl.cnn_baseline train --none --vel --name five_none   # 5단어 + 수어 아님
.\.venv\Scripts\python.exe -m tools.ksl.cnn_baseline train --name five                       # 5단어만
.\.venv\Scripts\python.exe -m tools.ksl.cnn_baseline predict recording.json --trimmed
.\.venv\Scripts\python.exe -m unittest tools.ksl.tests.test_cnn_baseline
```

결과(`model.pt`, `metrics.json`)는 학습할 때마다 `models/ksl_<다음 번호>_<이름>/`에 새로 저장되고, 이전 모델은
덮어쓰지 않습니다. 실험만 하려면 `--output`으로 다른 빈 폴더를 지정합니다. 기본 시드는 0입니다.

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
최종 모델은 전체 기준 영상으로 학습합니다. 신뢰도 임계값 보정이 없으므로 추론 결과를 앱의 정답 판정에 직접 사용하지 않습니다.
추론은 실험용 단어·점수만 반환하며 `recognized`를 제공하지 않습니다.
새 촬영자와 비수어 평가 후 앱 연결과 기존 자세 피드백 결합을 진행해야 합니다.

## 수어 아님(`--none`)과 속도 입력(`--vel`)

`--none`은 기준 영상에서 수어가 아닌 동작을 잘라 `none` 클래스로 가르칩니다(`none_clips`, ASL en_v2와 같은 방법).
NIA 영상은 라벨 앞뒤와 손 올리기, 직접 찍은 영상은 손 올리기만 씁니다. 직접 찍은 영상의 뒷부분에는 수어가
남아 있어서 쓰면 단어 인식률이 떨어집니다. `--vel`은 프레임 사이 변화량을 입력에 더합니다(ASL en_v3와 같은 방법).
`metrics.json`의 `accuracy_with_threshold`는 단어 인식률(0.5 미만과 `none`은 오답), `none.rejected`는 수어가 아닌
동작을 거절한 비율입니다. 결과 비교는 [docs/CNN_ACCURACY.md](../../docs/CNN_ACCURACY.md)에 있습니다.

## 모델 번호와 live_demo

| 번호 | 폴더 | 설명 |
|---|---|---|
| 1 | (파일 없음) | DTW. 학습하지 않음 |
| 2 | `models/ksl_02_cnn_five_mixed` | CNN, 5단어 |
| 3 | `models/ksl_03_cnn_five_none` | CNN, 5단어 + 수어 아님(`none`), 속도 입력 |
| 4 | `models/ksl_04_cnn_gru_five_mixed` | CNN + GRU(`--gru`), 5단어 |
| 5 | `models/ksl_05_cnn_gru_five_none` | CNN + GRU, 5단어 + 수어 아님, 속도 입력 |

다음에 학습하면 6번이 됩니다. live_demo는 `models/ksl_*/model.pt`를 번호 순서로 보여 줍니다.

```powershell
.\.venv\Scripts\python.exe tools\asl\live_demo.py --ksl-model 3
```

실행 중에는 `V`나 패널 클릭으로 바꿉니다. 새로 학습한 모델은 `V`를 누르면 목록에 나옵니다.
`models/`는 git에 올라가므로 커밋하면 팀원도 같은 번호로 씁니다. 두 사람이 동시에 학습해 번호가 겹치면
한쪽 폴더의 번호를 바꾸세요. 폴더 이름을 바꿔도 모델은 그대로 동작합니다.

결과는 `output/live/<시각>/log.csv`의 `model` 열에 폴더 이름과 함께 남고, 정답을 숫자 키로 기록하면(수어가
아니었으면 0) 모델별 웹캠 인식률을 비교할 수 있습니다. 점수 기준 0.5는 임시값입니다.
