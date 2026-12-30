# Sign Practice: ASL → 한국수어 학습 앱

웹캠 앞에서 **미국수어(ASL)로 단어를 보여 주면, 같은 뜻의 한국수어(KSL)를 배우고 따라 할 수 있는** 데스크톱 학습 앱입니다.
사용자의 동작은 MediaPipe로 키포인트를 뽑아 인식하고, 한국수어 동작은 정답 영상과 비교해 무엇을 고쳐야 하는지 알려 줍니다.

| ID | 단어 | ASL | 한국수어 |
|---|---|---|---|
| 0 | hello | HELLO | 안녕하세요 |
| 1 | no | NO | 아니 |
| 2 | what | WHAT | 무엇 |
| 3 | yes | CORRECT | 맞다 |
| 4 | you | YOU | 당신 (앱에서는 쓰지 않음) |

"당신"은 키포인트가 잘 잡히지 않아 앱 학습에서 뺐습니다. ASL 모델과 데이터가 쓰는 번호 4는 그대로 둡니다.

## 학습 흐름

```
ASL로 단어 수어  →  한국수어 정답 영상 보기  →  3초 준비  →  한국수어 따라 하기  →  판정 + 피드백
                                                     ↑__________ 3번 맞힐 때까지 반복 __________|
```

- **판정**: 같은 단어로 인식되고, 자세 검사(손이 보이는지, 손 높이, 움직임 크기)도 통과해야 정답입니다.
- **피드백**: 틀리면 "손을 더 높이", "양손으로", "움직임을 크게"처럼 고칠 점을 하나만 보여 줍니다. 다시 따라 하는 동안에도 다음 결과가 나올 때까지 화면에 남습니다.
- **정답이지만 알려 줄 점**: 안녕하세요에서 팔을 쓸지 않았을 때, 아니·무엇을 너무 높은 곳에서 했을 때, 무엇을 너무 크게 했을 때는 정답으로 세면서 고칠 점을 한 줄 보여 주고 연습을 1번 더합니다("+1 practice added" 카드와 +1 별로 표시). 단어마다 한 번만 더해서 최대 4번입니다.
- **보너스**: 4단어를 모두 마치면 이름을 입력하고, 상대와 짧은 수어 대화를 나눕니다. 이 단계에서는 "이름 무엇"(이름이 뭐예요?) 문장도 새로 배웁니다.

## 인식 방법

| | ASL | 한국수어(KSL) |
|---|---|---|
| 방식 | 학습 모델 (1D-CNN 앙상블, 좌표 + 속도 입력) | 단어 인식은 학습 모델 (1D-CNN), 자세 피드백은 DTW 비교. "이름 무엇"은 인식도 DTW |
| 데이터 | ASL Citizen, WLASL | AI Hub 수어 영상(NIA) 정면 영상 + 직접 촬영 |
| 거절 | `none` 클래스 (손 올리기·내리기 등 수어가 아닌 동작) | `none` 클래스와 점수 0.5 기준 (DTW 단어는 거리 비율·2등과의 차이, 준비·마무리 동작과 비교) |
| 모델 | [models/en_v3](models/en_v3/) (5단어 + `none`) | [models/ksl_03_cnn_five_none](models/ksl_03_cnn_five_none/) (5단어 + `none`), [tools/ksl/recognize_dtw.py](tools/ksl/recognize_dtw.py) |

공통 전처리: 어깨 중심을 원점으로, 어깨너비를 단위로 정규화한 뒤 시간축을 일정 길이로 다시 샘플링합니다.
동작 구간은 손이 화면의 노란 선 위로 올라가면 시작되고, 잠깐 멈추거나 손을 내리면 끝납니다.

## 프로젝트 구조

```
tools/
├── app/          데스크톱 앱 (PySide6): 화면, 카메라, 효과음
├── pipeline/     앱이 쓰는 공통 흐름: ASL → 안내 → 준비 → KSL → 판정 (README 별도)
├── asl/          ASL 데이터 정리, 모델 학습·추론, 실시간 데모
├── ksl/          KSL DTW 인식기, 자세 피드백, 예제 촬영, 정답 데이터 준비, 평가·검증 도구
├── keypoints.py  MediaPipe Holistic 키포인트 추출 (팀 공통, 설정 고정)
└── preprocess.py 키포인트 → 모델 입력 전처리
models/           학습된 ASL·KSL 모델과 성능 기록 (metrics.json, 혼동 행렬)
preview/          키포인트 비교 미리보기 영상
```

## 설치와 실행

Python **3.12**가 필요합니다. MediaPipe 0.10.21이 3.13 이상을 지원하지 않습니다.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

```powershell
# 학습 앱
.venv\Scripts\python.exe tools\app\sign_app.py

# 개발용: 실시간 인식 데모 + KSL 예제 영상·사진 촬영 (Tab으로 화면 전환)
.venv\Scripts\python.exe tools\asl\live_demo.py
```

앱 단축키: `1`–`5` 단어 선택, `P` 영상 다시 보기, `Esc` 연습 건너뛰기, `S` 카메라 설정, `M` 소리 켜기/끄기.
카메라 좌우가 반대로 잡히면 설정의 **좌우 보정**을 켜세요. 오른손을 들었을 때 `R`로 표시되어야 합니다.

### 데이터 준비

`data/`와 `output/`은 용량 문제로 git에 포함하지 않습니다. 실행하려면 팀에서 받아 같은 위치에 두세요.

| 경로 | 내용 |
|---|---|
| `data/kr_temp/kr_<단어>.mp4` | 앱에서 보여 주는 한국수어 정답 영상 (국립국어원 한국수어사전) |
| `data/morpheme/` | NIA 한국수어 원본 라벨 (동작 구간) |
| `output/keypoints/kr_*` | KSL 정답 키포인트 (`tools/ksl/prepare_reference.py`로 생성) |

ASL 모델을 다시 학습하려면 `tools/preprocess.py --background` → `tools/asl/train.py --background` 순서로 실행합니다.

## 테스트

```powershell
foreach ($d in "tools", "tools/asl", "tools/ksl", "tools/app") {
    .venv\Scripts\python.exe -m unittest discover -s $d -p "test_*.py"
}
```

## 한계

- 한국수어 판정 기준값은 소수의 수어자와 촬영 예제로 정한 임시값입니다. 더 많은 사람의 실촬영 검증이 필요합니다.
- 정답 판정은 "같은 단어로 인식됨 + 기본 자세 조건 통과"를 뜻하며, 언어적으로 완벽한 수어임을 보장하지 않습니다.
- 손가락 모양 비교는 웹캠과 정답 영상의 검출 차이가 커서 참고용으로만 표시합니다.
