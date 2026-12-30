# GUI 연결용 공통 파이프라인

카메라나 화면을 직접 열지 않습니다. ASL 학습 모델과 KSL 인식기(DTW, 선택하면 학습 모델)를 호출하며 다음 흐름을 관리합니다.

**ASL → 한국수어 안내 → 3초 준비 → KSL → 같은 단어인지 확인**

## 역할 분담

- GUI: 카메라 하나 열기, 카메라 선택·좌우 보정, 미리보기, MP4 재생, 버튼, 화면 갱신.
- 이 모듈: 키포인트 추출, 동작 구간 추출, 언어별 인식, 대상 단어 고정, 단계 전환.
- `process_frame`에는 거울 미리보기가 아닌 **좌우 보정된 BGR 원본 프레임**을 전달합니다. 모듈이 추가 반전하지 않습니다.
- GUI가 이미 키포인트를 추출한다면 `process_keypoints`만 사용합니다. 동일 프레임에 두 경로를 함께 호출하지 마세요.
- 모델 초기 로딩·추출·추론은 시간이 걸립니다. 모든 모듈 호출을 **한 작업 스레드에서 순서대로** 처리하고 반환값을 큐/시그널로 GUI에 전달하세요. GUI에서 직접 동시 호출하거나 매 프레임 작업을 무한히 큐에 쌓지 마세요. 입력 프레임은 최신 것을 사용합니다.

## 불러오기와 프레임 처리

프로젝트 루트가 Python import 경로에 있어야 합니다. 프로젝트 루트에서 GUI를 모듈 방식으로 실행하거나 GUI의 진입점에서 프로젝트 루트 경로를 설정하세요.

```python
from tools.pipeline import SignPipeline

pipeline = SignPipeline()

# 아래 작업은 GUI 작업 스레드에서 실행합니다.
result = pipeline.process_frame(corrected_bgr)
# 이미 추출한 키포인트라면 위 호출 대신:
# result = pipeline.process_keypoints(kp, width=1280, height=720)

# result를 GUI 스레드로 전달해서 화면을 갱신합니다.
# 필요하면 pipeline.last_keypoints로 골격을 그릴 수 있습니다.
```

`kp`는 기존 Extractor의 `pose`, `left_hand`, `right_hand`, 선택적 `face` 형식입니다. 좌표는 원본 픽셀 단위입니다. `now`는 생략하면 `time.monotonic()`을 사용합니다. 별도로 공급한다면 모든 호출에 동일한 단조 증가 초 단위 시계를 사용하세요.

## 반환값

| 필드 | 의미 |
|---|---|
| `state` | `asl`, `guide`, `preparing`, `ksl`, `success`, `closed` |
| `event` | 이번 호출에서 발생한 이벤트. 변화 없으면 `None` |
| `target` | 확정된 ASL 단어의 `id`, `label`, `korean`. 확정 전 `None` |
| `prediction` | 마지막 인식기의 원본 결과 + `language`. 결과 없으면 `None` |
| `matched` | KSL 인식 승인 후 대상과 일치하면 `True`, 다르면 `False`, 판단 전/인식 불가는 `None` (`form_check`면 자세까지 맞아야 `True`) |
| `feedback` | `form_check=True`일 때 KSL 시도의 자세 비교: `passed`, `issues`(`code`, `hand`, `value`, `blocking`), `template`. 그 밖에는 `None` |
| `guide` | `path`, `available`. 대상 미확정 시 `None` |
| `remaining_seconds` | 준비 단계의 남은 초 |
| `message` | 기본 한국어 안내 문구 |

`prediction.confidence`는 학습 모델(ASL, `ksl_model`)의 점수이고, `prediction.ratio`는 KSL DTW의 거리 비율입니다. 서로 같은 점수가 아닙니다. `recognized=False`인 후보 단어는 정답처럼 표시하지 마세요. 성공은 단어 인식 일치이며 자세의 언어적 정확성 보장이 아닙니다.

주요 이벤트는 `guide_requested`, `prepare_started`, `ksl_started`, `unrecognized`, `mismatched`, `form_mismatch`, `matched`, `reset`, `closed`입니다. **매 프레임 state가 guide라는 이유로 영상을 다시 시작하지 말고**, `guide_requested` 이벤트에서 한 번만 시작하세요.

## 안내 영상과 버튼

`sign_guides.json`의 `video`에 프로젝트 루트 기준 MP4 상대 경로 또는 절대 경로를 입력하세요. 현재 5개 단어 모두 `data/kr_temp/kr_<단어>.mp4`(출처: 국립국어원 한국수어사전)를 가리킵니다. `data/`는 git에 올라가지 않으므로 팀원은 영상 파일을 따로 받아 같은 위치에 두세요. 파일이 없으면 `available`이 `False`가 되어 개발용 건너뛰기를 쓰게 됩니다. `yes`의 원본 한국수어 단어명은 ‘맞다’입니다.

```json
"hello": {"id": 0, "korean": "안녕하세요", "video": "data/kr_temp/kr_hello.mp4"}
```

```python
# GUI가 실제 MP4를 끝까지 재생했을 때 (재생 실패에는 호출하지 않음)
result = pipeline.guide_finished()

# MP4가 아직 없는 동안 ‘개발용 건너뛰기’ 버튼을 눌렀을 때
result = pipeline.skip_guide()

# 카메라가 잠깐 멈춰도 타이머만 갱신할 때
result = pipeline.tick()

# 처음으로 / 다음 단어 버튼
result = pipeline.reset()

# 창 종료 시 작업 스레드의 진행 중 호출이 끝난 뒤
pipeline.close()
# GUI가 소유한 VideoCapture도 GUI 쪽에서 release()하세요.
```

손 인식 선(손이 이 선 위로 올라가면 동작 시작)은 기본적으로 어깨 기준으로 움직입니다. `SignPipeline(line_ratio=0.8)`처럼 주면 프레임 높이의 80% 지점(화면 아래에서 20%)에 고정됩니다. 이때 `process_keypoints`에 `height`를 꼭 넘기세요. GUI(`tools/app`)는 0.8을 사용합니다.

`guide_finished()`와 `skip_guide()`는 `guide` 상태에서만 호출합니다. 이후 3초간 입력 동작을 버리고 새 구간으로 KSL 인식을 시작합니다. 기본 준비 시간은 `SignPipeline(prepare_seconds=3.0)`으로 조절할 수 있습니다.

영상 경로의 존재 여부만 모듈에서 확인합니다. 실제 디코딩·재생 완료는 GUI의 책임입니다. 경로는 있으나 재생에 실패하면 오류를 표시하고 `guide_finished()`를 호출하지 마세요. 영상 미등록을 자동 건너뛰지 않습니다. 현재는 스켈레톤 재생을 추가하지 않아도 전체 연결을 시험할 수 있습니다.

## KSL 단어 인식에 학습 모델 쓰기 (선택)

`SignPipeline(ksl_model="ksl_03_cnn_five_none")`처럼 `models/` 안의 폴더 이름을 주면 KSL 단어를 그 모델이 인식합니다. 자세 비교(`form_check`)는 그대로 DTW 정답으로 합니다. 앱(`tools/app/engine.py`의 `KSL_MODEL`)은 3번 모델을 쓰고, 값을 주지 않으면 전처럼 DTW만 씁니다.

| 목표 단어 | 단어 인식 | 자세 비교 |
|---|---|---|
| 모델이 배운 단어 (3번: 안녕하세요, 아니, 무엇, 맞다, 이름) | 학습 모델 | DTW |
| 배우지 않은 단어 (당신, 이름 무엇) | DTW | DTW |

| 모델의 답 | `reason` | 처리 |
|---|---|---|
| 단어, 점수 0.5 이상 | `None` | 목표 단어와 비교 |
| 점수 0.5 미만 | `low_confidence` | 인식 불가. `feedback`에 고칠 점이 남음 |
| "수어 아님", 점수 0.5 이상 | `background_closer` | 준비·마무리 동작으로 안내 |

왼손만 쓴 동작은 DTW와 같이 좌우를 뒤집어 인식합니다. 아래의 "안녕하세요 필수 훑기 조건"은 DTW 인식의 조건이라 학습 모델이 인식할 때는 적용되지 않습니다. 대신 자세 비교가 안내로 알려 줍니다("안녕하세요 훑기 안내").

## 자세 확인과 반복 연습 (선택)

`SignPipeline(form_check=True)`이면 KSL 시도를 목표 단어의 가장 가까운 정답 템플릿과 DTW로 맞춰 비교합니다(`tools/ksl/sign_feedback.py`). 단어가 맞아도 자세가 다르면 `form_mismatch`(상태는 `ksl` 유지)이고, 틀린 단어·인식 불가일 때도 `feedback`에 목표 단어 기준으로 다른 점을 담습니다. 어깨가 안 보여 비교할 수 없으면 `feedback`은 `None`이고 단어만으로 판단합니다.

| `code` | 뜻 | 합격 판정에 사용 |
|---|---|---|
| `hand_missing` | 정답에서 쓰는 손이 잘 안 보임 | 예 |
| `extra_hand` | 한 손 수어인데 다른 손도 올라옴 | 예 |
| `out_of_box` | (맞다만) 손이 얼굴 네모 안에 들어오지 않음 | 예 |
| `out_of_chest_box` | (이름만) 손이 왼쪽 가슴 네모 안에 충분히 머물지 않음 | 예 |
| `too_low` / `too_high` | 손 높이가 정답보다 낮음 / 높음 (맞다는 대신 `out_of_box`, 이름은 `out_of_chest_box`) | 예 |
| `no_wave` | (무엇만) 검지를 좌우로 흔들지 않음 | 예 |
| `few_waves` | (무엇만) 한 번만 왕복함. 정답으로 세고 "두 번 왕복"을 안내 | 아니요 |
| `index_folded` | (아니만) 검지를 접고 엄지만 폄 | 예 |
| `thumb_inward` | (아니만) 엄지가 몸 안쪽을 향함 | 예 |
| `too_small` / `too_big` | 움직임이 정답보다 작음 / 큼 | 예 |
| `hand_shape` | 손가락 모양이 다름 (웹캠과 정답 영상 차이가 커서 참고용) | 아니요 |

맞다(`yes`)는 손 위치를 얼굴 네모로 판정합니다. 가로는 양쪽 귀 사이, 세로는 코부터 턱까지입니다(`face_anchors`, 구간 전체의 중앙값). 손의 **검지 끝**(손 점 8번)이 이 네모 안에 들어온 프레임이 2개 이상이면 손 위치는 OK입니다. 맞다는 검지 끝이 턱에 닿고 손목은 턱 아래에 있습니다. 손 점 아무거나로 판정하면 손을 코 위로 올려도 손가락 마디가 걸쳐서 통과하므로 검지 끝만 봅니다. 네모는 `feedback["box"]`(`[x0, y0, x1, y1]` 픽셀)로 받을 수 있습니다. 코·턱·귀가 잡히지 않으면 원래 높이 검사를 씁니다. 다른 단어로 넓히려면 `sign_feedback.FACE_BOX_WORDS`에 추가하세요.

무엇(`what`)은 검지를 좌우로 흔들어야 통과합니다. 검지 끝이 한쪽으로 0.05 어깨너비 이상 움직일 때마다 1번으로 세어(왕복 한 번 = 2번), 0~1번은 불합격, 2번은 통과하면서 안내, 3번 이상은 통과입니다. 동작 도중에 구간이 끝나지 않도록 무엇·안녕하세요·아니 차례에는 손목뿐 아니라 검지 끝까지 멈춰야, 그리고 시작 후 1.5초가 지나야 "멈춤"으로 봅니다(`sign_rules.WAIT_WORDS`). 움직임 크기(`too_small`)도 손목 대신 검지 끝으로 봅니다. 초당 3.5장보다 느리게 들어온 동작은 셀 수 없어서 흔들기를 판단하지 않습니다 (`tools/ksl/sign_rules.py`). `live_demo.py`도 같은 기준으로 WHAT을 거릅니다(왕복 1번 미만이면 인식 불가).

아니(`no`)는 엄지와 검지를 둘 다 펴야 통과합니다. 손이 보인 프레임마다 검지의 두 마디가 모두 140도 이상으로 곧거나, 손목에서 검지 끝까지가 손목에서 가운데 마디까지의 1.15배보다 멀면 편 것으로 봅니다. 양손을 합쳐 편 프레임이 45%(`sign_feedback.INDEX_OPEN_SHARE`) 미만이면 불합격입니다. 제대로 해도 손을 돌리다 검지가 카메라를 향하면 접힌 것처럼 보이므로 비율로 봅니다. 한 손만 검지를 접은 동작은 통과할 수 있고, 양손을 합쳐 손이 8번 미만으로 잡히면 판단하지 않습니다. 엄지가 몸 안쪽을 향해도 불합격입니다. `live_demo.py`도 같은 기준으로 NO를 거릅니다.

이름(`name`)은 왼쪽 가슴 네모로 판정합니다. 가로는 어깨 중앙에서 수어자의 왼쪽으로 0.05~0.65 어깨너비, 세로는 어깨선 위 0.10부터 아래 0.65 어깨너비까지입니다(`sign_feedback.CHEST_BOX`, 구간 전체의 중앙값). **엄지 끝과 검지 끝이 둘 다** 네모 안에 있는 프레임이 그 손이 보인 프레임의 절반(`CHEST_BOX_SHARE`) 이상이어야 합니다. 손을 올리다 네모를 지나가기만 해도 2~3프레임은 들어오므로 비율로 봅니다. 네모는 맞다와 같이 `feedback["box"]`로 받습니다. 왼손으로 하면 오른쪽 가슴이 기준이고, 어깨가 안 보이면 원래 높이 검사를 씁니다. `이름 무엇`(`what_name`)에는 적용하지 않습니다. `live_demo.py`도 같은 규칙으로 NAME을 거릅니다. 앱은 이름 연습의 카운트다운과 한국수어 단계에서 이 네모를 카메라 화면에 그립니다(`sign_feedback.guide_box`).

앱은 `sign_feedback.check()`로 위 항목을 모두 검사하고, 단어만 인식하는 `live_demo.py`는 `sign_feedback.answer_rule()`로 이름의 네모, 무엇의 흔들기, 아니의 검지와 엄지만 봅니다. 나머지 항목은 인식 결과를 바꾸지 않고, 결과 아래에 "앱 자세 검사" 한 줄로 보여 줍니다. 기준값은 두 프로그램이 같은 것을 씁니다. 단어의 필수 조건을 새로 만들 때는 두 함수에 같이 넣어야 양쪽에 적용됩니다.

임계값은 한 사람이 찍은 예제(`output/example_evaluate`)로 정한 임시값입니다. 그 예제의 정답 영상은 이 검사로 떨어지지 않습니다.

```python
# 같은 단어를 한 번 더 (KSL 단계 또는 성공 뒤): 안내 단계로 돌아가 guide_requested를 다시 받습니다.
result = pipeline.replay_guide()
```

GUI(`tools/app`)는 `form_check=True`를 쓰고, 단어 화면에서 정답 3번(안내가 뜬 단어는 4번)을 채울 때까지 성공 뒤 `replay_guide()`로 영상 → 준비 → KSL을 반복합니다.

KSL 인식 불가·다른 단어는 KSL 단계에서 재시도합니다. 기존 구간 추출 규칙에 따라 손을 내린 뒤 다음 동작을 시작하세요. 성공 후에는 `reset()`, `replay_guide()`, `keep_listening()` 전까지 추가 인식을 하지 않습니다. 단계 전환·reset 전에 대기 중이던 오래된 프레임과 영상 종료 이벤트는 GUI에서 폐기하세요.

## 실행 환경과 테스트

기존 `.venv`, `models/en_v1/`, 한국수어 `output/keypoints/kr_*`, `data/morpheme/`가 필요합니다. 인식기는 처음 사용할 때 로딩하며 파일 누락/모델 로딩 예외는 GUI에서 표시할 수 있도록 호출자에게 전달합니다. 다른 언어로 자동 대체하지 않습니다. 새 라이브러리 설치는 필요하지 않습니다.

```powershell
.\.venv\Scripts\python.exe -m unittest tools.pipeline.test_controller tools.ksl.tests.test_sign_feedback
```

이 폴더는 GUI에서 import하는 라이브러리입니다. 실행하면 화면이 뜨는 프로그램이 아닙니다. 기존 데모와 촬영 파일은 변경하지 않습니다.


## 보너스: 이름 무엇 (SEN0337)

`form_check=True`인 기본 한국수어 학습에서는 맞다는 코~턱·양쪽 귀 사이에 검지 끝이 2프레임 이상 들어와야 합니다. 안녕하세요·아니·무엇·당신은 턱부터 어깨 중앙 아래 `0.65 × 전체 어깨너비`까지의 세로 범위에 사용하는 손 각각의 손목이 2프레임 이상 들어와야 합니다(좌우 제한 없음). 이 조건은 기존 상대 높이 검사를 대체하며, 단어 인식 및 손 누락·움직임 크기 등 다른 합격 조건은 함께 적용됩니다. 턱/어깨가 없어 범위를 만들지 못하면 기존 상대 높이 검사로 돌아갑니다. 결과의 `chest_band`는 세로 범위의 픽셀 좌표입니다. 보너스의 기존 자세 검사 생략 흐름은 유지됩니다.

앱(`tools/app`)은 `you`(당신)를 학습과 보너스 대화에서 쓰지 않습니다. 키포인트가 잘 잡히지 않기 때문이며, 파이프라인은 그대로 지원합니다. 보너스 대화의 질문은 `what_name` 하나로 받습니다. `start_ksl("what_name")`은 별도 `ksl_bonus` 인식기(기존 5개 + `what_name`)를 호출합니다. 기본 단어 학습과 ASL 모델의 0~4 ID는 유지하며 보너스 ID만 5입니다. 이름과 무엇을 이어서 수행하고 끝에서 멈추세요. 아무 동작이나 완료했다고 성공시키지 않습니다.

`what_name`도 `form_check=True`일 때 가슴 마스크를 포함한 자세 검사를 실행합니다. 보너스 GUI는 이 문구의 `form_mismatch`를 통과시키지 않고 안내 후 재시도를 받습니다. 기본 단어의 보너스 진행 규칙은 유지됩니다. 위의 자세 검사 생략 설명은 기본 단어에만 해당합니다. 이름 단독 인식은 별도 템플릿과 목표 연결이 필요하며, 문구 템플릿을 그대로 이름 단독에 사용하지 않습니다.

원본 `data/keypoint/kr_what_name`의 정면 수어자 5명은 `output/keypoints/kr_what_name`으로 변환합니다. `data/morpheme/kr_what_name`의 원본 라벨에서 이름 시작부터 무엇 종료까지 전환 동작을 포함해 하나의 구간으로 읽습니다. 기존 임시 구간은 제거했습니다. 이름 무엇의 앞뒤 10개 거절 템플릿을 사용합니다. 맞다 REAL05의 품질 제외를 반영하면 기본 5단어 거절 기준은 48개, 보너스는 총 58개입니다. 적용 구간은 `output/check/bonus_what_name/range_notes.json`에 기록합니다.

골격 확인 후 REAL05 정면 morpheme의 이름 종료를 1.600초(f48)로 수정했습니다. 문구 전체 구간은 40~82로 유지됩니다. REAL02는 `evaluation_ranges.json`에서 종료를 f70으로 조정해 49~70을 사용합니다. 거절 템플릿은 기존 원본 구간 밖에서만 추출하므로 REAL02의 f71~89를 무동작으로 취급하지 않습니다.

### 이름 → 무엇 순서 조건

`what_name`은 전체 DTW 인식 조건 외에 `tools/ksl/sign_rules.py`의 순서 조건도 통과해야 합니다. morpheme의 이름/무엇 구간을 검토된 전체 범위와 교차해 각각 기준으로 사용합니다(REAL05 이름 종료 f48, REAL02 무엇 종료 f70). 이름 단독의 기존 학습 구간 설정은 변경하지 않습니다.

입력의 앞/뒤 구간과 최대 6/32 샘플의 전환 구간을 탐색합니다. 각 동작은 최소 4/32 샘플이 필요하며 부분별 거리비율 2.5 이하, 각 부분의 반대 동작 대비 우위 5% 이상, 전체 정순 비용이 역순 비용보다 30% 이상 낮아야 합니다. 이는 현재 기준 자료에서 검증한 임시 조건이며 별도 촬영 검증이 더 필요합니다. 제외한 수어자는 부분 기준과 거리 척도 계산에서도 제외합니다.

반대 순서·불확실·부분 기준 부재는 `recognized=False`, `reason=phrase_order_reverse/uncertain/unavailable`로 반환합니다. `prediction.order`에 부분 거리, 순서 비교, 분할 위치가 담깁니다. 이 조건은 자세 검사 옵션과 무관하게 문구 인식 자체에 적용되고, 보너스는 순서 오류 시 이름 먼저·무엇 다음 안내 후 재시도합니다.

증강 일괄 실행은 `python tools/experiments/run_augmentation_experiments.py --output output/check/augmentation_order_review`입니다. 20도 초과 손가락 회전은 생성·통계에서 제외하되 기존 사례 번호 자리는 유지합니다. 더 작은 회전도 생체적으로 가능한 자세가 보장되지는 않습니다. 사람이 볼 전체 번호는 출력 폴더의 `review_numbers.md`, 확인 화면은 `tools/experiments/review_augmentation_results.ipynb`입니다.

### 안녕하세요 필수 훑기 조건

`hello` 후보는 기존 DTW 조건 외에 `sign_rules.py`의 필수 동작 검사도 통과해야 합니다. 오른손 검지 끝을 왼팔꿈치→왼손목 축에 투영해, 축 방향 -0.25~1.60, 수직 거리 0.55 전완 길이 이내에서 손목 방향으로 0.20 전완 길이 이상 이동하는 관측이 2개 이상 필요합니다. 시간 길이나 원본 프레임 번호는 사용하지 않습니다. 이 값은 현재 자료를 위한 임시 조건이며, 2D 근접이 실제 접촉을 증명하지는 않습니다.

검출 부족·정지 접촉·반대 방향은 `recognized=False`, `reason=hello_sweep_missing`입니다. `prediction.required_motion`에 측정값이 담깁니다. 공통 KSL 인식기에 적용되므로 앱도 재시작하면 반영됩니다. 재검증: `python tools/experiments/check_hello_sweep.py`; 다른 단어는 이전 결과를 보존하고 안녕하세요 전체만 재평가합니다.

### 안녕하세요 훑기 안내

`form_check=True`이면 `hello`의 `feedback.issues`에 훑기 안내가 들어갈 수 있습니다. `blocking=False`라서 `passed`와 `matched`에는 영향이 없습니다. 거리와 진행 기준은 위와 같고, 왼손으로 오른팔을 쓸어도 인정합니다.

| `code` | 상황 |
|---|---|
| `sweep_short` | 손끝이 팔 근처에 있지만 손목 쪽으로 덜 움직임 |
| `sweep_far` | 손과 팔은 보이는데 손끝이 팔에서 멂 |
| 없음 | 쓸었거나, 손과 팔이 함께 보인 프레임이 10장(`MIN_SEEN`)보다 적어 판단할 수 없음 |

### 아니·무엇 높이와 크기 안내

같은 방식의 안내(`blocking=False`)입니다. 기준은 `sign_feedback.py`의 `TIP_*`이고, 적은 예제로 정한 임시값입니다.

| 단어 | `code` | 기준 |
|---|---|---|
| 아니, 무엇 | `too_high` | 쓰는 손들의 손목이 정답보다 평균 0.35 어깨너비 이상 높음 |
| 무엇 | `too_big` | 움직임 크기 비율(log)이 0.7 이상 (정답의 약 2배) |

낮은 동작은 가슴 범위 검사(`out_of_chest`)가 이미 불합격으로 알려 주므로 안내를 따로 두지 않았습니다.

앱은 정답으로 센 시도에서만 이 안내들을 새로 보여 주고, 다음 시도가 끝날 때까지 "Remember: …"로 이어서 보여 줍니다. 처음 보여 줄 때 필요한 정답을 3번에서 4번으로 늘리고, 같은 단어 화면에서는 다시 늘리지 않습니다. 단어 화면을 새로 열면 3번부터 시작합니다. 안내가 두 번 뜬 뒤에는 안내가 또 뜬 시도를 정답으로 세지 않고, `keep_listening()`으로 KSL 단계에 남아 다음 동작을 받습니다.

### 정답 품질 제외 목록

`recognize_dtw.EXCLUDED_REFERENCES`에서 `yes / NIA_SL_WORD1174_REAL05_F`를 제외합니다. 원본 2D 엄지 좌표의 급격한 이동과 3D 마디 길이 불일치를 확인한 뒤 내린 결정입니다. 이 영상은 정답과 준비·마무리 거절 은행에서 모두 제외하지만 원본 데이터·morpheme·검토 영상은 보존합니다. 다른 단어의 REAL05는 제외하지 않습니다. 모델을 이미 로딩한 앱은 재시작해야 반영됩니다. 기존 실험 결과는 수정 전 기록이므로 새 기준의 결과와 구분해야 합니다.
