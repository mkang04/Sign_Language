# tools 폴더 안내

`tools/` 안의 파일과 폴더가 각각 어디에 쓰이는지 정리했습니다. (2026-12-21 기준)

| 표시 | 뜻 |
|---|---|
| 🟢 | **앱 실행에 필요**. 지우거나 옮기면 앱이 동작하지 않음 |
| 🔵 | **학습·데이터 준비**. 앱은 안 쓰지만 모델이나 정답을 다시 만들 때 필요 |
| 🟡 | **검수·확인 도구**. 데이터를 눈으로 확인하거나 평가할 때 씀 |
| 🧪 | **실험**. 앱에 적용되지 않은 시도의 기록 |

모든 명령은 프로젝트 루트에서 실행합니다. 예: `.venv\Scripts\python.exe tools\app\sign_app.py`

---

## 전체 구조

```
tools/
├── app/                              연습 앱 (PySide6 데스크톱 GUI)
│   ├── sign_app.py               🟢  앱 시작 파일. 홈, 단어 페이지, 보너스 대화 화면
│   ├── engine.py                 🟢  카메라 → MediaPipe → 파이프라인을 화면과 별도 스레드에서 실행
│   ├── theme.py                  🟢  색, 글꼴, 모서리 같은 디자인 값
│   ├── icons.py                  🟢  선 아이콘 (Lucide)
│   ├── sounds.py                 🟢  효과음과 배경 음악 재생
│   ├── word_info.json            🟢  단어 페이지의 단어 설명
│   ├── bonus_dialogue.json       🟢  보너스 대화 대본
│   ├── assets/                   🟢  글꼴(Baloo 2), 체크 아이콘, 효과음과 배경 음악 wav
│   ├── make_sounds.py            🔵  효과음 wav 생성 (합성)
│   ├── make_music.py             🔵  배경 음악 wav 생성 (합성)
│   └── test_sign_app.py              앱 단위 테스트
│
├── pipeline/                         앱과 인식기를 잇는 공통 흐름
│   ├── __init__.py               🟢  SignPipeline 내보내기
│   ├── controller.py             🟢  ASL 인식 → 안내 영상 → 준비 → KSL 인식 → 판정 단계 관리
│   ├── sign_guides.json          🟢  단어별 한국어 이름과 안내 영상 경로 (data/kr_temp/)
│   ├── README.md                     GUI 연결 방법과 KSL 인식 규칙 상세 설명
│   └── test_controller.py            파이프라인 단위 테스트
│
├── phone_demo/                       폰 시연 (C 방식): 폰 브라우저가 좌표를 보내고 PC가 판정
│   ├── server.py                 🔵  FastAPI 서버. WebSocket으로 좌표를 받아 SignPipeline에 넘김
│   ├── static/                   🔵  폰 화면 (index.html, app.js) + PC 관전 화면 (view.html, view.js)
│   ├── README.md                     실행 방법, HTTPS 터널, 왼손·오른손 점검
│   └── test_server.py                서버 단위 테스트 (가짜 파이프라인)
│
├── asl/                              ASL(미국수어) 인식: 학습 모델
│   ├── infer.py                  🟢  ASL 추론. 기본 모델 models/en_v3, 확신도 기준 0.4
│   ├── live_demo.py              🟢  실시간 데모 (ASL·KSL, KSL 모델 선택). 앱이 수어 구간 자르기(Segmenter)를 여기서 가져다 씀
│   ├── make_en_overlay.py        🟢  영상 위에 키포인트 그리기 (live_demo가 사용)
│   ├── extract_all.py            🔵  data/video의 ASL 영상에서 키포인트 일괄 추출
│   ├── split_wlasl.py            🔵  WLASL 클립을 수어자 기준으로 다시 분할
│   ├── train.py                  🔵  모델 학습과 평가 (en_v1 / --background: en_v2 / --background --vel: en_v3)
│   ├── trim_review.py            🟡  브라우저에서 수어 구간 자르기 (결과: data/trim_meta.csv)
│   ├── wlasl_review.py           🟡  브라우저에서 WLASL 클립 사용·보류·제외 검수
│   ├── review_hand.py            🟡  왼손잡이로 분류된 영상의 실제 수어 손 확인 (결과: output/hand_review.csv)
│   ├── make_en_compare.py        🟡  ASL 5단어 골격 비교 영상 만들기 (preview/)
│   └── test_live_demo.py             실시간 구간 자르기 단위 테스트
│
├── ksl/                              KSL(한국수어) 인식: 학습 모델과 DTW 비교
│   ├── recognize_dtw.py          🟢  KSL 인식기. 정답 템플릿과 DTW로 비교해 가장 가까운 단어
│   ├── evaluate_wrist.py         🟢  KSL 키포인트 읽기, 정규화, 손목·손 모양 비교 공통 함수
│   ├── sign_feedback.py          🟢  자세 피드백 (손이 보이는지, 높이, 동작 크기, 손 모양)
│   ├── phrase_order.py           🟢  "이름 → 무엇" 순서 검사 (보너스 대화)
│   ├── hello_sweep.py            🟢  "안녕하세요" 팔 훑기 검사. DTW 인식에서는 필수, 앱에서는 안내용(sweep_hint)
│   ├── evaluate_examples.py      🟢  촬영 예제 평가. 인식기가 키포인트 추출 함수를 여기서 가져다 씀
│   ├── frame_review.py           🟡  확인용 영상을 브라우저에서 한 프레임씩 보고 이상한 프레임 표시 (frame_marks.csv)
│   ├── dtw_weights.json          🟢  단어별 DTW 특징 가중치 (live_demo에서 클릭으로 수정 가능)
│   ├── evaluation_ranges.json    🟢  NIA 정답별 실제 동작 구간 보정값
│   ├── rules/                    🟡  촬영 예제 평가 기준 (손 모양 오차, 높이 범위, 동작 크기). evaluate_examples가 사용
│   │   └── hello · no · what · yes · you .json
│   ├── references/               🟢  직접 촬영한 정답 템플릿 (git에 포함)
│   │   ├── kr_hello/                 OWN_hello_*.json 15개
│   │   └── kr_no/                    OWN_no_*.json 10개 (양손 버전 "아니")
│   ├── prepare_reference.py      🔵  NIA OpenPose 정면 키포인트 → 정답 템플릿 (output/keypoints/)
│   ├── add_reference.py          🔵  직접 촬영한 영상을 정답 템플릿으로 추가 (references/)
│   ├── import_live.py            🔵  live_demo 기록 중 정답을 누른 것만 정답 템플릿으로 옮김 (references/)
│   ├── extract_examples.py       🔵  촬영 예제 영상에서 키포인트만 추출 (output/example_evaluate/keypoint/)
│   ├── check_background.py       🟡  준비·마무리 동작 거절 효과 검증
│   ├── evaluate_recognizer.py    🟡  수어자 한 명씩 빼고 인식 정확도 측정 (recognize_dtw --check와 비슷한 역할)
│   ├── review_ranges.py          🟡  수어자 5명의 동작 구간을 영상으로 확인
│   ├── render_face_review.py     🟡  정답 25개의 얼굴 기준점을 영상으로 확인
│   ├── keypoint_playground.py    🟡  카메라 없이 정답 키포인트를 변형하며 비교하는 화면
│   ├── cnn_baseline.py           🟢  DTW 특징으로 학습한 KSL CNN → models/ksl_<번호>_<이름>. 앱은 3번을 씀 (app/engine.py의 KSL_MODEL)
│   └── test_*.py                     단위 테스트 (cnn_baseline, evaluate_wrist, hello_sweep, keypoint_playground,
│                                     phrase_order, recognize_dtw, sign_feedback)
│
├── experiments/                  🧪  끝난 KSL 실험 (자세한 결과는 experiments/README.md)
│   ├── augment_keypoints.py          정답 키포인트 변형 함수 (회전, 노이즈 등)
│   ├── run_augmentation_experiments.py   증강 실험 일괄 실행
│   ├── augmentation_review.py        저장된 증강 사례 다시 보기
│   ├── review_augmentation_results.ipynb 증강 결과 확인 노트북
│   ├── stabilize_joints.py           손 관절 튐 약한 보정 (앱에는 미적용)
│   ├── trial_joint_stabilization.py  보정 전후 인식 비교
│   ├── check_hello_sweep.py          hello만 다시 평가
│   ├── measure_reference_motion.py   NIA 정답의 손 움직임과 뼈 길이 일관성 측정
│   ├── measure_yes_view_motion.py    yes REAL05의 촬영 방향별 엄지 튐 비교
│   ├── analyze_signer_variation.py   NIA 수어자 5명 간 차이 측정
│   ├── README.md                     실험별 내용과 결과
│   └── test_*.py                     단위 테스트 (augment_keypoints, measure_reference_motion, stabilize_joints)
│
├── keypoints.py                  🟢  MediaPipe Holistic 키포인트 추출 (팀 전체가 이 모듈로만 추출)
├── face_anchors.py               🟢  얼굴 기준점 (수어자 기준 왼쪽·오른쪽)
├── cameras.py                    🟢  웹캠 찾기, 선택, 설정 저장 (앱, live_demo, ksl_capture 공용)
├── demo_window.py                🟢  비율이 고정된 크기 조절 창 (live_demo, ksl_capture 공용)
├── preprocess.py                 🟢  키포인트 → 모델 입력 (32프레임 × 104값). --background로 거절 데이터 생성
├── nets.py                       🟢  ASL 모델 구조 (GRU, CNN, 속도 입력 VelNet)
├── ksl_capture.py                🔵  웹캠으로 KSL 예제 촬영 (단어·종류별로 data/example/에 저장)
├── openpose.py                   🔵  NIA OpenPose JSON 읽기 (prepare_reference, make_preview가 사용)
├── make_preview.py               🟡  NIA 키포인트 골격 미리보기 영상 (preview/)
├── make_preview_views.py         🟡  NIA 촬영 방향 5개를 한 영상에 (preview/)
└── test_*.py                         단위 테스트 (face_anchors, ksl_capture, nets, openpose, preprocess_background)
```

---

## 앱이 실제로 쓰는 경로

```
sign_app.py
 ├─ engine.py ── cameras.py
 │              └─ keypoints.py ── face_anchors.py
 └─ pipeline/controller.py
     ├─ asl/infer.py ── preprocess.py, nets.py, models/en_v3/
     ├─ asl/live_demo.py (Segmenter: 손이 노란 선 위로 올라간 구간 자르기)
     ├─ ksl/recognize_dtw.py ── evaluate_wrist.py, hello_sweep.py, phrase_order.py, evaluate_examples.py
     │                         dtw_weights.json, evaluation_ranges.json
     │                         references/ + output/keypoints/ (NIA 정답 템플릿)
     └─ ksl/sign_feedback.py ── recognize_dtw.py, face_anchors.py
```

⚠️ KSL 인식기는 `tools/` 밖의 **`output/keypoints/`**(NIA 정답 템플릿)와 **`data/morpheme/`**(동작 구간 라벨)도 읽습니다. 이름은 output이지만 지우면 KSL 인식이 동작하지 않습니다.

---

## 자주 쓰는 명령

| 하려는 일 | 명령 |
|---|---|
| 앱 실행 | `tools\app\sign_app.py` |
| 실시간 데모 | `tools\asl\live_demo.py` (`--asl`로 ASL 모드, `--ksl-model 번호`로 KSL 모델 지정(1 = DTW), `--list`로 카메라 목록) |
| KSL 모델 학습 | `-m tools.ksl.cnn_baseline train --none --vel --name 이름` → `models/ksl_<다음 번호>_이름` |
| ASL 모델 학습 | `tools\asl\train.py --background --vel` → `models/en_v3` |
| ASL 자체 점검 | `tools\asl\infer.py --check` |
| KSL 인식 점검 | `tools\ksl\recognize_dtw.py --check` |
| KSL 예제 촬영 | `tools\ksl_capture.py` |
| KSL 정답 추가 | `tools\ksl\add_reference.py` |
| live_demo 기록을 KSL 정답으로 옮기기 | `tools\ksl\import_live.py <기록 폴더> --signer 19` |
| 전체 테스트 | `python -m unittest` 뒤에 `tools.<폴더>.test_<이름>` 모듈 나열 (예: `tools.test_nets tools.ksl.test_recognize_dtw`) |

모델 버전별 설명은 [models/MODELS.md](../models/MODELS.md), 파이프라인과 KSL 규칙은 [pipeline/README.md](pipeline/README.md)를 참고하세요.
