# 끝난 실험 (KSL)

앱과 인식기는 이 폴더의 파일을 쓰지 않습니다. 어떤 방법을 시도했고 결과가 어땠는지 남겨 두는 기록입니다.
2026-12-21 `tools/ksl/`에서 옮겼습니다. 출력은 그대로 `output/check/` 아래에 저장됩니다.

| 실험 | 파일 | 결과 |
|---|---|---|
| KSL 정답 증강 | `augment_keypoints.py`, `run_augmentation_experiments.py`, `augmentation_review.py`, `review_augmentation_results.ipynb` | 팔·손가락 회전, 노이즈 등으로 정답을 변형해 인식기와 자세 피드백이 어떻게 반응하는지 확인 |
| 안녕하세요 훑기 조건 재평가 | `check_hello_sweep.py` | `tools/ksl/sign_rules.py` 조건을 넣은 뒤 hello만 다시 평가. 조건 자체는 인식기에 적용됨 |

실행은 프로젝트 루트에서 합니다. 예: `.venv\Scripts\python.exe tools\experiments\run_augmentation_experiments.py --help`
테스트: `.venv\Scripts\python.exe -m unittest tools.experiments.test_augment_keypoints`
