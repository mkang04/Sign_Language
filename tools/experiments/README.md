# 끝난 실험 (KSL)

앱과 인식기는 이 폴더의 파일을 쓰지 않습니다. 어떤 방법을 시도했고 결과가 어땠는지 남겨 두는 기록입니다.
2026-12-21 `tools/ksl/`에서 옮겼습니다. 출력은 그대로 `output/check/` 아래에 저장됩니다.

| 실험 | 파일 | 결과 |
|---|---|---|
| KSL 정답 증강 | `augment_keypoints.py`, `run_augmentation_experiments.py`, `augmentation_review.py`, `review_augmentation_results.ipynb` | 팔·손가락 회전, 노이즈 등으로 정답을 변형해 인식기와 자세 피드백이 어떻게 반응하는지 확인 |
| 손 관절 약한 보정 | `stabilize_joints.py`, `trial_joint_stabilization.py` | 손 관절의 순간적인 튐을 줄여 보는 실험. **앱에는 적용하지 않음** ([tools/pipeline/README.md](../pipeline/README.md) 참고) |
| 안녕하세요 훑기 조건 재평가 | `check_hello_sweep.py` | `tools/ksl/hello_sweep.py` 조건을 넣은 뒤 hello만 다시 평가. 조건 자체는 인식기에 적용됨 |
| 정답 품질 확인 | `measure_reference_motion.py`, `measure_yes_view_motion.py` | yes REAL05의 엄지 좌표 튐 확인 → `recognize_dtw.EXCLUDED_REFERENCES`에서 제외하기로 결정 |
| 수어자별 차이 | `analyze_signer_variation.py` | NIA 수어자 5명의 위치·움직임·손 모양 차이를 측정한 탐색용 범위 (합격 기준 아님) |

실행은 프로젝트 루트에서 합니다. 예: `.venv\Scripts\python.exe tools\experiments\run_augmentation_experiments.py --help`
테스트: `.venv\Scripts\python.exe -m unittest tools.experiments.test_augment_keypoints tools.experiments.test_measure_reference_motion tools.experiments.test_stabilize_joints`
