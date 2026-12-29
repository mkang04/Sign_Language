# KSL 모델 기록

학습할 때마다 자동으로 다시 쓰는 표입니다. 여기에 적은 글은 지워지니, 메모는 각 모델의 `CHANGES.md`에 적어 주세요.
1번은 학습하지 않는 DTW라서 없습니다.

| 번호 | 학습한 때 | 비교한 모델 | 달라진 것 | 단어 | 수어 아님 (준비·마무리) | 추가한 수어 아님 | 메모 |
|---|---|---|---|---|---|---|---|
| [2번 cnn_five_mixed](ksl_02_cnn_five_mixed/CHANGES.md) | - | - | 첫 학습 모델 | 134 / 142 (94.4%) | - | - | - |
| [3번 cnn_five_none](ksl_03_cnn_five_none/CHANGES.md) | - | 2번 | 방법: CNN → CNN + 빠르기; 답할 수 있는 것: hello, no, what, name, yes → hello, no, what, name, yes, none; 수어 아님(준비·마무리) +323 | 133 / 142 (93.7%) | 286 / 323 (88.5%) | - | - |
| [4번 cnn_gru_five_mixed](ksl_04_cnn_gru_five_mixed/CHANGES.md) | - | 2번 | 방법: CNN → CNN + GRU | 136 / 142 (95.8%) | - | - | - |
| [5번 cnn_gru_five_none](ksl_05_cnn_gru_five_none/CHANGES.md) | - | 3번 | 방법: CNN + 빠르기 → CNN + GRU + 빠르기 | 128 / 142 (90.1%) | 279 / 323 (86.4%) | - | - |

- 단어: 맞힌 수. 수어 아님: 단어로 답하지 않고 걸러 낸 수. 처음 보는 사람 기준으로 채점했습니다.
- 2번의 단어 점수는 0.5 기준을 적용하지 않은 값이라 조금 높습니다. 수어 아님을 배우지 않은 모델(2번, 4번)은 그 점수가 없습니다. 다섯 모델을 같은 조건으로 비교한 표는 [docs/MODEL_COMPARISON.md](../docs/MODEL_COMPARISON.md)에 있습니다.
