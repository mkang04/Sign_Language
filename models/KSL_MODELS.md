# KSL 모델 기록

학습할 때마다 자동으로 다시 쓰는 표입니다. 여기에 적은 글은 지워지니, 메모는 각 모델의 `CHANGES.md`에 적어 주세요.
1번은 학습하지 않는 DTW라서 없습니다.

| 번호 | 학습한 때 | 비교한 모델 | 달라진 것 | 단어 | 수어 아님 (준비·마무리) | 추가한 수어 아님 | 메모 |
|---|---|---|---|---|---|---|---|
| [2번 cnn_five_mixed](ksl_02_cnn_five_mixed/CHANGES.md) | - | - | 첫 학습 모델 | 134 / 142 (94.4%) | - | - | - |
| [3번 cnn_five_none](ksl_03_cnn_five_none/CHANGES.md) | - | 2번 | 방법: CNN → CNN + 빠르기; 답할 수 있는 것: hello, no, what, name, yes → hello, no, what, name, yes, none; 수어 아님(준비·마무리) +323 | 133 / 142 (93.7%) | 286 / 323 (88.5%) | - | - |
| [4번 cnn_gru_five_mixed](ksl_04_cnn_gru_five_mixed/CHANGES.md) | - | 2번 | 방법: CNN → CNN + GRU | 136 / 142 (95.8%) | - | - | - |
| [5번 cnn_gru_five_none](ksl_05_cnn_gru_five_none/CHANGES.md) | - | 3번 | 방법: CNN + 빠르기 → CNN + GRU + 빠르기 | 128 / 142 (90.1%) | 279 / 323 (86.4%) | - | - |
| [6번 five_none_paper](ksl_06_five_none_paper/CHANGES.md) | 2026-12-29 15:42 | 3번 | none_paper +17 | 129 / 142 (90.8%) | 280 / 323 (86.7%) | none_paper 8 / 17 (47.1%) | 보자기를 내보이면 what 이나 yes로 오인식 되는 걸 무동작으로 학습하여 개선하기 위해서 |
| [7번 ksl_07](ksl_07_ksl_07/CHANGES.md) | 2026-12-29 15:56 | 6번 | none_paper +18 | 129 / 142 (90.8%) | 282 / 323 (87.3%) | none_paper 13 / 35 (37.1%) | 손가락을 편 채 보자기 자세가 yes로 인식되는 현상을 해결하기 위해 무동작 학습함 |
| [8번 ksl_08](ksl_08_ksl_08/CHANGES.md) | 2026-12-29 16:20 | 7번 | none_ok +34 | 130 / 142 (91.5%) | 281 / 323 (87.0%) | none_paper 13 / 35 (37.1%)<br>none_ok 12 / 34 (35.3%) | ok 사인이 yes나 what 으로 인식되는 것을 개선하기 위해 ok사인 촬영해 무동작으로 학습 |
| [9번 ksl_09](ksl_09_ksl_09/CHANGES.md) | 2026-12-29 16:38 | 8번 | none_ok +9 | 130 / 142 (91.5%) | 285 / 323 (88.2%) | none_paper 13 / 35 (37.1%)<br>none_ok 13 / 43 (30.2%) | ok사인 추가학습 |
| [10번 ksl_10](ksl_10_ksl_10/CHANGES.md) | 2026-12-29 17:34 | 9번 | none_thumb_out +36 | 130 / 142 (91.5%) | 282 / 323 (87.3%) | none_paper 13 / 35 (37.1%)<br>none_ok 13 / 43 (30.2%)<br>none_thumb_out 2 / 36 (5.6%) | 엄지와 검지만 폈을 때 what으로 인식되는 문제를 해결하기 위해 무동작 학습 |
| [11번 ksl_11](ksl_11_ksl_11/CHANGES.md) | 2026-12-29 17:41 | 10번 | none_thumb_out +33 | 127 / 142 (89.4%) | 283 / 323 (87.6%) | none_paper 13 / 35 (37.1%)<br>none_ok 13 / 43 (30.2%)<br>none_thumb_out 5 / 69 (7.2%) | 검지와 엄지만 편 손자세를 왼쪽에 하면 name 으로 인식됨. 그래서 그 동작과 위치에 찍은 사진을 무동작으로 학습 |
| [12번 ksl_12](ksl_12_ksl_12/CHANGES.md) | 2026-12-30 12:49 | 11번 | none_paper +64; none_hands_up +80 | 127 / 142 (89.4%) | 279 / 323 (86.4%) | none_paper 17 / 99 (17.2%)<br>none_ok 13 / 43 (30.2%)<br>none_thumb_out 5 / 69 (7.2%)<br>none_hands_up 7 / 80 (8.8%) | 두손 올리면 무조건 No로 인식되는 걸 막기 위해 두 손 올린 사진을 무동작으로 학습 |

- 단어: 맞힌 수. 수어 아님: 단어로 답하지 않고 걸러 낸 수. 처음 보는 사람 기준으로 채점했습니다.
- 2번의 단어 점수는 0.5 기준을 적용하지 않은 값이라 조금 높습니다. 수어 아님을 배우지 않은 모델(2번, 4번)은 그 점수가 없습니다. 다섯 모델을 같은 조건으로 비교한 표는 [docs/MODEL_COMPARISON.md](../docs/MODEL_COMPARISON.md)에 있습니다.
