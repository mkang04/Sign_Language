# 7번 ksl_07

- 학습한 때: 2026-12-29 15:56
- 메모: 손가락을 편 채 보자기 자세가 yes로 인식되는 현상을 해결하기 위해 무동작 학습함
- 비교한 모델: 6번 five_none_paper
- 방법: CNN + 빠르기, 에폭 100, 시드 0, 증강 없음

## 6번 five_none_paper에서 달라진 것

- 수어 아님: none_paper 18개 추가
- `none_paper` 구성: 사진 35장, 영상 0개, 수어자 REAL19

## 자료와 점수

단어는 맞힌 수, 수어 아님은 단어로 답하지 않고 걸러 낸 수입니다. 그 사람의 자료를 모두 빼고 학습한 모델로 채점했습니다.

| | 학습 자료 | 이번 | 비교한 모델 |
|---|---|---|---|
| **단어 전체** | 142개 | 129 / 142 (90.8%) | 129 / 142 (90.8%) |
| hello | 36개 | 34 / 36 (94.4%) | 32 / 36 (88.9%) |
| no | 20개 | 15 / 20 (75.0%) | 16 / 20 (80.0%) |
| what | 47개 | 43 / 47 (91.5%) | 43 / 47 (91.5%) |
| name | 23개 | 22 / 23 (95.7%) | 23 / 23 (100.0%) |
| yes | 16개 | 15 / 16 (93.8%) | 15 / 16 (93.8%) |
| 수어 아님 (기준 영상의 준비·마무리 동작) | 323개 | 282 / 323 (87.3%) | 280 / 323 (86.7%) |
| 수어 아님: none_paper | 35개 | 13 / 35 (37.1%) | 8 / 17 (47.1%) |

- 시드만 바꿔도 단어 점수가 4개쯤 달라진 적이 있습니다. 그 정도 차이는 우연일 수 있습니다.
- 한 사람만 찍은 클래스는 그 자료를 하나도 배우지 않은 모델로 채점됩니다. 그래서 점수가 낮게 나와도 실제 모델(모든 자료로 학습)은 걸러 낼 수 있습니다. 웹캠으로 확인하세요.

## 웹캠으로 써 본 결과

(직접 적어 주세요)

## 추가한 파일

**none_paper**

- what_none_paper_REAL19_20261229_143935
- what_none_paper_REAL19_20261229_143937
- what_none_paper_REAL19_20261229_143938
- what_none_paper_REAL19_20261229_143939
- what_none_paper_REAL19_20261229_143940
- what_none_paper_REAL19_20261229_143941
- what_none_paper_REAL19_20261229_143942
- what_none_paper_REAL19_20261229_143943
- what_none_paper_REAL19_20261229_143944
- what_none_paper_REAL19_20261229_143945
- what_none_paper_REAL19_20261229_143946
- what_none_paper_REAL19_20261229_143947
- what_none_paper_REAL19_20261229_143948
- what_none_paper_REAL19_20261229_143949
- what_none_paper_REAL19_20261229_143958
- what_none_paper_REAL19_20261229_144000
- what_none_paper_REAL19_20261229_144001
- yes_none_paper_REAL19_20261229_154556
- yes_none_paper_REAL19_20261229_154559
- yes_none_paper_REAL19_20261229_154600
- yes_none_paper_REAL19_20261229_154602
- yes_none_paper_REAL19_20261229_154604
- yes_none_paper_REAL19_20261229_154606
- yes_none_paper_REAL19_20261229_154608
- yes_none_paper_REAL19_20261229_154610
- yes_none_paper_REAL19_20261229_154613
- yes_none_paper_REAL19_20261229_154615
- yes_none_paper_REAL19_20261229_154617
- yes_none_paper_REAL19_20261229_154620
- yes_none_paper_REAL19_20261229_154622
- 외 5개
