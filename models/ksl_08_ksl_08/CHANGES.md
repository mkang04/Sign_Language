# 8번 ksl_08

- 학습한 때: 2026-12-29 16:20
- 메모: ok 사인이 yes나 what 으로 인식되는 것을 개선하기 위해 ok사인 촬영해 무동작으로 학습
- 비교한 모델: 7번 ksl_07
- 방법: CNN + 빠르기, 에폭 100, 시드 0, 증강 없음

## 7번 ksl_07에서 달라진 것

- 수어 아님: none_ok 34개 추가
- `none_paper` 구성: 사진 35장, 영상 0개, 수어자 REAL19
- `none_ok` 구성: 사진 34장, 영상 0개, 수어자 REAL19

## 자료와 점수

단어는 맞힌 수, 수어 아님은 단어로 답하지 않고 걸러 낸 수입니다. 그 사람의 자료를 모두 빼고 학습한 모델로 채점했습니다.

| | 학습 자료 | 이번 | 비교한 모델 |
|---|---|---|---|
| **단어 전체** | 142개 | 130 / 142 (91.5%) | 129 / 142 (90.8%) |
| hello | 36개 | 33 / 36 (91.7%) | 34 / 36 (94.4%) |
| no | 20개 | 16 / 20 (80.0%) | 15 / 20 (75.0%) |
| what | 47개 | 43 / 47 (91.5%) | 43 / 47 (91.5%) |
| name | 23개 | 23 / 23 (100.0%) | 22 / 23 (95.7%) |
| yes | 16개 | 15 / 16 (93.8%) | 15 / 16 (93.8%) |
| 수어 아님 (기준 영상의 준비·마무리 동작) | 323개 | 281 / 323 (87.0%) | 282 / 323 (87.3%) |
| 수어 아님: none_paper | 35개 | 13 / 35 (37.1%) | 13 / 35 (37.1%) |
| 수어 아님: none_ok | 34개 | 12 / 34 (35.3%) | - |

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

**none_ok**

- yes_none_ok_REAL19_20261229_160920
- yes_none_ok_REAL19_20261229_160924
- yes_none_ok_REAL19_20261229_160926
- yes_none_ok_REAL19_20261229_160928
- yes_none_ok_REAL19_20261229_160930
- yes_none_ok_REAL19_20261229_160932
- yes_none_ok_REAL19_20261229_160934
- yes_none_ok_REAL19_20261229_160941
- yes_none_ok_REAL19_20261229_160943
- yes_none_ok_REAL19_20261229_160945
- yes_none_ok_REAL19_20261229_160948
- yes_none_ok_REAL19_20261229_160950
- yes_none_ok_REAL19_20261229_160953
- yes_none_ok_REAL19_20261229_160955
- yes_none_ok_REAL19_20261229_160957
- yes_none_ok_REAL19_20261229_161000
- yes_none_ok_REAL19_20261229_161003
- yes_none_ok_REAL19_20261229_161005
- yes_none_ok_REAL19_20261229_161007
- yes_none_ok_REAL19_20261229_161010
- yes_none_ok_REAL19_20261229_161012
- yes_none_ok_REAL19_20261229_161015
- yes_none_ok_REAL19_20261229_161017
- yes_none_ok_REAL19_20261229_161020
- yes_none_ok_REAL19_20261229_161022
- yes_none_ok_REAL19_20261229_161025
- yes_none_ok_REAL19_20261229_161040
- yes_none_ok_REAL19_20261229_161043
- yes_none_ok_REAL19_20261229_161045
- yes_none_ok_REAL19_20261229_161047
- 외 4개
