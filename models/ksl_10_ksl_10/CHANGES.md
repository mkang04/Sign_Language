# 10번 ksl_10

- 학습한 때: 2026-12-29 17:34
- 메모: 엄지와 검지만 폈을 때 what으로 인식되는 문제를 해결하기 위해 무동작 학습
- 비교한 모델: 9번 ksl_09
- 방법: CNN + 빠르기, 에폭 100, 시드 0, 증강 없음

## 9번 ksl_09에서 달라진 것

- 수어 아님: none_thumb_out 36개 추가
- `none_paper` 구성: 사진 35장, 영상 0개, 수어자 REAL19
- `none_ok` 구성: 사진 43장, 영상 0개, 수어자 REAL19
- `none_thumb_out` 구성: 사진 36장, 영상 0개, 수어자 REAL19

## 자료와 점수

단어는 맞힌 수, 수어 아님은 단어로 답하지 않고 걸러 낸 수입니다. 그 사람의 자료를 모두 빼고 학습한 모델로 채점했습니다.

| | 학습 자료 | 이번 | 비교한 모델 |
|---|---|---|---|
| **단어 전체** | 142개 | 130 / 142 (91.5%) | 130 / 142 (91.5%) |
| hello | 36개 | 33 / 36 (91.7%) | 32 / 36 (88.9%) |
| no | 20개 | 16 / 20 (80.0%) | 16 / 20 (80.0%) |
| what | 47개 | 43 / 47 (91.5%) | 45 / 47 (95.7%) |
| name | 23개 | 23 / 23 (100.0%) | 23 / 23 (100.0%) |
| yes | 16개 | 15 / 16 (93.8%) | 14 / 16 (87.5%) |
| 수어 아님 (기준 영상의 준비·마무리 동작) | 323개 | 282 / 323 (87.3%) | 285 / 323 (88.2%) |
| 수어 아님: none_paper | 35개 | 13 / 35 (37.1%) | 13 / 35 (37.1%) |
| 수어 아님: none_ok | 43개 | 13 / 43 (30.2%) | 13 / 43 (30.2%) |
| 수어 아님: none_thumb_out | 36개 | 2 / 36 (5.6%) | - |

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
- 외 13개

**none_thumb_out**

- what_none_thumb_out_REAL19_20261229_172945
- what_none_thumb_out_REAL19_20261229_172947
- what_none_thumb_out_REAL19_20261229_172949
- what_none_thumb_out_REAL19_20261229_172951
- what_none_thumb_out_REAL19_20261229_172952
- what_none_thumb_out_REAL19_20261229_172954
- what_none_thumb_out_REAL19_20261229_172956
- what_none_thumb_out_REAL19_20261229_172957
- what_none_thumb_out_REAL19_20261229_172958
- what_none_thumb_out_REAL19_20261229_172959
- what_none_thumb_out_REAL19_20261229_173000
- what_none_thumb_out_REAL19_20261229_173001
- what_none_thumb_out_REAL19_20261229_173002
- what_none_thumb_out_REAL19_20261229_173003
- what_none_thumb_out_REAL19_20261229_173004
- what_none_thumb_out_REAL19_20261229_173005
- what_none_thumb_out_REAL19_20261229_173006
- what_none_thumb_out_REAL19_20261229_173007
- what_none_thumb_out_REAL19_20261229_173047
- what_none_thumb_out_REAL19_20261229_173050
- what_none_thumb_out_REAL19_20261229_173052
- what_none_thumb_out_REAL19_20261229_173053
- what_none_thumb_out_REAL19_20261229_173055
- what_none_thumb_out_REAL19_20261229_173057
- what_none_thumb_out_REAL19_20261229_173058
- what_none_thumb_out_REAL19_20261229_173101
- what_none_thumb_out_REAL19_20261229_173102
- what_none_thumb_out_REAL19_20261229_173104
- what_none_thumb_out_REAL19_20261229_173106
- what_none_thumb_out_REAL19_20261229_173107
- 외 6개
