# 12번 ksl_12

- 학습한 때: 2026-12-30 12:49
- 메모: 두손 올리면 무조건 No로 인식되는 걸 막기 위해 두 손 올린 사진을 무동작으로 학습
- 비교한 모델: 11번 ksl_11
- 방법: CNN + 빠르기, 에폭 100, 시드 0, 증강 없음

## 11번 ksl_11에서 달라진 것

- 수어 아님: none_paper 64개 추가
- 수어 아님: none_hands_up 80개 추가
- `none_paper` 구성: 사진 99장, 영상 0개, 수어자 REAL19
- `none_ok` 구성: 사진 43장, 영상 0개, 수어자 REAL19
- `none_thumb_out` 구성: 사진 69장, 영상 0개, 수어자 REAL19
- `none_hands_up` 구성: 사진 80장, 영상 0개, 수어자 REAL19

## 자료와 점수

단어는 맞힌 수, 수어 아님은 단어로 답하지 않고 걸러 낸 수입니다. 그 사람의 자료를 모두 빼고 학습한 모델로 채점했습니다.

| | 학습 자료 | 이번 | 비교한 모델 |
|---|---|---|---|
| **단어 전체** | 142개 | 127 / 142 (89.4%) | 127 / 142 (89.4%) |
| hello | 36개 | 34 / 36 (94.4%) | 32 / 36 (88.9%) |
| no | 20개 | 15 / 20 (75.0%) | 16 / 20 (80.0%) |
| what | 47개 | 43 / 47 (91.5%) | 43 / 47 (91.5%) |
| name | 23개 | 22 / 23 (95.7%) | 23 / 23 (100.0%) |
| yes | 16개 | 13 / 16 (81.2%) | 13 / 16 (81.2%) |
| 수어 아님 (기준 영상의 준비·마무리 동작) | 323개 | 279 / 323 (86.4%) | 283 / 323 (87.6%) |
| 수어 아님: none_paper | 99개 | 17 / 99 (17.2%) | 13 / 35 (37.1%) |
| 수어 아님: none_ok | 43개 | 13 / 43 (30.2%) | 13 / 43 (30.2%) |
| 수어 아님: none_thumb_out | 69개 | 5 / 69 (7.2%) | 5 / 69 (7.2%) |
| 수어 아님: none_hands_up | 80개 | 7 / 80 (8.8%) | - |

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
- 외 69개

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

- name_none_thumb_out_REAL19_20261229_173640
- name_none_thumb_out_REAL19_20261229_173642
- name_none_thumb_out_REAL19_20261229_173644
- name_none_thumb_out_REAL19_20261229_173646
- name_none_thumb_out_REAL19_20261229_173648
- name_none_thumb_out_REAL19_20261229_173650
- name_none_thumb_out_REAL19_20261229_173651
- name_none_thumb_out_REAL19_20261229_173653
- name_none_thumb_out_REAL19_20261229_173654
- name_none_thumb_out_REAL19_20261229_173656
- name_none_thumb_out_REAL19_20261229_173657
- name_none_thumb_out_REAL19_20261229_173658
- name_none_thumb_out_REAL19_20261229_173659
- name_none_thumb_out_REAL19_20261229_173700
- name_none_thumb_out_REAL19_20261229_173701
- name_none_thumb_out_REAL19_20261229_173702
- name_none_thumb_out_REAL19_20261229_173703
- name_none_thumb_out_REAL19_20261229_173704
- name_none_thumb_out_REAL19_20261229_173705
- name_none_thumb_out_REAL19_20261229_173706
- name_none_thumb_out_REAL19_20261229_173707
- name_none_thumb_out_REAL19_20261229_173708
- name_none_thumb_out_REAL19_20261229_173709
- name_none_thumb_out_REAL19_20261229_173710
- name_none_thumb_out_REAL19_20261229_173711
- name_none_thumb_out_REAL19_20261229_173712
- name_none_thumb_out_REAL19_20261229_173713
- name_none_thumb_out_REAL19_20261229_173714
- name_none_thumb_out_REAL19_20261229_173715
- name_none_thumb_out_REAL19_20261229_173716
- 외 39개

**none_hands_up**

- no_none_hands_up_REAL19_20261230_124445
- no_none_hands_up_REAL19_20261230_124445-02
- no_none_hands_up_REAL19_20261230_124445-03
- no_none_hands_up_REAL19_20261230_124445-04
- no_none_hands_up_REAL19_20261230_124445-05
- no_none_hands_up_REAL19_20261230_124445-06
- no_none_hands_up_REAL19_20261230_124445-07
- no_none_hands_up_REAL19_20261230_124446
- no_none_hands_up_REAL19_20261230_124446-02
- no_none_hands_up_REAL19_20261230_124446-03
- no_none_hands_up_REAL19_20261230_124446-04
- no_none_hands_up_REAL19_20261230_124446-05
- no_none_hands_up_REAL19_20261230_124446-06
- no_none_hands_up_REAL19_20261230_124447
- no_none_hands_up_REAL19_20261230_124447-02
- no_none_hands_up_REAL19_20261230_124447-03
- no_none_hands_up_REAL19_20261230_124447-04
- no_none_hands_up_REAL19_20261230_124447-05
- no_none_hands_up_REAL19_20261230_124447-06
- no_none_hands_up_REAL19_20261230_124447-07
- no_none_hands_up_REAL19_20261230_124448
- no_none_hands_up_REAL19_20261230_124448-02
- no_none_hands_up_REAL19_20261230_124448-03
- no_none_hands_up_REAL19_20261230_124448-04
- no_none_hands_up_REAL19_20261230_124448-05
- no_none_hands_up_REAL19_20261230_124448-06
- no_none_hands_up_REAL19_20261230_124449
- no_none_hands_up_REAL19_20261230_124449-02
- no_none_hands_up_REAL19_20261230_124449-03
- no_none_hands_up_REAL19_20261230_124449-04
- 외 50개
