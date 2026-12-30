"""실시간 데모와 예제 촬영을 한 창에서: 웹캠 / 휴대폰 카메라 -> (1) 수어 인식 (2) KSL 예제 영상 / 사진 촬영.
Tab 또는 패널 맨 위 버튼으로 두 화면을 오간다. 카메라, 좌우 보정, 거울 보기, 창은 두 화면이 같이 쓴다.
    수어 인식 (기본)   수어를 하면 잘라서 단어를 맞힌다. 모델 비교, KSL 가중치 조절, 기록 저장 (output/live/)
    예제 촬영          단어와 종류(클래스)를 골라 영상이나 사진을 찍고, 다시 보고, 지운다 (data/example/)
    수동 녹화나 촬영 중에는 화면을 바꿀 수 없다 (먼저 Space로 끝낸다).

====================================================================== 수어 인식
두 가지 모드 (k 또는 패널 클릭으로 전환, 기본 KSL):
    ASL  학습된 모델 models/en_v3 (5단어 + none 거절, infer.Recognizer: infer.py와 같은 전처리 + 모델)
    KSL  학습 없는 DTW 최근접 단어 (tools/ksl/recognize_dtw.DTWRecognizer: 안녕·아니·무엇·맞다 정답 자료와 비교)
         data/morpheme과 output/keypoints/kr_* (tools/ksl/prepare_reference.py)가 있어야 한다.
         당신은 인식 대상이 아니지만 비교는 한다: 당신에 가장 가까우면 인식 불가다. 비교에서 빼면 당신을 했을 때 남은
         단어 중 가장 가까운 무엇이나 맞다로 답한다.
         기본은 가장 높은 번호의 학습 모델이며, 없으면 DTW로 시작한다. v 또는 패널 클릭으로 바꿀 수 있다.
         번호는 학습한 순서다: 1 = DTW, 2부터 models/ksl_<번호>_<이름>/model.pt. cnn_baseline.py로 학습하면 다음 번호로
         저장되고, v를 누르면 목록에 나온다. --none으로 학습한 CNN은 준비 동작 등을 "수어 아님"으로
         답하고, 그렇지 않은 CNN은 항상 배운 단어 중 하나를 고른다.
         1등 점수가 기준값(CNN_THRESHOLD, 임시값) 미만이면 인식 불가로 보인다.
         왼손만 쓴 동작은 좌우를 뒤집어서 CNN에 넣는다 (앱, DTW와 같음). 학습 자료의 한 손 수어는 모두 오른손이고 왼손이
         올라온 단어는 아니와 안녕하세요뿐이라, 그대로 넣으면 왼손을 펴 보이기만 해도 NO로 답했다. 저장되는 키포인트는
         뒤집지 않은 것이다.
         단어마다 꼭 지켜야 하는 조건이 있고, 못 지키면 점수가 높아도 인식 불가다. 기준은 앱의 자세 검사와 같은 파일에
         있다 (tools/ksl/sign_feedback.py의 answer_rule):
         NAME(이름)  왼쪽 가슴 앞의 네모 안에서: 엄지 끝과 검지 끝이 손이 보인 프레임의 절반 이상 네모 안에 있어야 한다.
                     이름을 배운 CNN을 고르면 카메라 화면에 네모가 보인다. 이름으로 답한 뒤에는 통과하면 초록, 네모
                     밖이면 주황이 된다.
         WHAT(무엇)  검지를 좌우로 흔들어서: 왕복 1번 이상. 인식이 초당 3.5장보다 느리면 셀 수 없어서 통과시키고
                     "확인 못 함"으로 보여 준다.
         NO(아니)    엄지와 검지를 둘 다 펴서: 양손을 합쳐 검지를 편 프레임이 45% 이상이어야 한다 (엄지만 펴면 인식 불가).
                     엄지는 몸 바깥쪽을 향해야 한다.
         결과 아래의 "앱 자세 검사" 줄은 같은 동작을 앱에서 했을 때의 자세 검사 결과다 (sign_feedback.check: 높이, 크기, 얼굴
         네모 등). 보여 주기만 하고 인식 결과는 바꾸지 않는다. 모델이 답한 단어의 정답과 비교하므로 다른 단어로 잘못
         인식했으면 그 단어 기준이다. 고칠 점 전체는 터미널에 나온다.

프레임마다: keypoints.Extractor (학습과 같은 MediaPipe 설정) -> Segmenter (스트림에서 수어 하나씩 잘라냄)
-> 현재 모드의 인식기. 두 모드는 같은 Segmenter, 같은 키포인트를 쓴다.
키포인트 추출(한 장에 약 0.1초)은 Tracker가 따로 돌면서 항상 최신 프레임만 처리한다. 화면은 추출을 기다리지 않고 카메라
속도로 나오므로, 빠르게 움직이면 골격이 손보다 0.2초쯤 늦게 따라온다. 패널의 "화면 N · 인식 N fps"가 두 속도이고,
인식에 쓰이는 것은 뒤의 숫자다. 찍은 영상을 다시 볼 때는 골격과 프레임을 맞춰야 하므로 추출한 프레임만 보여준다.

결과 표시:
    ASL  신뢰도 (모델 확률). 기준값 이상이면 인식, 막대 = 단어별 확률
    KSL  거리 비율 (= DTW 거리 / 그 단어 정답끼리의 거리). 기준값 이하이고 2등과 차이가 충분하면 인식,
         막대 = 가까운 정도 (1등 거리 / 그 단어 거리), 숫자 = 단어별 DTW 거리 (작을수록 가까움)

KSL 단어별 가중치 (DTW 단독 또는 CNN에서 D 키 / DTW 버튼으로 DTW를 켜면 창 오른쪽에 표시):
    단어를 고르고 특징(손목 위치 / 검지 끝 위치 / 손가락 모양 / 손 방향)마다 - / + (0.25씩, 0~5)로 바꾼다.
    바꾸는 즉시 tools/ksl/dtw_weights.json에 저장되고, 마지막 결과를 새 가중치로 다시 계산해서 보여준다.
    자세한 의미는 tools/ksl/recognize_dtw.py 참고.

Segmenter (수동 자르기 규칙의 스트림 버전. 실시간 fps(CPU에서 ~12)가 학습 fps(~30)와 달라서 초 단위로 계산):
    손이 노란 선 위로 올라가면 수어가 시작된다 (노란 선 = 어깨에서 어깨너비의 RAISE_LINE배 아래);
    클립 시작은 그 손이 이미 보이던 프레임까지 거슬러 올라가고 (손이 올라오는 구간, BACK_SEC 이하),
    여기에 PRE_SEC (= 30 fps 기준 5프레임, 자르기 여유분)를 더한다;
    끝은 둘 중 먼저 오는 것:
      - 손 멈춤: 올라간 손이 STILL_SEC 동안 거의 안 움직이면 (손목이 움직인 범위 < 어깨너비의 STILL_RANGE배)
                 지금 프레임에서 끝난다. 손을 들고 기다릴 필요 없이 동작 끝에 잠깐 멈추면 결과가 나온다.
                 동작 중간에 잠깐 멈춰도 끊기지 않게 시작 후 STILL_MIN_SEC 이전에는 보지 않는다.
                 순간 속도 대신 범위를 보는 이유: 손 검출이 떨려서 가만히 있어도 순간 속도가 튄다.
                 KSL에서는 손목뿐 아니라 검지 끝도 멈춰야 하고, 시작 후 1.5초부터 본다: 무엇은 손목을 두고 검지만
                 흔들어서 흔드는 도중에 끊겼다 (sign_rules.tune_segmenter). 짧은 단어는 결과가 0.5초쯤 늦게 나온다.
      - 손 내림: END_SEC 동안 올라간 손이 없으면, 마지막으로 손이 올라가 있던 프레임에서 끝난다 (내리는 동작 제외).
    너무 짧으면 (< MIN_SEC) 무시하고, MAX_SEC보다 길면 잘라낸다.
    손 멈춤 / MAX_SEC로 끝난 뒤에는 손을 선 아래로 내려야 다음 수어가 시작된다 (같은 동작이 반복 인식되지 않게).
    기준값은 2026-12-09 live 로그(KSL seg_*.json 81개, ~10 fps)로 정했다: 멈춰 있을 때 손목 범위 < 0.1, 동작 중 > 0.3
    (0.4초). 이 값으로 다시 잘랐을 때 1등 단어가 79/81개 그대로이고, 손을 들고 기다려 4초에 끊기던 동작은 ~1.6초에 끝난다.
패널의 "멈춤" 게이지가 차면 (STILL_SEC) 결과가 나온다. 오른쪽 숫자는 시작 후 시간 / MAX_SEC.
손을 낮게 내려두면 (책상, 무릎) 아무것도 시작되지 않으니, 수어 사이에는 손을 선 아래에 둔다.

====================================================================== 예제 촬영
저장 위치 (단어마다 폴더를 만든다):
    data/example/<word>/<class>/<word>_<class>[_REAL19]_<YYYYmmdd_HHMMSS>.mp4      (사진은 .jpg)
        normal           정답
        shape            손모양 변경     정답과 손모양이 다름
        reshape          손 방향 변경    정답의 손목 앵글과 다름
        height_low       손위치 낮춤     원래 있어야 할 높이보다 낮음
        height_high      손위치 높임     원래 있어야 할 높이보다 높음
        direction        이동 방향 반전  정답과 반대 방향으로 손이 이동함
        amplitude_big    이동 범위 확대  동작을 과장되게 함
        amplitude_small  이동 범위 축소  동작을 소심하게 함
        (직접 추가한 클래스)
    data/example/capture_log.csv    영상 / 사진마다 한 줄: file, word, class, frames, seconds, real fps, ...

    카메라가 보낸 프레임을 모두 저장한다 (화면에 그리는 속도와 상관없음). 저장되는 영상은 반전되지 않은 영상이다
    (좌우 보정을 거친 뒤의 프레임). f(거울 보기)는 저장되는 영상을 바꾸지 않는다.
    촬영 화면에서는 카메라에 1280x720을 요청하고, 인식 화면에서는 앱처럼 카메라의 원래 크기를 쓴다.

사진 (T 또는 "사진 (T)" 클릭):
    지금 카메라 화면을 그대로 .jpg로 저장한다 (골격 없이, 반전 없이). 영상 도구(evaluate_examples.py, frame_review.py)는
    .mp4만 읽으므로 사진은 평가나 검수 목록에 나오지 않는다.
    T를 연타하면 누를 때마다 한 장씩 찍힌다. 같은 1초에 찍은 사진은 이름 끝에 -02, -03, ...이 붙는다. 누르고 있으면
    평균 PHOTO_GAP초마다 한 장씩 이어서 찍힌다.

클래스 추가 / 이름 변경 / 삭제 (클래스 카드의 버튼):
    모든 단어에 한꺼번에 적용되고 data/example/classes.json에 기억된다. 한글 이름도 된다 (예: 무동작).
    이름 변경  폴더, 파일 이름, capture_log.csv, frame_review.py의 표시 목록까지 같이 바꾼다. 뽑아 둔 키포인트
               (output/example_evaluate)는 바꾸지 않으므로 필요하면 evaluate_examples.py로 다시 뽑는다.
    삭제       파일을 지우지 않고 data/example_deleted/<시각>_<클래스>/ 로 옮긴다. 되돌리려면 그 안의 <word> 폴더를
               data/example/<word>/<클래스> 로 옮긴다.
    normal     인식 점검(evaluate_recognizer.py)이 이름으로 찾는 폴더라서 바꾸거나 지울 수 없다.

모델 학습 (클래스 카드의 버튼):
    고른 클래스의 사진과 영상을 "수어 아님"으로 넣어 KSL 모델을 새로 학습한다 (다섯 단어의 정답 자료와 함께,
    cnn_baseline.py train --none --vel --add <클래스>). 새 번호로 저장되고 있던 모델은 바뀌지 않는다. 앱이 쓰는 모델도 그대로다
    (바꾸려면 tools/app/engine.py의 KSL_MODEL).
    사진은 그 자세로 멈춰 있는 동작이 되고, 영상은 Segmenter가 자르는 구간만 쓴다.
    학습은 따로 돌아서 그동안 촬영할 수 있고, 창을 닫아도 계속된다. 다시 누르면 그만둘 수 있다.
    끝나면 인식 화면의 모델 목록에 나온다. 무엇이 추가되고 달라졌는지, 점수가 어떻게 바뀌었는지는
    models/ksl_<번호>_<이름>/CHANGES.md 와 models/KSL_MODELS.md (모든 모델의 표)에 기록된다.

안내 골격 (초록색, 화면에만 보이고 영상에는 저장되지 않음):
    고른 단어의 정답 동작을 상반신 크기에 맞춰 70% 진하기로 보여준다. 대기 중에는 첫 자세에 몸을 맞춘다.
    Space를 누르면 0.4초 뒤에 0.5배속으로 준비 동작부터 내리는 동작까지 재생되고, 끝나면 마지막 자세로 멈춘다.
    직접 추가한 클래스에는 정해진 동작이 없으므로 안내 골격이 나오지 않는다.
    Space를 다시 누르면 저장된다. 평가에 쓰는 실제 동작 구간은 .capture.json에 같이 저장된다.

수어자 번호:
    번호는 파일 이름에 들어간다 (add_reference.py가 정답 이름 ..._REAL19_F에 쓴다. REAL01-18은 NIA 수어자).
    이름은 이 PC에만 남는다: data/example/signers.json (번호 -> 이름)과 capture_log.csv의 signer / name 열.

마우스:
    단어 / 클래스를 클릭해서 고른다. 촬영한 영상을 클릭하면 키포인트와 함께 반복 재생된다 (노란 테두리, 리뷰).
    "■ 라이브" 또는 Esc로 카메라로 돌아간다. "삭제"를 3초 안에 두 번 누르면 영상과 기록이 지워진다.
    ◀ ▶ 또는 마우스 휠로 영상 목록을 넘긴다. 클래스 목록 위에서 휠을 돌리면 클래스가 바뀐다.

====================================================================== 두 화면 공통
휴대폰을 웹캠으로 쓰기 (Windows):
    Iriun Webcam  휴대폰에 "Iriun Webcam", PC에 Iriun Webcam 클라이언트를 설치하고 같은 Wi-Fi (또는 USB)로 연결.
                  그러면 휴대폰이 일반 웹캠으로 보인다: 번호는 --list로 확인.
    DroidCam      휴대폰에 DroidCam, PC에 DroidCam Client를 설치하고 연결 (Wi-Fi IP 또는 USB),
                  그 웹캠 번호를 쓰거나 (--list), 클라이언트 없이:  --cam http://<phone IP>:4747/video
    휴대폰은 가슴 높이에 두고, 상반신 + 들어 올린 두 손이 다 보이게, 정면 조명, 단순한 배경.

카메라 선택 (tools/cameras.py):
    시작할 때 연결된 카메라를 모두 확인해서 (USB / 노트북 웹캠, Iriun, DroidCam, ...), --cam이 없으면 실제 화면이
    나오는 첫 카메라를 연다. 휴대폰이 연결 안 된 Iriun처럼 검은 / 정지 화면만 주는 카메라는 건너뛴다.
    오른쪽 패널의 "카메라" 카드에서 클릭 (또는 c)으로 바꾸고, "다시 찾기"로 새로 꽂은 카메라를 찾는다.
    다른 프로그램(Chrome 탭, Discord 등)이 쓰고 있는 카메라는 "사용 불가"로 표시된다.

왼손 / 오른손 (좌우 보정):
    모델은 반전되지 않은 영상이 필요하다 (keypoints.py: 사람의 오른손 = MediaPipe "right_hand").
    휴대폰 앱처럼 좌우 반전된 영상을 주는 카메라는 "좌우 보정"(m 또는 클릭)을 켠다: 프레임을 읽자마자 되돌린 뒤
    MediaPipe에 넣는다. 카메라 이름별로 data/camera_settings.json에 기억된다 (기본 꺼짐, 앱과 공유).
    확인 방법: 오른손을 들었을 때 빨간 "R"이 그 손에 붙어야 한다. "L"이 붙으면 m을 누른다.
    f(거울 보기)는 창에 보이는 방향만 바꾼다. 인식, R / L 라벨, 저장되는 키포인트는 바뀌지 않는다.

사용법:
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py                   # 화면이 나오는 첫 카메라, 인식 화면 (KSL + 가중치 패널)
                                                                        # (VS Code 실행 버튼도 같음. KSL을 못 쓰면 ASL로 시작)
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --capture         # 촬영 화면으로 시작
  카메라 (두 화면 공통)
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --list            # 카메라 번호, 이름, 화면 유무 확인
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --cam 1           # 카메라 번호 지정; URL도 가능
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --unmirror        # 좌우 보정 강제 켜기 (--no-unmirror: 끄기)
  인식
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --asl             # ASL 모드로 시작
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --ksl-model 3     # 3번 KSL 모델로 시작 (폴더 이름도 가능)
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --simulate        # test 분할로 Segmenter를 오프라인 점검
  촬영 (이 옵션을 쓰면 --capture 없이도 촬영 화면으로 시작)
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --signer 19 --name 홍길동   # 지금 찍을 수어자 번호 (+ 이름)
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --name 홍길동      # 아는 이름 -> 그 번호, 새 이름 -> 다음 번호 (19, 20, ...)
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --signer 19       # 번호만 (전에 저장한 이름이 보인다)
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --words you thanks   # 촬영할 단어 목록 (data/example에 있는 단어는 항상 나온다)

창 크기: 모서리를 끌면 가로세로 비율이 유지된다. 글자는 창 크기에 맞는 글꼴로 매번 새로 그려서 줄여도 흐려지지 않는다.
    글자를 읽을 수 있는 크기(MIN_SCALE)보다 작게는 줄어들지 않는다. 최대화하면 남는 곳은 배경색으로 채운다.
    카메라 그림은 카메라 해상도와 관계없이 같은 칸(인식 VIEW_BOX, 촬영 capture_boxes)에 맞춰 그린다. 전에는 해상도가 높은
    카메라일수록 글자가 작아졌다. 그림만 줄이는 것이고, 인식과 저장에는 카메라가 준 크기 그대로 쓴다.

키 (두 화면 공통):
    Tab  인식 / 촬영 화면 전환      q / Esc  종료 (Esc는 리뷰 중이면 리뷰만 닫음)
    f  거울 보기 켜기/끄기 (화면만)      m  좌우 보정 켜기/끄기 (인식과 저장에 쓰는 영상)      c  다음 카메라
키 (인식 화면):
    space  수동 녹화 시작/종료 (자동 자르기 무시)      k  ASL / KSL 모드 전환      v  다음 KSL 모델
    1..5  마지막 결과에서 실제로 한 수어 (1 hello 2 no 3 what 4 yes 5 name)   0  수어가 아니었음
    - / =  기준값 (ASL 신뢰도 -0.05 / +0.05, KSL 거리 비율 -0.25 / +0.25)
키 (촬영 화면):
    space  영상 촬영 시작/저장      t  사진      ← → (또는 a d)  단어      ↑ ↓ (또는 w s) / 1..9  클래스
    p  다음 수어자 (라이브: 다음에 찍을 영상, 리뷰 중: 보고 있는 영상의 번호를 바꿈)

인식 화면의 출력 ("인식 불가" 기준값을 나중에 조정하기 위함): output/live/<date_time>/
    log.csv     결과마다 한 줄: time, model (asl / ksl = DTW / CNN 폴더 이름), prediction, confidence (KSL은 거리 비율), margin (KSL),
                단어별 값 (ASL 확률 / KSL DTW 거리), frames, seconds, fps, mode, truth (키 0-6)
                mode: auto-still (손 멈춤) / auto-lower (손 내림) / auto-max (최대 시간) / manual (Space)
    seg_NNN.json  잘라낸 수어 하나하나의 키포인트 (keypoints.py 형식), 나중에 다른 모델로 다시 돌려볼 수 있음
"""
from bisect import bisect_right
import csv
import glob
import itertools
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import threading
import time
import unicodedata
from collections import deque
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "tools", "asl"), os.path.join(ROOT, "tools")]
from cameras import (camera_key, default_camera, find_cameras, load_cam_settings,  # noqa: E402
                     print_cameras, save_cam_settings)
from demo_window import AspectLock, ask_form, ask_text, ask_yes, client_size, dpi_aware, fit_window, no_ime  # noqa: E402
from ksl import evaluate_wrist as evaluation  # noqa: E402

WORDS = ("hello", "no", "what", "yes")
TRUTH_WORDS = WORDS + ("name",)
MODELS = {"asl": "ASL · 학습 모델 en_v3", "ksl": "KSL · DTW (학습 없음)"}
CNN_THRESHOLD = 0.5       # 임시값: 점수가 정답 확률로 보정되지 않음 (cnn_baseline.py). - / = 로 조절
NONE, NOT_SIGN = "none", "수어 아님"               # the "not a sign" class of a CNN trained with --none, and its name

RAISE_LINE = 0.9          # shoulder widths below the shoulder centre (image y grows downwards)
PRE_SEC = 5 / 30          # the trimming margin: 5 frames at 30 fps
BACK_SEC = 0.6
END_SEC = 0.35
MIN_SEC, MAX_SEC = 0.3, 3.0
STILL_SEC = 0.4           # hands this long without moving (while raised) -> the sign has ended
STILL_RANGE = 0.12        # "not moving": each raised wrist stays within this many shoulder widths (x and y)
STILL_MIN_SEC = 1.0       # no stillness cut before this long after the segment start (pauses inside a sign)
KEEP = 120                # frames kept in the buffer while idle
HANDS = ("left_hand", "right_hand")
KEY_TAB = 9
KEY_LEFT, KEY_UP, KEY_RIGHT, KEY_DOWN = 2424832, 2490368, 2555904, 2621440   # cv2.waitKeyEx on Windows


class Segmenter:
    """push(t, kp_frame) per frame -> a finished segment dict or None. See the module docstring."""

    def __init__(self, raise_line=RAISE_LINE, pre=PRE_SEC, back=BACK_SEC, end=END_SEC, min_sec=MIN_SEC,
                 max_sec=MAX_SEC, still_sec=STILL_SEC, still_range=STILL_RANGE, still_min=STILL_MIN_SEC, line_frac=None):
        self.raise_line, self.pre, self.back, self.end, self.min, self.max = raise_line, pre, back, end, min_sec, max_sec
        self.still_sec, self.still_range, self.still_min = still_sec, still_range, still_min
        self.still_tips = False              # True: a hand is still only while its index fingertip is, too (무엇: only the finger waves)
        self.line_frac = line_frac           # fixed raise line as a fraction of the frame height (None: follow shoulders)
        self.height = None                   # frame height in px, given to push() (needed for line_frac)
        self.still = 0.0                     # seconds the raised hands have not moved (for the panel gauge)
        self.cut = None                      # how the last segment ended: "still" / "lower" / "max"
        self.buf = []
        self.ref = deque(maxlen=60)          # recent (shoulder centre y, shoulder width) in px
        self.active = self.wait_lower = False
        self.start = self.last_i = None
        self.last_t = 0.0

    def line_y(self):
        """y (px) of the raise line, or None before shoulders were seen.
        With line_frac (and a frame height from push) the line is fixed at line_frac * height instead."""
        if self.line_frac is not None and self.height:
            return self.line_frac * self.height
        if not self.ref:
            return None
        cy, w = np.median(np.array(self.ref), 0)
        return cy + self.raise_line * w

    def push(self, t, kp, height=None):
        if height:
            self.height = height
        pose = kp["pose"]
        if pose:
            (lx, ly), (rx, ry) = pose[11][:2], pose[12][:2]
            w = float(np.hypot(lx - rx, ly - ry))
            if w > 1:
                self.ref.append(((ly + ry) / 2, w))
        line = self.line_y()
        hands = [kp[h] for h in HANDS if kp[h]]
        raised = line is not None and any(h[0][1] < line for h in hands)
        wrists = {}                                      # raised wrists in shoulder widths (for the stillness test)
        if line is not None and self.ref:                # shoulder width is still the unit for "still"
            sw = float(np.median([w for _, w in self.ref]))
            up = [h for h in HANDS if kp[h] and kp[h][0][1] < line]
            wrists = {h: (kp[h][0][0] / sw, kp[h][0][1] / sw) for h in up}
            if self.still_tips:
                wrists |= {f"{h}_tip": (kp[h][8][0] / sw, kp[h][8][1] / sw) for h in up if len(kp[h]) > 8 and kp[h][8]}
        self.buf.append({"t": t, "kp": kp, "hand": bool(hands), "raised": raised, "wrists": wrists})
        i, out = len(self.buf) - 1, None
        if self.wait_lower:                      # after a forced cut: wait until the hands go down
            if raised:
                self.last_t = t
            elif t - self.last_t > self.end:
                self.wait_lower = False
        elif not self.active:
            if raised:
                self.active, self.last_t, self.last_i = True, t, i
                s = i
                while s > 0 and self.buf[s - 1]["hand"] and t - self.buf[s - 1]["t"] <= self.back:
                    s -= 1
                t0 = self.buf[s]["t"]
                while s > 0 and t0 - self.buf[s - 1]["t"] <= self.pre + 1e-6:
                    s -= 1
                self.start = s
        else:
            if raised:
                self.last_t, self.last_i = t, i
            self.still = self._still_time(i) if raised and self.ref else 0.0    # no shoulders yet: can't measure
            if t - self.last_t > self.end:
                self.cut = "lower"
                out = self._emit(self.last_i)
            elif raised and self.still >= self.still_sec and t - self.buf[self.start]["t"] >= self.still_min:
                self.cut = "still"
                out = self._emit(i)
                self.wait_lower, self.last_t = True, t
            elif t - self.buf[self.start]["t"] > self.max:
                self.cut = "max"
                out = self._emit(i)
                self.wait_lower, self.last_t = True, t
        if not self.active:
            self.still = 0.0
        if not self.active and len(self.buf) > KEEP:
            del self.buf[:len(self.buf) - KEEP]
        return out

    def _still_time(self, i):
        """Seconds back from frame i during which every raised wrist stayed inside a STILL_RANGE box.
        Needs at least 3 frames; frames where a hand is not raised / not seen are skipped for that hand."""
        lo, hi = {}, {}
        t_end, t_from, n = self.buf[i]["t"], self.buf[i]["t"], 0
        for j in range(i, self.start - 1, -1):
            for h, (x, y) in self.buf[j]["wrists"].items():
                a, b = lo.get(h, (x, y)), hi.get(h, (x, y))
                a, b = (min(a[0], x), min(a[1], y)), (max(b[0], x), max(b[1], y))
                if b[0] - a[0] > self.still_range or b[1] - a[1] > self.still_range:
                    return t_end - t_from if n >= 3 else 0.0
                lo[h], hi[h] = a, b
            t_from, n = self.buf[j]["t"], n + 1
        return t_end - t_from if n >= 3 else 0.0

    def waiting(self):
        """True after a stillness / MAX_SEC cut until the hands go below the line."""
        return self.wait_lower

    def flush(self):
        return self._emit(self.last_i) if self.active else None

    def recording(self):
        return self.active

    def _emit(self, end_i):
        seg = self.buf[self.start:end_i + 1]
        del self.buf[:end_i + 1]
        self.active = False
        dur = seg[-1]["t"] - seg[0]["t"]
        if dur < self.min or len(seg) < 4:
            return None
        return {"frames": [s["kp"] for s in seg], "seconds": dur, "fps": (len(seg) - 1) / dur if dur else 0.0}


def to_kp(frames, fps, w=0, h=0, video="live"):
    """Segment frames -> keypoints.py dict (what preprocess / Recognizer take)."""
    return {"video": video, "width": w, "height": h, "fps": round(fps, 2), "dominant_hand": "",
            "frames": [{"frame": i, **f} for i, f in enumerate(frames)]}


# ---------------------------------------------------------------- offline check of the Segmenter
def simulate(raise_line=RAISE_LINE):
    """Feed the raw (untrimmed) test-split keypoints frame by frame, at the original fps and thinned to ~12 fps
    (live speed), and compare with the hand-trimmed result."""
    from infer import Recognizer
    rec = Recognizer()
    meta = [m for m in csv.DictReader(open(os.path.join(ROOT, "data/processed/en_T32/meta.csv"), encoding="utf-8-sig"))
            if m["split"] == "test" and m["word"] in WORDS]
    for target_fps in (None, 12):
        ok = miss = 0
        wrong = []
        for m in meta:
            kp = json.load(open(os.path.join(ROOT, f"data/keypoint/en_{m['word']}/{m['video']}.json"), encoding="utf-8"))
            fps = kp["fps"] or 30
            step = 1 if target_fps is None else fps / target_fps
            seg, segs, k = Segmenter(raise_line), [], 0.0
            while round(k) < len(kp["frames"]):
                f = kp["frames"][round(k)]
                s = seg.push(round(k) / fps, {p: f[p] for p in ("pose", "left_hand", "right_hand", "face")})
                segs += [s] if s else []
                k += step
            segs += [s] if (s := seg.flush()) else []
            if not segs:
                miss += 1
                wrong.append((m["video"], m["word"], "no segment"))
                continue
            s = max(segs, key=lambda s: len(s["frames"]))
            r = exclude_you(rec.predict_keypoints(to_kp(s["frames"], s["fps"]), trimmed=True))
            ok += r["label"] == m["word"]
            if r["label"] != m["word"]:
                wrong.append((m["video"], m["word"], f"-> {r['label']} {r['confidence']:.3f}, {len(segs)} segs"))
        name = "original fps" if target_fps is None else f"thinned to {target_fps} fps"
        print(f"raise line {raise_line}  {name:18s} {ok}/{len(meta)} correct, {miss} without a segment")
        for w in wrong:
            print("   ", *w)


# ---------------------------------------------------------------- live
def rate(times):
    """Per second, from a list of times."""
    return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0


class Grabber:
    """Reads the camera in a thread and keeps only the newest frame, so slow processing never builds up lag."""

    def __init__(self, src, unmirror=False):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) else cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {src!r} (try --list)")
        self.frame, self.t, self.n, self.ok = None, 0.0, 0, True
        self.unmirror = unmirror          # 좌우 보정: flip a mirrored camera image back before MediaPipe sees it
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.ok:
            self.before_read()
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if self.unmirror:
                f = cv2.flip(f, 1)
            t = time.time()
            with self.lock:
                self.frame, self.t, self.n = f, t, self.n + 1
                self.got(f, t)

    def before_read(self):
        pass

    def got(self, f, t):
        """Called for every camera frame, with the lock held."""

    def read(self, last_n, timeout=2.0):
        """Newest frame if it is newer than last_n. If the camera sends nothing for `timeout` s (unplugged, phone
        app closed), a black frame is returned so the window stays responsive and another camera can be picked."""
        t0 = time.time()
        while self.ok:
            with self.lock:
                if self.n != last_n and self.frame is not None:
                    return self.frame, self.t, self.n
                if time.time() - t0 > timeout:
                    h, w = self.frame.shape[:2] if self.frame is not None else (720, 1280)
                    return np.zeros((h, w, 3), np.uint8), time.time(), last_n
            time.sleep(0.002)

    def close(self):
        self.ok = False
        self.cap.release()


class Camera(Grabber):
    """A Grabber that can also write every camera frame to a video file (촬영), and change the picture size it asks the
    camera for while it runs."""
    want = asked = own = None            # size to ask for next, size asked for last, the camera's own size

    def __init__(self, src, unmirror=False, size=None):
        self.want, self.times = size, deque(maxlen=60)     # camera frame times -> measured fps
        self.writer, self.rec = None, None
        super().__init__(src, unmirror)

    def request(self, size):
        """Ask the camera for (width, height), or None: its own size. frame is None until the first new picture."""
        with self.lock:
            size = size or self.own
            if size and size != self.asked:
                self.want, self.frame = size, None

    def before_read(self):
        """In the reading thread, so a size never changes in the middle of a read."""
        size = self.want
        if size is None:
            return
        props = cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT
        if self.own is None:
            own = tuple(int(self.cap.get(p)) for p in props)
            self.own = own if all(own) else None           # unknown (0): it then keeps the last size asked for
        for prop, v in zip(props, size):
            self.cap.set(prop, v)
        with self.lock:
            self.asked, self.frame = size, None
            self.times.clear()
            if self.want == size:
                self.want = None

    def got(self, f, t):
        if self.want is not None:                          # still the old size
            self.frame = None
        self.times.append(t)
        if self.writer is not None:
            guide = self.rec.get("guide")
            if guide and guide["motion_seconds"][0] <= t - self.rec["t0"] <= guide["motion_seconds"][1]:
                if not guide["attempt_range"]:
                    guide["attempt_range"] = [self.rec["frames"], self.rec["frames"]]
                else:
                    guide["attempt_range"][1] = self.rec["frames"]
            self.writer.write(f)
            self.rec["frames"] += 1
            self.rec["t1"] = t

    def fps(self):
        with self.lock:
            return rate(self.times)

    def start(self, path, guide=None):
        with self.lock:
            h, w = self.frame.shape[:2]
        fps = round(self.fps()) or 30
        os.makedirs(os.path.dirname(path), exist_ok=True)
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"cannot write {path}")
        with self.lock:
            self.rec = {"path": path, "frames": 0, "t0": time.time(), "t1": time.time(), "fps": fps, "w": w, "h": h}
            if guide is not None:
                self.rec["guide"] = dict(reference=guide.reference, speed=guide.SPEED,
                                         start_delay=guide.START_DELAY,
                                         reference_range=guide.motion_range,
                                         motion_seconds=guide.motion_seconds, attempt_range=[])
            self.writer = writer

    def stop(self):
        with self.lock:
            writer, rec, self.writer = self.writer, self.rec, None
        writer.release()
        return rec

    @property
    def recording(self):
        return self.writer is not None

    def close(self):
        if self.recording:
            self.stop()
        super().close()


NO_KP = {"pose": None, "left_hand": None, "right_hand": None, "face": None}     # nothing extracted yet


class Tracker:
    """Extracts keypoints in its own thread, always from the camera's newest frame. MediaPipe needs ~0.1 s a frame, so
    the window can show every camera frame meanwhile; the skeleton on it is 0.1-0.3 s older than the picture."""

    def __init__(self):
        self.lock = threading.Condition()
        self.grab, self.after, self.round, self.closed, self.error = None, 0, 0, False, None
        self.kp, self.done = None, deque(maxlen=100)     # newest keypoints; results not taken yet (~10 s at most)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def watch(self, grab):
        """Follow this Grabber from its next frame on, with fresh tracking; None: rest. Call it again when the picture
        changes (size, 좌우 보정). Results of earlier frames are dropped."""
        with self.lock:
            self.grab, self.after = grab, grab.n if grab else 0
            self.round += 1
            self.kp = None
            self.done.clear()
            self.lock.notify()

    def take(self):
        """The results since the last call, oldest first: [(keypoints, time of the frame, (width, height))]."""
        with self.lock:
            if self.error:
                raise self.error
            out = list(self.done)
            self.done.clear()
        return out

    def _run(self):
        ex, following, n = None, 0, 0
        try:
            from keypoints import Extractor              # imports mediapipe (slow)
            while True:
                with self.lock:
                    self.lock.wait_for(lambda: self.grab or self.closed)
                    if self.closed:
                        return
                    grab, round_, after = self.grab, self.round, self.after
                if round_ != following:                  # another video: never keep tracking from the last one
                    if ex:
                        ex.close()
                    ex, following, n = Extractor(), round_, after
                shot = grab.read(n)
                with self.lock:
                    if self.round != round_:
                        continue
                    if not shot:                         # this camera was closed: rest until the next watch()
                        self.grab = None
                        continue
                img, t, n = shot
                kp = ex.process(img)
                with self.lock:
                    if self.round == round_:
                        self.kp = kp
                        self.done.append((kp, t, img.shape[1::-1]))
        except Exception as exc:                         # raised again in take(): never stop silently
            self.error = exc
        finally:
            if ex:
                ex.close()

    def close(self):
        with self.lock:
            self.closed = True
            self.lock.notify()
        self.thread.join(3)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ---------------------------------------------------------------- UI (dark, 8px grid, one accent per meaning)
# colour tokens, RGB (PIL). Slate dark palette; text colours keep >= 4.5:1 contrast on CARD.
C = {
    "bg": (15, 23, 42),          # #0F172A  window / panel background
    "card": (27, 35, 54),        # #1B2336  section surface
    "track": (39, 47, 66),       # #272F42  empty bar, keycap
    "line": (51, 65, 85),        # #334155  dividers, borders
    "fg": (248, 250, 252),       # #F8FAFC  primary text (15:1)
    "muted": (148, 163, 184),    # #94A3B8  secondary text (6.4:1)
    "ok": (34, 197, 94),         # #22C55E  recognised
    "warn": (245, 158, 11),      # #F59E0B  인식 불가 / start line
    "rec": (239, 68, 68),        # #EF4444  recording
}
bgr = lambda name: C[name][::-1]  # noqa: E731  OpenCV wants BGR

S = 8                     # spacing unit: every gap is a multiple of it
PAD = 3 * S               # panel padding (24)
CARD_PAD = 2 * S          # inside a card (16)
GAP = 2 * S               # between cards (16)
RADIUS = 10
FS = {"caption": 13, "body": 15, "title": 17, "result": 44}   # type scale (Malgun Gothic, Korean legible >= 13)
PANEL_W = 400
LEFT_W = 640              # 인식 screen, left column: camera picture, models, shortcuts
VIEW_BOX = LEFT_W - 2 * PAD, 45 * S   # the camera picture is drawn as large as fits in here, whatever the camera's own size
MODEL_COLS = 3            # KSL models per row
WEIGHT_W = 320            # DTW weights, to the right of the main panel
WEIGHT_STEP = 0.25
MIN_H = 848               # the panel needs this height. The lower, the larger the text: a screen is wide but not high
MIN_SCALE = 0.7           # smallest window the user can drag to: the 13 px text is still ~9 px there


class ScaledDraw:
    """The ImageDraw calls the panels use, in layout units (see Text)."""

    def __init__(self, draw, scale):
        self.draw, self.scale = draw, scale

    def px(self, box):
        return [round(v * self.scale) for v in box]

    def line(self, box, fill, width=1):
        self.draw.line(self.px(box), fill=fill, width=max(1, round(width * self.scale)))

    def ellipse(self, box, fill):
        self.draw.ellipse(self.px(box), fill=fill)

    def textlength(self, s, font):
        return self.draw.textlength(s, font=font)


class Text:
    """PIL canvas for the panel (cv2.putText has no Hangul). Coordinates are the top-left of each text box.
    Layout and measuring are always in the same units; `scale` only sets how many pixels one unit is drawn with.
    So text in a resized window is drawn for that size instead of being a shrunken picture. Small Hangul drawn
    directly loses strokes (the font snaps them to whole pixels), so each string is drawn FINE times larger and
    averaged down, then made a little stronger because averaging dims thin strokes."""
    FINE = 4
    STRONGER = [round(255 * (v / 255) ** 0.65) for v in range(256)]

    def __init__(self):
        from PIL import ImageFont
        self.ImageFont, self.fonts, self.masks, self.scale = ImageFont, {}, {}, 1.0

    def font(self, size, bold=False):
        key = (size, bold)
        if key not in self.fonts:
            path = f"C:/Windows/Fonts/{'malgunbd' if bold else 'malgun'}.ttf"
            self.fonts[key] = (self.ImageFont.truetype(path, size) if os.path.exists(path)
                               else self.ImageFont.load_default())
        return self.fonts[key]

    def canvas(self, w, h):
        from PIL import Image, ImageDraw
        self.img = Image.new("RGB", (round(w * self.scale), round(h * self.scale)), C["bg"])
        self.d = ScaledDraw(ImageDraw.Draw(self.img), self.scale)
        return self

    def text(self, x, y, s, size="body", col="fg", bold=False, anchor="la"):
        size = FS[size] if isinstance(size, str) else size
        x, y = self.d.px((x, y))
        if self.scale == 1:
            self.d.draw.text((x, y), s, font=self.font(size, bold), fill=C[col], anchor=anchor)
        elif s:
            mask, dx, dy = self.mask(s, round(size * self.scale * self.FINE), bold, anchor)
            self.img.paste(C[col], (x + dx, y + dy), mask)

    def mask(self, s, size, bold, anchor):
        """(smooth text mask, x offset, y offset) for text drawn at `size` / FINE px; cached, most strings repeat."""
        from PIL import Image, ImageDraw
        key = (s, size, bold, anchor)
        if key not in self.masks:
            if len(self.masks) > 500:                    # e.g. after dragging the window through many sizes
                self.masks.clear()
                self.fonts.clear()
            k, f = self.FINE, self.font(size, bold)
            x0, y0, x1, y1 = f.getbbox(s, anchor=anchor)
            dx, dy = int(x0 // k), int(y0 // k)
            big = Image.new("L", ((int(-(-x1 // k)) - dx + 1) * k, (int(-(-y1 // k)) - dy + 1) * k))
            ImageDraw.Draw(big).text((-dx * k, -dy * k), s, font=f, fill=255, anchor=anchor)
            self.masks[key] = big.reduce(k).point(self.STRONGER), dx, dy
        return self.masks[key]

    def height(self, size="body", bold=False):
        f = self.font(FS[size] if isinstance(size, str) else size, bold)
        a, d = f.getmetrics()
        return a + d

    def box(self, x0, y0, x1, y1, fill="card", outline=None, r=RADIUS):
        self.d.draw.rounded_rectangle(self.d.px((x0, y0, x1, y1)), r * self.scale, fill=C[fill] if fill else None,
                                      outline=C[outline] if outline else None)

    def bgr(self):
        return cv2.cvtColor(np.asarray(self.img), cv2.COLOR_RGB2BGR)


def dashed(img, y, col, dash=12, gap=8):
    for x in range(0, img.shape[1], dash + gap):
        cv2.line(img, (x, y), (min(x + dash, img.shape[1]), y), col, 2, cv2.LINE_AA)


def pill(img, x, y, label, col):
    """Small status pill (dot + label) on the camera image."""
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    w, h = tw + 3 * S + 10, 4 * S
    over = img.copy()
    cv2.rectangle(over, (x, y), (x + w, y + h), bgr("bg"), -1)
    cv2.addWeighted(over, 0.75, img, 0.25, 0, img)
    cv2.circle(img, (x + S + 5, y + h // 2), 5, col, -1, cv2.LINE_AA)
    cv2.putText(img, label, (x + 2 * S + 10, y + h // 2 + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                bgr("fg"), 1, cv2.LINE_AA)


def draw_camera_card(t, y, x0, x1, st, hits):
    """카메라 card: a chip per camera (click = switch; an unusable one = look again), "다시 찾기", and the 좌우 보정
    toggle. Clickable boxes go to `hits` as (x0, y0, x1, y1, action, value). Returns the y below the card.
    st: "cams" (cameras.find_cameras), "cam_src" (current), "unmirror" (current 좌우 보정)."""
    ix0, ix1 = x0 + CARD_PAD, x1 - CARD_PAD
    font = t.font(FS["caption"])
    cap_h = t.height("caption")
    chip_h = cap_h + S
    chips = [(c["index"] if c["ok"] else "rescan",
              c["name"] + ("" if c["live"] else " · 화면 없음" if c["ok"] else " · 사용 불가")) for c in st["cams"]]
    chips += [("rescan", "다시 찾기")]
    rows, row, rx = [], [], ix0
    for value, label in chips:
        cw = int(t.d.textlength(label, font=font)) + 2 * S
        if row and rx + cw > ix1:
            rows.append(row)
            row, rx = [], ix0
        row.append((value, label, rx, cw))
        rx += cw + S // 2
    rows.append(row)
    card_h = 2 * CARD_PAD + cap_h + S // 2 + (len(rows) + 1) * (chip_h + S // 2) - S // 2
    t.box(x0, y, x1, y + card_h)
    t.text(ix0, y + CARD_PAD, "카메라  (클릭 또는 c)", "caption", "muted")
    yy = y + CARD_PAD + cap_h + S // 2
    for row in rows:
        for value, label, cx, cw in row:
            sel = value == st["cam_src"]
            t.box(cx, yy, cx + cw, yy + chip_h, fill="track" if sel else None, outline=None if sel else "line",
                  r=chip_h // 2)
            t.text(cx + cw // 2, yy + chip_h // 2, label, "caption", "fg" if sel else "muted", bold=sel, anchor="mm")
            hits.append((cx, yy, cx + cw, yy + chip_h, "camera", value))
        yy += chip_h + S // 2
    on = st["unmirror"]
    label = f"좌우 보정 {'켜짐' if on else '꺼짐'}  (m)"
    cw = int(t.d.textlength(label, font=font)) + 2 * S
    t.box(ix0, yy, ix0 + cw, yy + chip_h, fill="warn" if on else None, outline=None if on else "line", r=chip_h // 2)
    t.text(ix0 + cw // 2, yy + chip_h // 2, label, "caption", "bg" if on else "muted", bold=on, anchor="mm")
    hits.append((ix0, yy, ix0 + cw, yy + chip_h, "unmirror", None))
    t.text(ix0 + cw + S, yy + chip_h // 2, "오른손을 들면 R이 떠야 정상", "caption", "muted", anchor="lm")
    return y + card_h


def draw_mode_tabs(t, y, x0, x1, st, hits):
    """수어 인식 / 예제 촬영 buttons at the top of both panels (click or Tab). Returns the y below them."""
    mode, failed = st.get("mode", "recognize"), st.get("mode_failed")
    w, h = (x1 - x0 - S) // 2, 4 * S
    for i, (key, label) in enumerate((("recognize", "수어 인식"), ("capture", "예제 촬영"))):
        x, sel = x0 + i * (w + S), key == mode
        t.box(x, y, x + w, y + h, fill="fg" if sel else None, outline=None if sel else "warn" if key == failed else "line")
        t.text(x + w // 2, y + h // 2, label if sel else f"{label} 사용 불가" if key == failed else f"{label}  (Tab)",
               "body", "bg" if sel else "warn" if key == failed else "muted", bold=sel, anchor="mm")
        hits.append((x, y, x + w, y + h, "mode", key))
    return y + h


def no_picture_warning(view, st, busy):
    """Banner on the camera image when the current camera gave no live picture when it was checked."""
    cur = next((c for c in st["cams"] if c["index"] == st["cam_src"]), None)
    if cur is not None and not cur["live"] and not busy:
        pill(view, 3 * S, 3 * S, "NO PICTURE - pick another camera (c) or rescan", bgr("warn"))


def model_number(name):
    """(number, short name) of a KSL model: "ksl" (DTW) is number 1, ksl_03_five_none is (3, "five_none")."""
    if name == "ksl":
        return 1, "DTW (학습 없음)"
    m = re.match(r"ksl_(\d+)_(.+)", name)
    return (int(m[1]), m[2]) if m else (None, name)


def find_ksl_models(root=ROOT):
    """Trained KSL models on disk, models/ksl_<number>_<name>/model.pt: {folder name: path} in number order, i.e. in
    the order they were trained (tools/ksl/cnn_baseline.py numbers them). Folders without a number come last."""
    found = {os.path.basename(os.path.dirname(p)): p for p in glob.glob(os.path.join(root, "models", "ksl_*", "model.pt"))}
    return {name: found[name] for name in sorted(found, key=lambda n: (model_number(n)[0] or float("inf"), n))}


def is_cnn(name):
    return name not in MODELS


def model_label(name):
    if not name.startswith("ksl"):
        return MODELS.get(name, name)
    number, short = model_number(name)
    return "KSL " + (f"{number} · " if number else "") + short


def shorten(t, label, font, width):
    """Label cut with … to fit `width` px."""
    if t.d.textlength(label, font=font) <= width:
        return label
    while label and t.d.textlength(label + "…", font=font) > width:
        label = label[:-1]
    return label + "…"


def model_card_height(t, st):
    cap_h, chip_h = t.height("caption"), t.height("body") + S
    rows = -(-(len(st["ksl_models"]) + 1) // MODEL_COLS)  # DTW included
    note_h = S // 2 + cap_h if st.get("model_note") or not st["ksl_models"] else 0
    return 2 * CARD_PAD + 2 * (cap_h + S // 2) + chip_h + S + rows * (chip_h + S // 2) - S // 2 + note_h


def draw_model_card(t, y, x0, x1, st, hits):
    """인식 모델 card: ASL / KSL (click or k), then one chip per KSL model, MODEL_COLS per row (click or v): DTW + every
    trained model found. A model that failed to load shows why, in amber text."""
    ix0, ix1 = x0 + CARD_PAD, x1 - CARD_PAD
    cap_h, chip_h = t.height("caption"), t.height("body") + S
    note = st.get("model_note")
    ksl = ["ksl", *st["ksl_models"]]
    title = "KSL 모델  (클릭 또는 v)"
    if len(ksl) == 1:
        note = note or "학습한 KSL 모델 없음 (models/ksl_번호_이름)"
    card_h = model_card_height(t, st)
    t.box(x0, y, x1, y + card_h)
    t.text(ix0, y + CARD_PAD, "인식 모델  (클릭 또는 k)", "caption", "muted")
    yy, cx = y + CARD_PAD + cap_h + S // 2, ix0
    cw = (ix1 - ix0 - S // 2) // 2
    for key, label in (("asl", "ASL · en_v3"), (st["ksl_model"], "KSL")):
        sel = key == st["model"]
        t.box(cx, yy, cx + cw, yy + chip_h, fill="track" if sel else None, outline=None if sel else "line",
              r=chip_h // 2)
        t.text(cx + cw // 2, yy + chip_h // 2, label, "body", "fg" if sel else "muted", bold=sel, anchor="mm")
        hits.append((cx, yy, cx + cw, yy + chip_h, "model", key))
        cx += cw + S // 2
    yy += chip_h + S
    t.text(ix0, yy, title, "caption", "muted")
    yy += cap_h + S // 2
    cw = (ix1 - ix0 - (MODEL_COLS - 1) * S // 2) // MODEL_COLS
    for i, key in enumerate(ksl):
        cx = ix0 + (i % MODEL_COLS) * (cw + S // 2)
        sel = key == st["ksl_model"]
        used = sel and st["model"] == key
        t.box(cx, yy, cx + cw, yy + chip_h, fill="track" if used else None, outline=None if used else "line",
              r=chip_h // 2)
        label = shorten(t, model_label(key)[4:], t.font(FS["body"], sel), cw - 2 * S)
        t.text(cx + cw // 2, yy + chip_h // 2, label, "body", "fg" if sel else "muted", bold=sel, anchor="mm")
        hits.append((cx, yy, cx + cw, yy + chip_h, "model", key))
        if i % MODEL_COLS == MODEL_COLS - 1 or i == len(ksl) - 1:
            yy += chip_h + S // 2
    if note:
        t.text(ix0, yy, note, "caption", "warn" if st.get("model_note") else "muted")
    return y + card_h


SHORTCUT_COLS, SHORTCUT_H = 3, 2 * GAP + 3 * 4 * S    # divider and three rows


def draw_shortcuts(t, h, x0, x1, st):
    """Keycap + description, SHORTCUT_COLS columns, pinned to the bottom of a canvas h high."""
    keys = [(f"1–{len(TRUTH_WORDS)}", "정답 (0 수어 아님)"), ("Space", "수동 녹화"), ("- / =", "기준값"),
            ("F", "거울 보기" + (" 켬" if st["mirror"] else " 끔")), ("M", "좌우 보정" + (" 켬" if st["unmirror"] else " 끔")),
            ("K", "ASL / KSL"), ("V", "KSL 모델"), ("Q", "종료")]             # c is written on the camera card
    y = h - PAD - SHORTCUT_H + GAP
    t.d.line((x0, y, x1, y), fill=C["line"], width=1)
    y += GAP
    col_w = (x1 - x0) // SHORTCUT_COLS
    for k, (key, desc) in enumerate(keys):
        cx, cy = x0 + (k % SHORTCUT_COLS) * col_w, y + (k // SHORTCUT_COLS) * 4 * S
        kw = int(t.font(FS["caption"], True).getlength(key)) + 2 * S
        t.box(cx, cy, cx + kw, cy + 3 * S, "track", "line", r=6)
        t.text(cx + kw // 2, cy + 3 * S // 2, key, "caption", "fg", True, anchor="mm")
        t.text(cx + kw + S, cy + 3 * S // 2, desc, "caption", "muted", anchor="lm")


def draw_weights_panel(h, text, st, rec):
    """KSL 단어별 가중치: word chips, - value + per feature, 기본값 button, and a table of every word.
    Clickable boxes go to st["hits"] with x relative to the main panel (this panel starts at PANEL_W)."""
    from recognize_dtw import DEFAULT_WEIGHTS, FEATURE_NAMES, FEATURES
    t = text.canvas(WEIGHT_W, h)
    t.d.line((0, 0, 0, h), fill=C["line"], width=1)
    hits = st["hits"]
    x0, x1 = PAD, WEIGHT_W - PAD
    ix0, ix1 = x0 + CARD_PAD, x1 - CARD_PAD
    cap_h = t.height("caption")
    chip_h = cap_h + S
    word = st["weight_word"]
    y = PAD
    t.text(x0, y, "KSL 단어별 가중치", "title", "fg", True)
    y += t.height("title", True) + S // 2
    t.text(x0, y, "클릭해서 바꾸면 바로 저장돼요", "caption", "muted")
    y += cap_h + GAP

    # selected word: chips, then one row per feature
    font = t.font(FS["caption"], True)
    feat_h = 6 * S
    rows_h = len(FEATURES) * feat_h
    card_h = 2 * CARD_PAD + chip_h + GAP + rows_h + S + chip_h + S // 2 + cap_h
    t.box(x0, y, x1, y + card_h)
    yy, cx = y + CARD_PAD, ix0
    gap = S // 2
    cw = (ix1 - ix0 - gap * (len(WORDS) - 1)) // len(WORDS)
    for w in WORDS:
        sel = w == word
        t.box(cx, yy, cx + cw, yy + chip_h, fill="track" if sel else None, outline=None if sel else "line",
              r=chip_h // 2)
        t.text(cx + cw // 2, yy + chip_h // 2, w.upper(), "caption", "fg" if sel else "muted", sel, anchor="mm")
        hits.append((PANEL_W + cx, yy, PANEL_W + cx + cw, yy + chip_h, "wword", w))
        cx += cw + gap
    yy += chip_h + GAP
    bw = 4 * S
    for f in FEATURES:
        v = rec.weights[word][f]
        mid = yy + feat_h // 2
        t.text(ix0, mid + 1, FEATURE_NAMES[f], "body", "fg", anchor="ls")
        t.text(ix0, mid + 4, f"기본 {DEFAULT_WEIGHTS[f]:g}", "caption", "muted", anchor="la")
        plus_x0 = ix1 - bw
        minus_x0 = plus_x0 - S - 7 * S - S - bw
        for bx, label, step in ((minus_x0, "-", -WEIGHT_STEP), (plus_x0, "+", WEIGHT_STEP)):
            t.box(bx, mid - bw // 2, bx + bw, mid + bw // 2, "track", "line", r=8)
            t.text(bx + bw // 2, mid, label, "title", "fg", True, anchor="mm")
            hits.append((PANEL_W + bx, mid - bw // 2, PANEL_W + bx + bw, mid + bw // 2, "wstep", (f, step)))
        changed = abs(v - DEFAULT_WEIGHTS[f]) > 1e-9
        t.text(minus_x0 + bw + S + 7 * S // 2, mid, f"{v:.2f}", "title", "warn" if changed else "fg", True,
               anchor="mm")
        yy += feat_h
    yy += S
    label = f"{word.upper()} 기본값으로"
    rw = int(font.getlength(label)) + 2 * S
    t.box(ix0, yy, ix0 + rw, yy + chip_h, None, "line", r=chip_h // 2)
    t.text(ix0 + rw // 2, yy + chip_h // 2, label, "caption", "muted", anchor="mm")
    hits.append((PANEL_W + ix0, yy, PANEL_W + ix0 + rw, yy + chip_h, "wreset", word))
    t.text(ix1, yy + chip_h // 2, f"기준 거리 {rec.spread.get(word, 0):.2f}", "caption", "muted", anchor="rm")
    yy += chip_h + S // 2
    t.text(ix0, yy, "기준 거리: 정답끼리의 거리 (비율의 분모)", "caption", "muted")
    y += card_h + GAP

    # every word at a glance; changed values in amber
    row_h = 3 * S
    card_h = 2 * CARD_PAD + cap_h + S + (len(WORDS) + 1) * row_h - S
    t.box(x0, y, x1, y + card_h)
    yy = y + CARD_PAD
    t.text(ix0, yy, "전체 단어", "caption", "muted")
    yy += cap_h + S
    col_x = [ix0 + 64 + k * (ix1 - ix0 - 64) // len(FEATURES) for k in range(len(FEATURES))]
    short = {"pos": "손목", "tip": "검지", "shape": "모양", "dir": "방향", "thumb": "엄지"}
    for f, cx in zip(FEATURES, col_x):
        t.text(cx + (ix1 - ix0 - 64) // len(FEATURES) - 4, yy + S, short[f], "caption", "muted", anchor="rm")
    yy += row_h
    for w in WORDS:
        sel = w == word
        t.text(ix0, yy + S, w.upper(), "caption", "fg" if sel else "muted", sel, anchor="lm")
        hits.append((PANEL_W + ix0, yy, PANEL_W + ix1, yy + 2 * S, "wword", w))
        for f, cx in zip(FEATURES, col_x):
            v = rec.weights[w][f]
            col = "warn" if abs(v - DEFAULT_WEIGHTS[f]) > 1e-9 else ("fg" if sel else "muted")
            t.text(cx + (ix1 - ix0 - 64) // len(FEATURES) - 4, yy + S, f"{v:.2f}", "caption", col, sel, anchor="rm")
        yy += row_h
    y += card_h + GAP

    # how to read it
    for line in ("· 클수록 그 특징의 차이를 크게 봐요",
                 "· 0이면 그 특징은 무시해요",
                 "· 한 단어의 값을 모두 올리면 그 단어는",
                 "   1등이 되기 어려워져요 (내리면 반대)",
                 "· 바꾸면 마지막 결과를 다시 계산해요"):
        t.text(x0, y, line, "caption", "muted")
        y += cap_h + S // 2
    return t.bgr()


def ksl_result(r):
    """recognize_dtw result -> the dict the panel / log use (same keys as infer.Recognizer + model, values, margin).
    confidence = 거리 비율 (smaller is closer); probs = 가까운 정도 for the bars (1 = the nearest word)."""
    if r["label"] is None:
        return {"id": None, "label": None, "asl": None, "confidence": 0.0, "recognized": False, "probs": {},
                "model": "ksl", "margin": 0.0, "reason": r.get("reason", "")}
    d = r["distances"]
    return exclude_you({
        "id": r["id"], "label": r["label"], "asl": r["label"].upper(), "confidence": r["ratio"],
        "recognized": r["recognized"], "margin": r["margin"], "model": "ksl", "nearest": r["nearest"],
        "probs": {w: (d[r["label"]] / d[w] if d[w] > 0 else 1.0) for w in WORDS if w in d},
        "values": {w: d[w] for w in WORDS if w in d},
        "reason": r.get("reason"), "background_distance": r.get("background_distance")})


def exclude_you(r):
    probs = {word: score for word, score in r["probs"].items() if word != "you"}
    if r["label"] == "you":
        return r | dict(id=None, label=None, asl=None, recognized=False, confidence=0.0,
                        probs=probs, reason="excluded_word")
    return r | {"probs": probs}


def cnn_result(r, name, threshold):
    """cnn_baseline.Recognizer result -> the dict the panel / log use. confidence = the model's top score."""
    if r["label"] == "you":
        return exclude_you(r) | {"model": name}
    if r["label"] is None:
        return {"id": None, "label": None, "asl": None, "confidence": 0.0, "recognized": False, "probs": {},
                "model": name, "reason": r.get("reason", "")}
    order = [w for w in TRUTH_WORDS if w in r["probs"]] + [w for w in r["probs"] if w not in TRUTH_WORDS and w != "you"]
    conf = r["probs"][r["label"]]
    return {"id": None, "label": r["label"], "asl": NOT_SIGN if r["label"] == NONE else r["label"].upper(),
            "confidence": conf, "recognized": r["label"] != NONE and conf >= threshold, "probs": {w: r["probs"][w] for w in order}, "model": name}


def check_rule(r, kp):
    """A KSL answer whose word has a condition of its own (이름: in the chest box, 무엇: the finger waved, 아니: index
    fingers open and thumbs outward) is not recognized when the condition was not met. r["rule"] =
    sign_feedback.answer_rule(): {"passed", "note", ...}; no key for the other words or when it cannot be measured."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from tools.ksl.sign_feedback import answer_rule
    rule = answer_rule(kp, r["label"])
    return r if rule is None else r | {"rule": rule, "recognized": r["recognized"] and rule["passed"]}


def broke_rule(r):
    """True when the answer did not meet its word's condition."""
    return not r.get("rule", {"passed": True})["passed"]


def draw_person(img, kp, mirror, scale, extra):
    """Camera image at `scale` with the skeleton, whatever extra(view) draws (mirrored with the picture) and the L / R
    labels. All of it is drawn after resizing, so lines and labels stay sharp."""
    from make_en_overlay import COL_LEFT, COL_POSE, COL_RIGHT, HAND_PAIRS, POSE_PAIRS, draw_part
    size = (round(img.shape[1] * scale), round(img.shape[0] * scale))
    view = (img.copy() if size == img.shape[1::-1]
            else cv2.resize(img, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR))
    draw_part(view, kp["pose"], POSE_PAIRS, COL_POSE, scale, 0, 0, thick=2, dots=False)
    draw_part(view, kp["left_hand"], HAND_PAIRS, COL_LEFT, scale, 0, 0, thick=2)
    draw_part(view, kp["right_hand"], HAND_PAIRS, COL_RIGHT, scale, 0, 0, thick=2)
    extra(view)
    if mirror:
        view = cv2.flip(view, 1)
    w = view.shape[1]
    for part, name, col in (("left_hand", "L", COL_LEFT), ("right_hand", "R", COL_RIGHT)):
        if kp[part]:                                   # badge under the wrist: white letter on the hand colour
            x, y = (v * scale for v in kp[part][0][:2])
            cx, cy = int(w - x if mirror else x), int(y) + 3 * S
            cv2.circle(view, (cx, cy), 14, col, -1, cv2.LINE_AA)
            cv2.putText(view, name, (cx - 7, cy + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return view


def draw_view(img, kp, seg, mirror, recording, manual, scale=1.0, box=None, box_col="fg"):
    """The 인식 camera picture: skeleton + the dashed start line + box (px), where 이름 has to be signed."""
    def line(view):
        ly = seg.line_y()
        if ly is not None and 0 < ly * scale < view.shape[0]:
            dashed(view, int(ly * scale), bgr("warn"))
        if box is not None:
            x0, y0, x1, y1 = (int(v * scale) for v in box)
            cv2.rectangle(view, (x0, y0), (x1, y1), bgr(box_col), 2, cv2.LINE_AA)

    view = draw_person(img, kp, mirror, scale, line)
    if recording:
        cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), bgr("rec"), 4)
        pill(view, 2 * S, 2 * S, "MANUAL REC" if manual else "REC - pause briefly to finish", bgr("rec"))
    return view


def show_weights(st):
    return st["model"] == "ksl" or (is_cnn(st["model"]) and st.get("dtw_check", False))


def view_size(img, box=VIEW_BOX):
    """(width, height, zoom) of the camera picture fitted into box, in layout units; zoom = units per camera pixel."""
    h, w = img.shape[:2]
    zoom = min(box[0] / w, box[1] / h)
    return w * zoom, h * zoom, zoom


def left_column(t, camera, hits, st):
    """The finished left column: the camera picture goes to its top, centred. hits: its buttons, in the column's own
    units. Click coordinates are relative to the main panel, to the right of this column."""
    out = t.bgr()
    width = out.shape[1] / t.scale
    st["hits"] = [(x0 - width, y0, x1 - width, y1, action, value) for x0, y0, x1, y1, action, value in hits]
    x, y = (out.shape[1] - camera.shape[1]) // 2, round(PAD * t.scale)
    out[y:y + camera.shape[0], x:x + camera.shape[1]] = camera
    return out


def picture_size(img, st, text):
    """(width, height) of the whole window picture in layout units: left column, panel and (DTW) the weights panel."""
    width = LEFT_W + PANEL_W + (WEIGHT_W if show_weights(st) else 0)
    return width, max(round(PAD + view_size(img)[1] + GAP + model_card_height(text, st) + SHORTCUT_H + PAD), MIN_H)


def compose(size, layout, text, st, draw_view_at, panels):
    """The whole window at exactly `size` (w, h) px, so the window never stretches it. If the window has another shape
    (maximized), the picture is centred. layout: its (w, h) in layout units. draw_view_at(scale) -> the part with the
    camera, as wide as the panels leave; panels: (width, draw(height)) from left to right. Sets st["scale"] / st["origin"] /
    st["view_w"] for to_layout()."""
    lw, lh = layout
    s = text.scale = min(size[0] / lw, size[1] / lh)
    x = st["view_w"] = lw - sum(width for width, _ in panels)
    parts = [(0, draw_view_at(s))]
    for width, draw in panels:
        parts.append((x, draw(lh)))
        x += width
    out = np.empty((size[1], size[0], 3), np.uint8)
    cv2.rectangle(out, (0, 0), size, bgr("bg"), -1)      # np.full with a colour takes 5 ms
    ox, oy = int((size[0] - lw * s) / 2), int((size[1] - lh * s) / 2)
    st["scale"], st["origin"] = s, (ox, oy)
    for x, part in parts:
        x = ox + round(x * s)
        part = part[:size[1] - oy, :size[0] - x]           # rounding can make a part 1 px too large
        out[oy:oy + part.shape[0], x:x + part.shape[1]] = part
    return out


def draw_picture(size, img, kp, seg, text, st, rec=None):
    """The 인식 screen at `size` px (compose)."""
    layout = picture_size(img, st, text)

    def view(scale):
        busy = st["recording"] or st["manual"]
        rule = (st["last"] or {}).get("rule", {})
        _, h, zoom = view_size(img)
        camera = draw_view(img, kp, seg, st["mirror"], busy, st["manual"], scale * zoom, st.get("box"),
                           "fg" if "box" not in rule else "ok" if rule["passed"] else "warn")
        no_picture_warning(camera, st, busy)
        t = text.canvas(LEFT_W, layout[1])
        hits = []
        draw_model_card(t, PAD + round(h) + GAP, PAD, LEFT_W - PAD, st, hits)
        draw_shortcuts(t, layout[1], PAD, LEFT_W - PAD, st)
        return left_column(t, camera, hits, st)

    panels = [(PANEL_W, lambda h: draw_panel(h, text, st))]
    if show_weights(st):
        panels.append((WEIGHT_W, lambda h: draw_weights_panel(h, text, st, rec)))
    return compose(size, layout, text, st, view, panels)


def to_layout(st, x, y):
    """Window px -> layout units (what st["hits"] uses, x from the left edge of the main panel)."""
    return (x - st["origin"][0]) / st["scale"] - st["view_w"], (y - st["origin"][1]) / st["scale"]


def final_status(result, truth):
    if not result["recognized"] or (truth and truth != result["label"]):
        return "실패", "warn"
    passed = result.get("form_pass") if truth else result.get("form", {}).get("passed", result.get("form_pass"))
    if passed in (None, ""):
        return "판정 보류", "muted"
    return ("성공", "ok") if passed else ("실패", "warn")


def draw_panel(h, text, st):
    t = text.canvas(PANEL_W, h)
    x0, x1 = PAD, PANEL_W - PAD                         # card edges
    ix0, ix1 = x0 + CARD_PAD, x1 - CARD_PAD             # content edges inside cards
    hits = st["hits"]
    y = draw_mode_tabs(t, PAD, x0, x1, st, hits) + GAP

    # status: dot + state, fps (picture, keypoints) right-aligned, hint below
    busy = st["recording"] or st["manual"]
    state = "수동 녹화 중" if st["manual"] else "인식 중" if st["recording"] else "대기 중"
    hint = ("Space를 다시 누르면 끝" if st["manual"]
            else "동작이 끝나면 잠깐 멈추세요 (손을 내려도 돼요)" if st["recording"]
            else "손을 점선 아래로 내렸다가 다음 동작" if st.get("waiting")
            else "손을 점선 위로 올리면 시작")
    lh = t.height("title", True)
    t.d.ellipse((x0, y + lh // 2 - 5, x0 + 10, y + lh // 2 + 5), fill=C["rec" if busy else "muted"])
    t.text(x0 + 2 * S, y, state, "title", "fg", True)
    t.text(x1, y + 2, f"화면 {st['fps']:.0f} · 인식 {st['kp_fps']:.0f} fps", "caption", "muted", anchor="ra")
    y += lh + S // 2
    t.text(x0 + 2 * S, y, hint, "caption", "warn" if st.get("waiting") and not busy else "muted")
    y += t.height("caption") + S
    # 멈춤 gauge: fills while the raised hands stay still; full (STILL_SEC) = the sign ends here
    auto = st["recording"] and not st["manual"]
    still = min(1.0, st.get("still", 0.0) / STILL_SEC) if auto else 0.0
    mid = y + S
    t.text(x0 + 2 * S, mid, "멈춤", "caption", "fg" if auto else "muted", anchor="lm")
    gx0, gx1 = x0 + 2 * S + 40, x1 - 72
    t.box(gx0, mid - 3, gx1, mid + 3, "track", r=3)
    if still > 0.02:
        t.box(gx0, mid - 3, gx0 + max(6, int(still * (gx1 - gx0))), mid + 3, "ok" if still >= 1 else "warn", r=3)
    t.text(x1, mid, f"{st.get('elapsed', 0.0):.1f} / {MAX_SEC:.0f}초" if auto else f"최대 {MAX_SEC:.0f}초",
           "caption", "muted", anchor="rm")
    y += 2 * S + GAP

    y = draw_camera_card(t, y, x0, x1, st, hits) + GAP

    # result card
    r = st["last"]
    top = y
    y += CARD_PAD
    rows = r["probs"] if r and r["label"] else {}
    ksl = st["model"] == "ksl"
    form = r.get("form_target") if r and (st["truth"] or "form" not in r) else None
    card_h = (CARD_PAD * 2 + t.height("caption") + S + t.height("result", True) + S + t.height("body")
              + (S // 2 + t.height("caption") if not form and "form" in (r or {}) else 0)
              + (GAP + len(rows) * 3 * S - S if rows else 0) + (2 * S + t.height("caption") if st["truth"] else 0))
    if form:
        card_h += S + t.height("caption") * 2
    t.box(x0, top, x1, top + card_h)
    t.text(ix0, y, "결과", "caption", "muted")
    if is_cnn(st["model"]):
        on = show_weights(st)
        label = "DTW ON [D]" if on else "DTW OFF [D]"
        left = ix0 + t.d.textlength("결과", t.font(FS["caption"])) + S
        right = left + t.d.textlength(label, t.font(FS["caption"])) + 2 * S
        bottom = y + t.height("caption")
        t.box(left, y - 3, right, bottom + 3, fill="track", outline="ok" if on else "line", r=5)
        t.text(left + S, y, label, "caption", "ok" if on else "fg")
        hits.append((left, y - 3, right, bottom + 3, "dtw", None))
    t.text(ix1, y, f"기준 거리 비율 ≤ {st['threshold']:.2f}" if ksl else f"기준 {st['threshold']:.2f}",
           "caption", "muted", anchor="ra")
    y += t.height("caption") + S
    if r is None:
        big, col, sub = "—", "muted", "아직 인식한 동작이 없어요"
    elif r["label"] is None:
        big, col = "인식 불가", "warn"
        sub = "인식 대상에서 제외된 동작이에요" if r.get("reason") == "excluded_word" else "손이나 어깨가 보이지 않았어요"
    else:
        score = (f"거리 비율 {r['confidence']:.2f} · 2등과 차이 {r['margin']:.0%}" if r.get("model") == "ksl"
                 else f"신뢰도 {r['confidence']:.2f}")
        if r["recognized"]:
            big, col, sub = r["asl"], "ok", f"{score} · {r['rule']['note']}" if r.get("rule", {}).get("warn") else score
        elif r["label"] == NONE:
            big, col, sub = NOT_SIGN, "muted", f"{score} · 배운 단어가 아닌 동작"
        elif broke_rule(r):
            big, col, sub = "인식 불가", "warn", f"{score} · {r['asl']}, {r['rule']['note']}"
        else:
            big, col, sub = "인식 불가", "warn", f"{score} · 가장 가까운 {r['asl']}"
            if r.get("cnn_pass"):
                sub = f"{r['asl']} · DTW 거절 ({r['dtw_label'] or ('제외된 동작' if r.get('dtw_excluded') else '후보 없음')})"
    t.text(ix0, y, big, "result", col, True)
    if r and st["model"] != "asl":
        status, color = final_status(r, st["truth"])
        left = ix0 + t.d.textlength(big, t.font(FS["result"], True)) + S
        t.text(left, y + t.height("result", True) // 2, status, "body", color, True, anchor="lm")
    y += t.height("result", True) + S
    size = "body" if t.d.textlength(sub, t.font(FS["body"])) <= ix1 - ix0 else "caption"
    t.text(ix0, y, shorten(t, sub, t.font(FS[size]), ix1 - ix0), size, "fg")
    y += t.height("body")
    if form:
        y += S
        status = {"": "검사 불가", 0: "실패", 1: "통과"}[r["form_pass"]]
        target = "목표" if st["truth"] else "후보"
        t.text(ix0, y, f"{target} {form.upper()} · 자세 {status}", "caption", "ok" if r["form_pass"] else "warn")
        y += t.height("caption")
        hint = r["form_hint"] or "숫자 키로 목표 단어 지정"
        t.text(ix0, y, shorten(t, hint, t.font(FS["caption"]), ix1 - ix0), "caption", "fg")
        y += t.height("caption")
    elif "form" in (r or {}):                             # what the app would say about the form of the word in the answer
        good, line = r["form"]["line"]
        y += S // 2
        t.text(ix0, y, "앱 자세 검사", "caption", "muted")
        lx = ix0 + int(t.d.textlength("앱 자세 검사", font=t.font(FS["caption"]))) + S
        t.text(lx, y, shorten(t, line, t.font(FS["caption"]), ix1 - lx), "caption", "ok" if good else "warn")
        y += t.height("caption")
    if rows:                                            # grid: [key + word 88px] [bar] [value 40px right-aligned]
        y += GAP
        bx0, bx1 = ix0 + 88, ix1 - 48
        for w, v in rows.items():
            mid = y + S
            best = w == r["label"]
            if w in TRUTH_WORDS:                        # the key that records this word as the answer
                t.text(ix0, mid, f"{TRUTH_WORDS.index(w) + 1}", "caption", "muted", anchor="lm")
            t.text(ix0 + 2 * S, mid, NOT_SIGN if w == NONE else w.upper(), "caption", "fg" if best else "muted", best,
                   anchor="lm")
            t.box(bx0, mid - 3, bx1, mid + 3, "track", r=3)
            if v > 0.005:
                t.box(bx0, mid - 3, bx0 + max(6, int(v * (bx1 - bx0))), mid + 3, col if best else "muted", r=3)
            shown = r["values"][w] if "values" in r else v           # KSL: DTW 거리, 막대는 가까운 정도
            t.text(ix1, mid, f"{shown:.2f}", "caption", "fg" if best else "muted", anchor="rm")
            y += 3 * S
        y -= S
    if st["truth"]:
        y += 2 * S
        t.text(ix0, y, f"정답 기록됨 · {st['truth'].upper() if st['truth'] != 'not_sign' else '수어 아님'}",
               "caption", "ok")
        y += t.height("caption")
    y = top + card_h + GAP

    # history card: as many recent rows as fit
    row_h = 3 * S
    top = y
    fit = (h - PAD - top - CARD_PAD * 2 - t.height("caption")) // row_h
    hist = st["history"][::-1][:max(1, min(5, fit))]
    if fit >= 1:                                         # no room (many models, a note, a recorded answer): left out
        card_h = CARD_PAD * 2 + t.height("caption") + S + max(1, len(hist)) * row_h - S
        t.box(x0, top, x1, top + card_h)
        y += CARD_PAD
        t.text(ix0, y, "최근 결과", "caption", "muted")
        y += t.height("caption") + S
        if not hist:
            t.text(ix0, y + S, "없음", "caption", "muted", anchor="lm")
        for k, e in enumerate(hist):
            mid = y + S
            t.text(ix0, mid, e["time"], "caption", "muted", anchor="lm")
            t.text(ix0 + 80, mid, e["label"], "caption", e["col"] if k == 0 else "fg", k == 0, anchor="lm")
            t.text(ix1, mid, f"{e['conf']:.2f}", "caption", "muted", anchor="rm")
            y += row_h
    return t.bgr()


class Log:
    FIELDS = ["n", "time", "model", "label", "asl", "confidence", "margin", "recognized", "threshold", "frames",
              "seconds", "fps", "mode", "truth", *TRUTH_WORDS, "none", "keypoints",
              "cnn_pass", "dtw_label", "dtw_ratio", "dtw_margin", "dtw_pass", "combined_pass",
              "form_target", "form_pass", "form_hint"]

    def __init__(self):
        self.dir = os.path.join(ROOT, "output", "live", time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.dir, exist_ok=True)
        self.rows = []

    def add(self, r, seg, kp, mode, threshold):
        n = len(self.rows) + 1
        name = f"seg_{n:03d}.json"
        json.dump(kp, open(os.path.join(self.dir, name), "w", encoding="utf-8"))
        self.rows.append({"n": n, "time": time.strftime("%H:%M:%S"), "model": r.get("model", "asl"),
                          "label": r["label"] or "", "asl": r["asl"] or "", "confidence": r["confidence"],
                          "margin": r.get("margin", ""), "recognized": int(r["recognized"]), "threshold": threshold,
                          "frames": len(seg["frames"]), "seconds": round(seg["seconds"], 2),
                          "fps": round(seg["fps"], 1), "mode": mode, "truth": ""}
                         | {w: r.get("values", r["probs"]).get(w, "") for w in (*TRUTH_WORDS, NONE)} | {"keypoints": name})
        self.rows[-1].update({k: r[k] for k in self.FIELDS if k in r and k not in self.rows[-1]})
        self.save()

    def update_last(self, result, truth):
        row = self.rows[-1]
        row.update(truth=truth or "", recognized=int(result["recognized"]), label=result["label"] or "",
                   asl=result["asl"] or "", confidence=result["confidence"], margin=result.get("margin", ""))
        row.update({k: result.get(k, "") for k in self.FIELDS if k.startswith("form_")})
        row.update({k: result[k] for k in self.FIELDS if k.startswith(("dtw_", "cnn_pass", "combined_pass")) and k in result})
        row.update({w: result.get("values", result["probs"]).get(w, "") for w in (*TRUTH_WORDS, NONE)})
        self.save()

    def save(self):
        with open(os.path.join(self.dir, "log.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            w.writeheader()
            w.writerows(self.rows)


def loso_note(path):
    """", LOSO 94.4%" from the metrics.json next to a model, or "". A model trained with --none: with its rejections."""
    try:
        with open(os.path.join(os.path.dirname(path), "metrics.json"), encoding="utf-8") as f:
            m = json.load(f)
        if m.get("none"):
            return (f", LOSO 인식률 {m['accuracy_with_threshold']:.1%}, 수어 아닌 동작 거절 {m['none']['rejected']:.1%}"
                    " (기준 영상)")
        return f", LOSO 정확도 {m['accuracy_evaluated_only']:.1%} (기준 영상, 거절 없음)"
    except (OSError, ValueError, KeyError, TypeError):
        return ""


class Models:
    """Every recogniser behind one call, each loaded on first use. Names: "asl", "ksl" (DTW; needs data/morpheme +
    output/keypoints/kr_*), or the folder name of a trained KSL model (self.paths, find_ksl_models)."""

    def __init__(self):
        self.loaded, self.threshold = {}, {}
        self.dtw_check = False
        self.paths = find_ksl_models()
        self.answers, self.answer_thread = None, None    # what the app's form check compares with (load_answers)

    def load_answers(self):
        """Read the reference signs of the app's form check (2-3 s) in the background; the first check waits for them."""
        if self.answer_thread is not None:
            return
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)

        def read():
            from tools.ksl import recognize_dtw as rd
            try:
                self.answers = SimpleNamespace(templates=rd.load_templates(TRUTH_WORDS), weights=rd.load_weights())
            except (SystemExit, OSError, ValueError, KeyError) as exc:
                print(f"앱 자세 검사는 보여 주지 않습니다 (정답 자료를 읽을 수 없음): {exc}")

        self.answer_thread = threading.Thread(target=read, daemon=True)
        self.answer_thread.start()

    def check_form(self, r, kp):
        """r + "form": the app's form check (sign_feedback.check) of the word in the answer, and its "line". It never changes
        the answer. No key for "not a sign", without shoulders or without the reference signs."""
        if r["label"] in (None, NONE):
            return r
        self.load_answers()
        self.answer_thread.join()
        if self.answers is None or not any(t["word"] == r["label"] for t in self.answers.templates):
            return r
        from tools.ksl.sign_feedback import check, form_line
        if "ksl" in self.loaded:                         # changed in the weights panel: the app reads the same file
            self.answers.weights = self.loaded["ksl"].weights
        form = check(self.answers, kp, r["label"])
        return r if form is None else r | {"form": form | {"line": form_line(form)}}

    def rescan(self):
        self.paths = find_ksl_models()
        return list(self.paths)

    def load(self, name):
        if name != "asl":
            self.load_answers()
        if name not in self.loaded:
            if name == "asl":
                from infer import Recognizer
                rec = Recognizer()
                self.threshold[name] = rec.threshold
            elif is_cnn(name):
                if name not in self.paths:
                    raise RuntimeError(f"모델을 찾을 수 없습니다: {name} (있는 모델: {', '.join(self.paths) or '없음'})")
                if ROOT not in sys.path:
                    sys.path.insert(0, ROOT)
                try:
                    from tools.ksl.cnn_baseline import Recognizer
                    rec = Recognizer(self.paths[name])
                except Exception as exc:                 # another feature version / network, a broken file, ...
                    why = (str(exc).splitlines() or [""])[0][:100]
                    raise RuntimeError(f"{self.paths[name]}\n  파일이 깨졌거나 지금 코드와 맞지 않는 모델입니다 "
                                       f"({type(exc).__name__}: {why})") from exc
                self.threshold[name] = CNN_THRESHOLD
                print(f"KSL 모델 {name}: 단어 {', '.join(rec.labels)}{loso_note(self.paths[name])}")
            else:
                sys.path.insert(0, os.path.join(ROOT, "tools", "ksl"))
                from recognize_dtw import DTWRecognizer
                try:
                    rec = DTWRecognizer(words=(*WORDS, "you"))   # compared, never the answer: ksl_result
                except (SystemExit, OSError, ValueError, KeyError) as exc:
                    raise RuntimeError(str(exc)) from exc
                self.threshold[name] = rec.max_ratio
            self.loaded[name] = rec
        return self.loaded[name]

    def set_threshold(self, name, value):
        self.threshold[name] = value
        rec = self.loaded[name]
        if name == "ksl":
            rec.max_ratio = value
        else:
            rec.threshold = value                        # CNN: read from self.threshold in predict

    def predict(self, name, kp):
        rec = self.load(name)
        if name == "asl":
            return exclude_you(rec.predict_keypoints(kp, trimmed=True)) | {"model": "asl"}
        if is_cnn(name):
            from tools.ksl import recognize_dtw as rd
            mirrored = False
            try:                                         # it learnt one-handed signs with the right hand only: mirror, as the app and DTW do
                mirrored = rd.left_only(rd.sequence(kp))
                r = rec.predict_keypoints(rd.mirror_record(kp) if mirrored else kp, trimmed=True)
            except ValueError as exc:                    # no shoulders in the clip
                r = {"label": None, "reason": str(exc)}
            result = cnn_result(r, name, self.threshold[name]) | {"mirrored": mirrored}
            if self.dtw_check:
                dtw = self.predict("ksl", kp)
                accepted = result["recognized"] and dtw["recognized"] and result["label"] == dtw["label"]
                result.update(cnn_pass=int(result["recognized"]), dtw_label=dtw["label"],
                              dtw_ratio=dtw["confidence"] if dtw["label"] else None,
                              dtw_margin=dtw["margin"] if dtw["label"] else None,
                              dtw_pass=int(dtw["recognized"]), dtw_excluded=dtw.get("reason") == "excluded_word",
                              combined_pass=int(accepted), recognized=accepted)
            r = result
        else:
            r = ksl_result(rec.predict_keypoints(kp, trimmed=True))
        r = self.check_form(check_rule(r, kp), kp)
        if "combined_pass" in r:
            r["combined_pass"] = int(r["recognized"])
        return r


# ---------------------------------------------------------------- 예제 촬영: takes, guides, panel
TAKES = "data/example"
TAKE_LOG = f"{TAKES}/capture_log.csv"
SIGNERS = f"{TAKES}/signers.json"   # {"REAL19": "name"}: local only (data/ is not in git)
CLASS_FILE = f"{TAKES}/classes.json"   # the class list, {folder: built-in class it comes from or ""}
TRAIN_LOGS = "output/train"         # what the trainings started here printed
DELETED = "data/example_deleted"    # deleted classes are moved here with their files
REVIEW_LISTS = [f"{TAKES}/{f}.csv" for f in ("frame_marks", "bad_files", "range_redo")]   # frame_review.py --own
FIRST_OWN_SIGNER = 19             # NIA signers are REAL01-18
VIDEO, PHOTO = ".mp4", ".jpg"
PHOTO_GAP = 0.08                  # s per photo on average at most, to slow down T held down (~30 repeats a second); nobody
PHOTO_SLACK = 0.3                 # presses faster. Slack: presses that waited for a slow redraw arrive all at once
KEEP_CLASS = "normal"             # evaluate_recognizer.py / evaluate_examples.py look for this folder by name
CLASS_INFO = {                    # built-in classes. folder: (short label for the list, what to perform)
    "normal": ("정답", "정답 동작"),
    "shape": ("손모양 변경", "정답과 손모양이 다름"),
    "reshape": ("손 방향 변경", "정답의 손목 앵글과 다름"),
    "height_low": ("손위치 낮춤", "원래 있어야 할 높이보다 낮음"),
    "height_high": ("손위치 높임", "원래 있어야 할 높이보다 높음"),
    "direction": ("이동 방향 반전", "정답과 반대 방향으로 손이 이동함"),
    "amplitude_big": ("이동 범위 확대", "동작을 과장되게 함"),
    "amplitude_small": ("이동 범위 축소", "동작을 소심하게 함"),
}
CAPTURE_PANEL_W = 420
CAPTURE_LEFT_W = 840              # camera picture, below it: signer and word | takes
CAPTURE_MIN_H = 776               # the panel needs this height with CLASS_ROWS classes (as MIN_H: low = large text)
PAGE = 6                  # takes listed per page
CLASS_ROWS = 9            # classes listed at once; ↑ ↓ still go through all of them
TAKE_FIELDS = ["file", "word", "class", "frames", "seconds", "real_fps", "written_fps", "width", "height", "time",
              "signer", "name"]


# Guides for words with no NIA recording of their own: a labelled morpheme cut out of a phrase recording, the same cut
# as the recognizer's templates (recognize_dtw.PART_WORDS). word: (phrase recording, hand, morpheme index, pad frames)
PART_GUIDES = {"name": (evaluation.ROOT / "output/keypoints/kr_what_name/NIA_SL_SEN0337_REAL01_F.json", "right", 0, 3)}


def has_guide(word):
    return word in evaluation.SIGN_PROFILES or word in PART_GUIDES


class ReferenceGuide:
    SPEED = 0.5
    OPACITY = 0.70
    START_DELAY = 0.4

    def __init__(self, word):
        part = None
        if word in evaluation.SIGN_PROFILES:
            path, hand = evaluation.SIGN_PROFILES[word]
        else:
            path, hand, *part = PART_GUIDES[word]
        record = evaluation.read_record(path)
        if part:
            # 이름: from the resting start of 이름 무엇 to the end of 이름 (stops before 무엇, then holds that pose)
            bounds = evaluation.annotated_morpheme_range(record, *part)
            start, end, frames = evaluation.frames_in_range(record, (self.lift_start(record, hand, bounds[0]),
                                                                     bounds[1]))
        else:
            bounds = evaluation.annotated_reference_range(record)
            start, end, frames = evaluation.frames_in_range(record, None)
        self.frames = list(frames)
        self.indices = [frame["frame"] for frame in self.frames]
        fps = record.get("fps")
        if fps is None:
            source = Path(record["source"])
            annotation = Path(ROOT) / "data/morpheme" / Path(*source.parts[2:]).with_name(
                f"{source.name}_morpheme.json")
            duration = json.loads(annotation.read_text(encoding="utf-8-sig"))["metaData"]["duration"]
            fps = (max(frame["frame"] for frame in record["frames"]) + 1) / duration
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid reference FPS: {path}")
        self.fps = fps
        self.start, self.end = start, end
        self.duration = self.START_DELAY + (end - start) / fps / self.SPEED
        self.reference = path.relative_to(evaluation.ROOT).as_posix()
        motion_start, motion_end = bounds or (start, end)
        self.motion_range = (motion_start, motion_end)
        self.motion_seconds = (self.START_DELAY + (motion_start - start) / fps / self.SPEED,
                               self.START_DELAY + (motion_end - start) / fps / self.SPEED)
        self.hands = tuple(evaluation.WRISTS) if hand == "both" else (hand,)
        self.joints = {0, 11, 12} | {joint for h in self.hands for joint in
                                    ((13, 15) if h == "left" else (14, 16))}
        # Keep framing stable when evaluation ends change; playback still includes preparation and return.
        display_start, display_end = (bounds if part else
                                      evaluation.annotated_reference_range(record, use_overrides=False) or (start, end))
        points = [point for frame in self.frames if display_start <= frame["frame"] <= display_end
                  for joint, point in self.points(frame).items()
                  if joint in self.joints or (isinstance(joint, tuple) and joint[0] in self.hands)]
        if not points:
            raise ValueError(f"No visible reference points: {path}")
        self.low = tuple(min(p[axis] for p in points) for axis in (0, 1))
        self.high = tuple(max(p[axis] for p in points) for axis in (0, 1))
        if word == "you":
            shoulders = [(evaluation.pose_point(f, 11), evaluation.pose_point(f, 12))
                         for f in self.frames if display_start <= f["frame"] <= display_end]
            bottoms = [(a[1] + b[1]) / 2 + 1.2 * math.dist(a, b)
                       for a, b in shoulders if a is not None and b is not None]
            if bottoms:
                # Display crop only: keep the recorded coordinates and evaluation interval intact.
                self.high = (self.high[0], min(self.high[1], median(bottoms)))

    LEAD_FRAMES = 15                 # a cut-out guide starts this many frames before the hand starts to rise

    @classmethod
    def lift_start(cls, record, hand, limit):
        """First frame to play for a cut-out guide: LEAD_FRAMES before the guide hand's wrist first rises (0.05
        shoulder widths above where it rests in the clip's first frame), so the long still start of the phrase
        recording is skipped. Never after `limit` (the morpheme start); the clip's first frame if it cannot tell."""
        ordered = sorted(record["frames"], key=lambda frame: frame["frame"])
        first = ordered[0]["frame"]
        rest = ordered[0]
        joint = evaluation.WRISTS[hand]
        a, b, w = (evaluation.pose_point(rest, i) for i in (11, 12, joint))
        if a is None or b is None or w is None:
            return first
        width = math.dist(a[:2], b[:2]) or 1.0
        for frame in ordered:
            p = evaluation.pose_point(frame, joint)
            if frame["frame"] >= limit or (p is not None and (w[1] - p[1]) / width > 0.05):
                return max(first, min(frame["frame"], limit) - cls.LEAD_FRAMES)
        return first

    def points(self, frame):
        points = {}
        for joint in evaluation.UPPER_BODY:
            point = evaluation.pose_point(frame, joint)
            if point is not None:
                points[joint] = point
        for hand in evaluation.WRISTS:
            for joint, point in enumerate(frame.get(f"{hand}_hand") or []):
                if point is not None and len(point) >= 2 and all(map(math.isfinite, point[:2])):
                    points[hand, joint] = point[:2]
        return points

    def frame_at(self, elapsed):
        position = self.start + max(0, elapsed - self.START_DELAY) * self.SPEED * self.fps
        index = max(0, bisect_right(self.indices, position) - 1)
        return self.frames[min(index, len(self.frames) - 1)]

    def draw(self, view, elapsed):
        h, w = view.shape[:2]
        # Keep placement fixed for the whole reference; following live shoulders would hide position errors.
        scale = min(w * 0.85 / max(self.high[0] - self.low[0], 1),
                    h * 0.85 / max(self.high[1] - self.low[1], 1))
        origin = ((w - scale * (self.low[0] + self.high[0])) / 2,
                  (h - scale * (self.low[1] + self.high[1])) / 2)
        pixels = {joint: (round(p[0] * scale + origin[0]), round(p[1] * scale + origin[1]))
                  for joint, p in self.points(self.frame_at(elapsed)).items()}
        layer = view.copy()
        edges = list(evaluation.UPPER_BODY_EDGES) + [
            ((hand, a), (hand, b)) for hand in evaluation.WRISTS for a, b in evaluation.HAND_EDGES]
        for a, b in edges:
            if a in pixels and b in pixels:
                cv2.line(layer, pixels[a], pixels[b], (60, 255, 120), 3, cv2.LINE_AA)
        for point in pixels.values():
            cv2.circle(layer, point, 3, (60, 255, 120), -1, cv2.LINE_AA)
        bottom = max(0, min(h, math.ceil(self.high[1] * scale + origin[1]) + 1))
        layer[bottom:] = view[bottom:]
        cv2.addWeighted(layer, self.OPACITY, view, 1 - self.OPACITY, 0, dst=view)


def take_time(path):
    """'<word>_<class>[_REAL19]_<YYYYmmdd>_<HHMMSS>.mp4' -> 'YYYYmmdd_HHMMSS' (the signer ID does not change the order);
    'YYYYmmdd_HHMMSS-02' for the second photo of that second."""
    return "_".join(Path(path).stem.split("_")[-2:])


def is_photo(path):
    return str(path).endswith(PHOTO)


def list_takes(word, cls):
    """Videos and photos of one word / class, newest first (the file name ends with the recording time)."""
    d = f"{TAKES}/{word}/{cls}"
    if not os.path.isdir(d):
        return []
    return sorted((f"{d}/{f}" for f in os.listdir(d) if f.endswith((VIDEO, PHOTO))), key=take_time, reverse=True)


def count_takes(word, cls):
    """(videos, photos)"""
    takes = list_takes(word, cls)
    photos = sum(map(is_photo, takes))
    return len(takes) - photos, photos


def read_log():
    """capture_log.csv -> {file (relative to data/example): row}."""
    if not os.path.exists(TAKE_LOG):
        return {}
    return {r["file"]: r for r in csv.DictReader(open(TAKE_LOG, encoding="utf-8-sig"))}


def rel(path):
    return os.path.relpath(path, TAKES).replace(os.sep, "/")


def load_signers():
    """data/example/signers.json -> {"REAL19": "name"} ({} if missing)."""
    try:
        return json.loads(Path(SIGNERS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def resolve_signer(signer=None, name=None, signers=None):
    """(ID or None, name or None) from --signer / --name -> (ID, name, signers to save or None).
    ID only: the saved name. Name only: its saved ID, or the next free ID from 19. Both: saved as a pair, unless the
    ID already belongs to another name or the name to another ID (SystemExit, so takes are not mislabelled)."""
    from ksl.add_reference import signer_id
    signers = dict(signers or {})
    signer = signer_id(signer) if signer is not None else None
    name = " ".join(name.split()) if name else None
    if name and any(ch in name for ch in '\\/:*?"<>|,'):
        raise SystemExit(f"이름에 쓸 수 없는 문자가 있습니다: {name}")
    owner = next((k for k, v in signers.items() if v == name), None) if name else None
    if signer is None and name is None:
        return None, None, None
    if signer is None:
        if owner:
            return owner, name, None
        used = [int(k[4:]) for k in signers if k[4:].isdigit()]
        signer = f"REAL{max([FIRST_OWN_SIGNER - 1] + used) + 1:02d}"
    if name is None:
        return signer, signers.get(signer), None
    if signers.get(signer) not in (None, name):
        raise SystemExit(f"{signer}는 이미 '{signers[signer]}'(으)로 저장돼 있습니다. 번호나 이름을 확인하세요.")
    if owner not in (None, signer):
        raise SystemExit(f"'{name}'은(는) 이미 {owner}로 저장돼 있습니다. --name만 주면 그 번호를 씁니다.")
    if signers.get(signer) == name:
        return signer, name, None
    signers[signer] = name
    return signer, name, signers


def save_signers(signers):
    os.makedirs(TAKES, exist_ok=True)
    Path(SIGNERS).write_text(json.dumps(signers, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def take_signer(path):
    """'no_normal_REAL19_20261223_142534.mp4' -> 'REAL19', no ID -> None."""
    return next((p for p in Path(path).stem.split("_")[:-2] if p.startswith("REAL") and p[4:].isdigit()), None)


def known_signers(signers):
    """IDs to offer: those in signers.json and those already in take names under data/example, in number order."""
    ids = set(signers)
    if os.path.isdir(TAKES):
        for root, _, files in os.walk(TAKES):
            ids.update(filter(None, (take_signer(f) for f in files if f.endswith((VIDEO, PHOTO)))))
    return sorted(ids, key=lambda k: int(k[4:]))


def next_signer(ids):
    return f"REAL{max([FIRST_OWN_SIGNER - 1] + [int(k[4:]) for k in ids]) + 1:02d}"


def write_log(rows, path=None):
    with open(path or TAKE_LOG, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=TAKE_FIELDS, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def retag_take(path, signer, name=None):
    """Give a recorded take another signer ID (None: no ID) by renaming it (and its .capture.json sidecar) to
    <word>_<class>[_REALnn]_<date>_<time>.mp4 (.jpg) and fixing its capture_log.csv row. Returns the new path.
    The video must not be open (close a Review first: Windows cannot rename an open file)."""
    old = Path(path)
    word, cls = old.parent.parent.name, old.parent.name
    new = old.with_name(f"{word}_{cls}{'_' + signer if signer else ''}_{take_time(old)}{old.suffix}")
    if new == old:
        return path
    if new.exists():
        raise FileExistsError(f"이미 있는 파일입니다: {new}")
    old.rename(new)
    side = old.with_suffix(".capture.json")
    if side.exists():
        side.rename(new.with_suffix(".capture.json"))
    log = read_log()
    row = log.pop(rel(str(old)), None)
    if row is not None:
        row.update(file=rel(str(new)), signer=signer or "", name=name or "")
        log[row["file"]] = row
        write_log(log.values())
    return str(new).replace(os.sep, "/")


def append_log(rec, word, cls, signer=None, name=None):
    """Log a finished take. A take with fewer than 2 frames (Space pressed twice by accident) is deleted: None."""
    if rec["frames"] < 2:
        os.remove(rec["path"])
        return None
    if rec.get("guide"):
        metadata = dict(rec["guide"], complete=rec["t1"] - rec["t0"] >= rec["guide"]["motion_seconds"][1])
        Path(rec["path"]).with_suffix(".capture.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    secs = max(rec["t1"] - rec["t0"], 1e-6)
    row = {"file": rel(rec["path"]), "word": word, "class": cls,
           "frames": rec["frames"], "seconds": round(secs, 2), "real_fps": round(rec["frames"] / secs, 2),
           "written_fps": rec["fps"], "width": rec["w"], "height": rec["h"], "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "signer": signer or "", "name": name or ""}
    add_log_row(row)
    return row


def save_photo(frame, path, word, cls, signer=None, name=None):
    """Write one camera frame as a .jpg and log it (frames 1, no seconds / fps)."""
    ok, data = cv2.imencode(PHOTO, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise OSError(f"cannot write {path}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Path(path).write_bytes(data.tobytes())               # not cv2.imwrite: it cannot open a 한글 path
    row = {"file": rel(path), "word": word, "class": cls, "frames": 1, "seconds": 0, "width": frame.shape[1],
           "height": frame.shape[0], "time": time.strftime("%Y-%m-%d %H:%M:%S"), "signer": signer or "", "name": name or ""}
    add_log_row(row)
    return row


def add_log_row(row):
    if os.path.exists(TAKE_LOG):                                  # a log from before the signer / name columns: rewrite it
        with open(TAKE_LOG, encoding="utf-8-sig") as f:
            header = next(csv.reader(f), [])
        if header != TAKE_FIELDS:
            write_log(list(read_log().values()))
    new = not os.path.exists(TAKE_LOG)
    with open(TAKE_LOG, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=TAKE_FIELDS, restval="")
        if new:
            w.writeheader()
        w.writerow(row)


def load_classes():
    """{class folder: built-in class it comes from, or ""} in the order of the list: classes.json (all built-in classes
    if there is none yet), then folders that exist on disk but not there, e.g. copied from another PC."""
    try:
        saved = json.loads(Path(CLASS_FILE).read_text(encoding="utf-8"))
        saved = {str(k): v if v in CLASS_INFO else "" for k, v in saved.items()}
    except (OSError, ValueError, AttributeError):
        saved = {c: c for c in CLASS_INFO}
    classes = {KEEP_CLASS: KEEP_CLASS} | saved
    for d in sorted(Path(TAKES).glob("*/*")):
        if d.is_dir() and d.name not in classes:
            classes[d.name] = d.name if d.name in CLASS_INFO else ""
    return classes


def save_classes(classes):
    os.makedirs(TAKES, exist_ok=True)
    Path(CLASS_FILE).write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")


def class_name(typed, taken):
    """What was typed -> a usable folder name (spaces become _). ValueError with the reason if it cannot be one."""
    name = "_".join(unicodedata.normalize("NFC", typed).split())
    if not name:
        raise ValueError("이름을 입력해 주세요.")
    if len(name) > 30:
        raise ValueError("이름은 30자까지 쓸 수 있어요.")
    if any(ch in '\\/:*?"<>|,.' or not ch.isprintable() for ch in name):
        raise ValueError('이름에 \\ / : * ? " < > | , . 은 쓸 수 없어요.')
    if name.upper() in {"CON", "PRN", "AUX", "NUL"} or re.fullmatch(r"(COM|LPT)\d", name.upper()):
        raise ValueError(f"{name}은(는) Windows에서 폴더 이름으로 쓸 수 없어요.")
    if any(re.fullmatch(r"REAL\d+", part) for part in name.split("_")):
        raise ValueError("REAL19 같은 말은 수어자 번호로 쓰고 있어요. 다른 이름으로 해 주세요.")
    if name.casefold() in {c.casefold() for c in taken}:
        raise ValueError(f"{name} 클래스가 이미 있어요.")
    return name


def word_folders():
    return sorted(d.name for d in Path(TAKES).iterdir() if d.is_dir())


def move_all(moves):
    """Rename (from, to) pairs in order. If one fails (e.g. a video is open in a player), undo the others: OSError."""
    done = []
    try:
        for a, b in moves:
            os.makedirs(os.path.dirname(b), exist_ok=True)
            os.rename(a, b)
            done.append((b, a))
    except OSError:
        for b, a in reversed(done):
            os.rename(b, a)
        raise


def check_writable(paths):
    """OSError now, before anything is moved, if one of these files is locked (e.g. open in Excel)."""
    for path in paths:
        if os.path.exists(path):
            open(path, "r+b").close()


def rename_class(old, new):
    """Rename a class in every word: its folders, the takes in them (<word>_<class>_...), and their rows in
    capture_log.csv and in the lists of frame_review.py. All or nothing: OSError if a file is in use."""
    check_writable([TAKE_LOG, *REVIEW_LISTS])
    moves, paths = [], []
    for w in word_folders():
        src, dst = Path(TAKES, w, old), Path(TAKES, w, new)
        if not src.is_dir():
            continue
        moves.append((src, dst))
        moves += [(dst / f.name, dst / (f"{w}_{new}_" + f.name[len(f"{w}_{old}_"):]))
                  for f in sorted(src.iterdir()) if f.name.startswith(f"{w}_{old}_")]
        paths.append((f"{w}/{old}/{w}_{old}_", f"{w}/{new}/{w}_{new}_"))
    move_all(moves)
    for path in [TAKE_LOG, *REVIEW_LISTS]:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows, fields = list(reader), reader.fieldnames
        changed = False
        for row in rows:
            for a, b in paths:
                for col in ("file", "video", "keypoint"):
                    if a in (row.get(col) or ""):
                        row[col], changed = row[col].replace(a, b), True
                        if "class" in row:
                            row["class"] = new
        if changed:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)


def delete_class(name):
    """Take a class out of every word. Its files and their capture_log.csv rows are moved to
    data/example_deleted/<time>_<class>/ (returned; None if the class was empty), never erased."""
    check_writable([TAKE_LOG])
    dest = f"{DELETED}/{time.strftime('%Y%m%d_%H%M%S')}_{name}"
    folders = {w: Path(TAKES, w, name) for w in word_folders() if Path(TAKES, w, name).is_dir()}
    full = {w: d for w, d in folders.items() if any(d.iterdir())}
    move_all([(d, Path(dest, w)) for w, d in full.items()])
    for w in folders.keys() - full.keys():
        os.rmdir(folders[w])
    log = read_log()
    gone = [log.pop(f) for f in list(log) if any(f.startswith(f"{w}/{name}/") for w in full)]
    if gone:
        write_log(log.values())
        write_log(gone, f"{dest}/capture_log.csv")
    return dest if full else None


def delete_take(path):
    """Delete one video or photo and its row in capture_log.csv."""
    os.remove(path)
    Path(path).with_suffix(".capture.json").unlink(missing_ok=True)
    log = read_log()
    if log.pop(rel(path), None) is not None:
        write_log(log.values())


class Trainer:
    """Trains a new KSL model with chosen classes as "not a sign" (tools/ksl/cnn_baseline.py) in a process of its own at
    low priority: the window keeps running, and a training that has started goes on when the window is closed."""

    def __init__(self):
        self.proc = self.log = None
        self.text, self.checked = "", 0.0

    @property
    def running(self):
        return self.proc is not None

    def start(self, name, classes, note):
        os.makedirs(TRAIN_LOGS, exist_ok=True)
        self.log = f"{TRAIN_LOGS}/{time.strftime('%Y%m%d_%H%M%S')}.log"
        cmd = [sys.executable, "-u", "-W", "ignore", "-m", "tools.ksl.cnn_baseline", "train", "--none", "--vel",
               "--name", name, f"--note={note}"] + (["--add", *classes] if classes else [])
        flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else 0
        with open(self.log, "wb") as out:                # a file, not a pipe: nobody has to read it for the training to go on
            self.proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                         creationflags=flags, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        self.text, self.checked = "준비", time.time()

    def lines(self):
        with open(self.log, encoding="utf-8", errors="replace") as f:
            return [line.strip() for line in f if line.strip()]

    def poll(self):
        """Call often. None, or once at the end: (the new model's folder or None, last line of the log)."""
        if self.proc is None or time.time() - self.checked < .5:
            return None
        code, lines, self.checked = self.proc.poll(), self.lines(), time.time()
        if code is None:
            step = next((m for line in reversed(lines) if (m := re.match(r"\[(\d+/\d+)\] (\S+)", line))), None)
            last = lines[-1] if lines else ""
            self.text = ("마무리" if last.startswith(("마지막 학습", "Saved")) else "자료 읽기" if last.startswith("기준 자료") else
                         f"{step[2]} {step[1]}" if step else "준비")
            return None
        self.proc = None
        saved = next((m[1] for line in reversed(lines) if (m := re.match(r"Saved (.+?); words", line))), None)
        return (os.path.basename(saved) if code == 0 and saved else None), (lines[-1] if lines else f"code {code}")

    def stop(self):
        """Ends the training and the processes it started, nothing of it is saved. False: it had already ended by itself."""
        if self.proc.poll() is not None:
            return False
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
        else:
            self.proc.terminate()
        self.proc.wait()
        self.proc = None
        return True


class Review:
    """Plays one recorded take in a loop at its real speed, with keypoints from its own Extractor
    (frames are skipped when MediaPipe is slower than the video)."""

    def __init__(self, path, extractor_cls):
        self.path, self.Extractor = path, extractor_cls
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.n = max(int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        self.ex, self.i, self.img, self.t0 = extractor_cls(), -1, None, time.time()

    def frame(self):
        target = int((time.time() - self.t0) * self.fps) % self.n
        if target < self.i:                              # looped: start over with fresh tracking
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.i = -1
            self.ex.close()
            self.ex = self.Extractor()
        while self.i < target:
            ok, img = self.cap.read()
            if not ok:
                self.n = max(self.i + 1, 1)
                break
            self.i, self.img = self.i + 1, img
        return self.img, self.ex.process(self.img)

    def close(self):
        self.cap.release()
        self.ex.close()


class PhotoReview:
    """Shows one photo with its keypoints (same methods as Review)."""
    i, n = 0, 1

    def __init__(self, path, extractor_cls):
        self.path = path
        self.img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        with extractor_cls() as ex:
            self.kp = ex.process(self.img)

    def frame(self):
        time.sleep(0.03)                                 # nothing changes: do not redraw as fast as possible
        return self.img, self.kp

    def close(self):
        pass


def open_review(path, extractor_cls):
    return (PhotoReview if is_photo(path) else Review)(path, extractor_cls)


def draw_capture_view(img, kp, mirror, recording, rec_secs, review=None, guide=None, scale=1.0):
    """The 촬영 camera picture: skeleton + the reference guide (live), or the reviewed take."""
    def reference(view):
        if guide is not None and review is None:
            guide.draw(view, rec_secs if recording else 0)

    view = draw_person(img, kp, mirror, scale, reference)
    h, w = view.shape[:2]
    if recording:
        cv2.rectangle(view, (0, 0), (w - 1, h - 1), bgr("rec"), 12)
        pill(view, 3 * S, 3 * S, f"REC {rec_secs:4.1f}s", bgr("rec"))
    elif review is not None:
        cv2.rectangle(view, (0, 0), (w - 1, h - 1), bgr("warn"), 6)
        what = "PHOTO" if is_photo(review.path) else f"{review.i + 1}/{review.n}"
        pill(view, 3 * S, 3 * S, f"REVIEW {take_time(review.path)}  {what}", bgr("warn"))   # cv2 cannot draw a 한글 name
    if review is None:
        if guide is None:
            label = "NO REFERENCE GUIDE"
        elif not recording:
            label = f"GUIDE {guide.SPEED:g}x / 70% - match first pose, Space to start"
        elif rec_secs < guide.START_DELAY:
            label = f"GET READY - guide starts in {guide.START_DELAY - rec_secs:.1f}s"
        elif rec_secs >= guide.duration:
            label = "GUIDE DONE - Space to save"
        elif rec_secs < guide.motion_seconds[0]:
            label = f"GET READY - motion in {guide.motion_seconds[0] - rec_secs:.1f}s"
        elif rec_secs > guide.motion_seconds[1]:
            label = "MOTION DONE - return to rest, Space to save"
        else:
            label = f"GUIDE {guide.SPEED:g}x / 70%  {rec_secs:.1f}/{guide.duration:.1f}s"
        pill(view, 3 * S, h - 4 * S, label, bgr("track"))
    return view


def chip_rows(t, labels, x0, x1):
    """Chips that wrap: rows of (index, x, width) for labels between x0 and x1."""
    rows, x = [[]], x0
    for i, label in enumerate(labels):
        w = int(t.font(FS["body"]).getlength(label)) + 2 * S
        if rows[-1] and x + w > x1:
            rows.append([])
            x = x0
        rows[-1].append((i, x, w))
        x += w + S
    return rows


def chip_card_height(t, labels, width):
    """Height of a card with a caption and these chips."""
    rows = len(chip_rows(t, labels, CARD_PAD, width - CARD_PAD))
    return 2 * CARD_PAD + t.height("caption") + S + rows * (t.height("body") + 2 * S) - S


def signer_chips(st):
    return [("미지정", None)] + [(str(int(k[4:])), k) for k in st.get("signer_ids", [])] + [("+ 새 번호", "new")]


def draw_signer_card(t, y, x0, x1, st, hits):
    """수어자 card: one chip per known ID (미지정, 19, 20, ..., + 새 번호; the name is in the caption). Live: for the next
    takes. Review: re-tags the reviewed take. Returns the card's bottom."""
    ix0, ix1 = x0 + CARD_PAD, x1 - CARD_PAD
    rec, review = st["recording"], st["review"]
    cap_h, body_h = t.height("caption"), t.height("body")
    current = take_signer(review.path) if review else st.get("signer")
    names = st.get("signers", {})
    chips, chip_h = signer_chips(st), body_h + S
    labels = [label for label, _ in chips]
    h = chip_card_height(t, labels, x1 - x0)
    t.box(x0, y, x1, y + h, outline="warn" if review else None)
    who = f"{current} · {names[current]}" if current and names.get(current) else current or "미지정"
    where = "리뷰 중인 영상 바꾸기" if review else "다음 촬영"
    t.text(ix0, y + CARD_PAD, f"수어자  ({where} · p)", "caption", "muted")
    t.text(ix1, y + CARD_PAD, who, "caption", "warn" if review else "fg", bold=True, anchor="ra")
    yy = y + CARD_PAD + cap_h + S
    for row in chip_rows(t, labels, ix0, ix1):
        for i, cx, cw in row:
            label, value = chips[i]
            sel = value == current and value != "new"
            t.box(cx, yy, cx + cw, yy + chip_h, fill="rec" if sel and rec else "track" if sel else None,
                  outline=None if sel else "line", r=chip_h // 2)
            t.text(cx + cw // 2, yy + chip_h // 2, label, "body", "fg" if sel else "muted", bold=sel, anchor="mm")
            hits.append((cx, yy, cx + cw, yy + chip_h, "signer", value))
        yy += chip_h + S
    return y + h


def draw_word_card(t, y, x0, x1, st, hits):
    """단어 card: one chip per word. Returns the card's bottom."""
    ix0, ix1, rec = x0 + CARD_PAD, x1 - CARD_PAD, st["recording"]
    cap_h, chip_h = t.height("caption"), t.height("body") + S
    wh = chip_card_height(t, st["words"], x1 - x0)
    t.box(x0, y, x1, y + wh)
    t.text(ix0, y + CARD_PAD, "단어  (클릭 또는 ← →)", "caption", "muted")
    yy = y + CARD_PAD + cap_h + S
    for row in chip_rows(t, st["words"], ix0, ix1):
        for i, cx, cw in row:
            w, sel = st["words"][i], i == st["wi"]
            t.box(cx, yy, cx + cw, yy + chip_h, fill="rec" if sel and rec else "track" if sel else None,
                  outline=None if sel else "line", r=chip_h // 2)
            t.text(cx + cw // 2, yy + chip_h // 2, w, "body", "fg" if sel else "muted", bold=sel, anchor="mm")
            hits.append((cx, yy, cx + cw, yy + chip_h, "word", i))
        yy += chip_h + S
    return y + wh


def takes_card_height(t):
    return 2 * CARD_PAD + 2 * (t.height("caption") + S) + PAGE * (t.height("body") + S)


def draw_takes_card(t, y, x0, x1, st, hits):
    """The takes of the chosen word / class: click = review, 삭제, pages (mouse wheel, too). Returns the card's bottom."""
    ix0, ix1, review = x0 + CARD_PAD, x1 - CARD_PAD, st["review"]
    cap_h, lh, cap_font = t.height("caption"), t.height("body") + S, t.font(FS["caption"])
    word, cls = st["words"][st["wi"]], list(st["classes"])[st["ci"]]
    takes = list_takes(word, cls)
    pages = max(1, -(-len(takes) // PAGE))
    st["page"] = min(st["page"], pages - 1)
    shown = takes[st["page"] * PAGE:(st["page"] + 1) * PAGE]
    th = takes_card_height(t)
    t.box(x0, y, x1, y + th)
    hits.append((x0, y, x1, y + th, "takes", None))      # mouse-wheel area (checked last)
    photos = sum(map(is_photo, takes))
    total = f"영상 {len(takes) - photos}" + (f" · 사진 {photos}" if photos else "")
    t.text(ix0, y + CARD_PAD, shorten(t, f"{word}/{cls}   {total}" + ("" if review else "   (클릭해서 리뷰)"), cap_font,
                                      ix1 - ix0 - (90 if review else 0)), "caption", "muted")
    if review:
        bw = int(t.d.textlength("■ 라이브", font=t.font(FS["caption"]))) + 2 * S
        t.box(ix1 - bw, y + CARD_PAD - 3, ix1, y + CARD_PAD + cap_h + 1, fill="warn", r=6)
        t.text(ix1 - bw // 2, y + CARD_PAD + cap_h // 2 - 1, "■ 라이브", "caption", "bg", bold=True, anchor="mm")
        hits.insert(0, (ix1 - bw, y + CARD_PAD - 3, ix1, y + CARD_PAD + cap_h + 1, "live", None))
    yy = y + CARD_PAD + cap_h + S
    if not takes:
        t.text(ix0, yy, "아직 없어요. Space로 영상, T로 사진을 찍어 보세요.", "caption", "muted")
    log = st["log"]
    for path in shown:
        name = os.path.basename(path)[:-4]
        stamp, _, more = take_time(path).partition("-")  # YYYYmmdd_HHMMSS
        label = f"{stamp[4:6]}/{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}" if len(stamp) == 15 else name
        label += f"-{more}" if more else ""
        tag = next((p for p in name.split("_") if p.startswith("REAL") and p[4:].isdigit()), None)
        label += f"  {tag}" if tag else ""                # the signer of this take (--signer / --name)
        r = log.get(rel(path))
        info = "사진" if is_photo(path) else f"{float(r['seconds']):.1f}s · {r['frames']}f" if r else ""
        playing = review is not None and review.path == path
        if playing:
            t.box(ix0 - S, yy - 2, ix1 + S, yy + lh - 6, fill="track", outline="warn", r=6)
        t.text(ix0, yy, ("▶ " if playing else "") + label, "body", "fg" if playing else "fg", bold=playing)
        confirm = st["confirm"] and st["confirm"][0] == path and st["confirm"][1] > time.time()
        dl = "삭제?" if confirm else "삭제"
        dw = int(t.d.textlength(dl, font=t.font(FS["caption"]))) + 2 * S
        t.box(ix1 - dw, yy, ix1, yy + lh - 8, fill="rec" if confirm else None, outline=None if confirm else "line", r=6)
        t.text(ix1 - dw // 2, yy + (lh - 8) // 2, dl, "caption", "fg" if confirm else "muted", anchor="mm")
        t.text(ix1 - dw - S, yy + 2, info, "caption", "muted", anchor="ra")
        hits.insert(0, (ix1 - dw, yy, ix1, yy + lh - 8, "delete", path))
        hits.insert(1, (ix0 - S, yy - 2, ix1 - dw - 2, yy + lh - 6, "play", path))
        yy += lh
    py = y + CARD_PAD + cap_h + S + lh * PAGE
    if pages > 1:
        t.text((x0 + x1) // 2, py + cap_h // 2, f"◀   {st['page'] + 1} / {pages}   ▶", "caption", "muted", anchor="mm")
        hits.insert(0, (x0, py - 4, (x0 + x1) // 2 - 30, py + cap_h + 4, "page", -1))
        hits.insert(0, ((x0 + x1) // 2 + 30, py - 4, x1, py + cap_h + 4, "page", 1))
    return y + th


def capture_boxes(text, st):
    """((width, height) the camera picture is fitted into, height of the cards below it). The picture gets what the cards
    leave of CAPTURE_MIN_H: more signers or words make it a little smaller, not the text."""
    width = CAPTURE_LEFT_W - 2 * PAD
    half = (width - GAP) // 2
    cards = max(takes_card_height(text), GAP + chip_card_height(text, [label for label, _ in signer_chips(st)], half)
                + chip_card_height(text, st["words"], half))
    return (width, max(CAPTURE_MIN_H - 2 * PAD - GAP - cards, 30 * S)), cards


def draw_capture_panel(h, text, st):
    """Mode, status, camera and classes. Adds its clickable boxes to st["hits"]: (x0, y0, x1, y1, action, value)."""
    t = text.canvas(CAPTURE_PANEL_W, h)
    hits = st["hits"]
    x0, x1 = PAD, CAPTURE_PANEL_W - PAD
    ix0, ix1 = x0 + CARD_PAD, x1 - CARD_PAD
    y = draw_mode_tabs(t, PAD, x0, x1, st, hits) + GAP
    rec, review = st["recording"], st["review"]
    cap_h, body_h = t.height("caption"), t.height("body")
    classes = list(st["classes"])
    word, cls = st["words"][st["wi"]], classes[st["ci"]]
    cap_font = t.font(FS["caption"])

    def button(x1, mid, label, action, value, on=True):
        """Small clickable chip ending at x1. Returns its left edge."""
        w, h = int(t.d.textlength(label, font=cap_font)) + 2 * S, cap_h + S
        t.box(x1 - w, mid - h // 2, x1, mid + h // 2, fill=None, outline="muted" if on else "line", r=h // 2)
        t.text(x1 - w // 2, mid, label, "caption", "fg" if on else "line", anchor="mm")
        hits.insert(0, (x1 - w, mid - h // 2, x1, mid + h // 2, action, value))
        return x1 - w

    # status
    sh = 2 * CARD_PAD + t.height("title", True) + S // 2 + cap_h
    t.box(x0, y, x1, y + sh, outline="rec" if rec else "warn" if review else None)
    t.d.ellipse((ix0, y + CARD_PAD + 6, ix0 + 10, y + CARD_PAD + 16), fill=C["rec" if rec else "warn" if review else "muted"])
    t.text(ix0 + 18, y + CARD_PAD, "촬영 중" if rec else "리뷰 중" if review else "대기 중", "title", bold=True)
    t.text(ix1, y + CARD_PAD + 2, f"카메라 {st['cam_fps']:.0f} fps · 화면 {st['fps']:.0f} fps", "caption", "muted",
           anchor="ra")
    hint = ("Space를 다시 누르면 저장" if rec else "Space를 누르면 리뷰를 닫고 촬영 시작" if review
            else "Space를 누르면 촬영 시작")
    note = st["notice"] if st["notice"] and st["notice"][1] > time.time() else None      # (text, until, colour)
    ty = y + CARD_PAD + t.height("title", True) + S // 2
    right = ix1 if rec else button(ix1, ty + cap_h // 2, "사진 (T)", "photo", None) - S
    t.text(ix0, ty, shorten(t, note[0] if note else hint, cap_font, right - ix0), "caption", note[2] if note else "muted")
    y += sh + GAP

    # camera: the same card as on the 인식 screen
    y = draw_camera_card(t, y, x0, x1, st, hits) + GAP

    # class
    lh = body_h + S
    desc_h = S + t.height("body", True)
    first = max(0, min(st["ci"] - CLASS_ROWS // 2, len(classes) - CLASS_ROWS))
    rows = min(len(classes), CLASS_ROWS)
    ch = 2 * CARD_PAD + cap_h + S + lh * rows + desc_h
    t.box(x0, y, x1, y + ch)
    hits.append((x0, y, x1, y + ch, "classes", None))    # mouse-wheel area
    left, mid = ix1, y + CARD_PAD + cap_h // 2
    if not rec:
        own = cls != KEEP_CLASS
        for label, action, on in (("삭제", "class_delete", own), ("이름 변경", "class_rename", own), ("+ 추가", "class_add", True)):
            left = button(left, mid, label, action, None, on) - S // 2
    more = f"{st['ci'] + 1}/{len(classes)}" if len(classes) > CLASS_ROWS else "↑ ↓ / 1-9"
    t.text(ix0, y + CARD_PAD, f"클래스  ({more})", "caption", "muted")
    yy = y + CARD_PAD + cap_h + S
    for i, c in list(enumerate(classes))[first:first + rows]:
        sel, info = i == st["ci"], CLASS_INFO.get(st["classes"][c])
        if sel:
            t.box(ix0 - S, yy - 2, ix1 + S, yy + lh - 6, fill="rec" if rec else "track", r=6)
        videos, photos = st["counts"][word][c]
        count = f"{videos}개" + (f" · 사진 {photos}" if photos else "")
        room = 144 if info else ix1 - ix0 - S - int(t.d.textlength(count, font=cap_font))
        t.text(ix0, yy, shorten(t, f"{i + 1}  {c}", t.font(FS["body"], sel), room), "body", "fg" if sel else "muted", bold=sel)
        if info:
            t.text(ix0 + 150, yy + 1, info[0], "caption", "fg" if sel else "muted")
        t.text(ix1, yy, count, "caption", "fg" if sel else "muted", anchor="ra")
        hits.append((ix0 - S, yy - 2, ix1 + S, yy + lh - 6, "class", i))
        yy += lh
    info = CLASS_INFO.get(st["classes"][cls])
    right = ix1
    if not rec:                                          # the label is the progress while a training runs
        right = button(ix1, yy + S // 2 + body_h // 2, f"학습 중 · {st['training']}" if st["training"] else "모델 학습",
                       "train", None) - S
    t.text(ix0, yy + S // 2, shorten(t, f"→ {info[1]}" if info else "→ 직접 추가한 클래스", t.font(FS["body"], True), right - ix0),
           "body", "warn" if not rec else "rec", bold=True)

    t.text(x0, h - PAD - cap_h, "f 반전  m 좌우 보정  c 카메라  p 수어자  Esc 리뷰 닫기  q 끝", "caption", "muted")
    return t.bgr()


# ---------------------------------------------------------------- the two screens
# Both have the same methods, called by live(): enter (shown; loads on first use), reset (left, or another camera),
# shot (a picture to show instead of the camera's), step (one new picture), layout / picture (drawing), click, key,
# escape, close. busy: a sign / take is being recorded, so the camera and model stay. locked: the screen must stay, too.
class Recognition:
    """수어 인식: cuts one sign at a time out of the camera stream and names it with the chosen model."""
    title = "수어 인식"
    cam_size = None                                      # the camera's own picture size, as in the app
    ANYTIME = ("wword", "wstep", "wreset")               # clicks that also work while busy

    def __init__(self, st, text, model=None):
        """model: "ksl" (DTW), "asl" or a trained KSL model's name to start with (k / v switch)."""
        self.st, self.text, self.cam = st, text, None
        self.first_model, self.models, self.log = model or start_model([]), None, None
        self.form_models = {}
        self.seg, self.manual_frames, self.size = Segmenter(), [], (0, 0)
        st.update(last=None, last_kp=None, weight_word=WORDS[0], history=[], truth=None, manual=False, model_note=None)

    @property
    def loaded(self):
        return self.models is not None

    def enter(self):
        """First time: load the model. If it cannot load, start in ASL and say why."""
        if self.loaded:
            return
        models, model, note = Models(), self.first_model, None
        try:
            models.load(model)
        except RuntimeError as exc:                      # KSL without data/morpheme etc.: fall back to ASL
            print(f"{model_label(model)} 모드를 쓸 수 없어서 ASL 모드로 시작합니다: {exc}")
            model, note = "asl", "KSL 사용 불가 (이유는 터미널에)"
            models.load(model)
        self.st.update(model=model, model_note=note, ksl_model="ksl" if model == "asl" else model,
                       ksl_models=list(models.paths), threshold=models.threshold[model])
        self.models, self.log = models, Log()
        self.tune()
        print(f"log: {self.log.dir}")

    def reset(self):
        """Drop a half-cut sign."""
        self.seg, self.manual_frames = Segmenter(), []
        self.tune()
        self.st.update(manual=False, recording=False, still=0.0, waiting=False, elapsed=0.0)

    def tune(self):
        """KSL: any sign may turn out to be 무엇, so none of them ends while the finger still waves. ASL as before."""
        from ksl.sign_rules import WAIT_WORDS, tune_segmenter
        self.seg.still_tips, self.seg.still_min = False, STILL_MIN_SEC
        if self.st.get("model", self.first_model) != "asl":
            tune_segmenter(self.seg, WAIT_WORDS[0])

    def busy(self):
        return self.st["recording"] or self.st["manual"]

    def locked(self):
        return self.st["manual"]                         # an automatic cut just starts over later

    def shot(self):
        return None

    def tick(self):
        pass

    def step(self, kp, t, size):
        """One extracted frame: its keypoints, time and picture size."""
        st, seg = self.st, self.seg
        self.size = size
        if st["manual"]:
            self.manual_frames.append((t, kp))
        elif (s := seg.push(t, kp)) is not None:
            self.finish(s, f"auto-{seg.cut}")            # auto-still / auto-lower / auto-max
        st["recording"] = seg.recording()
        st["waiting"] = seg.waiting()
        st["elapsed"] = t - seg.buf[seg.start]["t"] if st["recording"] and seg.start is not None else 0.0
        st["still"] = max(0.0, min(seg.still, STILL_SEC - (seg.still_min - st["elapsed"])))   # full = it ends now, not before still_min

    def layout(self, img):
        return picture_size(img, self.st, self.text)

    def sign_box(self, kp):
        """Where 이름 has to be signed, for the shoulders in this frame; None if the model does not know the word."""
        rec = self.models.loaded.get(self.st["model"]) if is_cnn(self.st["model"]) else None
        if rec is None:
            return None
        from tools.ksl.sign_feedback import CHEST_BOX_WORDS, guide_box
        return guide_box([kp], self.seg.line_y()) if set(CHEST_BOX_WORDS) & set(rec.labels) else None

    def picture(self, size, img, kp):
        self.st["box"] = self.sign_box(kp)
        return draw_picture(size, img, kp, self.seg, self.text, self.st, self.models.loaded.get("ksl"))

    def check_form(self):
        st = self.st
        result = st["last"]
        target = st["truth"] or result["label"]
        if st["model"] == "asl" or target not in (*TRUTH_WORDS, "what_name"):
            result.pop("form_target", None)
            result.pop("form_pass", None)
            result.pop("form_hint", None)
            return
        result.update(form_target=target, form_pass="", form_hint="어깨를 확인해 주세요.")
        try:
            rec = self.models.load("ksl")
            if rec is None:
                result["form_hint"] = "정답 자료를 확인해 주세요."
                return
            from sign_feedback import check, message_ko
            if target in ("name", "what_name"):
                from recognize_dtw import DTWRecognizer
                if target not in self.form_models:
                    self.form_models[target] = DTWRecognizer(words=WORDS + (target,))
                rec = self.form_models[target]
            feedback = check(rec, st["last_kp"], target)
        except (RuntimeError, ValueError, OSError, KeyError, SystemExit) as exc:
            result["form_hint"] = str(exc)
            return
        if feedback is not None:
            result["form_pass"] = int(feedback["passed"])
            issue = next((i for i in feedback["issues"] if i["blocking"]), None)
            result["form_hint"] = message_ko(issue) if issue else ""

    def finish(self, s, mode):
        st = self.st
        kp = to_kp(s["frames"], s["fps"], *self.size, video=f"live_{mode}")
        r = self.models.predict(st["model"], kp)
        st["last"], st["last_kp"], st["truth"] = r, kp, None
        self.check_form()
        shown = (r["asl"] if r["recognized"] or r["label"] == NONE else f"인식 불가({r['asl']})") if r["label"] else "인식 불가"
        st["history"].append({"time": time.strftime("%H:%M:%S"), "conf": r["confidence"],
                              "label": (r["asl"] if r["recognized"] or r["label"] == NONE else "인식 불가") + f" · {'ASL' if st['model'] == 'asl' else model_label(st['model'])[4:18] if is_cnn(st['model']) else '1 · DTW'}",
                              "col": "ok" if r["recognized"] else "warn"})
        self.log.add(r, s, kp, mode, st["threshold"])
        score = "ratio" if st["model"] == "ksl" else "conf"
        print(f"[{'KSL DTW' if st['model'] == 'ksl' else st['model']}] {shown:16s} {score} {r['confidence']:.3f}  {len(s['frames'])} frames "
              f"{s['seconds']:.2f}s {s['fps']:.1f} fps  [{mode}]"
              + (f"  {r['rule']['note']}" if "rule" in r else "") + ("  (왼손: 뒤집어서 인식)" if r.get("mirrored") else ""))
        if "form" in r:
            from tools.ksl.sign_feedback import message_ko
            says = dict.fromkeys(("" if i["blocking"] else "(참고) ") + message_ko(i) for i in r["form"]["issues"])
            print("  ".join([f"    앱 자세 검사 ({r['asl']}): {'통과' if r['form']['passed'] else '불합격'}", " / ".join(says)]).rstrip())

    def switch_model(self, name):
        """ASL, DTW or a trained KSL model. One that cannot load (e.g. DTW without data/morpheme) keeps the current."""
        st = self.st
        if name == st["model"]:
            return
        try:
            self.models.load(name)
        except RuntimeError as exc:
            st["model_note"] = f"{'DTW' if name == 'ksl' else name} 사용 불가 (이유는 터미널에)"
            print(f"{model_label(name)} 모드를 쓸 수 없습니다: {exc}")
            return False
        st["model"], st["model_note"], st["threshold"] = name, None, self.models.threshold[name]
        self.tune()
        if name != "asl":
            st["ksl_model"] = name                       # k comes back to this one
        st["last"], st["truth"] = None, None
        print(f"model: {model_label(name)}")
        return True

    def new_model(self, name):
        """A training ended: put the model in the list (it is not chosen by itself)."""
        self.st["ksl_models"] = self.models.rescan()
        self.st["model_note"] = f"{model_number(name)[0]}번 모델이 완성됐어요 (v로 고르기)"

    def next_ksl_model(self):
        """v: the next KSL model (looks for newly trained ones first); from ASL, back to the last one used.
        A model that cannot load is skipped, so v never gets stuck on it."""
        st = self.st
        st["ksl_models"] = self.models.rescan()
        order = ["ksl", *st["ksl_models"]]
        if st["model"] == "asl" and st["ksl_model"] in order:
            self.switch_model(st["ksl_model"])
            return
        at = order.index(st["ksl_model"]) if st["ksl_model"] in order else -1
        failed = None
        for step in range(1, len(order)):
            if self.switch_model(order[(at + step) % len(order)]):
                break
            failed = failed or st["model_note"]
        st["model_note"] = failed or st["model_note"]

    def change_weight(self, action, value):
        """KSL 단어별 가중치 panel click: pick a word, step a weight, or reset the word; then rescore the last result."""
        st = self.st
        rec_k = self.models.loaded["ksl"]
        word = st["weight_word"]
        if action == "wword":
            st["weight_word"] = value
            return
        if action == "wreset":
            rec_k.reset_weights(value)
            print(f"KSL 가중치 {value}: 기본값")
        else:
            f, step = value
            old = rec_k.weights[word][f]
            new = rec_k.set_weight(word, f, old + step)
            if new == old:
                return
            print(f"KSL 가중치 {word}.{f} {old:.2f} -> {new:.2f}  (기준 거리 {rec_k.spread[word]:.3f})")
        if st["last"] is not None and st["last_kp"] is not None and show_weights(st):
            self.rescore_last()
            r = st["last"]
            if st["model"] == "ksl" and r["label"]:
                print(f"  다시 계산: {r['asl'] if r['recognized'] else '인식 불가(' + r['asl'] + ')'}  "
                      f"ratio {r['confidence']:.3f}  margin {r['margin']:.3f}")

    def rescore_last(self):
        st = self.st
        if st["last"] is not None:
            r = st["last"] = self.models.predict(st["model"], st["last_kp"])
            self.check_form()
            self.log.update_last(r, st["truth"])
            if is_cnn(st["model"]):
                label = r["asl"] if r["recognized"] or r["label"] == NONE else "인식 불가"
                st["history"][-1]["label"] = label + " · " + model_label(st["model"])[4:18]

    def click(self, action, value, wheel=0):
        """A click on something this screen drew. False: not handled (the wheel does nothing here)."""
        if wheel:
            return False
        if action == "model":
            self.switch_model(value)
        elif action == "dtw":
            self.key(ord("d"))
        else:
            self.change_weight(action, value)

    def key(self, k):
        st = self.st
        if k == ord("d") and is_cnn(st["model"]) and not self.busy():
            enabled = not self.models.dtw_check
            if enabled:
                try:
                    self.models.load("ksl")
                except RuntimeError as exc:
                    st["model_note"] = "DTW 사용 불가 (이유는 터미널에)"
                    print(exc)
                    return
            self.models.dtw_check = st["dtw_check"] = enabled
            st["model_note"] = None
            self.rescore_last()
        elif k == ord("k") and not self.busy():
            self.switch_model(st["ksl_model"] if st["model"] == "asl" else "asl")
        elif k == ord("v") and not self.busy():
            self.next_ksl_model()
        elif k == ord(" "):
            if not st["manual"]:
                self.reset()                             # drop any half-cut auto segment
                st["manual"] = True
            else:
                frames = self.manual_frames
                st["manual"] = False
                if len(frames) >= 4:
                    dur = frames[-1][0] - frames[0][0]
                    self.finish({"frames": [f for _, f in frames], "seconds": dur,
                                 "fps": (len(frames) - 1) / dur if dur else 0}, "manual")
        elif k in (ord("-"), ord("=")):
            sign = 1 if k == ord("=") else -1
            if st["model"] == "ksl":                     # 거리 비율: larger = more lenient
                v = round(min(6.0, max(0.5, st["threshold"] + 0.25 * sign)), 2)
            else:
                v = round(min(0.95, max(0.2, st["threshold"] + 0.05 * sign)), 2)
            self.models.set_threshold(st["model"], v)
            st["threshold"] = v
        elif ord("0") <= k <= ord("0") + len(TRUTH_WORDS) and st["last"] is not None:
            st["truth"] = "not_sign" if k == ord("0") else TRUTH_WORDS[k - ord("1")]
            self.check_form()
            self.log.update_last(st["last"], st["truth"])

    def escape(self):
        return False

    def close(self):
        if self.log:
            print(f"saved: {self.log.dir}  ({len(self.log.rows)} results)")


class Capture:
    """예제 촬영: records videos and photos per word and class next to a reference guide, reviews / deletes / re-tags
    them, and adds / renames / deletes classes."""
    title = "예제 촬영"
    cam_size = (1280, 720)                               # asked from the camera for the saved videos
    ANYTIME = ()

    def __init__(self, st, text, extractor, words=None, signer=None, name=None, signers=None):
        """extractor: keypoints.Extractor (each review tracks with its own). words / signer / name / signers:
        capture_options()."""
        self.st, self.text, self.Extractor, self.cam = st, text, extractor, None
        self.words, self.guides, self.loaded, self.secs = list(words or (*WORDS, "you", "name")), {}, False, 0.0
        signers = signers or {}
        self.photo_at = self.photo_due = 0.0             # when the last photo was taken; when PHOTO_GAP allows the next
        self.trainer = Trainer()
        st.update(training=None, wi=0, ci=0, cam_fps=0.0, page=0, review=None, confirm=None, notice=None, classes={}, signer=signer, name=name, signers=signers,
                  signer_ids=sorted(set(known_signers(signers)) | ({signer} if signer else set()), key=lambda k: int(k[4:])))

    def enter(self):
        """First time: make the folders and load the reference guides."""
        if self.loaded:
            return
        words = self.words
        if os.path.isdir(TAKES):                         # words recorded before stay selectable
            words += sorted(d for d in os.listdir(TAKES) if os.path.isdir(f"{TAKES}/{d}") and d not in words)
        self.st["classes"] = load_classes()
        self.make_folders()
        for w in filter(has_guide, words):
            try:
                self.guides[w] = ReferenceGuide(w)
            except (OSError, ValueError, KeyError) as exc:
                print(f"No reference guide for {w}: {exc}")
        self.st["words"] = words
        self.recount()
        self.loaded = True
        print(f"saving to {os.path.abspath(TAKES)}")

    @property
    def word(self):
        return self.words[self.st["wi"]]

    @property
    def cls(self):
        return list(self.st["classes"])[self.st["ci"]]

    @property
    def guide(self):
        """The reference guide of the word; none for an added class (e.g. 무동작), which has no known motion."""
        return self.guides.get(self.word) if self.st["classes"][self.cls] else None

    def make_folders(self):
        for w in self.words:
            for c in self.st["classes"]:
                os.makedirs(f"{TAKES}/{w}/{c}", exist_ok=True)

    def recount(self):
        self.st["counts"] = {w: {c: count_takes(w, c) for c in self.st["classes"]} for w in self.words}
        self.st["log"] = read_log()

    def notice(self, message, col="warn", secs=4.0):
        """A line in the status card for a few seconds (and in the terminal)."""
        self.st["notice"] = (message, time.time() + secs, col)
        print(message)

    def reset(self):
        self.close_review()

    def busy(self):
        return self.cam.recording

    locked = busy

    def shot(self):
        return self.st["review"].frame() if self.st["review"] else None

    def tick(self):
        """Before every redraw."""
        self.st["cam_fps"], self.st["recording"] = self.cam.fps(), self.cam.recording
        self.secs = time.time() - self.cam.rec["t0"] if self.cam.recording else 0

    def step(self, kp, t, size):
        pass                                             # the skeleton is only drawn

    def layout(self, img):
        (_, view_h), cards = capture_boxes(self.text, self.st)
        return CAPTURE_LEFT_W + CAPTURE_PANEL_W, 2 * PAD + view_h + GAP + cards

    def picture(self, size, img, kp):
        st, layout = self.st, self.layout(img)

        def view(scale):
            box, _ = capture_boxes(self.text, st)
            out = draw_capture_view(img, kp, st["mirror"], st["recording"], self.secs, st["review"],
                                    self.guide, scale * view_size(img, box)[2])
            no_picture_warning(out, st, bool(st["review"]) or st["recording"])
            since = time.time() - self.photo_at
            if since < 0.07:                             # a short blink, so photos taken quickly can be told apart
                cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), bgr("fg"), 24)
            if since < 0.6:
                pill(out, 3 * S, 3 * S, f"PHOTO SAVED  {st['counts'][self.word][self.cls][1]}", bgr("ok"))
            t, hits = self.text.canvas(CAPTURE_LEFT_W, layout[1]), []
            y, x0, x1 = PAD + box[1] + GAP, PAD, CAPTURE_LEFT_W - PAD
            half = (x1 - x0 - GAP) // 2
            draw_word_card(t, draw_signer_card(t, y, x0, x0 + half, st, hits) + GAP, x0, x0 + half, st, hits)
            draw_takes_card(t, y, x1 - half, x1, st, hits)
            return left_column(t, out, hits, st)

        return compose(size, layout, self.text, st, view,
                       [(CAPTURE_PANEL_W, lambda h: draw_capture_panel(h, self.text, st))])

    def close_review(self):
        if self.st["review"]:
            self.st["review"].close()
            self.st["review"] = None

    def select(self, wi=None, ci=None):
        self.close_review()
        if wi is not None:
            self.st["wi"] = wi % len(self.words)
        if ci is not None:
            self.st["ci"] = ci % len(self.st["classes"])
        self.st["page"], self.st["confirm"] = 0, None

    def refresh(self):
        self.st["counts"][self.word][self.cls] = count_takes(self.word, self.cls)
        self.st["log"] = read_log()

    def choose_signer(self, value):
        """value: an ID, None (미지정) or "new" (the next free ID). Live: used for the next takes.
        Review: the reviewed take is renamed to that ID (the review keeps playing it)."""
        st = self.st
        if value == "new":
            value = next_signer(st["signer_ids"])
            st["signers"].setdefault(value, "")
            save_signers(st["signers"])
            st["signer_ids"] = sorted(set(st["signer_ids"]) | {value}, key=lambda k: int(k[4:]))
            print(f"새 수어자 번호 {value} (이름은 --signer {int(value[4:])} --name 이름 으로 붙일 수 있어요)")
        name = st["signers"].get(value) or None if value else None
        if st["review"]:
            path = st["review"].path
            self.close_review()                          # Windows cannot rename an open video
            try:
                new = retag_take(path, value, name)
            except OSError as exc:
                print(f"수어자를 바꾸지 못했습니다: {exc}")
                new = path
            st["review"] = open_review(new, self.Extractor)
            self.refresh()
            if new != path:
                print(f"{os.path.basename(path)} -> {os.path.basename(new)}")
        else:
            st["signer"], st["name"] = value, name
            print(f"다음 촬영 수어자: {value or '미지정'}{' (' + name + ')' if name else ''}")

    def click(self, action, value, wheel=0):
        """A click (or the mouse wheel) on something this screen drew. False: not handled, look at the box below it."""
        st = self.st
        if wheel:
            if action == "takes":
                st["page"] = max(0, st["page"] - wheel)
            elif action == "classes":
                self.select(ci=min(max(st["ci"] - wheel, 0), len(st["classes"]) - 1))
            else:
                return False
        elif action in ("takes", "classes"):             # only for the wheel
            return False
        elif action == "photo":
            self.photo()
        elif action == "class_add":
            self.add_class()
        elif action == "class_rename":
            self.rename_class()
        elif action == "class_delete":
            self.delete_class()
        elif action == "train":
            self.train()
        elif action == "signer":
            self.choose_signer(value)
        elif action == "word":
            self.select(wi=value)
        elif action == "class":
            self.select(ci=value)
        elif action == "page":
            st["page"] = max(0, st["page"] + value)
        elif action == "live":
            self.close_review()
        elif action == "play":
            self.close_review()
            st["review"], st["confirm"] = open_review(value, self.Extractor), None
        elif action == "delete":
            if st["confirm"] and st["confirm"][0] == value and st["confirm"][1] > time.time():
                if st["review"] and st["review"].path == value:
                    self.close_review()
                delete_take(value)
                self.refresh()
                st["confirm"] = None
                print(f"deleted {value}")
            else:
                st["confirm"] = (value, time.time() + 3)   # click again within 3 s to delete

    def ask(self, question, *args):
        """ask_text / ask_yes. The window's own clicks are ignored while the question is open."""
        self.st["asking"] = True
        try:
            return question(*args)
        finally:
            self.st["asking"] = False

    def ask_class(self, title, prompt, old=""):
        """A usable class name (asked again with the reason if it is not), or None if cancelled. old: the class that
        is being renamed."""
        typed, problem = old, ""
        while True:
            typed = self.ask(ask_text, title, problem + prompt, typed)
            if typed is None:
                return None
            try:
                return class_name(typed, [c for c in self.st["classes"] if c != old])
            except ValueError as exc:
                problem = f"{exc}\n\n"

    def add_class(self):
        self.close_review()
        name = self.ask_class("클래스 추가", "새 클래스 이름 (예: 무동작)\n모든 단어에 추가됩니다.")
        if name is None:
            return
        self.st["classes"][name] = ""
        save_classes(self.st["classes"])
        self.make_folders()
        self.recount()
        self.select(ci=len(self.st["classes"]) - 1)
        self.notice(f"'{name}' 클래스를 추가했어요", "ok")

    def rename_class(self):
        old, classes = self.cls, self.st["classes"]
        if old == KEEP_CLASS:
            return self.notice(f"{KEEP_CLASS}은 인식 점검에 쓰여서 바꿀 수 없어요")
        self.close_review()                              # Windows cannot rename an open video
        new = self.ask_class("클래스 이름 변경", f"'{old}'의 새 이름\n모든 단어의 폴더와 파일 이름도 같이 바뀝니다.", old)
        if new is None or new == old:
            return
        try:
            rename_class(old, new)
        except OSError as exc:
            print(f"{type(exc).__name__}: {exc}")
            return self.notice("다른 프로그램이 파일을 쓰고 있어 못 바꿨어요")
        self.st["classes"] = {new if c == old else c: base for c, base in classes.items()}
        save_classes(self.st["classes"])
        self.recount()
        self.notice(f"'{old}' → '{new}'", "ok")

    def delete_class(self):
        name, classes = self.cls, self.st["classes"]
        if name == KEEP_CLASS:
            return self.notice(f"{KEEP_CLASS}은 인식 점검에 쓰여서 지울 수 없어요")
        self.close_review()
        self.recount()
        videos, photos = (sum(self.st["counts"][w][name][i] for w in self.words) for i in (0, 1))
        what = (f"모든 단어의 영상 {videos}개, 사진 {photos}장이 목록에서 사라집니다.\n"
                f"파일은 지워지지 않고 {DELETED} 폴더로 옮겨집니다." if videos or photos else "비어 있는 클래스입니다.")
        if not self.ask(ask_yes, "클래스 삭제", f"'{name}' 클래스를 지울까요?\n\n{what}"):
            return
        try:
            dest = delete_class(name)
        except OSError as exc:
            print(f"{type(exc).__name__}: {exc}")
            return self.notice("다른 프로그램이 파일을 쓰고 있어 못 지웠어요")
        self.st["classes"] = {c: base for c, base in classes.items() if c != name}
        save_classes(self.st["classes"])
        self.recount()
        self.select(ci=min(self.st["ci"], len(self.st["classes"]) - 1))
        self.notice(f"'{name}' 클래스를 지웠어요", "ok")
        if dest:
            print(f"옮긴 곳: {os.path.abspath(dest)}")

    def train(self):
        """모델 학습 button: choose the classes that are "not a sign", a name and a note, then train in the background.
        While a training runs, the button stops it."""
        if self.trainer.running:
            if self.ask(ask_yes, "모델 학습", f"학습 중입니다 ({self.st['training']}).\n\n그만둘까요? 이번 학습은 저장되지 않습니다."):
                if self.trainer.stop():                  # else it ended while the question was open: trained() tells
                    self.st["training"] = None
                    self.notice("학습을 그만뒀어요")
            return
        self.close_review()
        self.recount()
        classes = [c for c in self.st["classes"] if c != KEEP_CLASS]
        counts = {c: [sum(self.st["counts"][w][c][i] for w in self.words) for i in (0, 1)] for c in classes}
        on = [sum(counts[c]) > 0 and not self.st["classes"][c] for c in classes]
        name = "_".join(["five_none", *(re.sub("^none_", "", c) for c, o in zip(classes, on) if o)])
        note, problem = "", ""
        while True:
            answer = self.ask(ask_form, "모델 학습", problem + "'수어 아님'으로 가르칠 클래스를 고르세요. 다섯 단어의 정답 자료와 "
                              "함께 학습해서 새 번호의 모델로 저장합니다. 지금 있는 모델은 그대로 남습니다.",
                              [(f"{c}   (영상 {counts[c][0]}, 사진 {counts[c][1]})", o, sum(counts[c]) > 0) for c, o in zip(classes, on)],
                              [("모델 이름 (영어, 숫자, _)", name), ("메모: 왜 학습하는지, 무엇을 바꿨는지 (모델 기록에 남습니다)", note)])
            if answer is None:
                return
            on, (name, note) = answer
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", name):
                break
            problem = "모델 이름은 영어, 숫자, _, - 로 40자까지 쓸 수 있어요.\n\n"
        chosen = [c for c, o in zip(classes, on) if o]
        if not self.give_signer([p for c in chosen for w in self.words for p in list_takes(w, c) if not take_signer(p)]):
            return
        self.trainer.start(name, chosen, note)
        self.st["training"] = self.trainer.text
        self.notice("학습을 시작했어요. 그동안 계속 촬영할 수 있어요", "ok", 6)
        print(f"학습 기록: {os.path.abspath(self.trainer.log)}")

    def give_signer(self, paths):
        """Ask whose takes these are and rename them all to that ID: scoring needs to know. False: cancelled / failed."""
        if not paths:
            return True
        from ksl.add_reference import signer_id
        st, problem = self.st, ""
        known = ", ".join(f"{int(k[4:])} {st['signers'].get(k) or ''}".strip() for k in st["signer_ids"])
        while True:
            typed = self.ask(ask_text, "수어자 번호", f"{problem}수어자 번호가 없는 파일이 {len(paths)}개 있어요. 누가 찍힌 건가요?\n번호를 적으면 "
                             f"이 파일들의 이름에 모두 그 번호가 붙습니다.\n\n지금 있는 번호: {known or '없음'}\n(새로운 사람은 새 번호. "
                             "여러 사람이 섞여 있으면 취소하고 목록에서 하나씩 바꿔 주세요)")
            if typed is None:
                return False
            try:
                signer = signer_id(typed)
            except SystemExit:
                problem = "19 같은 숫자로 적어 주세요.\n\n"
                continue
            if int(signer[4:]) >= FIRST_OWN_SIGNER:
                break
            problem = f"1~{FIRST_OWN_SIGNER - 1}번은 NIA 영상의 수어자예요. {FIRST_OWN_SIGNER}번부터 써 주세요.\n\n"
        if signer not in st["signer_ids"]:
            st["signers"].setdefault(signer, "")
            save_signers(st["signers"])
            st["signer_ids"] = sorted({*st["signer_ids"], signer}, key=lambda k: int(k[4:]))
        try:
            for path in paths:
                retag_take(path, signer, st["signers"].get(signer) or None)
        except OSError as exc:
            print(f"{type(exc).__name__}: {exc}")
            self.notice("파일 이름을 바꾸지 못해 학습을 시작하지 않았어요")
            return False
        finally:
            self.recount()
        return True

    def trained(self):
        """Called for every picture, whichever screen is shown. The new model's folder name once a training ended well."""
        if not self.trainer.running:
            return None
        end = self.trainer.poll()
        self.st["training"] = self.trainer.text if end is None else None
        if end is None:
            return None
        name, last = end
        print(last)
        if name:
            self.notice(f"{model_number(name)[0]}번 모델 완성! 인식 화면에서 V로 고르세요", "ok", 60)
            print(f"달라진 것과 점수: models/{name}/CHANGES.md")
        else:
            self.notice("학습하지 못했어요 (이유는 터미널에)", "rec", 60)
            print(f"자세한 내용: {os.path.abspath(self.trainer.log)}")
        return name

    def new_path(self, suffix):
        tag = f"_{self.st['signer']}" if self.st["signer"] else ""
        return f"{TAKES}/{self.word}/{self.cls}/{self.word}_{self.cls}{tag}_{time.strftime('%Y%m%d_%H%M%S')}{suffix}"

    def photo(self):
        """Save the newest camera picture (not mirrored, without the skeleton): one per key press, however quick."""
        now = time.time()
        if self.photo_due - now > PHOTO_SLACK:
            return
        frame, age = self.cam.frame, now - self.cam.t
        if frame is None or age > 1:                     # the size is being changed, or the camera stopped
            return self.notice("카메라 화면이 아직 없어요. 잠시 뒤에 다시 눌러 주세요")
        self.close_review()
        path = first = self.new_path(PHOTO)
        n = 1
        while os.path.exists(path):                      # names go by the second
            n += 1
            path = f"{first[:-len(PHOTO)]}-{n:02d}{PHOTO}"
        r = save_photo(frame, path, self.word, self.cls, self.st["signer"], self.st["name"])
        self.refresh()
        self.st["page"], self.photo_at = 0, time.time()
        self.photo_due = max(self.photo_due, now) + PHOTO_GAP
        self.notice(f"사진 저장: {self.word}/{self.cls}  {self.st['counts'][self.word][self.cls][1]}장", "ok", 2)
        print(f"saved {r['file']}")

    def start(self):
        if self.cam.frame is None:                       # just switched here: the camera is changing its size
            return self.notice("카메라 화면이 아직 없어요. 잠시 뒤에 다시 눌러 주세요")
        self.close_review()
        self.cam.start(self.new_path(VIDEO), self.guide)
        print(f"REC  {self.word}/{self.cls}")

    def save(self):
        r = append_log(self.cam.stop(), self.word, self.cls, self.st["signer"], self.st["name"])
        self.st["recording"] = False
        if r is None:
            print("too short, not saved")
        else:
            self.refresh()
            self.st["page"] = 0
            print(f"saved {r['file']}  {r['seconds']}s {r['frames']} frames ({r['real_fps']} fps)")

    def key(self, k):
        st = self.st
        if k == ord(" "):
            self.save() if self.cam.recording else self.start()
        elif self.cam.recording:
            return                                       # word / class / signer are fixed while recording
        elif k == ord("t"):
            self.photo()
        elif k == ord("p"):
            options = [None] + st["signer_ids"]
            cur = take_signer(st["review"].path) if st["review"] else st["signer"]
            self.choose_signer(options[(options.index(cur) + 1) % len(options)] if cur in options else None)
        elif k in (KEY_LEFT, ord("a")):
            self.select(wi=st["wi"] - 1)
        elif k in (KEY_RIGHT, ord("d")):
            self.select(wi=st["wi"] + 1)
        elif k in (KEY_UP, ord("w")):
            self.select(ci=st["ci"] - 1)
        elif k in (KEY_DOWN, ord("s")):
            self.select(ci=st["ci"] + 1)
        elif ord("1") <= k <= ord("9") and k - ord("1") < len(st["classes"]):
            self.select(ci=k - ord("1"))

    def escape(self):
        """Esc closes a review first. True: it did."""
        open_ = bool(self.st["review"])
        self.close_review()
        return open_

    def close(self):
        if self.cam.recording:                           # window closed mid-take: keep what was recorded
            self.save()
        self.close_review()
        if self.trainer.running:
            print(f"학습은 창을 닫아도 계속됩니다 (끝나면 models/ 에 저장). 진행 상황: {os.path.abspath(self.trainer.log)}")


def live(src, cams, forced_unmirror=None, model=None, mode="recognize", capture=None):
    """The window. src: camera number or URL. cams: cameras.find_cameras(). forced_unmirror: --unmirror / --no-unmirror.
    model: see Recognition. mode: the screen to start with, "recognize" or "capture". capture: capture_options()."""
    from keypoints import Extractor
    settings, text = load_cam_settings(), Text()
    st = {"mode": mode, "mode_failed": None, "mirror": True, "recording": False, "fps": 0.0, "kp_fps": 0.0, "cams": cams, "cam_src": src,
          "unmirror": False, "switch": None, "hits": [], "view_w": 0, "scale": 1.0, "origin": (0, 0), "asking": False}
    screens = {"recognize": Recognition(st, text, model), "capture": Capture(st, text, Extractor, **(capture or {}))}
    screen = screens[mode]
    screen.enter()

    def open_camera(src_):
        nonlocal cam
        on = (forced_unmirror if forced_unmirror is not None
              else bool(settings.get(camera_key(src_, st["cams"]), {}).get("unmirror", False)))
        cam = Camera(src_, on, screen.cam_size)
        st["cam_src"], st["unmirror"] = src_, on
        for s in screens.values():
            s.cam = cam
        print(f"camera {src_}  좌우 보정 {'on' if on else 'off'}")

    cam = None
    open_camera(src)
    times, kp_times, n, events = deque(maxlen=30), deque(maxlen=30), -1, []
    win = "sign demo (q: quit)"
    dpi_aware()
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)   # the picture fills it exactly (compose)
    aspect = AspectLock(win)                             # dragging an edge keeps the picture's ratio
    no_ime(win)
    fitted = img = kp = None                             # layout size the window was fitted to; newest frame
    scales, scale = {}, None                             # each screen comes back at the scale it was left with
    cv2.setMouseCallback(win, lambda ev, x, y, flags, _: events.append((ev, x, y, flags))
                         if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEWHEEL) and not st["asking"] else None)

    def redraw(label=None):
        size = client_size(win)
        if size and img is not None:                     # not minimized
            picture = screen.picture(size, img, kp)
            if label:
                pill(picture, 3 * S, 7 * S, label, bgr("warn"))
            cv2.imshow(win, picture)

    aspect.on_size = redraw                              # sharp while an edge is being dragged, too

    def toggle_unmirror():
        """좌우 보정 on/off for the current camera, remembered under its name (shared with the app)."""
        cam.unmirror = st["unmirror"] = not cam.unmirror
        name = camera_key(st["cam_src"], st["cams"])
        settings[name] = {"unmirror": cam.unmirror}
        save_cam_settings(settings)
        print(f"좌우 보정 {'on' if cam.unmirror else 'off'} for {name}")

    def switch_camera(target):
        """Reopen: target = a camera number or "rescan" (look again). Falls back to the previous camera."""
        old = st["cam_src"]
        cam.close()                                      # DirectShow cannot open the same camera twice
        if target == "rescan":
            st["cams"] = find_cameras()
            print_cameras(st["cams"])
            known = [c["index"] for c in st["cams"] if c["ok"]]
            target = old if old in known or not isinstance(old, int) else default_camera(st["cams"])
        for src_ in dict.fromkeys(x for x in (target, old) if x is not None):
            try:
                return open_camera(src_)
            except SystemExit as exc:
                print(exc)
        raise SystemExit("카메라를 열 수 없습니다.")

    def switch_mode(name):
        """The other screen. Not during a manual recording / a take. One that cannot open leaves the current one."""
        nonlocal screen, scale
        new = screens[name]
        if new is screen or screen.locked():
            return
        if not new.loaded:                               # the first DTW load takes a few seconds
            redraw("LOADING - please wait")
            cv2.waitKey(1)
        try:
            new.enter()
        except (Exception, SystemExit) as exc:           # e.g. no torch / models on a PC used only for recording
            st["mode_failed"] = name
            print(f"{new.title} 화면을 열 수 없습니다 ({type(exc).__name__}): {exc}")
            return
        screen.reset()
        scales[st["mode"]] = st["scale"]
        scale = scales.get(name)
        if scale is None and fitted:                     # first visit: the window stays as high as it is
            scale = st["scale"] * fitted[1] / new.layout(img)[1]
        screen, st["mode"], st["mode_failed"], st["recording"] = new, name, None, False
        cam.request(new.cam_size)
        redraw()                                         # the new panel now; the camera may need a moment
        cv2.waitKey(1)
        print(f"화면: {new.title}")

    def click(ev, x, y, flags):
        wheel = (1 if flags > 0 else -1) if ev == cv2.EVENT_MOUSEWHEEL else 0
        x, y = to_layout(st, x, y)
        for x0, y0, x1, y1, action, value in st["hits"]:
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            if action in ("mode", "camera", "unmirror"):
                if wheel:
                    continue
                if action == "mode":
                    switch_mode(value)
                elif not screen.busy():
                    if action == "camera":
                        st["switch"] = value             # done in the main loop (the camera is reopened there)
                    else:
                        toggle_unmirror()
            elif screen.busy() and not wheel and action not in screen.ANYTIME:
                return
            elif screen.click(action, value, wheel) is False:
                continue
            return

    with Tracker() as tracker:
        watched = None                                   # what the tracker follows
        while True:
            if st["switch"] is not None and not screen.busy():
                target, st["switch"] = st["switch"], None
                if target != st["cam_src"]:
                    screen.reset()
                    switch_camera(target)
            shot = screen.shot()                         # a take being reviewed (it extracts its own keypoints)
            source = None if shot else (cam, cam.unmirror, screen)
            if source != watched:
                tracker.watch(source and cam)
                watched, n = source, -1
                times.clear()
                kp_times.clear()
            if shot:
                (img, kp), t = shot, time.time()
            else:
                img, t, n = cam.read(n)
                for result in tracker.take():
                    screen.step(*result)
                    kp_times.append(result[1])
                kp = tracker.kp or NO_KP
            times.append(t)
            st["fps"], st["kp_fps"] = rate(times), rate(kp_times)
            screen.tick()
            new = screens["capture"].trained()
            if new and screens["recognize"].loaded:
                screens["recognize"].new_model(new)
            layout = screen.layout(img)
            if layout != fitted:                         # first frame, another picture size, screen, or DTW panel on / off
                aspect.ratio = layout[0] / layout[1]
                if fit_window(win, *layout, scale=(scale or st["scale"]) if fitted else None):   # maximized: once restored
                    fitted, scale = layout, None
                    now = client_size(win)
                    aspect.min_w = min(round(layout[0] * MIN_SCALE), now[0] if now else layout[0])
            redraw()
            k = cv2.waitKeyEx(1)
            while events:
                click(*events.pop(0))
            if k == 27 and screen.escape():
                continue
            if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == KEY_TAB:
                switch_mode("capture" if st["mode"] == "recognize" else "recognize")
            elif k == ord("f"):
                st["mirror"] = not st["mirror"]
            elif k in (ord("m"), ord("c")):
                order = [c["index"] for c in st["cams"] if c["ok"]]
                if screen.busy():
                    pass
                elif k == ord("m"):
                    toggle_unmirror()
                elif order:
                    cur = order.index(st["cam_src"]) if st["cam_src"] in order else -1
                    st["switch"] = order[(cur + 1) % len(order)]
            elif k >= 0:
                screen.key(k)
    for s in screens.values():
        s.close()
    cam.close()
    cv2.destroyAllWindows()


def start_model(args):
    """Start with the highest numbered KSL model, or DTW if none is trained."""
    if "--ksl-model" not in args:
        if "--asl" in args:
            return "asl"
        return max(find_ksl_models(), key=lambda name: model_number(name)[0] or 0, default="ksl")
    i = args.index("--ksl-model") + 1
    names = list(find_ksl_models())
    name = args[i] if i < len(args) else ""
    if name.lower() == "dtw":
        return "ksl"
    match = [n for n in ("ksl", *names) if name and name in (n, str(model_number(n)[0]), model_number(n)[1])]
    if len(match) != 1:                                  # two PCs can give the same number: then the name decides
        raise SystemExit(f"KSL 모델을 {'하나로 정할' if match else '찾을'} 수 없습니다: {name or '(이름 없음)'}\n"
                         f"고를 수 있는 모델: {', '.join(['1 (DTW)', *names])}")
    return match[0]


def start_mode(args):
    """The screen to start with: 촬영 with --capture or any option that only means something there."""
    return "capture" if {"--capture", "--words", "--signer", "--name"} & set(args) else "recognize"


def capture_options(args):
    """--words / --signer / --name -> the arguments of Capture. A new signer number / name pair is saved."""
    def values(flag, example):
        i = args.index(flag) + 1
        found = list(itertools.takewhile(lambda a: not a.startswith("--"), args[i:]))
        if not found:
            raise SystemExit(f"{flag} 뒤에 값을 주세요 (예: {flag} {example})")
        return found

    words = values("--words", "you thanks") if "--words" in args else None
    signers = load_signers()
    signer, name, save = resolve_signer(values("--signer", "19")[0] if "--signer" in args else None,
                                        values("--name", "홍길동")[0] if "--name" in args else None, signers)
    if save is not None:
        signers = save
        save_signers(signers)
    if signer:
        print(f"수어자 {signer}{' (' + name + ')' if name else ''}: 번호를 파일 이름에 붙여 저장합니다 (이름은 이 PC에만)")
    return {"words": words, "signer": signer, "name": name, "signers": signers}


def main(args):
    os.chdir(ROOT)                                        # data/example paths are relative
    model = start_model(args)                             # a wrong name stops before the cameras open
    if "--simulate" in args:
        lines = [float(a) for a in args if a.replace(".", "", 1).isdigit()] or [RAISE_LINE]
        for v in lines:
            simulate(v)
        return
    capture = capture_options(args) if "--list" not in args else None
    print("카메라 찾는 중...")
    cams = find_cameras()
    print_cameras(cams)
    if "--list" in args:
        return
    if "--cam" in args:                                  # chosen by hand: a number or a URL
        src = args[args.index("--cam") + 1]
        src = int(src) if src.isdigit() else src
    else:                                                # first camera with a real picture
        src = default_camera(cams)
        if src is None:
            raise SystemExit("연결된 카메라가 없습니다. 웹캠을 연결하거나 --cam <번호|URL> 로 지정하세요.")
    forced = True if "--unmirror" in args else False if "--no-unmirror" in args else None
    live(src, cams, forced, model, start_mode(args), capture)


if __name__ == "__main__":
    main(sys.argv[1:])
    # Everything is saved and released here. A camera that did not answer the probe (cameras.find_cameras) can
    # still block in a background thread for ~20 s and would hold the process open, so exit right away.
    sys.stdout.flush()
    os._exit(0)
