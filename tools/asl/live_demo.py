"""실시간 데모: 웹캠 / 휴대폰 카메라 -> 수어 인식. 두 가지 모드 (k 또는 패널 클릭으로 전환, 기본 KSL):
    ASL  학습된 모델 models/en_v3 (5단어 + none 거절, infer.Recognizer: infer.py와 같은 전처리 + 모델)
    KSL  학습 없는 DTW 최근접 단어 (tools/ksl/recognize_dtw.DTWRecognizer: KSL 정답 25개와 DTW 비교)
         data/morpheme과 output/keypoints/kr_* (tools/ksl/prepare_reference.py)가 있어야 한다.
         KSL은 모델을 고를 수 있다 (v 또는 패널 클릭): DTW, 그리고 학습한 CNN (tools/ksl/cnn_baseline.py).
         번호는 학습한 순서다: 1 = DTW, 2부터 models/ksl_<번호>_<이름>/model.pt. cnn_baseline.py로 학습하면 다음 번호로
         저장되고, v를 누르면 목록에 나온다. --none으로 학습한 CNN은 준비 동작 등을 "수어 아님"으로
         답하고, 그렇지 않은 CNN은 항상 배운 단어 중 하나를 고른다.
         1등 점수가 기준값(CNN_THRESHOLD, 임시값) 미만일 때만 인식 불가로 보인다.

프레임마다: keypoints.Extractor (학습과 같은 MediaPipe 설정) -> Segmenter (스트림에서 수어 하나씩 잘라냄)
-> 현재 모드의 인식기. 두 모드는 같은 Segmenter, 같은 키포인트를 쓴다.

결과 표시:
    ASL  신뢰도 (모델 확률). 기준값 이상이면 인식, 막대 = 단어별 확률
    KSL  거리 비율 (= DTW 거리 / 그 단어 정답끼리의 거리). 기준값 이하이고 2등과 차이가 충분하면 인식,
         막대 = 가까운 정도 (1등 거리 / 그 단어 거리), 숫자 = 단어별 DTW 거리 (작을수록 가까움)

KSL 단어별 가중치 (KSL 모드에서 창 오른쪽 끝 패널):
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
      - 손 내림: END_SEC 동안 올라간 손이 없으면, 마지막으로 손이 올라가 있던 프레임에서 끝난다 (내리는 동작 제외).
    너무 짧으면 (< MIN_SEC) 무시하고, MAX_SEC보다 길면 잘라낸다.
    손 멈춤 / MAX_SEC로 끝난 뒤에는 손을 선 아래로 내려야 다음 수어가 시작된다 (같은 동작이 반복 인식되지 않게).
    기준값은 2026-12-09 live 로그(KSL seg_*.json 81개, ~10 fps)로 정했다: 멈춰 있을 때 손목 범위 < 0.1, 동작 중 > 0.3
    (0.4초). 이 값으로 다시 잘랐을 때 1등 단어가 79/81개 그대로이고, 손을 들고 기다려 4초에 끊기던 동작은 ~1.6초에 끝난다.
패널의 "멈춤" 게이지가 차면 (STILL_SEC) 결과가 나온다. 오른쪽 숫자는 시작 후 시간 / MAX_SEC.
손을 낮게 내려두면 (책상, 무릎) 아무것도 시작되지 않으니, 수어 사이에는 손을 선 아래에 둔다.

휴대폰을 웹캠으로 쓰기 (Windows):
    Iriun Webcam  휴대폰에 "Iriun Webcam", PC에 Iriun Webcam 클라이언트를 설치하고 같은 Wi-Fi (또는 USB)로 연결.
                  그러면 휴대폰이 일반 웹캠으로 보인다: 번호는 --list로 확인.
    DroidCam      휴대폰에 DroidCam, PC에 DroidCam Client를 설치하고 연결 (Wi-Fi IP 또는 USB),
                  그 웹캠 번호를 쓰거나 (--list), 클라이언트 없이:  --cam http://<phone IP>:4747/video
    휴대폰은 가슴 높이에 두고, 상반신 + 들어 올린 두 손이 다 보이게, 정면 조명, 단순한 배경.

카메라 선택 (tools/cameras.py, tools/ksl/ksl_capture.py와 같은 코드):
    시작할 때 연결된 카메라를 모두 확인해서 (USB / 노트북 웹캠, Iriun, DroidCam, ...), --cam이 없으면 실제 화면이
    나오는 첫 카메라를 연다. 휴대폰이 연결 안 된 Iriun처럼 검은 / 정지 화면만 주는 카메라는 건너뛴다.
    오른쪽 패널의 "카메라" 카드에서 클릭 (또는 c)으로 바꾸고, "다시 찾기"로 새로 꽂은 카메라를 찾는다.
    다른 프로그램(Chrome 탭, Discord 등)이 쓰고 있는 카메라는 "사용 불가"로 표시된다.

왼손 / 오른손 (좌우 보정):
    모델은 반전되지 않은 영상이 필요하다 (keypoints.py: 사람의 오른손 = MediaPipe "right_hand").
    휴대폰 앱처럼 좌우 반전된 영상을 주는 카메라는 "좌우 보정"(m 또는 클릭)을 켠다: 프레임을 읽자마자 되돌린 뒤
    MediaPipe에 넣는다. 카메라 이름별로 data/camera_settings.json에 기억된다 (기본 꺼짐, ksl_capture.py와 공유).
    확인 방법: 오른손을 들었을 때 빨간 "R"이 그 손에 붙어야 한다. "L"이 붙으면 m을 누른다.
    f(거울 보기)는 창에 보이는 방향만 바꾼다. 인식, R / L 라벨, 저장되는 키포인트는 바뀌지 않는다.

사용법:
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py                   # 화면이 나오는 첫 카메라, KSL 모드 + 가중치 패널
                                                                        # (VS Code 실행 버튼도 같음. KSL을 못 쓰면 ASL로 시작)
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --asl             # ASL 모드로 시작
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --ksl-model 3   # 3번 KSL 모델로 시작 (폴더 이름도 가능)
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --list            # 카메라 번호, 이름, 화면 유무 확인
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --cam 1           # 카메라 번호 지정; URL도 가능
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --unmirror        # 좌우 보정 강제 켜기 (--no-unmirror: 끄기)
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --simulate        # test 분할로 Segmenter를 오프라인 점검

창 크기: 모서리를 끌면 가로세로 비율이 유지된다. 글자는 창 크기에 맞는 글꼴로 매번 새로 그려서 줄여도 흐려지지 않는다.
    글자를 읽을 수 있는 크기(MIN_SCALE)보다 작게는 줄어들지 않는다. 최대화하면 남는 곳은 배경색으로 채운다.

키:
    q / Esc  종료        f  거울 보기 켜기/끄기 (화면만)      space  수동 녹화 시작/종료 (자동 자르기 무시)
    c  다음 카메라       m  좌우 보정 켜기/끄기 (인식에 쓰는 영상)     k  ASL / KSL 모드 전환
    1..6  마지막 결과에서 실제로 한 수어 (1 hello 2 no 3 what 4 yes 5 you 6 name)   0  수어가 아니었음
    - / =  기준값 (ASL 신뢰도 -0.05 / +0.05, KSL 거리 비율 -0.25 / +0.25)

출력 ("인식 불가" 기준값을 나중에 조정하기 위함): output/live/<date_time>/
    log.csv     결과마다 한 줄: time, model (asl / ksl = DTW / CNN 폴더 이름), prediction, confidence (KSL은 거리 비율), margin (KSL),
                단어별 값 (ASL 확률 / KSL DTW 거리), frames, seconds, fps, mode, truth (키 0-6)
                mode: auto-still (손 멈춤) / auto-lower (손 내림) / auto-max (최대 시간) / manual (Space)
    seg_NNN.json  잘라낸 수어 하나하나의 키포인트 (keypoints.py 형식), 나중에 다른 모델로 다시 돌려볼 수 있음
"""
import csv
import glob
import json
import os
import re
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "tools", "asl"), os.path.join(ROOT, "tools")]
from cameras import (camera_key, default_camera, find_cameras, load_cam_settings,  # noqa: E402
                     print_cameras, save_cam_settings)
from demo_window import AspectLock, client_size, dpi_aware, fit_window  # noqa: E402

WORDS = ("hello", "no", "what", "yes", "you")     # 표현 ID 0..4, 키 1..5 (ASL / KSL 공통)
TRUTH_WORDS = WORDS + ("name",)                   # 정답 기록 키 1..6 (이름은 KSL CNN만 배운 단어)
MODELS = {"asl": "ASL · 학습 모델 en_v3", "ksl": "KSL · DTW (학습 없음)"}
CNN_THRESHOLD = 0.5       # 임시값: 점수가 정답 확률로 보정되지 않음 (cnn_baseline.py). - / = 로 조절
NONE, NOT_SIGN = "none", "수어 아님"               # the "not a sign" class of a CNN trained with --none, and its name
SHOWN_KSL = 6             # KSL model chips drawn at once; v still goes through all of them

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


class Segmenter:
    """push(t, kp_frame) per frame -> a finished segment dict or None. See the module docstring."""

    def __init__(self, raise_line=RAISE_LINE, pre=PRE_SEC, back=BACK_SEC, end=END_SEC, min_sec=MIN_SEC,
                 max_sec=MAX_SEC, still_sec=STILL_SEC, still_range=STILL_RANGE, still_min=STILL_MIN_SEC, line_frac=None):
        self.raise_line, self.pre, self.back, self.end, self.min, self.max = raise_line, pre, back, end, min_sec, max_sec
        self.still_sec, self.still_range, self.still_min = still_sec, still_range, still_min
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
            wrists = {h: (kp[h][0][0] / sw, kp[h][0][1] / sw) for h in HANDS if kp[h] and kp[h][0][1] < line}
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
            if m["split"] == "test"]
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
            r = rec.predict_keypoints(to_kp(s["frames"], s["fps"]), trimmed=True)
            ok += r["label"] == m["word"]
            if r["label"] != m["word"]:
                wrong.append((m["video"], m["word"], f"-> {r['label']} {r['confidence']:.3f}, {len(segs)} segs"))
        name = "original fps" if target_fps is None else f"thinned to {target_fps} fps"
        print(f"raise line {raise_line}  {name:18s} {ok}/{len(meta)} correct, {miss} without a segment")
        for w in wrong:
            print("   ", *w)


# ---------------------------------------------------------------- live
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
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if self.unmirror:
                f = cv2.flip(f, 1)
            with self.lock:
                self.frame, self.t, self.n = f, time.time(), self.n + 1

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
WEIGHT_W = 320            # KSL 단어별 가중치 panel (KSL mode only), right of the main panel
WEIGHT_STEP = 0.25
MIN_H = 1040              # the panel needs this height; smaller camera images are padded below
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


def no_picture_warning(view, st, busy):
    """Banner on the camera image when the current camera gave no live picture when it was checked."""
    cur = next((c for c in st["cams"] if c["index"] == st["cam_src"]), None)
    if cur is not None and not cur["live"] and not busy:
        pill(view, 3 * S, 3 * S, "NO PICTURE from this camera - pick another one (c) or 'rescan' in the panel",
             bgr("warn"))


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


def draw_model_card(t, y, x0, x1, st, hits):
    """인식 모델 card: ASL / KSL (click or k), then one chip per KSL model, two per row (click or v): DTW + every
    trained model found. A model that failed to load shows why, in amber text."""
    ix0, ix1 = x0 + CARD_PAD, x1 - CARD_PAD
    cap_h = t.height("caption")
    chip_h = cap_h + S
    note = st.get("model_note")
    ksl = ["ksl", *st["ksl_models"]]
    k = ksl.index(st["ksl_model"]) if st["ksl_model"] in ksl else 0
    first = max(0, min(k - SHOWN_KSL + 1, len(ksl) - SHOWN_KSL)) if k >= SHOWN_KSL else 0
    shown = ksl[first:first + SHOWN_KSL]
    title = "KSL 모델  (클릭 또는 v)" + (f"  {k + 1} / {len(ksl)}" if len(ksl) > SHOWN_KSL else "")
    if len(ksl) == 1:
        note = note or "학습한 KSL 모델 없음 (models/ksl_번호_이름)"
    rows = (len(shown) + 1) // 2
    card_h = (2 * CARD_PAD + 2 * (cap_h + S // 2) + chip_h + S + rows * (chip_h + S // 2) - S // 2
              + (S // 2 + cap_h if note else 0))
    t.box(x0, y, x1, y + card_h)
    t.text(ix0, y + CARD_PAD, "인식 모델  (클릭 또는 k)", "caption", "muted")
    yy, cx = y + CARD_PAD + cap_h + S // 2, ix0
    cw = (ix1 - ix0 - S // 2) // 2
    for key, label in (("asl", "ASL · en_v3"), (st["ksl_model"], "KSL")):
        sel = key == st["model"]
        t.box(cx, yy, cx + cw, yy + chip_h, fill="track" if sel else None, outline=None if sel else "line",
              r=chip_h // 2)
        t.text(cx + cw // 2, yy + chip_h // 2, label, "caption", "fg" if sel else "muted", bold=sel, anchor="mm")
        hits.append((cx, yy, cx + cw, yy + chip_h, "model", key))
        cx += cw + S // 2
    yy += chip_h + S
    t.text(ix0, yy, title, "caption", "muted")
    yy += cap_h + S // 2
    for i, key in enumerate(shown):
        cx = ix0 + (i % 2) * (cw + S // 2)
        sel = key == st["ksl_model"]
        used = sel and st["model"] == key
        t.box(cx, yy, cx + cw, yy + chip_h, fill="track" if used else None, outline=None if used else "line",
              r=chip_h // 2)
        label = shorten(t, model_label(key)[4:], t.font(FS["caption"], sel), cw - 2 * S)
        t.text(cx + cw // 2, yy + chip_h // 2, label, "caption", "fg" if sel else "muted", bold=sel, anchor="mm")
        hits.append((cx, yy, cx + cw, yy + chip_h, "model", key))
        if i % 2 or i == len(shown) - 1:
            yy += chip_h + S // 2
    if note:
        t.text(ix0, yy, note, "caption", "warn" if st.get("model_note") else "muted")
    return y + card_h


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
    return {"id": r["id"], "label": r["label"], "asl": r["label"].upper(), "confidence": r["ratio"],
            "recognized": r["recognized"], "margin": r["margin"], "model": "ksl", "nearest": r["nearest"],
            "probs": {w: (d[r["label"]] / d[w] if d[w] > 0 else 1.0) for w in WORDS if w in d},
            "values": {w: d[w] for w in WORDS if w in d},
            "reason": r.get("reason"), "background_distance": r.get("background_distance")}


def cnn_result(r, name, threshold):
    """cnn_baseline.Recognizer result -> the dict the panel / log use. confidence = the model's top score."""
    if r["label"] is None:
        return {"id": None, "label": None, "asl": None, "confidence": 0.0, "recognized": False, "probs": {},
                "model": name, "reason": r.get("reason", "")}
    order = [w for w in TRUTH_WORDS if w in r["probs"]] + [w for w in r["probs"] if w not in TRUTH_WORDS]
    conf = r["probs"][r["label"]]
    return {"id": None, "label": r["label"], "asl": NOT_SIGN if r["label"] == NONE else r["label"].upper(),
            "confidence": conf, "recognized": r["label"] != NONE and conf >= threshold, "probs": {w: r["probs"][w] for w in order}, "model": name}


def draw_view(img, kp, seg, mirror, recording, manual, scale=1.0):
    """Camera image at `scale` with the skeleton and labels drawn on it afterwards, so those are never resized."""
    from make_en_overlay import COL_LEFT, COL_POSE, COL_RIGHT, HAND_PAIRS, POSE_PAIRS, draw_part
    size = (round(img.shape[1] * scale), round(img.shape[0] * scale))
    view = (img.copy() if size == img.shape[1::-1]
            else cv2.resize(img, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR))
    draw_part(view, kp["pose"], POSE_PAIRS, COL_POSE, scale, 0, 0, thick=2, dots=False)
    draw_part(view, kp["left_hand"], HAND_PAIRS, COL_LEFT, scale, 0, 0, thick=2)
    draw_part(view, kp["right_hand"], HAND_PAIRS, COL_RIGHT, scale, 0, 0, thick=2)
    ly = seg.line_y()
    if ly is not None and 0 < ly * scale < view.shape[0]:
        dashed(view, int(ly * scale), bgr("warn"))
    if mirror:
        view = cv2.flip(view, 1)
    w = view.shape[1]
    for part, name, col in (("left_hand", "L", COL_LEFT), ("right_hand", "R", COL_RIGHT)):
        if kp[part]:                                   # badge under the wrist: white letter on the hand colour
            x, y = (v * scale for v in kp[part][0][:2])
            cx, cy = int(w - x if mirror else x), int(y) + 3 * S
            cv2.circle(view, (cx, cy), 14, col, -1, cv2.LINE_AA)
            cv2.putText(view, name, (cx - 7, cy + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    if recording:
        cv2.rectangle(view, (0, 0), (w - 1, view.shape[0] - 1), bgr("rec"), 4)
        pill(view, 2 * S, 2 * S, "MANUAL REC" if manual else "REC - pause briefly to finish", bgr("rec"))
    return view


def picture_size(img, model):
    """(width, height) of the whole window picture in layout units: camera, panel and (DTW) the weights panel."""
    return img.shape[1] + PANEL_W + (WEIGHT_W if model == "ksl" else 0), max(img.shape[0], MIN_H)


def draw_picture(size, img, kp, seg, text, st, rec=None):
    """The whole window at exactly `size` (w, h) px, so the window never stretches it. If the window has another
    shape (maximized), the picture is centred. Sets st["scale"] / st["origin"] for to_layout()."""
    lw, lh = picture_size(img, st["model"])
    s = text.scale = min(size[0] / lw, size[1] / lh)
    busy = st["recording"] or st["manual"]
    view = draw_view(img, kp, seg, st["mirror"], busy, st["manual"], s)
    no_picture_warning(view, st, busy)
    st["view_w"] = img.shape[1]
    parts = [(0, view), (img.shape[1], draw_panel(lh, text, st))]
    if st["model"] == "ksl":
        parts.append((img.shape[1] + PANEL_W, draw_weights_panel(lh, text, st, rec)))
    out = np.full((size[1], size[0], 3), bgr("bg"), np.uint8)
    ox, oy = int((size[0] - lw * s) / 2), int((size[1] - lh * s) / 2)
    st["scale"], st["origin"] = s, (ox, oy)
    for x, part in parts:
        x = ox + round(x * s)
        part = part[:size[1] - oy, :size[0] - x]           # rounding can make a part 1 px too large
        out[oy:oy + part.shape[0], x:x + part.shape[1]] = part
    return out


def to_layout(st, x, y):
    """Window px -> layout units (what st["hits"] uses, x from the left edge of the main panel)."""
    return (x - st["origin"][0]) / st["scale"] - st["view_w"], (y - st["origin"][1]) / st["scale"]


def draw_panel(h, text, st):
    t = text.canvas(PANEL_W, h)
    x0, x1 = PAD, PANEL_W - PAD                         # card edges
    ix0, ix1 = x0 + CARD_PAD, x1 - CARD_PAD             # content edges inside cards
    y = PAD

    # status: dot + state, fps right-aligned, hint below
    busy = st["recording"] or st["manual"]
    state = "수동 녹화 중" if st["manual"] else "인식 중" if st["recording"] else "대기 중"
    hint = ("Space를 다시 누르면 끝" if st["manual"]
            else "동작이 끝나면 잠깐 멈추세요 (손을 내려도 돼요)" if st["recording"]
            else "손을 점선 아래로 내렸다가 다음 동작" if st.get("waiting")
            else "손을 점선 위로 올리면 시작")
    lh = t.height("title", True)
    t.d.ellipse((x0, y + lh // 2 - 5, x0 + 10, y + lh // 2 + 5), fill=C["rec" if busy else "muted"])
    t.text(x0 + 2 * S, y, state, "title", "fg", True)
    t.text(x1, y + 2, f"{st['fps']:.0f} fps", "caption", "muted", anchor="ra")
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

    hits = st["hits"] = []
    y = draw_camera_card(t, y, x0, x1, st, hits) + GAP
    y = draw_model_card(t, y, x0, x1, st, hits) + GAP

    # result card
    r = st["last"]
    top = y
    y += CARD_PAD
    rows = r["probs"] if r and r["label"] else {}
    ksl = st["model"] == "ksl"
    card_h = (CARD_PAD * 2 + t.height("caption") + S + t.height("result", True) + S + t.height("body")
              + (GAP + len(rows) * 3 * S - S if rows else 0) + (2 * S + t.height("caption") if st["truth"] else 0))
    t.box(x0, top, x1, top + card_h)
    t.text(ix0, y, "결과", "caption", "muted")
    t.text(ix1, y, f"기준 거리 비율 ≤ {st['threshold']:.2f}" if ksl else f"기준 {st['threshold']:.2f}",
           "caption", "muted", anchor="ra")
    y += t.height("caption") + S
    if r is None:
        big, col, sub = "—", "muted", "아직 인식한 동작이 없어요"
    elif r["label"] is None:
        big, col, sub = "인식 불가", "warn", "손이나 어깨가 보이지 않았어요"
    else:
        score = (f"거리 비율 {r['confidence']:.2f} · 2등과 차이 {r['margin']:.0%}" if r.get("model") == "ksl"
                 else f"신뢰도 {r['confidence']:.2f}")
        if r["recognized"]:
            big, col, sub = r["asl"], "ok", score
        elif r["label"] == NONE:
            big, col, sub = NOT_SIGN, "muted", f"{score} · 배운 단어가 아닌 동작"
        else:
            big, col, sub = "인식 불가", "warn", f"{score} · 가장 가까운 {r['asl']}"
    t.text(ix0, y, big, "result", col, True)
    y += t.height("result", True) + S
    size = "body" if t.d.textlength(sub, t.font(FS["body"])) <= ix1 - ix0 else "caption"
    t.text(ix0, y, shorten(t, sub, t.font(FS[size]), ix1 - ix0), size, "fg")
    y += t.height("body")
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

    # history card: as many recent rows as fit above the shortcuts
    row_h = 3 * S
    top = y
    keys = [("1–6", "정답 (0 수어 아님)"), ("Space", "수동 녹화"), ("- / =", "기준값"),
            ("F", "거울 보기" + (" 켬" if st["mirror"] else " 끔")), ("M", "좌우 보정" + (" 켬" if st["unmirror"] else " 끔")),
            ("C", "카메라 바꾸기"), ("K", "ASL / KSL"), ("V", "KSL 모델"), ("Q", "종료")]
    keys = [k for k in keys if k[0] != "C"]               # c is written on the camera card
    key_rows = (len(keys) + 1) // 2
    foot = h - PAD - key_rows * 4 * S - GAP              # top of the shortcut divider
    fit = (foot - GAP - top - CARD_PAD * 2 - t.height("caption")) // row_h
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

    # shortcuts: keycap + description, 2 columns, pinned to the bottom
    row_h = 4 * S
    y = foot + GAP
    t.d.line((x0, y - GAP, x1, y - GAP), fill=C["line"], width=1)
    col_w = (x1 - x0) // 2
    for k, (key, desc) in enumerate(keys):
        cx, cy = x0 + (k % 2) * col_w, y + (k // 2) * row_h
        kw = int(t.font(FS["caption"], True).getlength(key)) + 2 * S
        t.box(cx, cy, cx + kw, cy + 3 * S, "track", "line", r=6)
        t.text(cx + kw // 2, cy + 3 * S // 2, key, "caption", "fg", True, anchor="mm")
        t.text(cx + kw + S, cy + 3 * S // 2, desc, "caption", "muted", anchor="lm")
    return t.bgr()


class Log:
    FIELDS = ["n", "time", "model", "label", "asl", "confidence", "margin", "recognized", "threshold", "frames",
              "seconds", "fps", "mode", "truth", "hello", "no", "what", "yes", "you", "name", "none", "keypoints"]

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
        self.save()

    def set_truth(self, truth):
        if self.rows:
            self.rows[-1]["truth"] = truth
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
        self.paths = find_ksl_models()

    def rescan(self):
        self.paths = find_ksl_models()
        return list(self.paths)

    def load(self, name):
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
                    rec = DTWRecognizer()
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
            return rec.predict_keypoints(kp, trimmed=True) | {"model": "asl"}
        if is_cnn(name):
            try:
                r = rec.predict_keypoints(kp, trimmed=True)
            except ValueError as exc:                    # no shoulders in the clip
                r = {"label": None, "reason": str(exc)}
            return cnn_result(r, name, self.threshold[name])
        return ksl_result(rec.predict_keypoints(kp, trimmed=True))


def live(src, cams, forced_unmirror=None, model="ksl"):
    """src: camera number or URL. cams: cameras.find_cameras(). forced_unmirror: --unmirror / --no-unmirror.
    model: "ksl" (DTW, default), "asl" or a trained KSL model's name to start with (k / v switch). If it cannot load,
    start in ASL and say why."""
    from keypoints import Extractor
    models = Models()
    note = None
    try:
        models.load(model)
    except RuntimeError as exc:                          # KSL without data/morpheme etc.: fall back to ASL
        print(f"{model_label(model)} 모드를 쓸 수 없어서 ASL 모드로 시작합니다: {exc}")
        model, note = "asl", "KSL 사용 불가 (이유는 터미널에)"
        models.load(model)
    settings = load_cam_settings()

    def unmirror_for(src_):
        if forced_unmirror is not None:
            return forced_unmirror
        return bool(settings.get(camera_key(src_, st["cams"]), {}).get("unmirror", False))

    seg, text, log = Segmenter(), Text(), Log()
    st = {"last": None, "last_kp": None, "weight_word": WORDS[0], "history": [], "model": model, "model_note": note,
          "ksl_model": "ksl" if model == "asl" else model, "ksl_models": list(models.paths),
          "threshold": models.threshold[model], "mirror": True, "recording": False,
          "manual": False, "truth": None, "fps": 0.0, "cams": cams, "cam_src": src, "unmirror": False,
          "switch": None, "hits": [], "view_w": 0, "scale": 1.0, "origin": (0, 0)}
    grab = Grabber(src, unmirror_for(src))
    st["unmirror"] = grab.unmirror
    print(f"camera {src}  좌우 보정 {'on' if grab.unmirror else 'off'}")
    manual_frames, times, n, events = [], deque(maxlen=30), -1, []
    win = "sign demo (q: quit)"
    dpi_aware()
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)   # draw_picture fills it exactly
    aspect = AspectLock(win)                             # dragging an edge keeps the picture's ratio
    fitted = img = kp = None                             # layout size the window was fitted to; newest frame
    cv2.setMouseCallback(win, lambda ev, x, y, flags, _: events.append((x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    print(f"log: {log.dir}")

    def redraw():
        size = client_size(win)
        if size and kp is not None:                      # not minimized
            cv2.imshow(win, draw_picture(size, img, kp, seg, text, st, models.loaded.get("ksl")))

    aspect.on_size = redraw                              # sharp while an edge is being dragged, too

    def toggle_unmirror():
        """좌우 보정 on/off for the current camera, remembered under its name (shared with ksl_capture.py)."""
        grab.unmirror = st["unmirror"] = not grab.unmirror
        name = camera_key(st["cam_src"], st["cams"])
        settings[name] = {"unmirror": grab.unmirror}
        save_cam_settings(settings)
        print(f"좌우 보정 {'on' if grab.unmirror else 'off'} for {name}")

    def switch_camera(target):
        """Reopen: target = a camera number or "rescan" (look again). Falls back to the previous camera."""
        nonlocal grab
        old = st["cam_src"]
        grab.close()                                     # DirectShow cannot open the same camera twice
        if target == "rescan":
            st["cams"] = find_cameras()
            print_cameras(st["cams"])
            known = [c["index"] for c in st["cams"] if c["ok"]]
            target = old if old in known or not isinstance(old, int) else default_camera(st["cams"])
        for src_ in dict.fromkeys(x for x in (target, old) if x is not None):
            try:
                grab = Grabber(src_, unmirror_for(src_))
                st["cam_src"], st["unmirror"] = src_, grab.unmirror
                print(f"camera {src_}  좌우 보정 {'on' if grab.unmirror else 'off'}")
                return
            except SystemExit as exc:
                print(exc)
        raise SystemExit("카메라를 열 수 없습니다.")

    def switch_model(name):
        """ASL, DTW or a trained KSL model. One that cannot load (e.g. DTW without data/morpheme) keeps the current."""
        if name == st["model"]:
            return
        try:
            models.load(name)
        except RuntimeError as exc:
            st["model_note"] = f"{'DTW' if name == 'ksl' else name} 사용 불가 (이유는 터미널에)"
            print(f"{model_label(name)} 모드를 쓸 수 없습니다: {exc}")
            return False
        st["model"], st["model_note"], st["threshold"] = name, None, models.threshold[name]
        if name != "asl":
            st["ksl_model"] = name                       # k comes back to this one
        st["last"], st["truth"] = None, None
        print(f"model: {model_label(name)}")
        return True

    def next_ksl_model():
        """v: the next KSL model (looks for newly trained ones first); from ASL, back to the last one used.
        A model that cannot load is skipped, so v never gets stuck on it."""
        st["ksl_models"] = models.rescan()
        order = ["ksl", *st["ksl_models"]]
        if st["model"] == "asl" and st["ksl_model"] in order:
            switch_model(st["ksl_model"])
            return
        at = order.index(st["ksl_model"]) if st["ksl_model"] in order else -1
        failed = None
        for step in range(1, len(order)):
            if switch_model(order[(at + step) % len(order)]):
                break
            failed = failed or st["model_note"]
        st["model_note"] = failed or st["model_note"]

    def change_weight(action, value):
        """KSL 단어별 가중치 panel click: pick a word, step a weight, or reset the word; then rescore the last result."""
        rec_k = models.loaded["ksl"]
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
        if st["last"] is not None and st["last"].get("model") == "ksl" and st["last_kp"] is not None:
            st["last"] = models.predict("ksl", st["last_kp"])
            r = st["last"]
            if r["label"]:
                print(f"  다시 계산: {r['asl'] if r['recognized'] else '인식 불가(' + r['asl'] + ')'}  "
                      f"ratio {r['confidence']:.3f}  margin {r['margin']:.3f}")

    def finish(s, mode):
        kp = to_kp(s["frames"], s["fps"], w, h, video=f"live_{mode}")
        r = models.predict(st["model"], kp)
        st["last"], st["last_kp"], st["truth"] = r, kp, None
        shown = (r["asl"] if r["recognized"] or r["label"] == NONE else f"인식 불가({r['asl']})") if r["label"] else "인식 불가"
        st["history"].append({"time": time.strftime("%H:%M:%S"), "conf": r["confidence"],
                              "label": (r["asl"] if r["recognized"] or r["label"] == NONE else "인식 불가") + f" · {'ASL' if st['model'] == 'asl' else model_label(st['model'])[4:18] if is_cnn(st['model']) else '1 · DTW'}",
                              "col": "ok" if r["recognized"] else "warn"})
        log.add(r, s, kp, mode, st["threshold"])
        score = "ratio" if st["model"] == "ksl" else "conf"
        print(f"[{'KSL DTW' if st['model'] == 'ksl' else st['model']}] {shown:16s} {score} {r['confidence']:.3f}  {len(s['frames'])} frames "
              f"{s['seconds']:.2f}s {s['fps']:.1f} fps  [{mode}]")

    with Extractor() as ex:
        while True:
            busy = st["recording"] or st["manual"]
            if st["switch"] is not None and not busy:
                target, st["switch"] = st["switch"], None
                if target != st["cam_src"]:
                    switch_camera(target)
                    seg, manual_frames, n = Segmenter(), [], -1
                    times.clear()
            img, t, n = grab.read(n)
            h, w = img.shape[:2]
            kp = ex.process(img)
            times.append(t)
            st["fps"] = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0
            if st["manual"]:
                manual_frames.append((t, kp))
            elif (s := seg.push(t, kp)) is not None:
                finish(s, f"auto-{seg.cut}")                # auto-still / auto-lower / auto-max
            st["recording"] = seg.recording()
            st["still"], st["waiting"] = seg.still, seg.waiting()
            st["elapsed"] = t - seg.buf[seg.start]["t"] if st["recording"] and seg.start is not None else 0.0
            layout = picture_size(img, st["model"])
            if layout != fitted:                            # first frame, another camera size, or DTW panel on / off
                aspect.ratio = layout[0] / layout[1]
                if fit_window(win, *layout, scale=st["scale"] if fitted else None):   # maximized: once it is restored
                    fitted = layout
                    now = client_size(win)
                    aspect.min_w = min(round(layout[0] * MIN_SCALE), now[0] if now else layout[0])
            redraw()
            k = cv2.waitKey(1) & 0xFF
            while events:                                   # clicks on the 카메라 card (not while recording)
                x, y = to_layout(st, *events.pop(0))
                hit = next((hh for hh in st["hits"] if hh[0] <= x <= hh[2] and hh[1] <= y <= hh[3]), None)
                if hit and hit[4] in ("wword", "wstep", "wreset"):   # 가중치: allowed any time
                    change_weight(hit[4], hit[5])
                elif hit and not (st["recording"] or st["manual"]):
                    if hit[4] == "unmirror":
                        toggle_unmirror()
                    elif hit[4] == "model":
                        switch_model(hit[5])
                    else:
                        st["switch"] = hit[5]
            if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord("f"):
                st["mirror"] = not st["mirror"]
            elif k == ord("m") and not (st["recording"] or st["manual"]):
                toggle_unmirror()
            elif k == ord("k") and not (st["recording"] or st["manual"]):
                switch_model(st["ksl_model"] if st["model"] == "asl" else "asl")
            elif k == ord("v") and not (st["recording"] or st["manual"]):
                next_ksl_model()
            elif k == ord("c") and not (st["recording"] or st["manual"]):
                order = [c["index"] for c in st["cams"] if c["ok"]]
                if order:
                    cur = order.index(st["cam_src"]) if st["cam_src"] in order else -1
                    st["switch"] = order[(cur + 1) % len(order)]
            elif k == ord(" "):
                if not st["manual"]:
                    st["manual"], manual_frames = True, []
                    seg = Segmenter()                       # drop any half-cut auto segment
                else:
                    st["manual"] = False
                    if len(manual_frames) >= 4:
                        dur = manual_frames[-1][0] - manual_frames[0][0]
                        finish({"frames": [f for _, f in manual_frames], "seconds": dur,
                                "fps": (len(manual_frames) - 1) / dur if dur else 0}, "manual")
            elif k in (ord("-"), ord("=")):
                sign = 1 if k == ord("=") else -1
                if st["model"] == "ksl":                    # 거리 비율: larger = more lenient
                    v = round(min(6.0, max(0.5, st["threshold"] + 0.25 * sign)), 2)
                else:
                    v = round(min(0.95, max(0.2, st["threshold"] + 0.05 * sign)), 2)
                models.set_threshold(st["model"], v)
                st["threshold"] = v
            elif ord("0") <= k <= ord("0") + len(TRUTH_WORDS) and st["last"] is not None:
                st["truth"] = "not_sign" if k == ord("0") else TRUTH_WORDS[k - ord("1")]
                log.set_truth(st["truth"])
    grab.close()
    cv2.destroyAllWindows()
    print(f"saved: {log.dir}  ({len(log.rows)} results)")


def start_model(args):
    """--asl / --ksl-model <number or name> -> the model to start with (DTW by default; --ksl still accepted)."""
    if "--ksl-model" not in args:
        return "asl" if "--asl" in args else "ksl"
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


def main(args):
    model = start_model(args)                             # a wrong name stops before the cameras open
    if "--simulate" in args:
        lines = [float(a) for a in args if a.replace(".", "", 1).isdigit()] or [RAISE_LINE]
        for v in lines:
            simulate(v)
        return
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
    live(src, cams, forced, model)


if __name__ == "__main__":
    main(sys.argv[1:])
    # Everything is saved and released here. A camera that did not answer the probe (cameras.find_cameras) can
    # still block in a background thread for ~20 s and would hold the process open, so exit right away.
    sys.stdout.flush()
    os._exit(0)
