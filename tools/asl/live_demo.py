"""실시간 데모: 웹캠 / 휴대폰 카메라 -> 학습된 모델(models/en_v1)로 수어 인식.

프레임마다: keypoints.Extractor (학습과 같은 MediaPipe 설정) -> Segmenter (스트림에서 수어 하나씩 잘라냄)
-> infer.Recognizer (infer.py와 같은 전처리 + 모델). 새로 구현한 부분은 없다.

Segmenter (수동 자르기 규칙의 스트림 버전. 실시간 fps(CPU에서 ~12)가 학습 fps(~30)와 달라서 초 단위로 계산):
    손이 노란 선 위로 올라가면 수어가 시작된다 (노란 선 = 어깨에서 어깨너비의 RAISE_LINE배 아래);
    클립 시작은 그 손이 이미 보이던 프레임까지 거슬러 올라가고 (손이 올라오는 구간, BACK_SEC 이하),
    여기에 PRE_SEC (= 30 fps 기준 5프레임, 자르기 여유분)를 더한다;
    END_SEC 동안 올라간 손이 없으면, 마지막으로 손이 올라가 있던 프레임에서 끝난다 (손을 내리는 동작은 제외).
    너무 짧으면 (< MIN_SEC) 무시하고, MAX_SEC보다 길면 잘라낸다.
손을 낮게 내려두면 (책상, 무릎) 아무것도 시작되지 않으니, 수어 사이에는 손을 선 아래에 둔다.

휴대폰을 웹캠으로 쓰기 (Windows):
    Iriun Webcam  휴대폰에 "Iriun Webcam", PC에 Iriun Webcam 클라이언트를 설치하고 같은 Wi-Fi (또는 USB)로 연결.
                  그러면 휴대폰이 일반 웹캠으로 보인다: 번호는 --list로 확인.
    DroidCam      휴대폰에 DroidCam, PC에 DroidCam Client를 설치하고 연결 (Wi-Fi IP 또는 USB),
                  그 웹캠 번호를 쓰거나 (--list), 클라이언트 없이:  --cam http://<phone IP>:4747/video
    휴대폰은 가슴 높이에 두고, 상반신 + 들어 올린 두 손이 다 보이게, 정면 조명, 단순한 배경.

카메라 선택 (tools/cameras.py, tools/ksl_capture.py와 같은 코드):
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
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py                   # 화면이 나오는 첫 카메라
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --list            # 카메라 번호, 이름, 화면 유무 확인
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --cam 1           # 카메라 번호 지정; URL도 가능
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --unmirror        # 좌우 보정 강제 켜기 (--no-unmirror: 끄기)
    .venv\\Scripts\\python.exe tools\\asl\\live_demo.py --simulate        # test 분할로 Segmenter를 오프라인 점검

키:
    q / Esc  종료        f  거울 보기 켜기/끄기 (화면만)      space  수동 녹화 시작/종료 (자동 자르기 무시)
    c  다음 카메라       m  좌우 보정 켜기/끄기 (인식에 쓰는 영상)
    1..5  마지막 결과에서 실제로 한 수어 (1 hello 2 no 3 what 4 yes 5 you)   0  수어가 아니었음
    - / =  기준값 -0.05 / +0.05

출력 ("인식 불가" 기준값을 나중에 조정하기 위함): output/live/<date_time>/
    log.csv     결과마다 한 줄: time, prediction, confidence, probs, frames, seconds, fps, mode, truth (키 0-5)
    seg_NNN.json  잘라낸 수어 하나하나의 키포인트 (keypoints.py 형식), 나중에 다른 모델로 다시 돌려볼 수 있음
"""
import csv
import json
import os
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

RAISE_LINE = 0.9          # shoulder widths below the shoulder centre (image y grows downwards)
PRE_SEC = 5 / 30          # the trimming margin: 5 frames at 30 fps
BACK_SEC = 0.6
END_SEC = 0.35
MIN_SEC, MAX_SEC = 0.3, 4.0
KEEP = 120                # frames kept in the buffer while idle
HANDS = ("left_hand", "right_hand")


class Segmenter:
    """push(t, kp_frame) per frame -> a finished segment dict or None. See the module docstring."""

    def __init__(self, raise_line=RAISE_LINE, pre=PRE_SEC, back=BACK_SEC, end=END_SEC, min_sec=MIN_SEC,
                 max_sec=MAX_SEC):
        self.raise_line, self.pre, self.back, self.end, self.min, self.max = raise_line, pre, back, end, min_sec, max_sec
        self.buf = []
        self.ref = deque(maxlen=60)          # recent (shoulder centre y, shoulder width) in px
        self.active = self.wait_lower = False
        self.start = self.last_i = None
        self.last_t = 0.0

    def line_y(self):
        """y (px) of the raise line, or None before shoulders were seen."""
        if not self.ref:
            return None
        cy, w = np.median(np.array(self.ref), 0)
        return cy + self.raise_line * w

    def push(self, t, kp):
        pose = kp["pose"]
        if pose:
            (lx, ly), (rx, ry) = pose[11][:2], pose[12][:2]
            w = float(np.hypot(lx - rx, ly - ry))
            if w > 1:
                self.ref.append(((ly + ry) / 2, w))
        line = self.line_y()
        hands = [kp[h] for h in HANDS if kp[h]]
        raised = line is not None and any(h[0][1] < line for h in hands)
        self.buf.append({"t": t, "kp": kp, "hand": bool(hands), "raised": raised})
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
            if t - self.last_t > self.end:
                out = self._emit(self.last_i)
            elif t - self.buf[self.start]["t"] > self.max:
                out = self._emit(i)
                self.wait_lower, self.last_t = True, t
        if not self.active and len(self.buf) > KEEP:
            del self.buf[:len(self.buf) - KEEP]
        return out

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
MIN_H = 900               # the panel needs this height; smaller camera images are padded below


class Text:
    """PIL canvas for the panel (cv2.putText has no Hangul). Coordinates are the top-left of each text box."""

    def __init__(self):
        from PIL import ImageFont
        self.ImageFont, self.fonts = ImageFont, {}

    def font(self, size, bold=False):
        key = (size, bold)
        if key not in self.fonts:
            path = f"C:/Windows/Fonts/{'malgunbd' if bold else 'malgun'}.ttf"
            self.fonts[key] = (self.ImageFont.truetype(path, size) if os.path.exists(path)
                               else self.ImageFont.load_default())
        return self.fonts[key]

    def canvas(self, w, h):
        from PIL import Image, ImageDraw
        self.img = Image.new("RGB", (w, h), C["bg"])
        self.d = ImageDraw.Draw(self.img)
        return self

    def text(self, x, y, s, size="body", col="fg", bold=False, anchor="la"):
        f = self.font(FS[size] if isinstance(size, str) else size, bold)
        self.d.text((x, y), s, font=f, fill=C[col], anchor=anchor)

    def height(self, size="body", bold=False):
        f = self.font(FS[size] if isinstance(size, str) else size, bold)
        a, d = f.getmetrics()
        return a + d

    def box(self, x0, y0, x1, y1, fill="card", outline=None, r=RADIUS):
        self.d.rounded_rectangle((x0, y0, x1, y1), r, fill=C[fill] if fill else None,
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


def draw_view(img, kp, seg, mirror, recording, manual):
    from make_en_overlay import COL_LEFT, COL_POSE, COL_RIGHT, HAND_PAIRS, POSE_PAIRS, draw_part
    view = img.copy()
    draw_part(view, kp["pose"], POSE_PAIRS, COL_POSE, 1, 0, 0, thick=2, dots=False)
    draw_part(view, kp["left_hand"], HAND_PAIRS, COL_LEFT, 1, 0, 0, thick=2)
    draw_part(view, kp["right_hand"], HAND_PAIRS, COL_RIGHT, 1, 0, 0, thick=2)
    ly = seg.line_y()
    if ly is not None and 0 < ly < view.shape[0]:
        dashed(view, int(ly), bgr("warn"))
    if mirror:
        view = cv2.flip(view, 1)
    w = view.shape[1]
    for part, name, col in (("left_hand", "L", COL_LEFT), ("right_hand", "R", COL_RIGHT)):
        if kp[part]:                                   # badge under the wrist: white letter on the hand colour
            x, y = kp[part][0][:2]
            cx, cy = int(w - x if mirror else x), int(y) + 3 * S
            cv2.circle(view, (cx, cy), 14, col, -1, cv2.LINE_AA)
            cv2.putText(view, name, (cx - 7, cy + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    if recording:
        cv2.rectangle(view, (0, 0), (w - 1, view.shape[0] - 1), bgr("rec"), 4)
        pill(view, 2 * S, 2 * S, "MANUAL REC" if manual else "REC", bgr("rec"))
    return view


def draw_panel(h, text, st):
    t = text.canvas(PANEL_W, h)
    x0, x1 = PAD, PANEL_W - PAD                         # card edges
    ix0, ix1 = x0 + CARD_PAD, x1 - CARD_PAD             # content edges inside cards
    y = PAD

    # status: dot + state, fps right-aligned, hint below
    busy = st["recording"] or st["manual"]
    state = "수동 녹화 중" if st["manual"] else "인식 중" if st["recording"] else "대기 중"
    hint = ("Space를 다시 누르면 끝" if st["manual"] else "손을 내리면 결과가 나와요" if st["recording"]
            else "손을 점선 위로 올리면 시작")
    lh = t.height("title", True)
    t.d.ellipse((x0, y + lh // 2 - 5, x0 + 10, y + lh // 2 + 5), fill=C["rec" if busy else "muted"])
    t.text(x0 + 2 * S, y, state, "title", "fg", True)
    t.text(x1, y + 2, f"{st['fps']:.0f} fps", "caption", "muted", anchor="ra")
    y += lh + S // 2
    t.text(x0 + 2 * S, y, hint, "caption", "muted")
    y += t.height("caption") + GAP

    hits = st["hits"] = []
    y = draw_camera_card(t, y, x0, x1, st, hits) + GAP

    # result card
    r = st["last"]
    top = y
    y += CARD_PAD
    rows = r["probs"] if r and r["label"] else {}
    card_h = (CARD_PAD * 2 + t.height("caption") + S + t.height("result", True) + S + t.height("body")
              + (GAP + len(rows) * 3 * S - S if rows else 0) + (2 * S + t.height("caption") if st["truth"] else 0))
    t.box(x0, top, x1, top + card_h)
    t.text(ix0, y, "결과", "caption", "muted")
    t.text(ix1, y, f"기준 {st['threshold']:.2f}", "caption", "muted", anchor="ra")
    y += t.height("caption") + S
    if r is None:
        big, col, sub = "—", "muted", "아직 인식한 동작이 없어요"
    elif r["label"] is None:
        big, col, sub = "인식 불가", "warn", "손이나 어깨가 보이지 않았어요"
    elif r["recognized"]:
        big, col, sub = r["asl"], "ok", f"신뢰도 {r['confidence']:.2f}"
    else:
        big, col, sub = "인식 불가", "warn", f"신뢰도 {r['confidence']:.2f} · 가장 가까운 단어 {r['asl']}"
    t.text(ix0, y, big, "result", col, True)
    y += t.height("result", True) + S
    t.text(ix0, y, sub, "body", "fg")
    y += t.height("body")
    if rows:                                            # grid: [key + word 88px] [bar] [value 40px right-aligned]
        y += GAP
        bx0, bx1 = ix0 + 88, ix1 - 48
        for k, (w, v) in enumerate(rows.items()):
            mid = y + S
            best = w == r["label"]
            t.text(ix0, mid, f"{k + 1}", "caption", "muted", anchor="lm")
            t.text(ix0 + 2 * S, mid, w.upper(), "caption", "fg" if best else "muted", best, anchor="lm")
            t.box(bx0, mid - 3, bx1, mid + 3, "track", r=3)
            if v > 0.005:
                t.box(bx0, mid - 3, bx0 + max(6, int(v * (bx1 - bx0))), mid + 3, col if best else "muted", r=3)
            t.text(ix1, mid, f"{v:.2f}", "caption", "fg" if best else "muted", anchor="rm")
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
    foot = h - PAD - 4 * 4 * S - S - t.height("caption") - GAP        # top of the shortcut divider
    fit = (foot - GAP - top - CARD_PAD * 2 - t.height("caption")) // row_h
    hist = st["history"][::-1][:max(1, min(5, fit))]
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
    keys = [("1–5", "정답 기록"), ("0", "수어 아님"), ("Space", "수동 녹화"), ("- / =", "기준값"),
            ("F", "거울 보기" + (" 켬" if st["mirror"] else " 끔")), ("M", "좌우 보정" + (" 켬" if st["unmirror"] else " 끔")),
            ("C", "카메라 바꾸기"), ("Q", "종료")]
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
    t.text(x0, y + 4 * row_h + S, "확인: 오른손을 들면 빨간 R이 떠야 해요 (아니면 M)", "caption", "muted")
    return t.bgr()


class Log:
    FIELDS = ["n", "time", "label", "asl", "confidence", "recognized", "threshold", "frames", "seconds", "fps", "mode",
              "truth", "hello", "no", "what", "yes", "you", "keypoints"]

    def __init__(self):
        self.dir = os.path.join(ROOT, "output", "live", time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.dir, exist_ok=True)
        self.rows = []

    def add(self, r, seg, kp, mode, threshold):
        n = len(self.rows) + 1
        name = f"seg_{n:03d}.json"
        json.dump(kp, open(os.path.join(self.dir, name), "w", encoding="utf-8"))
        self.rows.append({"n": n, "time": time.strftime("%H:%M:%S"), "label": r["label"] or "", "asl": r["asl"] or "",
                          "confidence": r["confidence"], "recognized": int(r["recognized"]), "threshold": threshold,
                          "frames": len(seg["frames"]), "seconds": round(seg["seconds"], 2),
                          "fps": round(seg["fps"], 1), "mode": mode, "truth": ""}
                         | {w: r["probs"].get(w, "") for w in ("hello", "no", "what", "yes", "you")} | {"keypoints": name})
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


def live(src, cams, forced_unmirror=None):
    """src: camera number or URL. cams: cameras.find_cameras(). forced_unmirror: --unmirror / --no-unmirror."""
    from infer import Recognizer
    from keypoints import Extractor
    rec = Recognizer()
    settings = load_cam_settings()

    def unmirror_for(src_):
        if forced_unmirror is not None:
            return forced_unmirror
        return bool(settings.get(camera_key(src_, st["cams"]), {}).get("unmirror", False))

    seg, text, log = Segmenter(), Text(), Log()
    st = {"last": None, "history": [], "threshold": rec.threshold, "mirror": True, "recording": False,
          "manual": False, "truth": None, "fps": 0.0, "cams": cams, "cam_src": src, "unmirror": False,
          "switch": None, "hits": [], "view_w": 0}
    grab = Grabber(src, unmirror_for(src))
    st["unmirror"] = grab.unmirror
    print(f"camera {src}  좌우 보정 {'on' if grab.unmirror else 'off'}")
    manual_frames, times, n, events = [], deque(maxlen=30), -1, []
    win = "sign demo (q: quit)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, lambda ev, x, y, flags, _: events.append((x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    print(f"log: {log.dir}")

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

    def finish(s, mode):
        kp = to_kp(s["frames"], s["fps"], w, h, video=f"live_{mode}")
        r = rec.predict_keypoints(kp, trimmed=True)
        st["last"], st["truth"] = r, None
        shown = (r["asl"] if r["recognized"] else f"인식 불가({r['asl']})") if r["label"] else "인식 불가"
        st["history"].append({"time": time.strftime("%H:%M:%S"), "conf": r["confidence"],
                              "label": r["asl"] if r["recognized"] else "인식 불가",
                              "col": "ok" if r["recognized"] else "warn"})
        log.add(r, s, kp, mode, st["threshold"])
        print(f"{shown:16s} conf {r['confidence']:.3f}  {len(s['frames'])} frames {s['seconds']:.2f}s "
              f"{s['fps']:.1f} fps  [{mode}]")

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
                finish(s, "auto")
            st["recording"] = seg.recording()
            view = draw_view(img, kp, seg, st["mirror"], st["recording"] or st["manual"], st["manual"])
            no_picture_warning(view, st, st["recording"] or st["manual"])
            if view.shape[0] < MIN_H:
                view = cv2.copyMakeBorder(view, 0, MIN_H - view.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=bgr("bg"))
            st["view_w"] = view.shape[1]
            panel = draw_panel(view.shape[0], text, st)
            cv2.imshow(win, np.hstack([view, panel]))
            k = cv2.waitKey(1) & 0xFF
            while events:                                   # clicks on the 카메라 card (not while recording)
                x, y = events.pop(0)
                hit = next((hh for hh in st["hits"] if hh[0] <= x - st["view_w"] <= hh[2] and hh[1] <= y <= hh[3]), None)
                if hit and not (st["recording"] or st["manual"]):
                    if hit[4] == "unmirror":
                        toggle_unmirror()
                    else:
                        st["switch"] = hit[5]
            if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord("f"):
                st["mirror"] = not st["mirror"]
            elif k == ord("m") and not (st["recording"] or st["manual"]):
                toggle_unmirror()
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
                rec.threshold = st["threshold"] = round(min(0.95, max(0.2, st["threshold"] + (0.05 if k == ord("=") else -0.05))), 2)
            elif ord("0") <= k <= ord("5") and st["last"] is not None:
                st["truth"] = "not_sign" if k == ord("0") else rec.labels[k - ord("1")]
                log.set_truth(st["truth"])
    grab.close()
    cv2.destroyAllWindows()
    print(f"saved: {log.dir}  ({len(log.rows)} results)")


def main(args):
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
    live(src, cams, forced)


if __name__ == "__main__":
    main(sys.argv[1:])
    # Everything is saved and released here. A camera that did not answer the probe (cameras.find_cameras) can
    # still block in a background thread for ~20 s and would hold the process open, so exit right away.
    sys.stdout.flush()
    os._exit(0)
