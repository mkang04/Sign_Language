"""Real-time demo: webcam / phone camera -> sign recognition with the trained model (models/en_v1).

Pipeline per frame: keypoints.Extractor (same MediaPipe settings as training) -> Segmenter (cuts each sign out of the
stream) -> infer.Recognizer (same preprocess + model as infer.py). Nothing is re-implemented.

Segmenter (stream version of the manual trimming rule, in SECONDS because the live fps (~12 on CPU) is not the
training fps (~30)):
    a sign starts when a hand is RAISED above the yellow line (RAISE_LINE shoulder widths below the shoulders);
    the clip start goes back over the frames where that hand was already visible (hand coming up, <= BACK_SEC),
    plus PRE_SEC (= 5 frames at 30 fps, the trimming margin);
    it ends at the last raised frame once no hand has been raised for END_SEC (the hands dropping is left out).
    Too short (< MIN_SEC) is ignored, longer than MAX_SEC is cut.
Hands resting low (desk, lap) do not trigger anything, so rest them below the line between signs.

phone as a webcam (Windows):
    Iriun Webcam  install "Iriun Webcam" on the phone and the Iriun Webcam client on the PC, same Wi-Fi (or USB).
                  The phone then appears as a normal webcam: find its number with --list.
    DroidCam      install DroidCam on the phone and the DroidCam Client on the PC, connect (Wi-Fi IP or USB),
                  then use its webcam number (--list), or without the client:  --cam http://<phone IP>:4747/video
    Turn OFF mirroring in the phone / PC app: the model needs the UNMIRRORED image (keypoints.py). Check: raise your
    RIGHT hand -> the red "R" label must be on it. (The window itself shows a mirror view; press f to toggle.)
    Put the phone at chest height, upper body + both raised hands in view, front light, plain background.

usage:
    .venv\\Scripts\\python.exe tools\\live_demo.py --list            # which camera numbers exist
    .venv\\Scripts\\python.exe tools\\live_demo.py --cam 1           # default 0; a URL also works
    .venv\\Scripts\\python.exe tools\\live_demo.py --simulate        # check the Segmenter offline on the test split

keys:
    q / Esc  quit        f  mirror view on/off      space  manual recording start/stop (bypasses the auto cut)
    1..5  the sign you really did for the LAST result (1 hello 2 no 3 what 4 yes 5 you)   0  it was not a sign
    - / =  threshold -0.05 / +0.05

output (to tune the "인식 불가" threshold later): output/live/<date_time>/
    log.csv     one row per result: time, prediction, confidence, probs, frames, seconds, fps, mode, truth (keys 0-5)
    seg_NNN.json  the keypoints of each cut sign (keypoints.py format), to re-run any later model on them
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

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

    def __init__(self, src):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) else cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {src!r} (try --list)")
        self.frame, self.t, self.n, self.ok = None, 0.0, 0, True
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.ok:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame, self.t, self.n = f, time.time(), self.n + 1

    def read(self, last_n):
        """Newest frame if it is newer than last_n, else (None, ...)."""
        while self.ok:
            with self.lock:
                if self.n != last_n and self.frame is not None:
                    return self.frame, self.t, self.n
            time.sleep(0.002)

    def close(self):
        self.ok = False
        self.cap.release()


def list_cameras():
    for i in range(6):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        ok, f = cap.read() if cap.isOpened() else (False, None)
        print(f"camera {i}: " + (f"{f.shape[1]}x{f.shape[0]}" if ok else "-"))
        cap.release()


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
MIN_H = 760               # the panel needs this height; smaller camera images are padded below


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
    foot = h - PAD - 3 * 4 * S - S - t.height("caption") - GAP        # top of the shortcut divider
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
            ("F", "거울 보기" + (" 켬" if st["mirror"] else " 끔")), ("Q", "종료")]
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
    t.text(x0, y + 3 * row_h + S, "카메라 확인: 오른손을 들면 빨간 R이 그 손에 떠야 해요", "caption", "muted")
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


def live(src):
    from infer import Recognizer
    from keypoints import Extractor
    rec = Recognizer()
    grab = Grabber(src)
    seg, text, log = Segmenter(), Text(), Log()
    st = {"last": None, "history": [], "threshold": rec.threshold, "mirror": True, "recording": False,
          "manual": False, "truth": None, "fps": 0.0}
    manual_frames, times, n = [], deque(maxlen=30), -1
    win = "sign demo (q: quit)"
    print(f"log: {log.dir}")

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
            if view.shape[0] < MIN_H:
                view = cv2.copyMakeBorder(view, 0, MIN_H - view.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=bgr("bg"))
            panel = draw_panel(view.shape[0], text, st)
            cv2.imshow(win, np.hstack([view, panel]))
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord("f"):
                st["mirror"] = not st["mirror"]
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
    if "--list" in args:
        return list_cameras()
    if "--simulate" in args:
        lines = [float(a) for a in args if a.replace(".", "", 1).isdigit()] or [RAISE_LINE]
        for v in lines:
            simulate(v)
        return
    src = args[args.index("--cam") + 1] if "--cam" in args else "0"
    live(int(src) if src.isdigit() else src)


if __name__ == "__main__":
    main(sys.argv[1:])
