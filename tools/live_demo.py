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


class Text:
    """Korean text with PIL (cv2.putText has no Hangul)."""

    def __init__(self):
        from PIL import ImageFont
        self.fonts = {}
        self.ImageFont = ImageFont

    def font(self, size, bold=False):
        key = (size, bold)
        if key not in self.fonts:
            path = f"C:/Windows/Fonts/{'malgunbd' if bold else 'malgun'}.ttf"
            self.fonts[key] = (self.ImageFont.truetype(path, size) if os.path.exists(path)
                               else self.ImageFont.load_default())
        return self.fonts[key]

    def draw(self, img, items):
        """items: [(x, y, text, size, (b, g, r), bold)] -> drawn onto the BGR image in place."""
        from PIL import Image, ImageDraw
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for x, y, s, size, (b, g, r), bold in items:
            d.text((x, y), s, font=self.font(size, bold), fill=(r, g, b))
        img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


PANEL_W = 380
MIN_H = 620               # panel needs this height; smaller camera images are padded below
WHITE, GREY, GREEN, ORANGE, RED, YELLOW = (240, 240, 240), (150, 150, 150), (90, 210, 90), (60, 160, 255), (60, 60, 230), (0, 220, 255)


def draw_view(img, kp, seg, mirror, recording, manual):
    from make_en_overlay import COL_LEFT, COL_POSE, COL_RIGHT, HAND_PAIRS, POSE_PAIRS, draw_part
    view = img.copy()
    draw_part(view, kp["pose"], POSE_PAIRS, COL_POSE, 1, 0, 0, thick=2, dots=False)
    draw_part(view, kp["left_hand"], HAND_PAIRS, COL_LEFT, 1, 0, 0, thick=2)
    draw_part(view, kp["right_hand"], HAND_PAIRS, COL_RIGHT, 1, 0, 0, thick=2)
    ly = seg.line_y()
    if ly is not None:
        cv2.line(view, (0, int(ly)), (view.shape[1], int(ly)), YELLOW, 1, cv2.LINE_AA)
    if mirror:
        view = cv2.flip(view, 1)
    w = view.shape[1]
    for part, name, col in (("left_hand", "L", COL_LEFT), ("right_hand", "R", COL_RIGHT)):
        if kp[part]:
            x, y = kp[part][0][:2]
            x = w - x if mirror else x
            cv2.putText(view, name, (int(x) - 10, int(y) + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 3, cv2.LINE_AA)
    if recording:
        cv2.rectangle(view, (0, 0), (w - 1, view.shape[0] - 1), RED if not manual else ORANGE, 6)
    return view


def draw_panel(h, text, st):
    p = np.full((h, PANEL_W, 3), 30, np.uint8)
    items = []
    state = ("● 수동 녹화 중 (space로 끝)" if st["manual"] else "● 인식 중…" if st["recording"]
             else "대기: 손을 노란 선 위로 올려 시작")
    items.append((16, 12, state, 18, RED if st["recording"] or st["manual"] else GREY, True))
    r = st["last"]
    y = 60
    if r is None:
        items.append((16, y, "결과 없음", 30, GREY, True))
    elif r["label"] is None:
        items.append((16, y, "인식 불가", 40, ORANGE, True))
        items.append((16, y + 56, r.get("reason", ""), 15, GREY, False))
    else:
        big = r["asl"] if r["recognized"] else "인식 불가"
        items.append((16, y, big, 44, GREEN if r["recognized"] else ORANGE, True))
        sub = f"신뢰도 {r['confidence']:.2f}  (기준 {st['threshold']:.2f})"
        if not r["recognized"]:
            sub += f"  최고 {r['asl']}"
        items.append((16, y + 58, sub, 16, WHITE, False))
        yb = y + 92
        for k, (w, v) in enumerate(r["probs"].items()):
            yy = yb + k * 28
            cv2.rectangle(p, (110, yy + 6), (110 + int(v * (PANEL_W - 140)), yy + 22),
                          (90, 160, 90) if w == r["label"] else (90, 90, 90), -1)
            items.append((16, yy + 2, f"{k + 1} {w.upper()}", 15, WHITE, False))
            items.append((PANEL_W - 60, yy + 2, f"{v:.2f}", 14, GREY, False))
        if st["truth"] is not None:
            items.append((16, yb + 146, f"정답 기록: {st['truth']}", 15, YELLOW, False))
    y = 330
    items.append((16, y, "최근 결과", 15, GREY, True))
    for k, s in enumerate(st["history"][-6:][::-1]):
        items.append((16, y + 24 + k * 22, s, 14, WHITE if k == 0 else GREY, False))
    y = h - 120
    for k, s in enumerate([f"fps {st['fps']:.1f}   보기 {'거울' if st['mirror'] else '원본'} (f)",
                           "1~5 방금 결과의 정답  0 수어 아님",
                           "space 수동 녹화   - / = 기준값   q 종료",
                           "오른손을 들면 빨간 R이 그 손에 떠야 정상"]):
        items.append((16, y + k * 24, s, 14, GREY, False))
    text.draw(p, items)
    return p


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
        st["history"].append(f"{time.strftime('%H:%M:%S')}  {shown}  {r['confidence']:.2f}  {s['seconds']:.1f}s")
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
                view = cv2.copyMakeBorder(view, 0, MIN_H - view.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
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
