"""Background worker for the Sign Practice app: camera -> MediaPipe -> SignPipeline, off the UI thread.

The GUI owns the camera (opened here, once) and the display; tools/pipeline (SignPipeline) owns segmenting,
ASL / KSL recognition and the step flow  asl -> guide -> preparing -> ksl -> success.

Every pipeline call (frames, reset, skip_guide, guide_finished, replay_guide, keep_listening, tick, close) runs in
this one thread, in order. The pipeline runs with form_check: a KSL try must match the word AND the form (hands in view, height,
movement size); its "feedback" says what to fix.
The UI sends commands with request() and gets results through signals. Each result carries the "generation"
of the last reset, so the UI can drop results that were already on their way when the user started over.

Keypoints are extracted by live_demo.Tracker in a thread of its own (~10 a second; they also draw the hand skeleton),
so the picture moves at the camera's speed. The pipeline gets process_keypoints(), never process_frame(), once per
extracted frame. The image extracted from is the left/right corrected one; mirroring is display only.
"""
from collections import deque
from contextlib import nullcontext
import os
import queue
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools", "asl"), os.path.join(ROOT, "tools"), os.path.join(ROOT, "tools", "ksl")]

from cameras import camera_key, default_camera, find_cameras, load_cam_settings, save_cam_settings  # noqa: E402
from live_demo import NO_KP, Grabber, Segmenter, Tracker, rate  # noqa: E402
from tools.ksl.sign_rules import tune_segmenter  # noqa: E402

# 21-point hand skeleton (MediaPipe HAND_CONNECTIONS), written out so the UI does not need mediapipe.solutions
HAND_PAIRS = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))
HAND_COLORS = {"right_hand": (94, 63, 244), "left_hand": (136, 148, 13)}    # BGR: coral (right), teal (left)
SEG_RESET_EVENTS = ("reset", "guide_requested", "prepare_started")         # the pipeline starts a new Segmenter
KSL_MODEL = "ksl_03_cnn_five_none"   # names the KSL word (models/<folder>); DTW checks the form and the words it did not learn
LINE_RATIO = 0.8   # the yellow hand line: fixed 20 % above the bottom of the camera picture (pipeline + on screen)


class Engine(QThread):
    frame_ready = Signal(QImage)
    status = Signal(dict)          # on-screen cues: recording, still, elapsed, waiting, fps, line (0..1) or None, hands,
                                   # box: where 이름 has to be signed, (x0, y0, x1, y1) 0..1 of the shown picture, or None
    step = Signal(dict)            # every SignPipeline result (frame, tick or command) + "gen"; events arrive once
    cameras_found = Signal(list, object)     # cameras.find_cameras(), the camera in use (or None)
    camera_state = Signal(str, str)          # "searching" / "open" / "failed", message
    pipeline_ready = Signal(object)          # None = models loaded, otherwise the error text
    pipeline_error = Signal(str)             # an exception from a pipeline call (shown, the app keeps running)

    def __init__(self, guides_path=None):
        super().__init__()
        self.phone = False
        self.phone_frames = deque(maxlen=1)
        self.phone_results = deque(maxlen=60)
        self.phone_session = None
        self.phone_overlay = None
        self._visible_points = {}
        self._phone_size = None
        self._cmds = queue.Queue()
        self._stop = False
        self.active = True             # home also recognises ASL without a selected word
        self.mirror_view = True        # display only
        self.show_hand_labels = False  # R / L badges (shown while the settings dialog is open)
        self.guides_path = guides_path
        self.pipe = None
        self.pipe_error = None
        self.bonus_error = None        # the bonus recogniser (what_name references) could not be loaded
        self._pipe_done = threading.Event()
        self.gen = 0
        self._last_now = 0.0
        self._recent = deque(maxlen=5)           # last keypoints (half a second): a steady box, no gap when one misses

    # ------------------------------------------------------------ commands from the UI thread
    def request(self, cmd, value=None):
        """cmd: "camera" (index or URL), "rescan", "unmirror" (bool),
        "reset" (gen), "skip_guide" (gen), "guide_finished" (gen), "replay_guide" (gen: same word, watch again),
        "keep_listening" (gen: the app does not count this success, take the next try),
        "start_ksl" ((gen, word): straight to the countdown and KSL for word; the bonus dialogue),
        "start_guide" ((gen, word): straight to the answer video for word, no ASL step; the word 이름)."""
        self._cmds.put((cmd, value))

    def stop(self):
        self._stop = True
        self.wait(8000)

    # ------------------------------------------------------------ worker thread
    def _load_pipeline(self):
        """Build the pipeline and load the recognisers up front, so the first sign does not stall the camera.
        Runs once in a helper thread; the worker does not touch the pipeline until _pipe_done is set."""
        try:
            from tools.pipeline import SignPipeline
            pipe = SignPipeline(line_ratio=LINE_RATIO, form_check=True, ksl_model=KSL_MODEL,
                                **({"guides_path": self.guides_path} if self.guides_path else {}))
            for name in ("asl", "ksl", "ksl_learned"):
                pipe._model(name)      # no public preload yet; same loader the pipeline uses on first use
            try:                       # recognisers of the bonus phrase and of 이름: only those steps need them
                pipe._model("ksl_bonus")
                pipe._model("ksl_name")
            except (Exception, SystemExit) as exc:
                self.bonus_error = f"{type(exc).__name__}: {exc}".splitlines()[0]
                print("bonus recogniser not loaded:", self.bonus_error)
            self.pipe = pipe
        except Exception as exc:       # missing models/en_v1, data/morpheme, torch, ...: shown in the UI
            import traceback
            traceback.print_exc()
            self.pipe_error = f"{type(exc).__name__}: {exc}".splitlines()[0]
        self._pipe_done.set()
        self.pipeline_ready.emit(self.pipe_error)

    def _open(self, src, cams, settings):
        unmirror = bool(settings.get(camera_key(src, cams), {}).get("unmirror", False))
        try:
            grab = Grabber(src, unmirror)
        except SystemExit as exc:
            self.camera_state.emit("failed", str(exc))
            return None
        self.camera_state.emit("open", camera_key(src, cams))
        return grab

    def run(self):
        try:
            if self.phone:
                import uvicorn
                from tools.phone_demo.server import create_app
                config = uvicorn.Config(create_app(desktop=self), host="127.0.0.1", port=8001, ws_max_size=1 << 20)
                server = uvicorn.Server(config)
                thread = threading.Thread(target=server.run, daemon=True)
                thread.start()
                try:
                    self._run()
                finally:
                    server.should_exit = True
                    thread.join(2)
            else:
                self._run()
        except Exception as exc:                 # never die silently: tell the UI, print the details
            import traceback
            traceback.print_exc()
            self.camera_state.emit("failed", f"{type(exc).__name__}: {exc}")
        finally:
            if self._pipe_done.is_set() and self.pipe is not None:
                self.pipe.close()                # after the last pipeline call, in the same thread

    def _ready(self):
        return self._pipe_done.is_set() and self.pipe is not None

    def _now(self, frame_time=None):
        """Clock of the pipeline (time.monotonic) for its next call; frame_time: when that camera frame was taken
        (time.time). Never earlier than the call before: the pipeline refuses that."""
        now = time.monotonic()
        if frame_time is not None:
            now = max(self._last_now, now - max(0.0, time.time() - frame_time))
        self._last_now = now
        return now

    def _call(self, fn, *args, **kw):
        """One pipeline call; an exception is reported and the loop goes on."""
        try:
            return fn(*args, **kw)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.pipeline_error.emit(f"{type(exc).__name__}: {exc}".splitlines()[0])
            return None

    def _pipe_command(self, cmd, gen):
        if not self._ready():
            if cmd == "reset":
                self.gen = gen
            return None
        if cmd == "reset":
            self.gen = gen
            self.seg = Segmenter(line_frac=LINE_RATIO)
            return self._call(self.pipe.reset)
        word = None
        if cmd in ("start_ksl", "start_guide"):
            gen, word = gen
        if gen != self.gen:
            return None                          # stale: the user started over
        if cmd == "start_ksl":
            result = self._call(self.pipe.start_ksl, word, now=self._now())
        elif cmd == "start_guide":
            result = self._call(self.pipe.start_guide, word)
        elif cmd == "replay_guide":
            if self.pipe.state not in ("ksl", "success"):
                return None
            result = self._call(self.pipe.replay_guide)
        elif cmd == "keep_listening":
            result = self._call(self.pipe.keep_listening)
        else:
            if self.pipe.state != "guide":
                return None                      # not in the guide step any more
            fn = self.pipe.skip_guide if cmd == "skip_guide" else self.pipe.guide_finished
            result = self._call(fn, now=self._now())
        if result is not None and result["event"] in SEG_RESET_EVENTS:
            self.seg = Segmenter(line_frac=LINE_RATIO)
        return result

    def _run(self):
        threading.Thread(target=self._load_pipeline, daemon=True).start()
        from evaluate_wrist import pose_point

        if self.phone:
            from tools.phone_demo.server import to_keypoints
            grab = None
            self.camera_state.emit("phone", "")
        else:
            settings = load_cam_settings()
            self.camera_state.emit("searching", "")
            cams = find_cameras()
            src = default_camera(cams)
            self.cameras_found.emit(cams, src)
            grab = self._open(src, cams, settings) if src is not None else None
            if src is None:
                self.camera_state.emit("failed", "no camera")
        # self.seg mirrors the pipeline's own Segmenter (same frames, same times, reset on the same events);
        # it only drives the on-screen cues: start line, "watching" border, hold-still meter.
        self.seg, n, times = Segmenter(line_frac=LINE_RATIO), -1, []

        with (nullcontext() if self.phone else Tracker()) as tracker:
            if tracker:
                tracker.watch(grab)
            while not self._stop:
                while not self._cmds.empty():
                    cmd, value = self._cmds.get()
                    if self.phone and cmd in ("camera", "rescan", "unmirror"):
                        continue
                    if cmd in ("camera", "rescan"):
                        if grab is not None:
                            grab.close()
                            grab = None
                        if cmd == "rescan":
                            self.camera_state.emit("searching", "")
                            cams = find_cameras()
                            value = src if any(c["index"] == src and c["ok"] for c in cams) else default_camera(cams)
                            self.cameras_found.emit(cams, value)
                        src = value
                        grab = self._open(src, cams, settings) if src is not None else None
                        if src is None:
                            self.camera_state.emit("failed", "no camera")
                        tracker.watch(grab)
                        self._recent.clear()
                        n, times = -1, []
                    elif cmd == "unmirror" and grab is not None:
                        grab.unmirror = bool(value)
                        tracker.watch(grab)
                        self._recent.clear()
                        settings[camera_key(src, cams)] = {"unmirror": grab.unmirror}
                        save_cam_settings(settings)
                    elif cmd in ("reset", "skip_guide", "guide_finished", "replay_guide", "keep_listening", "start_ksl",
                                 "start_guide"):
                        self._step(self._pipe_command(cmd, value))
                if self.phone:
                    msg = self.phone_frames.pop() if self.phone_frames else None
                    if msg is not None:
                        try:
                            kp, w, h = to_keypoints(msg)
                        except (ValueError, TypeError, OverflowError):
                            continue
                        if any(abs(v) > 1e6 for part in ("pose", "left_hand", "right_hand")
                               for point in kp[part] or [] for v in point):
                            continue
                        img = self._skeleton(self._display_points(kp, w, h, time.monotonic()), w, h)
                        samples = [(kp, time.time(), (w, h))]
                    else:
                        if times and time.monotonic() - times[-1] > 2:
                            self.camera_state.emit("phone", "")
                            times.clear()
                            self._visible_points.clear()
                if grab is None and (not self.phone or msg is None):  # no camera: keep the countdown going
                    if self._ready():
                        self._step(self._call(self.pipe.tick, now=self._now()))
                    if not self.phone or not times:
                        self._emit(False, (1, 1), None, times)
                    time.sleep(0.05)
                    continue

                if tracker:
                    img, _, n = grab.read(n)
                    samples = tracker.take()
                for kp, t, (w, h) in samples:
                    now = self._now(t)
                    times = (times + [now])[-30:]
                    live = False
                    if self._ready() and self.active:
                        before = self.pipe.state
                        pipe = self._call(self.pipe.process_keypoints, kp, now=now, width=w, height=h)
                        if pipe is not None:
                            ev = pipe["event"]
                            if ev == "ksl_started":
                                self.seg = tune_segmenter(Segmenter(line_frac=LINE_RATIO), pipe["target"]["label"])
                            if before in ("asl", "ksl") or ev == "ksl_started":
                                masked = kp
                                if any(pose_point(kp, j) is None for j in (11, 12)):     # same rule as the pipeline
                                    masked = {**kp, "pose": None, "left_hand": None, "right_hand": None}
                                self.seg.push(now, masked, height=h)
                            if ev in SEG_RESET_EVENTS:
                                self.seg = Segmenter(line_frac=LINE_RATIO)
                            live = pipe["state"] in ("asl", "ksl")
                            self._step(pipe)
                    self._recent.append(kp)
                    self._emit(live, (w, h), kp, times)
                self.frame_ready.emit(self._view(img, tracker.kp or NO_KP) if tracker else img)
        if grab is not None:
            grab.close()

    def _step(self, result):
        if result is not None:
            self.step.emit(result | {"gen": self.gen})
            if self.phone:
                if self.phone_session is None:
                    from tools.phone_demo.server import Session
                    self.phone_session = Session(self.pipe)
                self.phone_results.append(self.phone_session.view(result) | {"desktop": True})

    def _box(self, w, h, line):
        """The chest box of the target word (이름) while it is its turn (countdown and KSL), as the picture is shown."""
        if not (self._ready() and self.active and self.pipe.state in ("preparing", "ksl")):
            return None
        from tools.ksl.sign_feedback import CHEST_BOX_WORDS, guide_box
        if (self.pipe.target or {}).get("label") not in CHEST_BOX_WORDS:
            return None
        box = guide_box(list(self._recent), line)
        if box is None:
            return None
        x0, y0, x1, y1 = box[0] / w, box[1] / h, box[2] / w, box[3] / h
        return (1 - x1, y0, 1 - x0, y1) if self.mirror_view else (x0, y0, x1, y1)

    def _emit(self, live, size, kp, times):
        """Cues for the camera view and the hold-still meter (live = the pipeline is watching for a sign; size = picture
        width and height)."""
        seg, (w, h) = self.seg, size
        line = seg.line_y() if live else None
        elapsed = seg.buf[-1]["t"] - seg.buf[seg.start]["t"] if live and seg.recording() and seg.start is not None else 0.0
        early = seg.still_tips and elapsed < seg.still_min       # WAIT_WORDS: a pause this early does not end it, so no "Done!"
        self.status.emit({
            "recording": live and seg.recording(),
            "still": seg.still if live and not early else 0.0, "waiting": live and seg.waiting(),
            "elapsed": elapsed,
            "fps": rate(times),
            "line": line / h if line is not None and 0 < line < h else None,
            "hands": bool(kp and (kp["left_hand"] or kp["right_hand"])),
            "box": self._box(w, h, LINE_RATIO * h) if kp else None,
        })

    def _display_points(self, kp, w, h, now):
        # Keep brief tracking gaps out of the preview only.
        if self._phone_size != (w, h):
            self._visible_points.clear()
            self._phone_size = (w, h)
        visible = kp.copy()
        for part in ("pose", "left_hand", "right_hand"):
            if kp[part]:
                self._visible_points[part] = (now, kp[part])
            elif part in self._visible_points:
                seen, points = self._visible_points[part]
                if now - seen <= 0.2:
                    visible[part] = points
        return visible

    def _skeleton(self, kp, w, h):
        scale = 960 / max(w, h)
        image = np.full((max(1, round(h * scale)), max(1, round(w * scale)), 3), (43, 28, 31), np.uint8)
        pose = kp["pose"]
        if pose:
            points = [(round(x * scale), round(y * scale)) for x, y, *_ in pose]
            for a, b in ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)):
                cv2.line(image, points[a], points[b], (210, 210, 210), 3, cv2.LINE_AA)
            cv2.circle(image, points[0], 6, (255, 255, 255), -1, cv2.LINE_AA)
        for point in kp["face_anchors"].values():
            if point and all(abs(v) < 1e6 for v in point):
                cv2.circle(image, tuple(round(v * scale) for v in point), 3, (180, 180, 180), -1, cv2.LINE_AA)
        hands = {part: [(x * scale, y * scale) for x, y, *_ in kp[part] or []] for part in HAND_COLORS}
        return self._view(image, hands)

    def _view(self, img, kp):
        """Camera image for display: soft hand skeletons, optional R / L badges, mirrored when mirror view is on."""
        view = img.copy()
        for part, col in HAND_COLORS.items():
            pts = kp[part]
            if not pts:
                continue
            p = [(int(x), int(y)) for x, y, *_ in pts]
            for a, b in HAND_PAIRS:
                cv2.line(view, p[a], p[b], (255, 255, 255), 5, cv2.LINE_AA)
                cv2.line(view, p[a], p[b], col, 2, cv2.LINE_AA)
            for q in p:
                cv2.circle(view, q, 4, col, -1, cv2.LINE_AA)
        if self.mirror_view:
            view = cv2.flip(view, 1)
        if self.show_hand_labels:
            w = view.shape[1]
            for part, col, name in (("right_hand", HAND_COLORS["right_hand"], "R"),
                                    ("left_hand", HAND_COLORS["left_hand"], "L")):
                if kp[part]:
                    x, y = kp[part][0][:2]
                    cx, cy = int(w - x if self.mirror_view else x), int(y) + 34
                    cv2.circle(view, (cx, cy), 22, col, -1, cv2.LINE_AA)
                    cv2.putText(view, name, (cx - 10, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                                cv2.LINE_AA)
        rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        return QImage(np.ascontiguousarray(rgb).data, w, h, 3 * w, QImage.Format_RGB888).copy()
