"""Background worker for the Sign Practice app: camera -> MediaPipe -> Segmenter -> recogniser, off the UI thread.

Everything here is reused from tools/asl/live_demo.py (Grabber, Segmenter, Models, to_kp) and tools/cameras.py,
so the app cuts and recognises signs exactly like live_demo.py. The UI talks to the worker through request()
and listens to its signals; frames arrive as QImage, already flipped for display when mirror view is on.
"""
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "tools", "asl"), os.path.join(ROOT, "tools"), os.path.join(ROOT, "tools", "ksl")]

from cameras import camera_key, default_camera, find_cameras, load_cam_settings, save_cam_settings  # noqa: E402
from live_demo import Grabber, Models, Segmenter, to_kp  # noqa: E402

# 21-point hand skeleton (MediaPipe HAND_CONNECTIONS), written out so the UI does not need mediapipe.solutions
HAND_PAIRS = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))
HAND_COLORS = {"right_hand": (94, 63, 244), "left_hand": (136, 148, 13)}    # BGR: coral (right), teal (left)


class Engine(QThread):
    frame_ready = Signal(QImage)
    status = Signal(dict)          # recording, still, elapsed, waiting, fps, line (0..1 of the height) or None
    result = Signal(dict)          # recogniser result (live_demo.Models.predict) + "target"
    cameras_found = Signal(list, object)     # cameras.find_cameras(), the camera in use (or None)
    camera_state = Signal(str, str)          # "searching" / "open" / "failed", message
    models_ready = Signal(dict)    # {"ksl": None or error text, "asl": None or error text}

    def __init__(self, model="ksl"):
        super().__init__()
        self._cmds = queue.Queue()
        self._stop = False
        self.target = None             # the word the user picked; segments are ignored while None
        self.model = model
        self.mirror_view = True        # display only
        self.show_hand_labels = False  # R / L badges (shown while the settings dialog is open)
        self.models = Models()
        self.model_errors = {}
        self._models_done = threading.Event()

    # ------------------------------------------------------------ commands from the UI thread
    def request(self, cmd, value=None):
        """cmd: "camera" (index or URL), "rescan", "unmirror" (bool), "reset" (forget the half-cut sign)."""
        self._cmds.put((cmd, value))

    def stop(self):
        self._stop = True
        self.wait(5000)

    # ------------------------------------------------------------ worker thread
    def _load_models(self):
        for name in ("ksl", "asl"):
            try:
                self.models.load(name)
                self.model_errors[name] = None
            except Exception as exc:          # KSL without data/morpheme, ASL without torch / model file, ...
                self.model_errors[name] = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        self._models_done.set()
        self.models_ready.emit(dict(self.model_errors))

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
            self._run()
        except Exception as exc:                 # never die silently: tell the UI, print the details
            import traceback
            traceback.print_exc()
            self.camera_state.emit("failed", f"{type(exc).__name__}: {exc}")

    def _run(self):
        threading.Thread(target=self._load_models, daemon=True).start()
        from keypoints import Extractor                     # imports mediapipe (slow): keep it off the UI thread

        settings = load_cam_settings()
        self.camera_state.emit("searching", "")
        cams = find_cameras()
        src = default_camera(cams)
        self.cameras_found.emit(cams, src)
        grab = self._open(src, cams, settings) if src is not None else None
        if src is None:
            self.camera_state.emit("failed", "no camera")
        seg, n, times = Segmenter(), -1, []

        with Extractor() as ex:
            while not self._stop:
                while not self._cmds.empty():
                    cmd, value = self._cmds.get()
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
                        seg, n, times = Segmenter(), -1, []
                    elif cmd == "unmirror" and grab is not None:
                        grab.unmirror = bool(value)
                        settings[camera_key(src, cams)] = {"unmirror": grab.unmirror}
                        save_cam_settings(settings)
                        seg = Segmenter()
                    elif cmd == "reset":
                        seg = Segmenter()
                if grab is None:
                    time.sleep(0.05)
                    continue

                img, t, n = grab.read(n)
                kp = ex.process(img)
                times = (times + [t])[-30:]
                out = seg.push(t, kp)
                if out is not None and self.target is not None:
                    self._recognise(out, img.shape)
                line = seg.line_y()
                h = img.shape[0]
                self.status.emit({
                    "recording": seg.recording() and self.target is not None,
                    "still": seg.still, "waiting": seg.waiting(),
                    "elapsed": t - seg.buf[seg.start]["t"] if seg.recording() and seg.start is not None else 0.0,
                    "fps": (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0,
                    "line": line / h if line is not None and 0 < line < h else None,
                    "hands": bool(kp["left_hand"] or kp["right_hand"]),
                })
                self.frame_ready.emit(self._view(img, kp))
        if grab is not None:
            grab.close()

    def _recognise(self, s, shape):
        target = self.target
        if not self._models_done.wait(timeout=0.01) or self.model_errors.get(self.model):
            reason = "loading" if not self._models_done.is_set() else self.model_errors.get(self.model)
            self.result.emit({"label": None, "recognized": False, "reason": reason, "target": target,
                              "model": self.model})
            return
        kp = to_kp(s["frames"], s["fps"], shape[1], shape[0], video="app")
        r = self.models.predict(self.model, kp)
        self.result.emit(r | {"target": target, "seconds": s["seconds"]})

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
