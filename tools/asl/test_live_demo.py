"""live_demo.Segmenter 단위 테스트 (합성 키포인트, 카메라 없이).

Run: .venv/Scripts/python.exe -m unittest tools/asl/test_live_demo.py
"""
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import live_demo as L  # noqa: E402

FPS = 10
W = 100.0                       # shoulder width in px; shoulders at y = 300, raise line at 300 + 0.9 * W = 390


def frame(y=None, x=300.0):
    """Right wrist at (x, y) px (None = no hand)."""
    pose = [[0.0, 0.0]] * 33
    pose[11], pose[12] = [350.0, 300.0], [250.0, 300.0]
    hand = None if y is None else [[x, y]] + [[x, y - 10.0]] * 20
    return {"pose": pose, "left_hand": None, "right_hand": hand}


def run(track, line_frac=None, height=None, shoulders=True):
    """track: list of wrist y (or None) per frame at FPS -> [(segment, cut, frame index when it ended)]."""
    seg, out = L.Segmenter(line_frac=line_frac), []
    for i, y in enumerate(track):
        kp = frame(*y) if isinstance(y, tuple) else frame(y)
        if not shoulders:
            kp["pose"] = None
        s = seg.push(i / FPS, kp, height=height)
        if s:
            out.append((s, seg.cut, i))
    return out, seg


def moving(n, y0=380.0, amp=40.0):
    """n frames of the wrist moving up and down (well above the still range)."""
    return [(y0 - amp * ((i % 4) / 3), 300.0 + 15 * (i % 3)) for i in range(n)]


class SegmenterTests(unittest.TestCase):
    def test_pause_after_the_sign_ends_it_without_lowering(self):
        track = [None] * 5 + [450.0] * 3 + moving(12) + [(340.0, 300.0)] * 30   # sign, then hold the hands up
        out, seg = run(track)
        self.assertEqual(len(out), 1)
        s, cut, i = out[0]
        self.assertEqual(cut, "still")
        hold_start = 5 + 3 + 12
        self.assertLessEqual(i - hold_start, round((L.STILL_SEC + 0.2) * FPS))   # ~0.4 s after the hands stop
        self.assertTrue(seg.waiting())

    def test_no_new_segment_until_the_hands_go_down(self):
        track = [None] * 5 + moving(12) + [(340.0, 300.0)] * 30 + [None] * 6 + moving(12) + [None] * 8
        out, _ = run(track)
        self.assertEqual([c for _, c, _ in out], ["still", "lower"])

    def test_short_pause_inside_a_sign_does_not_cut(self):
        # 0.5 s pause right after the start (before STILL_MIN_SEC), then more movement, then lowered
        track = [None] * 5 + moving(3) + [(340.0, 300.0)] * 5 + moving(8) + [None] * 8
        out, _ = run(track)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][1], "lower")

    def test_detection_jitter_counts_as_still(self):
        jitter = [(340.0 + (3 if i % 2 else -3), 300.0 + (4 if i % 3 else -4)) for i in range(30)]
        out, _ = run([None] * 5 + moving(12) + jitter)
        self.assertEqual(out[0][1], "still")

    def test_lowering_still_works(self):
        out, _ = run([None] * 5 + moving(14) + [None] * 8)
        self.assertEqual([c for _, c, _ in out], ["lower"])

    def test_max_length(self):
        out, _ = run([None] * 5 + moving(int(L.MAX_SEC * FPS) + 10))
        self.assertEqual(out[0][1], "max")

    def test_fixed_line_follows_the_frame_not_the_shoulders(self):
        # wrist at y 430..470: below the shoulder line (390) but above a fixed line at 0.8 * 600 = 480
        track = [None] * 5 + moving(14, y0=470.0) + [None] * 8
        self.assertEqual(run(track)[0], [])
        out, seg = run(track, line_frac=0.8, height=600)
        self.assertEqual([c for _, c, _ in out], ["lower"])
        self.assertEqual(seg.line_y(), 480.0)

    def test_fixed_line_without_shoulders_does_not_crash(self):
        out, seg = run([None] * 5 + moving(14, y0=470.0) + [None] * 8, line_frac=0.8, height=600, shoulders=False)
        self.assertEqual([c for _, c, _ in out], ["lower"])
        self.assertEqual(seg.still, 0.0)


class WindowTests(unittest.TestCase):
    """The resizable window (drawing only, no real window)."""

    def state(self):
        return {"last": None, "history": [], "model": "cnn", "ksl_model": "cnn", "ksl_models": ["cnn"], "threshold": 0.5,
                "mirror": True, "recording": False, "manual": False, "truth": None, "fps": 30.0, "cam_src": 0,
                "unmirror": False, "cams": [{"index": 0, "name": "cam", "ok": True, "live": True}]}

    def test_picture_fills_any_window_exactly_and_clicks_land(self):
        img, st, text = L.np.zeros((720, 1280, 3), L.np.uint8), self.state(), L.Text()
        lw, lh = L.picture_size(img, "cnn")
        kp = {"pose": None, "left_hand": None, "right_hand": None}
        for size in ((lw, lh), (1176, 728), (1201, 743), (1920, 1009), (2400, 1486)):
            with self.subTest(size=size):
                out = L.draw_picture(size, img, kp, SimpleNamespace(line_y=lambda: 600.0), text, st)
                self.assertEqual(out.shape, (size[1], size[0], 3))
                x0, y0, x1, y1 = next(h for h in st["hits"] if h[4] == "unmirror")[:4]
                s, (ox, oy) = st["scale"], st["origin"]
                x, y = L.to_layout(st, round(ox + (1280 + x0 + 2) * s), round(oy + (y0 + 2) * s))
                self.assertTrue(x0 <= x <= x1 and y0 <= y <= y1)

    def test_dragging_keeps_the_ratio_and_the_smallest_size(self):
        from ctypes import wintypes

        def rect(target, values):
            target.left, target.top, target.right, target.bottom = values

        user32 = SimpleNamespace(GetWindowRect=lambda h, r: rect(r._obj, (100, 100, 916, 539)),   # 800 x 400 + frame
                                 GetClientRect=lambda h, r: rect(r._obj, (0, 0, 800, 400)))
        lock = L.AspectLock("no such window")
        lock.ratio, lock.min_w = 2.0, 600
        for edge in range(1, 9):
            for grow, width in ((100, None), (-700, 600)):
                left, top = edge in (1, 4, 7), edge in (3, 4, 5)
                r = wintypes.RECT(100 - grow * left, 100 - grow * top, 916 + grow * (not left), 539 + grow * (not top))
                lock._fix(user32, None, edge, r)
                w, h = r.right - r.left - 16, r.bottom - r.top - 39
                self.assertAlmostEqual(w / h, 2.0, delta=0.01)
                if width:
                    self.assertEqual(w, width)
                self.assertEqual(r.right if left else r.left, 916 if left else 100)     # the opposite side stays


class KslModelTests(unittest.TestCase):
    """Choosing a trained KSL model (no camera, no real model files)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name

    def model(self, *parts, age=0, data=b"x"):
        path = os.path.join(self.root, *parts, "model.pt")
        os.makedirs(os.path.dirname(path))
        with open(path, "wb") as f:
            f.write(data)
        os.utime(path, (1e9 - age, 1e9 - age))
        return path

    def test_finds_ksl_models_in_number_order_and_nothing_else(self):
        for name in ("ksl_10_c", "ksl_02_a", "ksl_03_b", "ksl_extra"):
            self.model("models", name)
        self.model("output", "check", "ksl_cnn_baseline")                         # experiments are not listed
        self.model("models", "en_v3")                                             # ASL
        os.makedirs(os.path.join(self.root, "models", "ksl_empty"))               # training not finished
        self.assertEqual(list(L.find_ksl_models(self.root)), ["ksl_02_a", "ksl_03_b", "ksl_10_c", "ksl_extra"])
        self.assertEqual([L.model_label(n) for n in ("ksl", "ksl_02_a", "ksl_extra")],
                         ["KSL 1 · DTW (학습 없음)", "KSL 2 · a", "KSL ksl_extra"])

    def test_start_model(self):
        with patch.object(L, "find_ksl_models", return_value={"ksl_02_a": "x", "ksl_03_b": "x", "ksl_03_c": "x"}):
            self.assertEqual([L.start_model(a) for a in ([], ["--asl"])], ["ksl", "asl"])
            self.assertEqual([L.start_model(["--ksl-model", v]) for v in ("dtw", "1", "2", "ksl_02_a", "c")],
                             ["ksl", "ksl", "ksl_02_a", "ksl_02_a", "ksl_03_c"])
            for wrong in (["--ksl-model", "none"], ["--ksl-model"], ["--ksl-model", "3"]):     # 3: two of them
                with self.assertRaises(SystemExit):
                    L.start_model(wrong)

    def test_result_uses_the_threshold_and_the_answer_key_order(self):
        probs = {"hello": .1, "no": .05, "what": .1, "name": .7, "yes": .05}
        r = L.cnn_result({"label": "name", "probs": probs}, "ksl_cnn_v1", .5)
        self.assertEqual((r["label"], r["recognized"], r["model"]), ("name", True, "ksl_cnn_v1"))
        self.assertEqual(list(r["probs"]), ["hello", "no", "what", "yes", "name"])
        self.assertFalse(L.cnn_result({"label": "name", "probs": probs}, "ksl_cnn_v1", .8)["recognized"])
        none = L.cnn_result({"label": None, "reason": "no_valid_hand_features"}, "ksl_cnn_v1", .5)
        self.assertEqual((none["label"], none["recognized"]), (None, False))

    def test_not_a_sign_is_never_recognized(self):
        probs = {"hello": .02, "no": .02, "what": .02, "name": .02, "yes": .02, "none": .9}
        r = L.cnn_result({"label": "none", "probs": probs}, "ksl_cnn_v1", .5)
        self.assertEqual((r["label"], r["asl"], r["recognized"]), ("none", L.NOT_SIGN, False))
        self.assertEqual(list(r["probs"])[-1], "none")

    def test_broken_model_is_reported_not_raised_as_something_else(self):
        path = self.model("models", "ksl_broken")
        models = L.Models()
        models.paths = {"ksl_broken": path}
        for name in ("ksl_broken", "ksl_missing"):
            with self.assertRaises(RuntimeError):
                models.load(name)


if __name__ == "__main__":
    unittest.main()
