"""live_demo 단위 테스트: Segmenter, 창, 모델 선택, 인식 / 촬영 화면 전환 (합성 키포인트, 카메라 없이).

Run: .venv/Scripts/python.exe -m unittest tools/asl/test_live_demo.py
"""
import contextlib
import csv
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import keypoints  # noqa: E402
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

    def test_a_waving_finger_is_not_still_when_the_tips_count(self):
        def cut_at(tips, waving):                                               # the wrist never moves
            seg = L.Segmenter()
            seg.still_tips = tips
            for i in range(40):
                kp = frame(340.0)
                kp["right_hand"][8] = [300.0 + (60 if waving and i // 3 % 2 else 0), 300.0]
                if seg.push(i / FPS, kp):
                    return i / FPS, seg.cut
        self.assertEqual(cut_at(False, True), cut_at(False, False))             # as before: only the wrist
        self.assertEqual(cut_at(True, False), cut_at(False, False))
        self.assertEqual(cut_at(True, True)[1], "max")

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
    def test_final_status_uses_target_and_form(self):
        result = {"recognized": True, "label": "yes", "form": {"passed": False}}
        self.assertEqual(L.final_status(result, None)[0], "실패")
        result["form"]["passed"] = True
        self.assertEqual(L.final_status(result, None)[0], "성공")
        self.assertEqual(L.final_status(result, "hello")[0], "실패")
        self.assertEqual(L.final_status(dict(result, form_pass=0), "yes")[0], "실패")
        self.assertEqual(L.final_status(dict(result, recognized=False), None)[0], "실패")
        self.assertEqual(L.final_status(dict(result, form={}), None)[0], "판정 보류")

    """The resizable window (drawing only, no real window)."""

    def state(self):
        return {"last": None, "history": [], "model": "cnn", "ksl_model": "cnn", "ksl_models": ["cnn"], "threshold": 0.5,
                "mirror": True, "recording": False, "manual": False, "truth": None, "fps": 30.0, "kp_fps": 10.0, "cam_src": 0,
                "unmirror": False, "cams": [{"index": 0, "name": "cam", "ok": True, "live": True}]}

    def test_cnn_dtw_button_opens_weights_and_rescores(self):
        from ksl.recognize_dtw import DEFAULT_WEIGHTS
        sys.path.insert(0, os.path.join(L.ROOT, "tools", "ksl"))
        self.addCleanup(sys.path.pop, 0)
        st = self.state()
        screen = L.Recognition(st, L.Text(), "cnn")
        screen.models = L.Models()
        rec = SimpleNamespace(weights={w: DEFAULT_WEIGHTS.copy() for w in L.WORDS},
                              spread={w: 1.0 for w in L.WORDS}, set_weight=Mock(return_value=1.25))
        screen.models.loaded["ksl"] = rec
        img = L.np.zeros((720, 1280, 3), L.np.uint8)
        kp = {"pose": None, "left_hand": None, "right_hand": None}
        size = screen.layout(img)
        screen.picture(size, img, kp)
        self.assertIn("dtw", [hit[4] for hit in st["hits"]])
        screen.click("dtw", None)
        self.assertEqual(screen.layout(img)[0], size[0] + L.WEIGHT_W)
        screen.picture(screen.layout(img), img, kp)
        step = next(hit[5] for hit in st["hits"] if hit[4:] == ("wstep", ("shape", L.WEIGHT_STEP)))
        st.update(last={}, last_kp=kp)
        with patch.object(screen, "rescore_last") as rescore:
            screen.click("wstep", step)
            rescore.assert_called_once()
        rec.set_weight.assert_called_once_with(L.WORDS[0], "shape", 1.25)
        st["last"] = None
        screen.key(ord("d"))
        self.assertEqual(screen.layout(img), size)

    def test_picture_fills_any_window_exactly_and_clicks_land(self):
        img, st, text = L.np.zeros((720, 1280, 3), L.np.uint8), self.state(), L.Text()
        lw, lh = L.picture_size(img, st, text)
        kp = {"pose": None, "left_hand": None, "right_hand": None}
        for size in ((lw, lh), (1176, 728), (1201, 743), (1920, 1009), (2400, 1486)):
            with self.subTest(size=size):
                out = L.draw_picture(size, img, kp, SimpleNamespace(line_y=lambda: 600.0), text, st)
                self.assertEqual(out.shape, (size[1], size[0], 3))
                x0, y0, x1, y1 = next(h for h in st["hits"] if h[4] == "unmirror")[:4]
                s, (ox, oy) = st["scale"], st["origin"]
                x, y = L.to_layout(st, round(ox + (L.LEFT_W + x0 + 2) * s), round(oy + (y0 + 2) * s))
                self.assertTrue(x0 <= x <= x1 and y0 <= y <= y1)

    def test_the_camera_size_does_not_change_the_text_size_and_models_can_be_clicked(self):
        st, text = self.state() | {"ksl_models": [f"ksl_{i:02d}_cnn_gru_five_mixed" for i in range(2, 12)]}, L.Text()
        kp, seg, layouts = {"pose": None, "left_hand": None, "right_hand": None}, SimpleNamespace(line_y=lambda: None), set()
        for w, h in ((640, 480), (1920, 1080), (720, 1280)):
            img = L.np.full((h, w, 3), 255, L.np.uint8)
            layouts.add(L.picture_size(img, st, text))
            out = L.draw_picture((1230, 993), img, kp, seg, text, st)
            ys, xs = L.np.nonzero((out[:, :int(L.LEFT_W * st["scale"])] == 255).all(axis=2))    # the white camera picture
            vw, vh, _ = L.view_size(img)
            self.assertAlmostEqual(vw / vh, w / h)
            self.assertGreaterEqual(len(xs), .98 * vw * vh * st["scale"] ** 2)                    # all of it is there
            models = [hit for hit in st["hits"] if hit[4] == "model"]
            self.assertEqual(len(models), 2 + 11)                                                # ASL / KSL, DTW + 10 models
            self.assertTrue(all(-L.LEFT_W < x0 < x1 < 0 and L.PAD + vh < y0 < y1 for x0, y0, x1, y1, *_ in models))
        self.assertEqual(layouts, {(L.LEFT_W + L.PANEL_W, L.MIN_H)})

    def test_the_capture_screen_keeps_its_text_size_whatever_the_camera_and_the_number_of_signers(self):
        st = self.state() | {"mode": "capture"}
        screen = L.Capture(st, L.Text(), None, words=["hello", "no", "what", "yes", "you", "name"], signer="REAL19")
        screen.cam = SimpleNamespace(recording=False, fps=lambda: 30.0)
        st["words"], st["classes"] = screen.words, {c: c for c in L.CLASS_INFO} | {"none_paper": "", "none_ok": ""}
        kp, layouts, heights = {"pose": None, "left_hand": None, "right_hand": None}, set(), []
        with patch.multiple(L, TAKES="no such folder", TAKE_LOG="no such file"):
            screen.recount()
            for signers, (w, h) in ((3, (640, 480)), (3, (1920, 1080)), (3, (720, 1280)), (40, (1920, 1080))):
                st["signer_ids"] = [f"REAL{i}" for i in range(19, 19 + signers)]
                img = L.np.full((h, w, 3), 255, L.np.uint8)
                size = screen.layout(img)
                layouts.add(size)
                screen.tick()
                out = screen.picture(size, img, kp)
                (box, _), left = L.capture_boxes(screen.text, st), L.CAPTURE_LEFT_W
                vw, vh, _ = L.view_size(img, box)
                heights.append(box[1])
                self.assertGreaterEqual((out[:, :left] == 255).all(axis=2).sum(), .9 * vw * vh)       # the whole picture, but for its label
                hits = [hit for hit in st["hits"] if hit[4] not in ("classes", "takes")]            # those two: wheel areas
                self.assertEqual(sum(hit[4] == "signer" for hit in hits), signers + 2)
                self.assertEqual(sum(hit[4] == "word" for hit in hits), 6)
                for i, (x0, y0, x1, y1, *_) in enumerate(hits):
                    self.assertTrue(-left <= x0 < x1 <= L.CAPTURE_PANEL_W and 0 <= y0 < y1 <= size[1])
                    self.assertTrue(x0 >= 0 or y0 >= L.PAD + vh)                                    # not on the picture
                    self.assertFalse([b for b in hits[i + 1:] if x0 < b[2] and b[0] < x1 and y0 < b[3] and b[1] < y1])
        self.assertEqual(layouts, {(L.CAPTURE_LEFT_W + L.CAPTURE_PANEL_W, L.CAPTURE_MIN_H)})
        self.assertLess(heights[-1], heights[0])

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
    def test_you_is_excluded_without_promoting_the_runner_up(self):
        raw = {"label": "you", "probs": {"you": .6, "yes": .4}, "recognized": True}
        for result in (L.exclude_you(raw), L.cnn_result(raw, "ksl_example", .5)):
            self.assertIsNone(result["label"])
            self.assertFalse(result["recognized"])
            self.assertNotIn("you", result["probs"])
        self.assertNotIn("you", L.TRUTH_WORDS)
        self.assertNotIn("you", L.Log.FIELDS)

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
            self.assertEqual([L.start_model(a) for a in ([], ["--asl"])], ["ksl_03_b", "asl"])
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

    def test_name_has_to_be_signed_in_the_chest_box(self):
        def clip(index_y):                               # shoulders 250-350 at y 300: the box is x 305-365, y 290-365
            frames = [frame(330.0, 300.0) for _ in range(6)]
            for f in frames:
                f["right_hand"][4], f["right_hand"][8] = [330.0, 335.0], [340.0, index_y]
            return L.to_kp(frames, FPS, 640, 480)
        probs = {"hello": .1, "no": .05, "what": .1, "name": .7, "yes": .05}
        name = L.cnn_result({"label": "name", "probs": probs}, "ksl_cnn_v1", .5)
        inside, outside = L.check_rule(name, clip(315.0)), L.check_rule(name, clip(270.0))
        self.assertEqual((inside["recognized"], L.broke_rule(inside)), (True, False))
        self.assertEqual((outside["recognized"], outside["label"], L.broke_rule(outside)), (False, "name", True))
        self.assertEqual((outside["rule"]["box"], outside["rule"]["note"]), ([305.0, 290.0, 365.0, 365.0], "네모 안 0%"))
        low = L.cnn_result({"label": "name", "probs": probs}, "ksl_cnn_v1", .8)
        self.assertFalse(L.check_rule(low, clip(315.0))["recognized"])                # the box does not replace the score
        yes = L.cnn_result({"label": "yes", "probs": probs | {"yes": .8}}, "ksl_cnn_v1", .5)
        self.assertEqual(L.check_rule(yes, clip(270.0)), yes)

    def wave(self, xs, hand="right_hand", fps=FPS, right_arm=True):
        """The wrist stays where it is, the index fingertip goes through xs (shoulders are 100 px apart)."""
        frames = [frame(330.0, 300.0) for _ in xs]
        for f, x in zip(frames, xs):
            f["right_hand"][5:9] = [[float(x), y] for y in (310, 300, 290, 280)]
            for base in (1, 9, 13, 17):
                f["right_hand"][base:base + 4] = [[x, 310], [x, 300], [x + 10, 300], [x + 10, 310]]
            f["left_hand"], f["right_hand"] = (f["right_hand"], None) if hand == "left_hand" else (None, f["right_hand"])
            f["pose"][16] = f["pose"][16] if right_arm else None
        return L.to_kp(frames, fps, 640, 480)

    def test_what_requires_only_index_extended_during_wave(self):
        straight = [[0, 0], [0, -10], [0, -20], [0, -30]]
        bent = [[0, 0], [0, -10], [10, -10], [10, 0]]
        for side in ("right_hand", "left_hand"):
            for wrong in (None, 5, 9, 13, 17):
                clip = self.wave([300, 320, 300, 320, 300], side, right_arm=side == "right_hand")
                for frame in clip["frames"]:
                    points = frame[side]
                    x = points[8][0]
                    for base in (1, 5, 9, 13, 17):
                        extended = (base == 5) != (base == wrong)
                        points[base:base + 4] = [[x + dx, 310 + dy] for dx, dy in (straight if extended else bent)]
                result = L.check_rule({"label": "what", "recognized": True}, clip)
                self.assertEqual(result["recognized"], wrong is None, (side, wrong))

    def test_what_has_to_be_waved(self):
        probs = {"hello": .05, "no": .05, "what": .8, "name": .05, "yes": .05}
        what = L.cnn_result({"label": "what", "probs": probs}, "ksl_cnn_v1", .5)
        for hand, right_arm in (("right_hand", True), ("left_hand", False), ("left_hand", True)):
            results = [L.check_rule(what, self.wave(xs, hand, right_arm=right_arm))
                       for xs in ([300] * 12, [300] * 4 + [320] * 8, [300] * 4 + [320] * 4 + [300] * 4)]
            self.assertEqual([(r["recognized"], L.broke_rule(r), r["rule"]["note"]) for r in results],
                             [(False, True, "흔들기 왕복 0번"), (False, True, "흔들기 왕복 0.5번"), (True, False, "흔들기 왕복 1번")])
        slow = L.check_rule(what, self.wave([300] * 12, fps=3.4))                      # too slow to count: it says so
        self.assertEqual((slow["recognized"], slow["rule"]["warn"]), (True, True))
        self.assertIn("초당 3.4장", slow["rule"]["note"])
        self.assertFalse(L.check_rule(what, self.wave([300] * 12, fps=3.6))["recognized"])
        low = L.cnn_result({"label": "what", "probs": probs}, "ksl_cnn_v1", .9)
        self.assertFalse(L.check_rule(low, self.wave([300, 320] * 6))["recognized"])  # waving does not replace the score

    def without_answers(self):
        """Models whose reference signs could not be read: no form line."""
        models = L.Models()
        models.answer_thread = threading.Thread(target=lambda: None)
        models.answer_thread.start()
        return models

    def test_no_rejects_inward_thumb_on_either_hand(self):
        for side, direction in (("right_hand", -1), ("left_hand", 1)):
            for offset in (-30, 0, 30):
                clip = self.wave([300] * 9, side)
                for f in clip["frames"]:
                    f[side][4] = [300 + direction * offset, 330]
                result = L.check_rule({"label": "no", "recognized": True}, clip)
                self.assertEqual(result["recognized"], offset >= 0)

    def test_no_with_folded_index_fingers_is_not_recognized(self):
        for side in ("right_hand", "left_hand"):
            for points, passed in (([[300, y] for y in (310, 280, 260, 240)], True),
                                   ([[300, 310], [300, 280], [305, 295], [306, 305]], False)):
                clip = self.wave([300] * 9, side)
                for f in clip["frames"]:
                    f[side][5:9] = [[float(x), float(y)] for x, y in points]
                    f[side][4] = [300 + (-30 if side == "right_hand" else 30), 330]
                result = L.check_rule({"label": "no", "recognized": True}, clip)
                self.assertEqual((result["recognized"], L.broke_rule(result)), (passed, not passed))
                if not passed:
                    self.assertEqual(result["rule"]["note"], "엄지와 함께 검지도 펴 주세요")

    def test_every_ksl_model_uses_the_rules_and_asl_does_not(self):
        models, still = self.without_answers(), self.wave([300] * 12)
        probs = {"hello": .05, "no": .05, "what": .8, "name": .05, "yes": .05}
        dtw = {"id": 2, "label": "what", "distances": {"what": 1.0, "no": 2.0}, "ratio": 1.0, "recognized": True, "margin": .5,
               "nearest": "x"}
        asl = {"label": "what", "asl": "WHAT", "confidence": .9, "recognized": True, "probs": {}}
        for name, answer in (("ksl_a", {"label": "what", "probs": probs}), ("ksl", dtw), ("asl", asl)):
            models.loaded[name] = SimpleNamespace(predict_keypoints=lambda kp, trimmed, answer=answer: answer)
            models.threshold[name] = .5
        with patch.object(L, "is_cnn", lambda name: name == "ksl_a"):
            self.assertEqual([models.predict(n, still)["recognized"] for n in ("ksl_a", "ksl", "asl")], [False, False, True])
            self.assertTrue(models.predict("ksl", self.wave([300, 320] * 6))["recognized"])

    def test_a_left_handed_sign_is_mirrored_for_a_trained_model(self):
        models, got = self.without_answers(), []
        def predict(kp, trimmed):
            got.append(kp)
            return {"label": "yes", "probs": {"yes": .8, "no": .2}}
        models.loaded["ksl_a"], models.threshold["ksl_a"] = SimpleNamespace(predict_keypoints=predict), .5
        right, left = self.wave([300] * 6), self.wave([300] * 6, "left_hand", right_arm=False)
        both = self.wave([300] * 6)
        for f in both["frames"]:
            f["left_hand"] = [list(p) for p in f["right_hand"]]
        no_shoulders = L.to_kp([frame(330.0) | {"pose": None}] * 6, FPS, 640, 480)
        with patch.object(L, "is_cnn", lambda name: name == "ksl_a"):
            results = [models.predict("ksl_a", kp) for kp in (right, left, both)]
            lost = models.predict("ksl_a", no_shoulders)
        self.assertEqual([r["mirrored"] for r in results], [False, True, False])
        self.assertIs(got[0], right)
        self.assertIs(got[2], both)
        self.assertEqual((got[1]["frames"][0]["left_hand"], got[1]["frames"][0]["right_hand"][0]), (None, [640 - 300.0, 330.0]))
        self.assertIsNone(left["frames"][0]["right_hand"])                            # what is saved stays as it was
        self.assertEqual((lost["label"], len(got)), (None, 3))

    def test_dtw_compares_you_but_never_answers_it(self):
        def dtw(label, distances):
            return {"id": 4, "label": label, "ratio": .9, "margin": .3, "recognized": True, "reason": None, "nearest": {},
                    "distances": distances}
        you, yes = dtw("you", {"you": .1, "yes": .2, "what": .4}), dtw("yes", {"yes": .1, "you": .2, "what": .4})
        r = L.ksl_result(you)
        self.assertEqual((r["label"], r["recognized"], r["reason"], r["model"]), (None, False, "excluded_word", "ksl"))
        self.assertEqual((list(r["probs"]), list(r["values"])), (["what", "yes"], ["what", "yes"]))
        self.assertEqual((L.ksl_result(yes)["label"], L.ksl_result(yes)["recognized"]), ("yes", True))
        made = []
        def recognizer(words):
            made.append(words)
            return SimpleNamespace(max_ratio=2.0, predict_keypoints=lambda kp, trimmed: you)
        models = self.without_answers()
        models.loaded["ksl_a"], models.threshold["ksl_a"] = SimpleNamespace(
            predict_keypoints=lambda kp, trimmed: {"label": "yes", "probs": {"yes": .8, "no": .2}}), .5
        models.dtw_check = True
        with patch.object(L, "is_cnn", lambda name: name == "ksl_a"), \
                patch.dict(sys.modules, {"recognize_dtw": SimpleNamespace(DTWRecognizer=recognizer)}):
            both = models.predict("ksl_a", self.wave([300] * 6))
        self.assertIn("you", made[0])                                                 # without it 당신 would be 무엇 or 맞다
        self.assertEqual((both["label"], both["recognized"], both["dtw_label"], both["dtw_excluded"]), ("yes", False, None, True))

    def test_the_apps_form_check_is_shown_and_never_changes_the_answer(self):
        from tools.ksl import sign_feedback as fb
        models, clip = self.without_answers(), self.wave([300, 320] * 6)
        bad = {"passed": False, "issues": [{"code": "out_of_box", "hand": "right", "value": 0, "blocking": True}]}
        def answer(word, form=bad, name="ksl_a"):
            probs = {w: .8 if w == word else .04 for w in ("hello", "no", "what", "name", "yes", "none")}
            raw = {"label": word, "asl": word, "confidence": .8, "recognized": True, "probs": probs}
            models.loaded[name] = SimpleNamespace(predict_keypoints=lambda kp, trimmed: raw)
            models.threshold[name] = .5
            with patch.object(L, "is_cnn", lambda n: n == "ksl_a"), patch.object(fb, "check", return_value=form) as check:
                return models.predict(name, clip), check
        self.assertNotIn("form", answer("yes")[0])                                    # no reference signs
        models.answers = SimpleNamespace(templates=[{"word": "yes"}], weights="file")
        r, check = answer("yes")
        self.assertEqual((r["label"], r["recognized"], r["form"]["line"]), ("yes", True, (False, "불합격 · 손을 얼굴 앞으로")))
        self.assertEqual((check.call_args.args[0].weights, check.call_args.args[1:]), ("file", (clip, "yes")))
        self.assertNotIn("form", answer("yes", None)[0])                              # no shoulders
        for word, name in (("none", "ksl_a"), ("hello", "ksl_a"), ("yes", "asl")):    # not a sign, no reference, ASL
            r, check = answer(word, name=name)
            self.assertNotIn("form", r)
            check.assert_not_called()
        models.loaded["ksl"] = SimpleNamespace(weights="panel")                       # DTW's weights panel
        self.assertEqual(answer("yes")[1].call_args.args[0].weights, "panel")

    def test_missing_reference_signs_only_leave_the_form_line_out(self):
        from tools.ksl import recognize_dtw as rd
        for error in (SystemExit("no data"), OSError("no data")):
            models, out = L.Models(), io.StringIO()
            with patch.object(rd, "load_templates", side_effect=error), contextlib.redirect_stdout(out):
                r = models.check_form({"label": "yes"}, self.wave([300] * 6))
            self.assertEqual(r, {"label": "yes"})
            self.assertIn("no data", out.getvalue())

    def test_only_ksl_waits_for_the_finger(self):
        from ksl.sign_rules import WAVE_STILL_MIN
        screen = L.Recognition({"mirror": True}, None, model="asl")
        screen.models = SimpleNamespace(load=lambda name: None, threshold={"asl": .4, "ksl": 1.0, "ksl_a": .5})
        now = lambda: (screen.seg.still_tips, screen.seg.still_min)      # noqa: E731
        asl, ksl = (False, L.STILL_MIN_SEC), (True, WAVE_STILL_MIN)
        screen.reset()
        self.assertEqual(now(), asl)
        screen.st["model"] = "asl"
        with contextlib.redirect_stdout(io.StringIO()):
            for name, expected in (("ksl", ksl), ("asl", asl), ("ksl_a", ksl)):
                screen.switch_model(name)
                self.assertEqual(now(), expected)
        screen.reset()
        self.assertEqual(now(), ksl)

    def test_the_gauge_is_full_only_when_the_sign_ends(self):
        for model, least in (("asl", L.STILL_MIN_SEC), ("ksl", 1.5)):
            screen, shown = L.Recognition({"mirror": True}, None), []
            screen.st["model"], ended = model, []
            screen.tune()
            screen.finish = lambda s, mode: ended.append((s, mode))
            for i in range(40):
                screen.step(frame(340.0), i / FPS, (640, 480))
                if ended:
                    break
                shown.append(screen.st["still"])
            self.assertEqual(ended[0][1], "auto-still")
            self.assertGreaterEqual(ended[0][0]["seconds"], least)
            self.assertEqual(shown, sorted(shown))
            self.assertGreater(shown[-1], 0)
            self.assertLess(shown[-1], L.STILL_SEC)

    def test_box_is_drawn_only_for_models_that_know_the_word(self):
        screen = L.Recognition({"model": "ksl_a"}, None)
        screen.models = SimpleNamespace(loaded={"ksl_a": SimpleNamespace(labels=["what", "name"])})
        box = screen.sign_box(frame())
        self.assertEqual(box, [305.0, 290.0, 365.0, 365.0])
        self.assertIsNone(screen.sign_box(frame() | {"pose": None}))
        for loaded in ({"ksl_a": SimpleNamespace(labels=["what"])}, {}):
            screen.models = SimpleNamespace(loaded=loaded)
            self.assertIsNone(screen.sign_box(frame()))
        for model in ("ksl", "asl"):                     # DTW here and ASL never answer 이름
            screen.st["model"] = model
            self.assertIsNone(screen.sign_box(frame()))
        img, kp = L.np.zeros((480, 640, 3), L.np.uint8), frame() | {"pose": None}
        view = L.draw_view(img, kp, SimpleNamespace(line_y=lambda: None), True, False, False, box=box, box_col="warn")
        self.assertEqual(tuple(view[330, 640 - 1 - 305]), L.bgr("warn"))              # mirrored with the picture

    def test_broken_model_is_reported_not_raised_as_something_else(self):
        path = self.model("models", "ksl_broken")
        models = L.Models()
        models.paths = {"ksl_broken": path}
        for name in ("ksl_broken", "ksl_missing"):
            with self.assertRaises(RuntimeError):
                models.load(name)


class FakeCap:
    """A camera that gives 640 x 480 until another size is asked for."""

    def __init__(self, *_):
        self.size, self.asked = [640, 480], []

    def isOpened(self):
        return True

    def get(self, prop):
        return self.size[0 if prop == L.cv2.CAP_PROP_FRAME_WIDTH else 1]

    def set(self, prop, v):
        self.asked.append(v)
        self.size[0 if prop == L.cv2.CAP_PROP_FRAME_WIDTH else 1] = v

    def read(self):
        time.sleep(.005)
        return True, L.np.zeros((self.size[1], self.size[0], 3), L.np.uint8)

    def release(self):
        pass


class CameraTests(unittest.TestCase):
    def camera(self, size=None):
        with patch.object(L.cv2, "VideoCapture", FakeCap):
            cam = L.Camera(0, size=size)
        self.addCleanup(cam.close)
        return cam

    def test_size_follows_the_screen_and_no_old_picture_is_left(self):
        cam = self.camera()
        self.assertEqual(cam.read(-1)[0].shape, (480, 640, 3))
        self.assertEqual(cam.cap.asked, [])                          # 인식: the camera's own size, like the app
        for size, shape in (((1280, 720), (720, 1280, 3)), (None, (480, 640, 3)), ((1280, 720), (720, 1280, 3))):
            cam.request(size)
            self.assertEqual(cam.read(-1)[0].shape, shape)
        self.assertGreater(len(cam.times), 0)

    def test_starting_on_the_capture_screen(self):
        cam = self.camera((1280, 720))
        self.assertEqual(cam.read(-1)[0].shape, (720, 1280, 3))
        cam.request(None)
        self.assertEqual(cam.read(-1)[0].shape, (480, 640, 3))


class FakeGrabber:
    """A camera whose newest frame is set by the test. The frame's value is its number."""

    def __init__(self):
        self.n, self.ok = 0, True

    def shoot(self):
        self.n += 1

    def read(self, last_n):
        while self.ok:
            n = self.n
            if n != last_n and n:
                return L.np.full((48, 64, 3), n % 256, L.np.uint8), 100.0 + n / 30, n
            time.sleep(.001)


class TrackerTests(unittest.TestCase):
    """The extraction thread, with an Extractor that waits until the test lets it finish a frame."""

    def setUp(self):
        test, self.made, self.go, self.busy, self.fail = self, [], threading.Semaphore(0), threading.Event(), None

        class Slow:
            def __init__(self):
                self.seen, self.closed = [], False
                test.made.append(self)

            def process(self, img):
                self.seen.append(int(img[0, 0, 0]))
                test.busy.set()
                test.go.acquire(timeout=5)
                if test.fail:
                    raise test.fail
                return {**L.NO_KP, "n": int(img[0, 0, 0])}

            def close(self):
                self.closed = True

        patcher = patch.object(keypoints, "Extractor", Slow)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tracker, self.cam = L.Tracker(), FakeGrabber()
        self.addCleanup(self.stop)

    def stop(self):
        self.cam.ok = False
        self.go.release(50)
        self.tracker.close()
        self.assertFalse(self.tracker.thread.is_alive())
        self.assertTrue(all(ex.closed for ex in self.made))

    def until(self, ok):
        t0 = time.time()
        while not ok():
            self.assertLess(time.time() - t0, 5)
            time.sleep(.002)

    def in_process(self):
        self.assertTrue(self.busy.wait(5))
        self.busy.clear()

    def test_newest_frame_is_extracted_and_every_result_arrives_in_order(self):
        self.tracker.watch(self.cam)
        self.cam.shoot()
        self.in_process()
        for _ in range(5):                                           # the camera goes on: frames 2-5 are skipped
            self.cam.shoot()
        self.go.release()
        self.in_process()
        self.assertEqual(self.tracker.kp["n"], 1)
        self.go.release()
        self.until(lambda: len(self.tracker.done) == 2)
        got = self.tracker.take()
        self.assertEqual([kp["n"] for kp, _, _ in got], [1, 6])
        self.assertEqual([(t, size) for _, t, size in got], [(100 + 1 / 30, (64, 48)), (100.2, (64, 48))])
        self.assertEqual(self.tracker.take(), [])                    # each result only once
        self.assertEqual(self.tracker.kp["n"], 6)                    # but the skeleton stays on the picture

    def test_watch_drops_older_frames_and_starts_fresh_tracking(self):
        self.tracker.watch(self.cam)
        self.cam.shoot()
        self.in_process()
        self.tracker.watch(self.cam)                                 # e.g. 좌우 보정, while frame 1 is being extracted
        self.go.release()
        self.until(lambda: len(self.made) == 2)
        self.assertEqual((self.tracker.take(), self.tracker.kp), ([], None))
        self.assertTrue(self.made[0].closed)
        self.assertEqual(self.made[1].seen, [])                      # frame 1 is not used again either
        self.cam.shoot()
        self.in_process()
        self.go.release()
        self.until(lambda: self.tracker.kp)
        self.assertEqual([kp["n"] for kp, _, _ in self.tracker.take()], [2])

    def test_rests_without_a_camera(self):
        self.tracker.watch(self.cam)
        self.cam.ok = False                                          # closed: another one is opened
        self.until(lambda: self.tracker.grab is None)
        self.cam = FakeGrabber()
        self.tracker.watch(self.cam)
        self.cam.shoot()
        self.in_process()
        self.go.release()
        self.until(lambda: self.tracker.kp)
        self.tracker.watch(None)                                     # a take is being reviewed
        self.cam.shoot()
        self.assertFalse(self.busy.wait(.1))
        self.assertEqual((self.tracker.take(), self.tracker.kp), ([], None))

    def test_an_error_is_not_swallowed(self):
        self.fail = RuntimeError("mediapipe")
        self.tracker.watch(self.cam)
        self.cam.shoot()
        self.go.release()
        self.until(lambda: self.tracker.error)
        with self.assertRaisesRegex(RuntimeError, "mediapipe"):
            self.tracker.take()


class ProgramTests(unittest.TestCase):
    """live() from start to end with scripted keys and clicks: no camera, no window, no real models."""

    def play(self, script, mode="recognize", broken_model=False, answers=(), extract_sec=0):
        """extract_sec: how long the fake Extractor takes. answers: what is typed / clicked in the questions that open, in order. script: one entry per window update: a key code / character, ("click", action, value), a function(st), or
        None. Returns what happened."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        old = os.getcwd()
        self.addCleanup(os.chdir, old)
        os.chdir(tmp.name)
        self.tmp = tmp.name
        seen = SimpleNamespace(modes=[], shapes=[], saved=[], predicted=[], scales=[], st=None, reviews=0)
        steps, mouse = iter([None, *script, None, "q"]), []
        seen.questions, seen.extracted, answers = [], [], iter(answers)

        def ask(title, text, *_):
            seen.questions.append(text)
            mouse[0](L.cv2.EVENT_LBUTTONDOWN, 5, 5, 0, None)            # clicks on the window meanwhile are ignored
            return next(answers)

        hand = frame(350.0)

        class FakeExtractor:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def process(self, img):
                time.sleep(extract_sec)
                seen.extracted.append(img.shape[:2])
                return hand

            def close(self):
                pass

        class FakeModels:
            def __init__(self):
                self.paths, self.threshold, self.loaded = {"ksl_02_a": "x"}, {"ksl": 2.5, "asl": .5, "ksl_02_a": .5}, {}

            def rescan(self):
                return list(self.paths)

            def load(self, name):
                if broken_model:
                    raise OSError("no model files")

            def set_threshold(self, name, v):
                self.threshold[name] = v

            def predict(self, name, kp):
                seen.predicted.append((name, len(kp["frames"]), kp["width"], kp["height"]))
                return {"id": None, "label": "no", "asl": "NO", "confidence": .9, "recognized": True,
                        "probs": {"no": .9}, "model": name}

        real_compose, real_person = L.compose, L.draw_person

        def compose(size, layout, text, st, *rest):
            seen.st = st
            seen.modes.append(st["mode"])
            seen.reviews += bool(st["mode"] == "capture" and st["review"])
            return real_compose(size, layout, text, st, *rest)

        def draw_person(img, *rest):
            seen.shapes.append(img.shape[:2])
            return real_person(img, *rest)

        def key(_):
            time.sleep(.012)                                         # let the camera thread run
            step = next(steps)
            if isinstance(step, tuple):
                _, action, value = step
                x0, y0, x1, y1 = next(h for h in seen.st["hits"] if h[4] == action and value in (h[5], ...))[:4]
                s, (ox, oy) = seen.st["scale"], seen.st["origin"]
                mouse[0](L.cv2.EVENT_LBUTTONDOWN, round(ox + (seen.st["view_w"] + (x0 + x1) / 2) * s),
                         round(oy + (y0 + y1) / 2 * s), 0, None)
                return -1
            if callable(step):
                step(seen.st)
                return -1
            return -1 if step is None else ord(step) if isinstance(step, str) else step

        caps = []

        def open_cap(src, *_):
            if isinstance(src, str):                                 # a reviewed take: the real file
                return real_capture(src)
            caps.append(FakeCap())
            return caps[-1]

        real_capture = L.cv2.VideoCapture
        cams = [{"index": i, "name": f"cam{i}", "ok": True, "live": True} for i in (0, 1)]
        nothing = lambda *a, **k: None  # noqa: E731
        fakes = dict(ROOT=tmp.name, Models=FakeModels, compose=compose, draw_person=draw_person, ask_text=ask, ask_yes=ask, no_ime=nothing, dpi_aware=nothing,
                     has_guide=lambda w: False, client_size=lambda w: (1000, 640), load_cam_settings=dict,
                     fit_window=lambda *a, scale=None: seen.scales.append(scale) or True, save_cam_settings=seen.saved.append)
        window = dict(VideoCapture=open_cap, waitKeyEx=key, setMouseCallback=lambda w, f: mouse.append(f),
                      getWindowProperty=lambda *a: 1, namedWindow=nothing, imshow=nothing, waitKey=nothing, destroyAllWindows=nothing)
        with patch.object(keypoints, "Extractor", FakeExtractor), patch.multiple(L, **fakes), patch.multiple(L.cv2, **window), \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            L.live(0, cams, None, "ksl_02_a", mode, {"words": ["no"], "signer": "REAL19", "name": None, "signers": {}})
        seen.caps, seen.printed = caps, printed.getvalue()
        return seen

    def takes(self, suffix=".mp4"):
        return [os.path.join(d, f) for d, _, files in os.walk(os.path.join(self.tmp, "data")) for f in files if f.endswith(suffix)]

    def test_tab_and_click_switch_the_screens(self):
        seen = self.play([None, L.KEY_TAB, None, ("click", "mode", "recognize"), None, ("click", "mode", "capture"), None])
        order = [m for i, m in enumerate(seen.modes) if i == 0 or m != seen.modes[i - 1]]
        self.assertEqual(order, ["recognize", "capture", "recognize", "capture"])
        self.assertEqual(seen.shapes[0], (480, 640))
        self.assertEqual(seen.shapes[-1], (720, 1280))
        self.assertEqual(len(seen.caps), 1)                          # the camera stays open
        first, new, back, _ = seen.scales                            # 인식 comes back as large as it was left
        self.assertIsNone(first)
        self.assertAlmostEqual(new * L.CAPTURE_MIN_H, back * L.MIN_H)   # 촬영 for the first time: as high as the window was
        self.assertAlmostEqual(back, min(1000 / (L.LEFT_W + L.PANEL_W), 640 / L.MIN_H))

    def test_a_take_is_recorded_and_keeps_the_screen(self):
        seen = self.play([L.KEY_TAB, None, None, " ", None, L.KEY_TAB, "c", "m", ("click", "mode", "recognize"), None, None, " "])
        self.assertEqual(set(seen.modes[-6:]), {"capture"})          # Tab, camera and 좌우 보정 did nothing meanwhile
        self.assertEqual((len(seen.caps), seen.saved), (1, []))
        take, = self.takes()
        self.assertRegex(os.path.basename(take), r"^no_normal_REAL19_\d{8}_\d{6}\.mp4$")
        video = L.cv2.VideoCapture(take)
        self.assertEqual(video.read()[1].shape, (720, 1280, 3))
        video.release()

    def test_closing_the_window_while_recording_keeps_the_take(self):
        self.play([None, None, " ", None, None, None], mode="capture")
        self.assertEqual(len(self.takes()), 1)
        with open(os.path.join(self.tmp, "data", "example", "capture_log.csv"), encoding="utf-8-sig") as f:
            self.assertEqual(len(f.readlines()), 2)

    def test_the_same_key_means_the_right_thing_on_each_screen(self):
        got = {}
        seen = self.play([" ", None, None, None, None, None, None, " ", "2", lambda st: got.update(truth=st["truth"]),
                          L.KEY_TAB, "2", lambda st: got.update(ci=st["ci"], truth_after=st["truth"])])
        self.assertEqual(got, {"truth": "no", "ci": 1, "truth_after": "no"})      # 2 = answer "no" / class 2
        self.assertEqual([(p[0], *p[2:]) for p in seen.predicted], [("ksl_02_a", 640, 480)])
        self.assertEqual(self.takes(), [])                           # Space there was a manual recording, not a take

    def test_manual_recording_keeps_the_screen(self):
        seen = self.play([" ", None, L.KEY_TAB, None, None, None, None, " "])
        self.assertEqual(set(seen.modes), {"recognize"})
        self.assertEqual(len(seen.predicted), 1)

    def test_esc_closes_a_review_first_and_tab_leaves_it(self):
        seen = self.play([None, None, " ", None, None, None, " ", ("click", "play", ...), None, None, 27, None,
                          ("click", "play", ...), None, L.KEY_TAB, None], mode="capture")
        self.assertGreater(seen.reviews, 2)
        self.assertIsNone(seen.st["review"])
        self.assertEqual(seen.modes[-1], "recognize")                # Esc did not quit the program

    def test_a_take_can_be_deleted_with_two_clicks(self):
        self.play([None, None, " ", None, None, None, " ", ("click", "delete", ...), None, ("click", "delete", ...)], mode="capture")
        self.assertEqual(self.takes(), [])

    def test_photo(self):
        got = []
        seen = self.play([None, None, "t", None, lambda st: got.append(st["counts"]["no"]["normal"]), ("click", "photo", None),
                          ("click", "play", ...), None, None, " ", None, "t", None, None, " "], mode="capture")
        self.assertEqual(got, [(0, 1)])
        photo = self.takes(".jpg")[0]
        self.assertRegex(os.path.basename(photo), r"^no_normal_REAL19_\d{8}_\d{6}(-02)?\.jpg$")
        self.assertEqual(L.cv2.imread(photo).shape, (720, 1280, 3))
        self.assertGreater(seen.reviews, 1)
        self.assertEqual(len(self.takes()), 1)                       # t while recording did not stop the video

    def test_every_quick_press_takes_a_photo_and_a_held_key_is_slowed_down(self):
        got, listed = [], []
        with patch.object(L.time, "strftime", lambda f, *_: "20261230_120000"):               # all in one second
            self.play([None, None, *"ttttt", lambda st: got.append(st["counts"]["no"]["normal"]),
                       lambda st: listed.extend(h[5] for h in sorted(st["hits"], key=lambda h: h[1]) if h[4] == "play")], mode="capture")
        self.assertEqual(got, [(0, 5)])
        ends = ["", "-02", "-03", "-04", "-05"]
        names = [f"no_normal_REAL19_20261230_120000{end}.jpg" for end in ends]
        self.assertEqual(sorted(map(os.path.basename, self.takes(".jpg"))), sorted(names))
        self.assertEqual([os.path.basename(p) for p in listed], names[::-1])                  # newest first
        self.assertEqual([L.take_signer(p) for p in listed], ["REAL19"] * 5)
        with open(os.path.join(self.tmp, "data", "example", "capture_log.csv"), encoding="utf-8-sig") as f:
            self.assertEqual([r["file"] for r in csv.DictReader(f)], [f"no/normal/{n}" for n in names])
        with patch.object(L, "PHOTO_GAP", 60):
            self.play([None, None, *"ttttt"], mode="capture")
        self.assertEqual(len(self.takes(".jpg")), 1)

    def test_add_a_class_record_in_it_rename_and_delete(self):
        got = []
        look = lambda st: got.append((list(st["classes"])[st["ci"]], len(st["classes"])))  # noqa: E731
        seen = self.play([None, None, ("click", "class_add", None), look, " ", None, None, None, " ", "t", None,
                          ("click", "class_rename", None), look, ("click", "class_delete", None), look,
                          ("click", "class_delete", None), look], mode="capture",
                         answers=["normal", "무동작", "가만히 있기", False, True])
        self.assertEqual(got, [("무동작", 9), ("가만히_있기", 9), ("가만히_있기", 9), ("amplitude_small", 8)])
        self.assertIn("이미 있어요", seen.questions[1])               # asked again with the reason
        self.assertIn("영상 1개, 사진 1장", seen.questions[-1])
        self.assertEqual(sorted(re.sub(r"\d(?=.*\.)", "0", os.path.basename(p)) for p in self.takes() + self.takes(".jpg")),
                         ["no_가만히_있기_REAL00_00000000_000000.jpg", "no_가만히_있기_REAL00_00000000_000000.mp4"])
        self.assertTrue(all("example_deleted" in p for p in self.takes() + self.takes(".jpg")))
        with open(os.path.join(self.tmp, "data", "example", "classes.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f), {c: c for c in L.CLASS_INFO})

    def test_normal_cannot_be_renamed_or_deleted_and_cancel_changes_nothing(self):
        seen = self.play([None, ("click", "class_rename", None), ("click", "class_delete", None), None,
                          ("click", "class_add", None), "2", ("click", "class_rename", None), None], mode="capture", answers=[None, None])
        self.assertEqual(len(seen.questions), 2)
        self.assertEqual(list(seen.st["classes"]), list(L.CLASS_INFO))
        self.assertIn("바꿀 수 없어요", seen.printed)
        self.assertIn("지울 수 없어요", seen.printed)

    def test_picture_goes_on_while_a_frame_is_extracted(self):
        seen = self.play([None] * 25, extract_sec=.12)
        self.assertGreater(len(seen.extracted), 1)
        self.assertGreater(len(seen.modes), 2 * len(seen.extracted))

    def test_no_keypoints_of_the_other_screens_picture(self):
        sizes, step = [], L.Recognition.step
        with patch.object(L.Recognition, "step", lambda r, kp, t, size: (sizes.append(size), step(r, kp, t, size))):
            self.play([None] * 4 + [L.KEY_TAB] + [None] * 12, mode="capture", extract_sec=.05)
        self.assertEqual(set(sizes), {(640, 480)})                   # not the 1280 x 720 frame that was in the works

    def test_a_review_has_the_extractor_to_itself(self):
        rounds, watch = [], L.Tracker.watch
        with patch.object(L.Tracker, "watch", lambda t, grab: (rounds.append(grab is not None), watch(t, grab))):
            self.play([None, None, "t", ("click", "play", ...), None, None, 27, None], mode="capture")
        self.assertEqual(rounds, [True, False, True])

    def test_train_button(self):
        """Photos without a signer get one, the chosen class is trained, and the new model shows up on both screens."""
        started, got, forms = [], [], []

        def popen(cmd, **options):
            started.append(cmd)
            code = ("print('[1/2] 키포인트 a.jpg'); print('[2/3] 채점 REAL19'); import time; time.sleep(.7); "
                    r"print(r'Saved C:\x\models\ksl_07_mine; words 90%')")
            return real([sys.executable, "-u", "-c", code], **options)

        def form(title, intro, checks, fields):
            forms.append((intro, checks, fields))
            return [on for _, on, _ in checks], ["한글" if len(forms) == 1 else "mine", "메모"]

        def wait(st):
            t0 = time.time()
            while st["mode"] == "capture" and st["training"] and time.time() - t0 < 10:
                time.sleep(.55)
                got.append(st["training"])
                return

        real = L.subprocess.Popen
        with patch.object(L.subprocess, "Popen", popen), patch.object(L, "ask_form", form):
            seen = self.play([None, ("click", "class_add", None), ("click", "signer", None), "t", None, ("click", "train", None),
                              *[wait] * 6, lambda st: got.append(st["notice"][0]), L.KEY_TAB, None],
                             mode="capture", answers=["무동작", "3", "24"])
        self.assertEqual(forms[0][1], [(c + "   (영상 0, 사진 0)", False, False) for c in list(L.CLASS_INFO)[1:]]
                         + [("무동작   (영상 0, 사진 1)", True, True)])
        self.assertIn("영어, 숫자", forms[1][0])                       # asked again because of the name
        self.assertEqual(started[0][started[0].index("--name"):], ["--name", "mine", "--note=메모", "--add", "무동작"])
        self.assertIn("NIA 영상의 수어자", seen.questions[-1])
        self.assertTrue(self.takes(".jpg")[0].split(os.sep)[-1].startswith("no_무동작_REAL24_"))
        self.assertIn("채점 2/3", got)
        self.assertIn("7번 모델 완성", got[-1])
        self.assertIsNone(seen.st["training"])
        self.assertIn("models/ksl_07_mine/CHANGES.md", seen.printed)

    def test_training_can_be_stopped_or_goes_on_after_closing(self):
        procs, real = [], L.subprocess.Popen

        def popen(cmd, **options):
            if cmd[0] == "taskkill":
                return real(cmd, **options)
            procs.append(real([sys.executable, "-c", "import time; time.sleep(60)"], **options))
            return procs[-1]

        with patch.object(L.subprocess, "Popen", popen), patch.object(L, "ask_form", lambda *a: ([False] * 7, ["x", ""])):
            seen = self.play([None, ("click", "train", None), None, ("click", "train", None), None, ("click", "train", None),
                              None], mode="capture", answers=[True])
        self.addCleanup(procs[1].wait)
        self.addCleanup(procs[1].kill)
        self.assertIsNotNone(procs[0].poll())                        # stopped
        self.assertIsNone(procs[1].poll())                           # still running although the window is closed
        self.assertIn("창을 닫아도 계속", seen.printed)

    def test_a_training_that_ends_while_being_asked_to_stop_is_kept(self):
        real, procs, got = L.subprocess.Popen, [], []
        done = "print('[1/2] 채점 REAL01'); import time; time.sleep(1.5); print('Saved models/ksl_07_x; words 90%')"

        def popen(cmd, **options):
            procs.append(real([sys.executable, "-c", done], **options))
            return procs[-1]

        def yes():                                                   # the answer comes after the training has ended
            procs[0].wait()
            yield True

        with patch.object(L.subprocess, "Popen", popen), patch.object(L, "ask_form", lambda *a: ([False] * 7, ["x", ""])):
            self.play([None, ("click", "train", None), None, ("click", "train", None), lambda st: time.sleep(.6), None,
                       lambda st: got.append((st["notice"][0], st["training"]))], mode="capture", answers=yes())
        self.assertEqual(got, [("7번 모델 완성! 인식 화면에서 V로 고르세요", None)])

    def test_a_failed_training_says_so(self):
        real = L.subprocess.Popen
        fail = lambda cmd, **o: real([sys.executable, "-c", "raise SystemExit('no data')"], **o)  # noqa: E731
        got = []
        with patch.object(L.subprocess, "Popen", fail), patch.object(L, "ask_form", lambda *a: ([False] * 7, ["x", ""])):
            seen = self.play([None, ("click", "train", None), *[lambda st: time.sleep(.3)] * 6,
                              lambda st: got.append((st["notice"][0], st["training"]))], mode="capture")
        self.assertEqual(got, [("학습하지 못했어요 (이유는 터미널에)", None)])
        self.assertIn("no data", seen.printed)

    def test_shared_camera_settings(self):
        seen = self.play([L.KEY_TAB, "m", "c", None, None, L.KEY_TAB, None])
        self.assertEqual(seen.saved, [{"cam0": {"unmirror": True}}])
        self.assertEqual((len(seen.caps), seen.st["cam_src"], seen.st["unmirror"]), (2, 1, False))   # per camera
        self.assertEqual(seen.caps[1].asked, [1280, 720, 640, 480])  # opened for 촬영, then back to its own size

    def test_recording_still_works_when_no_model_can_be_opened(self):
        seen = self.play([None, None, L.KEY_TAB, None, " ", None, None, " "], mode="capture", broken_model=True)
        self.assertEqual((set(seen.modes), seen.st["mode_failed"]), ({"capture"}, "recognize"))
        self.assertEqual(len(self.takes()), 1)


class OptionTests(unittest.TestCase):
    def test_start_screen(self):
        for args in ([], ["--asl"], ["--ksl-model", "3"], ["--cam", "1"]):
            self.assertEqual(L.start_mode(args), "recognize")
        for args in (["--capture"], ["--signer", "19"], ["--name", "a"], ["--words", "you"]):
            self.assertEqual(L.start_mode(args), "capture")

    def test_capture_options(self):
        saved = []
        with patch.object(L, "load_signers", lambda: {"REAL19": "a"}), patch.object(L, "save_signers", saved.append), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(L.capture_options([]), {"words": None, "signer": None, "name": None, "signers": {"REAL19": "a"}})
            got = L.capture_options(["--words", "you", "thanks", "--cam", "1", "--name", "b"])
            self.assertEqual((got["words"], got["signer"]), (["you", "thanks"], "REAL20"))
            self.assertEqual(saved, [{"REAL19": "a", "REAL20": "b"}])
            for wrong in (["--signer"], ["--name", "--cam", "1"], ["--words"]):
                with self.assertRaises(SystemExit):
                    L.capture_options(wrong)


if __name__ == "__main__":
    unittest.main()
