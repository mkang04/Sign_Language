import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tools.ksl import recognize_dtw as rd
from tools.ksl import sign_feedback as fb


def hand(y=0.3, swing=0.4, shape=0.5):
    """Wrist moving left-right at height y (shoulder widths, down = +)."""
    x = np.linspace(-swing / 2, swing / 2, rd.L)
    pos = np.stack([x, np.full(rd.L, y)], 1)
    return {"pos": pos, "tip": pos + [0, -0.3], "shape": np.full((rd.L, 10), shape),
            "dir": np.tile([0., -1.], (rd.L, 1))}


NONE = {"pos": None, "tip": None, "shape": None, "dir": None}


def codes(template, attempt):
    return [(i["code"], i["hand"]) for i in fb.issues(fb.measure(template, attempt))]


class FeedbackTests(unittest.TestCase):
    def test_same_motion_has_no_issues(self):
        one = {"left": NONE, "right": hand()}
        self.assertEqual(codes(one, one), [])

    def test_height_size_and_hand_shape(self):
        ref = {"left": NONE, "right": hand()}
        self.assertEqual(codes(ref, {"left": NONE, "right": hand(y=0.8)}), [("too_low", "right")])
        self.assertEqual(codes(ref, {"left": NONE, "right": hand(y=-0.2)}), [("too_high", "right")])
        self.assertEqual(codes(ref, {"left": NONE, "right": hand(swing=0.05)}), [("too_small", "right")])
        self.assertEqual(codes(ref, {"left": NONE, "right": hand(swing=3.0)}), [("too_big", "right")])
        self.assertEqual(codes(ref, {"left": NONE, "right": hand(shape=2.0)}), [("hand_shape", "right")])

    def test_missing_and_extra_hands(self):
        both = {"left": hand(), "right": hand()}
        # a two-handed sign with one hand down: "use both hands"; with both down: show each hand
        self.assertEqual(codes(both, {"left": hand(), "right": NONE}), [("both_hands", "right")])
        self.assertEqual(codes(both, {"left": NONE, "right": NONE}), [("hand_missing", "left"), ("hand_missing", "right")])
        self.assertIn("양손", fb.message_ko({"code": "both_hands", "hand": "left"}))
        one = {"left": NONE, "right": hand()}
        self.assertEqual(codes(one, {"left": hand(), "right": hand()}), [("extra_hand", "left")])

    def test_check_uses_the_nearest_template_of_the_target_word(self):
        far = {"left": NONE, "right": hand(y=2.0)}
        near = {"left": NONE, "right": hand()}
        rec = SimpleNamespace(templates=[{"word": "yes", "name": "far", "seq": far},
                                         {"word": "yes", "name": "near", "seq": near},
                                         {"word": "no", "name": "other", "seq": near}],
                              weights={w: dict(rd.DEFAULT_WEIGHTS) for w in rd.KSL_WORDS})
        with patch.object(rd, "sequence", return_value={"left": NONE, "right": hand(y=0.8)}):
            result = fb.check(rec, {"frames": []}, "yes")
        self.assertEqual(result["template"], "near")
        self.assertFalse(result["passed"])
        self.assertEqual(result["issues"][0]["code"], "too_low")
        self.assertIn("높여", fb.message_ko(result["issues"][0]))
        with patch.object(rd, "sequence", side_effect=ValueError("no shoulders in the clip")):
            self.assertIsNone(fb.check(rec, {"frames": []}, "yes"))

    def test_no_inward_thumb_blocks_form(self):
        ref = {"left": NONE, "right": hand()}
        rec = SimpleNamespace(templates=[{"word": "no", "name": "no", "seq": ref}],
                              weights={"no": dict(rd.DEFAULT_WEIGHTS)})
        frame = {"pose": [None] * 11 + [[200, 0], [100, 0]], "right_hand": [[100, 0]] * 4 + [[130, 0]]}
        with patch.object(rd, "sequence", return_value=ref), patch.object(fb, "chest_band", return_value=None):
            result = fb.check(rec, {"frames": [frame] * 9}, "no")
        self.assertFalse(result["passed"])
        self.assertIn("thumb_inward", [i["code"] for i in result["issues"] if i["blocking"]])

    def test_no_needs_the_index_fingers_open(self):
        def clip(right, left, frames=10):
            def one(kind):
                if kind is None:
                    return None
                points = [[100., 200.]] + [[60. - 10 * k, 180.] for k in range(4)]                  # wrist, open thumb
                points += {"open": [[90., 150.], [90., 120.], [90., 100.], [90., 80.]],
                           "folded": [[90., 150.], [90., 120.], [95., 140.], [97., 160.]],
                           "to_camera": [[90., 150.], [86., 140.], [70., 128.], [84., 118.]]}[kind]     # looks bent, still far
                for x in (105., 120., 135.):
                    points += [[x, 150.], [x, 120.], [x + 3, 140.], [x + 4, 155.]]
                return points
            return {"frames": [{"pose": None, "right_hand": one(right if i < 10 else "folded"), "left_hand": one(left)}
                               for i in range(frames)]}

        ref = {"left": hand(), "right": hand()}
        rec = SimpleNamespace(templates=[{"word": w, "name": w, "seq": ref} for w in ("no", "hello")],
                              weights={w: dict(rd.DEFAULT_WEIGHTS) for w in rd.WORDS})

        def result(record, word="no"):
            with patch.object(rd, "sequence", return_value=ref), patch.object(fb, "chest_band", return_value=None):
                form = fb.check(rec, record, word)
            rule = fb.answer_rule(record, word)
            self.assertEqual(form["passed"], rule is None or rule["passed"])              # the app and live_demo agree
            return form["passed"], [(i["code"], i["hand"]) for i in form["issues"] if i["blocking"]]

        self.assertEqual(result(clip("open", "open")), (True, []))
        self.assertEqual(result(clip("to_camera", "to_camera")), (True, []))
        self.assertEqual(result(clip("folded", "folded")), (False, [("index_folded", "left")]))
        self.assertEqual(result(clip("folded", None)), (False, [("index_folded", "right")]))
        self.assertEqual(result(clip("open", None, 22)), (True, []))                      # 10 of 22 frames = 0.4545...
        self.assertEqual(result(clip("open", None, 23)), (False, [("index_folded", "right")]))
        self.assertEqual(result(clip("folded", None, 7)), (True, []))                     # seen too little to judge
        self.assertEqual(result(clip("folded", "folded"), "hello"), (True, []))           # only 아니
        self.assertIn("검지", fb.answer_rule(clip("folded", "folded"), "no")["note"])

    def test_size_is_not_checked_for_size_free_words(self):
        tiny = {"left": hand(swing=0.01), "right": hand(swing=0.01)}
        ref = {"left": hand(), "right": hand()}
        rec = SimpleNamespace(templates=[{"word": w, "name": w, "seq": ref} for w in ("no", "you")],
                              weights={w: dict(rd.DEFAULT_WEIGHTS) for w in rd.WORDS})
        with patch.object(rd, "sequence", return_value=tiny), patch.object(fb, "chest_band", return_value=None):
            self.assertNotIn("too_small", [i["code"] for i in fb.check(rec, {"frames": []}, "no")["issues"]])
            self.assertIn("too_small", [i["code"] for i in fb.check(rec, {"frames": []}, "you")["issues"]])

    def test_missing_sweep_is_a_tip_for_hello_only(self):
        both = {"left": hand(), "right": hand()}
        rec = SimpleNamespace(templates=[{"word": w, "name": w, "seq": both} for w in ("hello", "no")],
                              weights={w: dict(rd.DEFAULT_WEIGHTS) for w in rd.WORDS})
        with patch.object(rd, "sequence", return_value=both), patch.object(fb, "chest_band", return_value=None), \
                patch.object(fb, "sweep_hint", return_value=("sweep_short", "right", 0.1)):
            hello, no = [fb.check(rec, {"frames": []}, w) for w in ("hello", "no")]
        self.assertTrue(hello["passed"])
        self.assertEqual([(i["code"], i["blocking"]) for i in hello["issues"]], [("sweep_short", False)])
        self.assertEqual(fb.message_ko(hello["issues"][0]), "오른손으로 왼팔을 손목 쪽으로 더 쓸어 주세요.")
        self.assertEqual(no["issues"], [])

    def test_too_high_and_too_big_are_tips_for_the_chest_words(self):
        def check(word, left, right, ref):
            rec = SimpleNamespace(templates=[{"word": word, "name": word, "seq": ref}],
                                  weights={w: dict(rd.DEFAULT_WEIGHTS) for w in rd.WORDS})
            with patch.object(rd, "sequence", return_value={"left": left, "right": right}), \
                    patch.object(rd, "left_only", return_value=False), \
                    patch.object(fb, "chest_band", return_value=(0, 1)), patch.object(fb, "frames_in_box", return_value=9):
                result = fb.check(rec, {"frames": []}, word)
            self.assertTrue(all(not i["blocking"] for i in result["issues"]) and result["passed"])
            return [(i["code"], i["hand"]) for i in result["issues"]]
        one, two = {"left": NONE, "right": hand()}, {"left": hand(), "right": hand()}
        self.assertEqual(check("what", NONE, hand(), one), [])
        self.assertEqual(check("what", NONE, hand(y=-0.1), one), [("too_high", "right")])
        self.assertEqual(check("what", NONE, hand(swing=1.2), one), [("too_big", "right")])
        self.assertEqual(check("no", hand(y=-0.1), hand(y=-0.1), two), [("too_high", "left"), ("too_high", "right")])
        self.assertEqual(check("no", hand(y=0.1), hand(y=-0.1), two), [])          # one hand alone is not enough
        self.assertEqual(check("no", hand(swing=1.2), hand(swing=1.2), two), [])   # size: only 무엇
        self.assertEqual(check("you", NONE, hand(y=-0.1), one), [])
        blocked = [{"code": "too_high", "hand": "right", "value": -.4, "blocking": True}]
        self.assertEqual(fb.form_tips("what", {"right": {"used": True, "dy": -.4, "size": 0.}}, blocked), [])

    def test_one_line_for_live_demo(self):
        def line(*found):
            issues = [{"code": c, "hand": h, "value": 0, "blocking": b} for c, h, b in found]
            return fb.form_line({"passed": not any(i["blocking"] for i in issues), "issues": issues})
        self.assertEqual(line(), (True, "통과"))
        self.assertEqual(line(("hand_shape", "right", False)), (True, "통과"))
        self.assertEqual(line(("few_waves", "right", False)), (True, "통과 · 안내: 두 번 왕복하기"))
        self.assertEqual(line(("out_of_box", "right", True), ("hand_shape", "right", False)), (False, "불합격 · 손을 얼굴 앞으로"))
        self.assertEqual(line(("out_of_chest", "left", True), ("out_of_chest", "right", True), ("too_small", "right", True)),
                         (False, "불합격 · 손목을 가슴 높이로 외 1개"))
        for code in fb.ORDER:                                      # a new check needs both texts
            for hand in fb.HANDS:
                issue = {"code": code, "hand": hand}
                self.assertTrue(fb.message_ko(issue))
                self.assertLessEqual(len(fb.short_ko(issue)), 14)

    def test_what_has_to_be_waved(self):
        ref = {"left": NONE, "right": hand()}
        def check(xs, word="what", fps=10., attempt=None, left=False):
            rec = SimpleNamespace(templates=[{"word": word, "name": word, "seq": ref}],
                                  weights={w: dict(rd.DEFAULT_WEIGHTS) for w in rd.WORDS})
            pose = [None] * 33
            pose[11], pose[12] = [200., 0.], [100., 0.]
            points = [[[0., 0.]] * 8 + [[x, 5.]] + [[0., 0.]] * 12 for x in xs]
            if word == "yes":
                for p in points:
                    for base in (5, 17):
                        p[base:base + 4] = [[0, y] for y in (35, 25, 15, 5)]
            frames = [{"frame": i, "pose": pose, "left_hand": p if left else None, "right_hand": None if left else p}
                      for i, p in enumerate(points)]
            with patch.object(rd, "sequence", return_value=attempt or ref), \
                    patch.object(rd, "left_only", side_effect=[left, False]), \
                    patch.object(fb, "chest_band", return_value=None), patch.object(fb, "face_box", return_value=None):
                result = fb.check(rec, {"fps": fps, "width": 300, "frames": frames}, word)
            return result["passed"], [(i["code"], i["hand"]) for i in result["issues"]]
        still, once, twice = [0] * 9, [0, 40, 0], [0, 40, 0, 40, 0]
        self.assertEqual(check(still), (False, [("no_wave", "right")]))
        self.assertEqual(check(once), (True, [("few_waves", "right")]))
        self.assertEqual(check(twice), (True, []))
        self.assertEqual(check(still, left=True), (False, [("no_wave", "left")]))      # left-handed: mirrored and back
        self.assertEqual(check(still, "yes"), (True, []))                              # the other words are not waved
        self.assertEqual(check(still, fps=fb.WAVE_MIN_FPS - .1), (True, []))           # too slow to count
        small = {"left": NONE, "right": hand(swing=.05)}
        self.assertEqual(check(still, attempt=small), (False, [("no_wave", "right")]))  # says it once, not "bigger" too
        self.assertEqual(check(twice, attempt=small), (False, [("too_small", "right")]))
        wrist_still = {"left": NONE, "right": {**hand(swing=.02), "tip": hand()["tip"]}}
        self.assertEqual(check(twice, attempt=wrist_still), (True, []))                 # only the finger has to move
        self.assertEqual(check(still, fps=fb.WAVE_MIN_FPS - .1, attempt=small), (False, [("too_small", "right")]))
        self.assertIn("흔들어", fb.message_ko({"code": "no_wave", "hand": "right"}))
        self.assertIn("두 번", fb.message_ko({"code": "few_waves", "hand": "right"}))

    def test_hand_shape_alone_does_not_fail(self):
        ref = {"left": NONE, "right": hand()}
        found = fb.issues(fb.measure(ref, {"left": NONE, "right": hand(shape=2.0)}))
        self.assertFalse(any(i["blocking"] for i in found))


FACE = {"nose": [100, 100], "chin": [102, 200], "ear_left": [150, 110], "ear_right": [50, 110]}


def face_frames(tip_xy, n=4, face=FACE, knuckle_xy=(0, 0)):
    """n frames, the right index fingertip (8) at tip_xy, the wrist 60 px below it and the middle knuckle (9)
    at knuckle_xy; left hand down."""
    hand = [None] * 21
    hand[0], hand[9] = [tip_xy[0], tip_xy[1] + 60], list(knuckle_xy)
    for base in (5, 17):
        hand[base:base + 4] = [[tip_xy[0], tip_xy[1] + dy] for dy in (30, 20, 10, 0)]
    return [{"face_anchors": face, "left_hand": None, "right_hand": hand} for _ in range(n)]


class FaceBoxTests(unittest.TestCase):
    def setUp(self):
        one = {"left": NONE, "right": hand()}
        self.rec = SimpleNamespace(templates=[{"word": w, "name": w, "seq": one} for w in ("yes", "no")],
                                   weights={w: dict(rd.DEFAULT_WEIGHTS) for w in rd.WORDS})

    def run_check(self, frames, word="yes"):
        # The DTW features say "too low": the face box must decide the hand position for yes on its own.
        with patch.object(rd, "sequence", return_value={"left": NONE, "right": hand(y=0.8)}):
            return fb.check(self.rec, {"frames": frames}, word)

    def test_box_spans_the_ears_and_nose_to_chin(self):
        mirrored = {**FACE, "ear_left": FACE["ear_right"], "ear_right": FACE["ear_left"]}
        covered = {**FACE, "chin": None}                       # hand over the chin in one frame
        box = [50.0, 100.0, 150.0, 200.0]
        self.assertEqual(fb.face_box({"frames": face_frames((0, 0), 3) + face_frames((0, 0), 1, covered)}), box)
        self.assertEqual(fb.face_box({"frames": face_frames((0, 0), 3, mirrored)}), box)

    def test_yes_fingers_required_and_repeated_folds(self):
        for base in (5, 9, 13, 17):
            frames = [face_frames((110, 190), 1)[0] for _ in range(4)]
            for frame in frames:
                frame["right_hand"][base:base + 4] = [[100, 200], [100, 190], [110, 190], [110, 180]]
            result = self.run_check(frames)
            self.assertFalse(result["passed"], base)
            self.assertEqual(result["issues"][0]["code"], "yes_fingers")
            self.assertTrue(self.run_check(frames[:1] + face_frames((110, 190), 3))["passed"])
        frames = face_frames((110, 190))
        frames[0]["right_hand"][17:21] = [None] * 4
        self.assertFalse(self.run_check(frames)["passed"])

    def test_the_index_fingertip_in_the_box_is_enough(self):
        frames = face_frames((300, 300), 3) + face_frames((110, 190), 2)    # wrist stays below the chin
        result = self.run_check(frames)
        self.assertTrue(result["passed"])
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["box"], [50.0, 100.0, 150.0, 200.0])

    def test_hand_outside_the_box_fails(self):
        result = self.run_check(face_frames((110, 260), 4) + face_frames((110, 190), 1))   # 1 frame < BOX_MIN_FRAMES
        self.assertFalse(result["passed"])
        self.assertEqual([(i["code"], i["hand"]) for i in result["issues"]], [("out_of_box", "right")])
        self.assertIn("코와 턱 사이", fb.message_ko(result["issues"][0]))

    def test_other_hand_points_in_the_box_do_not_count(self):
        # Hand raised above the nose: a knuckle is in the box, the index fingertip is not.
        result = self.run_check(face_frames((110, 40), knuckle_xy=(110, 150)))
        self.assertEqual([(i["code"], i["hand"]) for i in result["issues"]], [("out_of_box", "right")])

    def test_left_handed_attempt_is_checked_mirrored_and_reported_for_the_left_hand(self):
        frames = face_frames((110, 260), 4) + face_frames((110, 190), 1)
        left = rd.mirror_record({"width": 200, "frames": frames})
        real = rd.sequence
        def seq(record, bounds=None):        # the attempt is right-handed only after mirroring back
            return {"left": NONE, "right": hand(y=0.8)} if record["frames"][0]["right_hand"] else                    {"left": hand(y=0.8), "right": NONE}
        with patch.object(rd, "sequence", side_effect=seq):
            result = fb.check(self.rec, left, "yes")
        self.assertTrue(result["mirrored"])
        self.assertEqual([(i["code"], i["hand"]) for i in result["issues"]], [("out_of_box", "left")])
        self.assertIn("왼손", fb.message_ko(result["issues"][0]))
        self.assertEqual(result["box"], [50.0, 100.0, 150.0, 200.0])       # back in the user's picture
        self.assertIs(rd.sequence, real)

    def test_other_words_and_missing_faces_keep_the_height_check(self):
        self.assertEqual(self.run_check(face_frames((110, 190)), "no")["issues"][0]["code"], "too_low")
        no_face = self.run_check(face_frames((110, 190), face={**FACE, "nose": None}))
        self.assertIsNone(no_face["box"])
        self.assertEqual(no_face["issues"][0]["code"], "too_low")


def name_frames(tips, shoulders=((300, 200), (100, 200)), width=400):
    """Frames with shoulders (left, right) and the right hand's (thumb tip, index tip) at each of tips; None = no hand."""
    frames = []
    for i, tip in enumerate(tips):
        pose, points = [None] * 33, None
        pose[11], pose[12] = map(list, shoulders)
        if tip is not None:
            points = [[0, 0]] * 21
            points[4], points[8] = map(list, tip)
        frames.append({"frame": i, "pose": pose, "left_hand": None, "right_hand": points})
    return {"width": width, "frames": frames}


class ChestBoxTests(unittest.TestCase):
    """이름: shoulders 200 px apart around (200, 200), so the box is x 210-330, y 180-330."""
    IN, UP = ((260, 270), (280, 230)), ((260, 270), (280, 170))          # UP: the index finger points above the shoulder
    BOX = [210.0, 180.0, 330.0, 330.0]

    def setUp(self):
        one = {"left": NONE, "right": hand()}
        self.rec = SimpleNamespace(templates=[{"word": "name", "name": "name", "seq": one}],
                                   weights={w: dict(rd.DEFAULT_WEIGHTS) for w in rd.KSL_WORDS})

    def run_check(self, record):
        with patch.object(rd, "sequence", return_value={"left": NONE, "right": hand(y=0.8)}):      # "too low" by height
            return fb.check(self.rec, record, "name")

    def test_box_is_at_the_signers_left_chest(self):
        self.assertEqual(fb.chest_box(name_frames([self.IN])), self.BOX)
        flipped = name_frames([self.IN], shoulders=((100, 200), (300, 200)))      # a mirrored picture
        self.assertEqual(fb.chest_box(flipped), [70.0, 180.0, 190.0, 330.0])
        self.assertIsNone(fb.chest_box({"frames": [{"pose": None}]}))

    def test_half_of_the_frames_with_the_hand_must_be_inside(self):
        ok = self.run_check(name_frames([None, None, self.UP, self.UP, self.IN, self.IN]))
        self.assertTrue(ok["passed"])                                             # frames without the hand do not count
        self.assertEqual((ok["issues"], ok["box"]), ([], self.BOX))
        passing = self.run_check(name_frames([self.UP] * 5 + [self.IN] * 3))      # only on the way: not enough
        self.assertFalse(passing["passed"])
        self.assertEqual([(i["code"], i["hand"], i["value"]) for i in passing["issues"]],
                         [("out_of_chest_box", "right", .375)])
        self.assertIn("왼쪽 가슴", fb.message_ko(passing["issues"][0]))

    def test_both_tips_must_be_inside(self):
        for tips in (self.UP, ((260, 270), (200, 230)), ((400, 270), (280, 230))):      # index up, index right, thumb left
            self.assertFalse(self.run_check(name_frames([tips] * 4))["passed"], tips)

    def test_left_hand_is_checked_at_the_right_chest(self):
        left = rd.mirror_record(name_frames([self.UP] * 4))
        def seq(record, bounds=None):
            right = record["frames"][0]["right_hand"] is not None
            return {"left": NONE, "right": hand()} if right else {"left": hand(), "right": NONE}
        with patch.object(rd, "sequence", side_effect=seq):
            result, place = fb.check(self.rec, left, "name"), fb.chest_place(left)
            self.assertTrue(fb.chest_place(rd.mirror_record(name_frames([self.IN] * 4)))["passed"])
        self.assertEqual([(i["code"], i["hand"]) for i in result["issues"]], [("out_of_chest_box", "left")])
        self.assertIn("오른쪽 가슴", fb.message_ko(result["issues"][0]))
        self.assertEqual(result["box"], [70.0, 180.0, 190.0, 330.0])
        self.assertEqual(place, {"box": result["box"], "share": 0.0, "passed": False})

    def test_guide_box_is_the_judged_box(self):
        frames = name_frames([self.IN] * 3)["frames"]
        self.assertEqual(fb.guide_box(frames), self.BOX)
        self.assertEqual(fb.guide_box(frames + [{"pose": None, "left_hand": None, "right_hand": None}]), self.BOX)
        self.assertIsNone(fb.guide_box([]))
        self.assertIsNone(fb.guide_box([{"pose": None, "left_hand": None, "right_hand": None}]))
        left, right = [[100, 250]] * 21, [[300, 250]] * 21
        def shown(left_hand, right_hand, line=300):
            return fb.guide_box([dict(frames[0], left_hand=left_hand, right_hand=right_hand)], line)
        self.assertEqual(shown(left, None), [70.0, 180.0, 190.0, 330.0])          # only the left hand is up: right chest
        self.assertEqual(shown(left, [[300, 350]] * 21), [70.0, 180.0, 190.0, 330.0])        # right hand rests below the line
        self.assertEqual(shown(left, right), self.BOX)
        self.assertEqual(shown(left, None, line=200), self.BOX)                   # the left hand is still below the line

    def test_no_shoulders_keeps_the_height_check(self):
        record = name_frames([self.IN] * 4)
        for frame in record["frames"]:
            frame["pose"] = None
        result = self.run_check(record)
        self.assertEqual((result["box"], result["issues"][0]["code"]), (None, "too_low"))
        self.assertIsNone(fb.chest_place(record))


class ChestBandTests(unittest.TestCase):
    def frames(self, y, n=4):
        frames = face_frames((100, y - 60), n)
        for i, frame in enumerate(frames):
            frame['pose'] = [None] * 33
            frame['pose'][11], frame['pose'][12] = [0, 250], [200, 250]
            frame['right_hand'] = [[1000, y], *frame['right_hand'][1:]]  # 좌우 제한 없음
            frame['right_hand'][fb.INDEX_TIP] = [100 + i % 2 * 40, y - 60]     # 무엇은 흔들어야 통과
        return frames

    def test_chin_to_shoulder_depth_and_two_wrist_frames(self):
        record = {'frames': self.frames(380, 2) + self.frames(390, 3)}
        band = fb.chest_band(record)
        self.assertEqual(band, [200, 380])
        measures = {'right': {'used': True}, 'left': {'used': False}}
        self.assertEqual(fb.box_issues([], measures, record, [-np.inf, band[0], np.inf, band[1]],
                                       point_index=0, code='out_of_chest'), [])
        for y in (199, 381):
            record = {'frames': self.frames(y, 3) + self.frames(300, 1)}
            found = fb.box_issues([], measures, record, [-np.inf, 200, np.inf, 380],
                                  point_index=0, code='out_of_chest')
            self.assertEqual(found[0]['code'], 'out_of_chest')
            self.assertTrue(found[0]['blocking'])

    def test_check_replaces_relative_height_for_chest_words(self):
        one = {'left': NONE, 'right': hand()}
        rec = SimpleNamespace(templates=[{'word': w, 'name': w, 'seq': one} for w in fb.CHEST_BAND_WORDS],
                              weights={w: dict(rd.DEFAULT_WEIGHTS) for w in rd.KSL_WORDS})
        with patch.object(rd, 'sequence', return_value={'left': NONE, 'right': hand(y=0.8)}):
            for word in fb.CHEST_BAND_WORDS:
                self.assertTrue(fb.check(rec, {'frames': self.frames(300)}, word)['passed'])
                result = fb.check(rec, {'frames': self.frames(400)}, word)
                self.assertFalse(result['passed'])
                self.assertEqual(result['issues'][0]['code'], 'out_of_chest')
        self.assertIsNone(fb.chest_band({'frames': face_frames((100, 200))}))


if __name__ == "__main__":
    unittest.main()
