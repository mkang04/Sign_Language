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

    def test_hand_shape_alone_does_not_fail(self):
        ref = {"left": NONE, "right": hand()}
        found = fb.issues(fb.measure(ref, {"left": NONE, "right": hand(shape=2.0)}))
        self.assertFalse(any(i["blocking"] for i in found))


FACE = {"nose": [100, 100], "chin": [102, 200], "ear_left": [150, 110], "ear_right": [50, 110]}


def face_frames(tip_xy, n=4, face=FACE, knuckle_xy=(0, 0)):
    """n frames, the right index fingertip (8) at tip_xy, the wrist 60 px below it and the middle knuckle (9)
    at knuckle_xy; left hand down."""
    hand = [None] * 21
    hand[0], hand[8], hand[9] = [tip_xy[0], tip_xy[1] + 60], list(tip_xy), list(knuckle_xy)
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


class ChestBandTests(unittest.TestCase):
    def frames(self, y, n=4):
        frames = face_frames((100, y - 60), n)
        for frame in frames:
            frame['pose'] = [None] * 33
            frame['pose'][11], frame['pose'][12] = [0, 250], [200, 250]
            frame['right_hand'][0] = [1000, y]  # 좌우 제한 없음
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
