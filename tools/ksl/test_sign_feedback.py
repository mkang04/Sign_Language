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
        self.assertEqual(codes(both, {"left": hand(), "right": NONE}), [("hand_missing", "right")])
        one = {"left": NONE, "right": hand()}
        self.assertEqual(codes(one, {"left": hand(), "right": hand()}), [("extra_hand", "left")])

    def test_check_uses_the_nearest_template_of_the_target_word(self):
        far = {"left": NONE, "right": hand(y=2.0)}
        near = {"left": NONE, "right": hand()}
        rec = SimpleNamespace(templates=[{"word": "yes", "name": "far", "seq": far},
                                         {"word": "yes", "name": "near", "seq": near},
                                         {"word": "no", "name": "other", "seq": near}],
                              weights={w: dict(rd.DEFAULT_WEIGHTS) for w in rd.WORDS})
        with patch.object(rd, "sequence", return_value={"left": NONE, "right": hand(y=0.8)}):
            result = fb.check(rec, {"frames": []}, "yes")
        self.assertEqual(result["template"], "near")
        self.assertFalse(result["passed"])
        self.assertEqual(result["issues"][0]["code"], "too_low")
        self.assertIn("높여", fb.message_ko(result["issues"][0]))
        with patch.object(rd, "sequence", side_effect=ValueError("no shoulders in the clip")):
            self.assertIsNone(fb.check(rec, {"frames": []}, "yes"))

    def test_hand_shape_alone_does_not_fail(self):
        ref = {"left": NONE, "right": hand()}
        found = fb.issues(fb.measure(ref, {"left": NONE, "right": hand(shape=2.0)}))
        self.assertFalse(any(i["blocking"] for i in found))


if __name__ == "__main__":
    unittest.main()
