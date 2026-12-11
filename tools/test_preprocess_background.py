"""preprocess.background_pieces / raise_end: the "none" (거절) clips cut around a hand-trimmed sign.

    .venv\\Scripts\\python.exe -m unittest tools.test_preprocess_background
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preprocess as P  # noqa: E402

FPS = 30


def frame(wrist_y):
    """Shoulders at y 0.5 (width 0.2); right hand (21 points) at wrist_y, or no hand when wrist_y is None."""
    pose = [[0.5, 0.3, 0.0]] * 33
    pose[11], pose[12] = [0.6, 0.5, 0.0], [0.4, 0.5, 0.0]
    hand = None if wrist_y is None else [[0.45, wrist_y - 0.01 * j, 0.0] for j in range(21)]
    return {"pose": pose, "left_hand": None, "right_hand": hand, "face": None}


def recording():
    """0-4 no hand, 5-10 raise (0.8 -> 0.5), 11-30 sign at 0.5, 31-39 lowering (0.5 -> 0.9). Sign trimmed 0..30."""
    ys = [None] * 5 + [0.8, 0.72, 0.64, 0.56, 0.5, 0.5] + [0.5] * 20 + [0.5 + 0.05 * k for k in range(1, 10)]
    return {"video": "t", "fps": FPS, "dominant_hand": "right",
            "frames": [{"frame": i, **frame(y)} for i, y in enumerate(ys)]}


class BackgroundTests(unittest.TestCase):
    def test_raise_ends_at_sixty_percent_of_the_way_up(self):
        # y 0.8 -> 0.5: 60 % of the way = 0.62, first passed at frame 8 (0.56)
        self.assertEqual(P.raise_end(recording(), 0, 30), 8)

    def test_no_raise_when_the_hand_is_already_at_sign_height(self):
        kp = recording()
        kp["frames"] = kp["frames"][11:31]
        self.assertIsNone(P.raise_end(kp, 0, 19))

    def test_pieces(self):
        kp = recording()
        pieces = dict(P.background_pieces(kp, 0, 30))
        self.assertEqual(sorted(pieces), ["after", "raise_hold", "raise_lower"])     # nothing with hands before 0
        self.assertEqual(len(pieces["after"]["frames"]), 9)
        up = kp["frames"][0:9]
        hold = pieces["raise_hold"]["frames"]
        self.assertEqual(hold[:9], up)
        self.assertEqual(hold[9:], [kp["frames"][8]] * round(P.HOLD_SEC * FPS))
        self.assertEqual(pieces["raise_lower"]["frames"], up + up[::-1])
        for piece in pieces.values():
            self.assertEqual(P.preprocess(piece).shape, (P.T, P.F))

    def test_before_piece_needs_hand_frames(self):
        kp = recording()
        self.assertNotIn("before", dict(P.background_pieces(kp, 8, 30)))          # 3 hand frames before: too few
        self.assertIn("before", dict(P.background_pieces(kp, 10, 30)))            # 5 hand frames before


if __name__ == "__main__":
    unittest.main()
