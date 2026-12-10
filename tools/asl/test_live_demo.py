"""live_demo.Segmenter 단위 테스트 (합성 키포인트, 카메라 없이).

Run: .venv/Scripts/python.exe -m unittest tools/asl/test_live_demo.py
"""
import os
import sys
import unittest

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


if __name__ == "__main__":
    unittest.main()
