from copy import deepcopy
import math
import unittest

from tools.ksl import evaluate_wrist as ev
from tools.ksl.keypoint_playground import DEFAULT, deform


class DeformTests(unittest.TestCase):
    def setUp(self):
        frames = []
        for i in range(30):
            pose = [None] * 33
            pose[11], pose[12], pose[16] = [0, 0], [100, 0], [100 + i, 20]
            hand = [[100 + i + j, 20 + j % 4] for j in range(21)]
            frames.append(dict(frame=i, pose=pose, right_hand=hand))
        self.record = dict(frames=frames)

    def test_identity_and_immutability(self):
        original = deepcopy(self.record)
        result = deform(self.record, (0, 29), {'right': DEFAULT})
        self.assertEqual(result, original)
        self.assertEqual(self.record, original)
        self.assertIsNot(result['frames'][0], self.record['frames'][0])

    def test_shift_and_amplitude_move_entire_hand(self):
        result = deform(self.record, (0, 29), {'right': (.2, -.3, 2, 0)})
        first, last = result['frames'][0], result['frames'][-1]
        self.assertEqual(first['pose'][16], [120, -10])
        self.assertEqual(last['pose'][16], [178, -10])
        self.assertEqual(first['right_hand'][0], first['pose'][16])
        self.assertEqual(last['right_hand'][0], last['pose'][16])
        self.assertEqual(first['pose'][11], self.record['frames'][0]['pose'][11])

    def test_bend_rotates_distal_chain_and_preserves_bone_lengths(self):
        result = deform(self.record, (0, 29), {'right': (0, 0, 1, 45)})
        a = self.record['frames'][0]['right_hand']
        b = result['frames'][0]['right_hand']
        self.assertEqual(a[6], b[6])
        self.assertNotEqual(a[7], b[7])
        self.assertAlmostEqual(math.dist(a[6], a[7]), math.dist(b[6], b[7]))
        self.assertAlmostEqual(math.dist(a[7], a[8]), math.dist(b[7], b[8]))
        self.assertGreater(ev.compare(self.record, result, ['right'])['right']['shape_error'], 0)

    def test_outside_interval_and_other_hand_unchanged(self):
        result = deform(self.record, (5, 20), {'left': (.5, .5, 2, 45)})
        self.assertEqual(result, self.record)
        result = deform(self.record, (5, 20), {'right': (.5, .5, 2, 45)})
        self.assertEqual(result['frames'][0], self.record['frames'][0])
        self.assertEqual(result['frames'][29], self.record['frames'][29])


if __name__ == '__main__':
    unittest.main()
