import unittest
from tools.openpose import read_points, valid_edges


class OpenPoseTests(unittest.TestCase):
    def test_missing_points_and_edges(self):
        person = {"pose": [0, 0, 1, 0, 10, 1, 20, 0, 1, 4, 5, 0, float('nan'), 2, 1]}
        points = read_points(person, "pose", 5)
        self.assertEqual(points, [None, [0, 10], [20, 0], None, None])
        self.assertEqual(list(valid_edges(points, [(0, 1), (1, 2), (2, 3)])),
                         [([0, 10], [20, 0])])
        self.assertEqual(person['pose'][:3], [0, 0, 1])

    def test_missing_and_malformed(self):
        self.assertEqual(read_points({}, 'pose', 2), [None, None])
        with self.assertRaises(ValueError):
            read_points({'pose': [1, 2]}, 'pose', 1)


if __name__ == '__main__':
    unittest.main()
