import unittest
from tools.ksl.prepare_reference import bad_pose_joints, read_points, valid_edges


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


    def test_bad_pose_joints(self):
        def person(points):
            return {"pose_keypoints_3d": [v for q in points for v in (*q, 1)]}
        # 0 nose, 1 neck, 2 / 5 shoulders (width 0.4), 3 / 4 fine, 6 / 7 share one made-up point, 8 far behind
        pts = [(0, -0.3, 2.3), (0, -0.1, 2.4), (-0.2, -0.1, 2.4), (-0.3, 0.1, 2.4), (-0.3, 0.3, 2.3),
               (0.2, -0.1, 2.4), (-0.9, -0.4, 2.2), (-0.9, -0.4, 2.2), (0.1, -0.7, 4.6)]
        self.assertEqual(bad_pose_joints(person(pts)), {6, 7, 8})
        mm = [tuple(v * 1000 for v in q) for q in pts]      # same take in millimetres
        self.assertEqual(bad_pose_joints(person(mm)), {6, 7, 8})
        self.assertEqual(bad_pose_joints({}), set())
        zeros = pts[:8] + [(0, 0, 0), (0, 0, 0)]             # (0, 0, 0) = no 3D point: left to read_points
        self.assertEqual(bad_pose_joints(person(zeros)), {6, 7})


if __name__ == '__main__':
    unittest.main()
