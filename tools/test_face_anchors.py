import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.face_anchors import mediapipe_anchors, openpose_anchors
from tools.ksl.prepare_reference import convert_frame


class FaceAnchorTests(unittest.TestCase):
    def test_source_indices_and_mouth_center(self):
        body = [[i, i + 1] for i in range(25)]
        face = [[i + 100, i + 101] for i in range(70)]
        anchors = openpose_anchors(body, face)
        self.assertEqual(anchors['chin'], face[8])
        self.assertEqual(anchors['ear_left'], body[18])
        self.assertEqual(anchors['ear_right'], body[17])
        self.assertEqual(anchors['mouth_left'], face[54])
        self.assertEqual(anchors['mouth_right'], face[48])
        self.assertEqual(anchors['mouth_center'], [151, 152])
        pose = [[i, i + 1, 0, 1] for i in range(33)]
        face = [[i + 100, i + 101, 0, 1] for i in range(468)]
        anchors = mediapipe_anchors(pose, face)
        self.assertEqual(anchors['chin'], face[152][:2])
        self.assertEqual(anchors['mouth_left'], face[291][:2])
        self.assertEqual(anchors['ear_right'], pose[8][:2])
        pose[7][3] = .1
        self.assertIsNone(mediapipe_anchors(pose, face)['ear_left'])

    def test_missing_points_and_no_fake_confidence(self):
        anchors = mediapipe_anchors(None, None)
        self.assertTrue(all(v is None for v in anchors.values()))
        face = [None] * 468
        face[61] = [3, 4, 0, 1]
        face[291] = [float('nan'), 5, 0, 1]
        anchors = mediapipe_anchors(None, face)
        self.assertEqual(anchors['mouth_right'], [3, 4])
        self.assertIsNone(anchors['mouth_center'])

    def test_conversion_preserves_all_original_parts(self):
        person = {'pose_keypoints_2d': [v for i in range(25) for v in (i + 1, i + 2, 1)],
                  'face_keypoints_2d': [v for i in range(70) for v in (i + 3, i + 4, 1)]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'frame.json'
            path.write_text(json.dumps({'people': [person]}), encoding='utf-8')
            frame = convert_frame(path, 10)
        self.assertEqual(len(frame['pose']), 33)
        self.assertEqual(sum(p is not None for p in frame['pose']), 7)
        self.assertEqual(len(frame['pose_openpose']), 25)
        self.assertEqual(len(frame['face_openpose']), 70)
        self.assertEqual(frame['face_anchors']['chin'], [11, 12])
        self.assertNotIn('face', frame)


if __name__ == '__main__':
    unittest.main()
