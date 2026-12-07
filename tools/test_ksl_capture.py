from collections import deque
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools import ksl_capture as capture
from tools.ksl_capture import Camera, ReferenceGuide, draw_view


class ReferenceGuideTests(unittest.TestCase):
    def guide(self, fps=10):
        frames = []
        for index in range(11):
            pose = [None] * 33
            pose[0], pose[11], pose[12] = [50, 10], [30, 30], [70, 30]
            pose[15], pose[16] = [20 + index, 70], [80 - index, 70]
            frames.append(dict(frame=index, pose=pose, left_hand=None, right_hand=None))
        with patch('tools.ksl_capture.evaluation.read_record', return_value=dict(fps=fps, frames=frames)), \
                patch('tools.ksl_capture.evaluation.annotated_reference_range', return_value=(2, 8)):
            return ReferenceGuide('hello')

    def test_slow_playback_and_hold(self):
        guide = self.guide()
        self.assertAlmostEqual(guide.duration, 4 / 3)
        self.assertEqual(guide.frame_at(-1)['frame'], 0)
        self.assertEqual(guide.frame_at(0.4)['frame'], 3)
        self.assertEqual(guide.frame_at(100)['frame'], 10)
        self.assertAlmostEqual(guide.motion_seconds[0], 0.2 / 0.75)
        self.assertAlmostEqual(guide.motion_seconds[1], 0.8 / 0.75)
        # Every new recording uses elapsed=0, independently of the preceding take.
        self.assertEqual(guide.frame_at(0)['frame'], 0)

    def test_overlay_is_translucent_and_does_not_change_camera_frame(self):
        guide = self.guide()
        image = np.full((240, 320, 3), 100, dtype=np.uint8)
        original = image.copy()
        kp = dict(pose=None, left_hand=None, right_hand=None)
        result = draw_view(image, kp, False, False, 0, guide=guide)
        self.assertTrue(np.array_equal(image, original))
        self.assertFalse(np.array_equal(result, image))
        overlay = original.copy()
        guide.draw(overlay, 0)
        self.assertLessEqual(int(overlay.max()), 209)
        self.assertGreater(np.count_nonzero(np.all(overlay == original, axis=2)), 0.8 * 240 * 320)

    def test_invalid_fps(self):
        with self.assertRaises(ValueError):
            self.guide(fps=0)

    def test_capture_saves_actual_motion_frames_for_evaluation(self):
        guide = self.guide()
        with TemporaryDirectory() as directory:
            video = Path(directory) / 'take.mp4'
            camera = Camera.__new__(Camera)
            camera.ok, camera.unmirror = True, False
            camera.n, camera.times, camera.lock = 0, deque(), threading.Lock()
            camera.writer, camera.cap = Mock(), Mock()
            camera.rec = dict(path=str(video), frames=0, t0=0, t1=0, fps=4, w=20, h=20,
                              guide=dict(reference=guide.reference, speed=0.75,
                                         motion_seconds=[0.2, 0.6], attempt_range=[]))
            images = [np.zeros((20, 20, 3), dtype=np.uint8) for _ in range(5)]

            def read_frame():
                image = images.pop(0)
                if not images:
                    camera.ok = False
                return True, image

            camera.cap.read.side_effect = read_frame
            with patch('tools.ksl_capture.time.time', side_effect=[0, 0.25, 0.5, 0.75, 1]):
                camera._run()
            self.assertEqual(camera.rec['guide']['attempt_range'], [1, 2])
            with patch.object(capture, 'OUT', directory), patch.object(capture, 'LOG', str(Path(directory)/'log.csv')):
                capture.append_log(camera.rec, 'hello', 'normal')
            attempt = dict(video=str(video), frames=[dict(frame=i) for i in range(5)])
            ref = capture.evaluation.SIGN_PROFILES['hello'][0]
            self.assertEqual(capture.evaluation.captured_attempt_range(attempt, ref), (1, 2))
            metadata_path = video.with_suffix('.capture.json')
            metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
            metadata['complete'] = False
            metadata_path.write_text(json.dumps(metadata), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'ended before'):
                capture.evaluation.captured_attempt_range(attempt, ref)
            metadata['complete'] = True
            for bounds in ([1], ['1', 2], [False, 2], [0, 8]):
                with self.subTest(bounds=bounds):
                    metadata['attempt_range'] = bounds
                    metadata_path.write_text(json.dumps(metadata), encoding='utf-8')
                    with self.assertRaises(ValueError):
                        capture.evaluation.captured_attempt_range(attempt, ref)
            metadata_path.unlink()
            self.assertIsNone(capture.evaluation.captured_attempt_range(attempt, ref))


if __name__ == '__main__':
    unittest.main()
