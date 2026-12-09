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
    def guide(self, fps=10, word='hello', end=8):
        frames = []
        for index in range(11):
            pose = [None] * 33
            pose[0], pose[11], pose[12] = [50, 10], [30, 30], [70, 30]
            pose[15], pose[16] = [20 + index, 70], [80 - index, 70]
            if index < 2 or index > 8:
                pose[15][1] = pose[16][1] = 700
            if word == 'what':
                pose[15][1] = 900
            if word == 'you':
                pose[16][1] = 700
            frames.append(dict(frame=index, pose=pose, left_hand=None, right_hand=None))
        with patch('tools.ksl_capture.evaluation.read_record', return_value=dict(fps=fps, frames=frames)), \
                patch('tools.ksl_capture.evaluation.annotated_reference_range',
                      side_effect=lambda record, use_overrides=True: (2, end if use_overrides else 8)):
            return ReferenceGuide(word)

    def test_adjusted_endpoint_changes_timing_without_changing_playback_or_framing(self):
        original = self.guide()
        adjusted = self.guide(end=5)
        self.assertEqual(adjusted.motion_range, (2, 5))
        self.assertAlmostEqual(adjusted.motion_seconds[1], adjusted.START_DELAY + 0.5 / 0.5)
        self.assertEqual(adjusted.duration, original.duration)
        self.assertEqual((adjusted.low, adjusted.high), (original.low, original.high))
        self.assertEqual(adjusted.frame_at(100)['frame'], 10)

    def test_crop_ignores_preparation_and_unused_arm(self):
        for word in ('hello', 'what'):
            with self.subTest(word=word):
                guide = self.guide(word=word)
                self.assertEqual(guide.high[1], 70)
                self.assertEqual(guide.low[1], 10)
                self.assertGreater(guide.frame_at(0)['pose'][15][1], guide.high[1])

    def test_slow_playback_and_hold(self):
        guide = self.guide()
        self.assertAlmostEqual(guide.duration, guide.START_DELAY + 2)
        self.assertEqual(guide.frame_at(-1)['frame'], 0)
        self.assertEqual(guide.frame_at(guide.START_DELAY / 2)['frame'], 0)
        self.assertEqual(guide.frame_at(guide.START_DELAY)['frame'], 0)
        self.assertEqual(guide.frame_at(guide.START_DELAY + 0.4)['frame'], 2)
        self.assertEqual(guide.frame_at(100)['frame'], 10)
        self.assertAlmostEqual(guide.motion_seconds[0], guide.START_DELAY + 0.2 / 0.5)
        self.assertAlmostEqual(guide.motion_seconds[1], guide.START_DELAY + 0.8 / 0.5)
        # Every new recording uses elapsed=0, independently of the preceding take.
        self.assertEqual(guide.frame_at(0)['frame'], 0)

    def test_both_arms_are_available_for_display(self):
        for word in ('what', 'hello'):
            with self.subTest(word=word):
                guide = self.guide(word=word)
                frame = guide.frame_at(guide.START_DELAY + 0.4)
                frame['pose'][13], frame['pose'][14] = [20, 50], [80, 50]
                frame['left_hand'] = frame['right_hand'] = [[50, 50]] * 21
                points = guide.points(frame)
                self.assertTrue({0, 11, 12, 14, 16, ('right', 20)} <= points.keys())
                for joint in (13, 15, ('left', 0), ('left', 20)):
                    self.assertIn(joint, points)

    def test_you_crops_lower_arms_without_changing_coordinates(self):
        guide = self.guide(word='you')
        self.assertEqual(guide.high[1], 78)
        self.assertEqual(guide.frame_at(guide.START_DELAY + 0.4)['pose'][16][1], 700)
        image = np.full((240, 320, 3), 100, dtype=np.uint8)
        guide.draw(image, guide.START_DELAY + 0.4)
        self.assertTrue(np.all(image[225:] == 100))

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
            ref = Path(directory) / 'reference.json'
            ref.write_text(json.dumps(dict(frames=[dict(frame=i) for i in range(5)])), encoding='utf-8')
            camera = Camera.__new__(Camera)
            camera.ok, camera.unmirror = True, False
            camera.n, camera.times, camera.lock = 0, deque(), threading.Lock()
            camera.writer, camera.cap = Mock(), Mock()
            camera.rec = dict(path=str(video), frames=0, t0=0, t1=0, fps=4, w=20, h=20,
                              guide=dict(reference=str(ref), speed=0.5, start_delay=guide.START_DELAY,
                                         motion_seconds=[0.2 + guide.START_DELAY, 0.6 + guide.START_DELAY], attempt_range=[]))
            images = [np.zeros((20, 20, 3), dtype=np.uint8) for _ in range(5)]

            def read_frame():
                image = images.pop(0)
                if not images:
                    camera.ok = False
                return True, image

            camera.cap.read.side_effect = read_frame
            with patch('tools.ksl_capture.time.time', side_effect=[0, 0.25, 0.5, 0.75, 1]):
                camera._run()
            self.assertEqual(camera.rec['guide']['attempt_range'], [3, 4])
            with patch.object(capture, 'OUT', directory), patch.object(capture, 'LOG', str(Path(directory)/'log.csv')):
                capture.append_log(camera.rec, 'hello', 'normal')
            attempt = dict(video=str(video), frames=[dict(frame=i) for i in range(5)])
            self.assertEqual(capture.evaluation.captured_attempt_range(attempt, ref), (3, 4))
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
