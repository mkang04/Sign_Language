"""The 촬영 (capture) screen of live_demo: reference guides, saved takes, signer numbers (no camera).

Run: .venv/Scripts/python.exe -m unittest tools.asl.test_live_capture
"""
from collections import deque
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.asl import live_demo as capture
from tools.asl.live_demo import Camera, ReferenceGuide, draw_capture_view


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
        with patch('tools.asl.live_demo.evaluation.read_record', return_value=dict(fps=fps, frames=frames)), \
                patch('tools.asl.live_demo.evaluation.annotated_reference_range',
                      side_effect=lambda record, use_overrides=True: (2, end if use_overrides else 8)):
            return ReferenceGuide(word)

    def test_name_guide_is_cut_out_of_the_phrase(self):
        frames = []
        for index in range(60):                          # rest until 30, right wrist rises from 31, 무엇 from 50
            pose = [None] * 33
            pose[0], pose[11], pose[12] = [50, 10], [30, 30], [70, 30]
            pose[15] = [20, 90]
            pose[16] = [80, 90 - max(0, index - 30) * 3]
            frames.append(dict(frame=index, pose=pose, left_hand=None, right_hand=None))
        with patch('tools.asl.live_demo.evaluation.read_record', return_value=dict(fps=30, frames=frames)), \
                patch('tools.asl.live_demo.evaluation.annotated_morpheme_range', return_value=(35, 48)) as cut:
            guide = ReferenceGuide('name')
        cut.assert_called_once()
        self.assertEqual(cut.call_args.args[1:], (0, 3))                       # same cut as recognize_dtw.PART_WORDS
        self.assertEqual((guide.start, guide.end), (31 - guide.LEAD_FRAMES, 48))   # skips the still start, stops before 무엇
        self.assertEqual(guide.motion_range, (35, 48))
        self.assertEqual(guide.hands, ('right',))
        self.assertTrue(capture.has_guide('name'))
        from tools.ksl import recognize_dtw
        self.assertEqual(recognize_dtw.PART_WORDS['name'][1:], tuple(capture.PART_GUIDES['name'][2:]))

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
        result = draw_capture_view(image, kp, False, False, 0, guide=guide)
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
            with patch('tools.asl.live_demo.time.time', side_effect=[0, 0.25, 0.5, 0.75, 1]):
                camera._run()
            self.assertEqual(camera.rec['guide']['attempt_range'], [3, 4])
            with patch.object(capture, 'TAKES', directory), patch.object(capture, 'TAKE_LOG', str(Path(directory)/'log.csv')):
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



class TakeOrderTests(unittest.TestCase):
    def test_signer_tag_does_not_change_newest_first_order(self):
        names = ["no_normal_20261223_142534.mp4", "no_normal_REAL19_20261223_142612.mp4",
                 "no_normal_20261207_011018.mp4"]
        with TemporaryDirectory() as tmp:
            d = Path(tmp) / "no" / "normal"
            d.mkdir(parents=True)
            for n in names:
                (d / n).write_bytes(b"")
            with patch.object(capture, "TAKES", tmp):
                got = [Path(p).name for p in capture.list_takes("no", "normal")]
        self.assertEqual(got, [names[1], names[0], names[2]])
        self.assertEqual(capture.take_time(names[1]), "20261223_142612")


class SignerTests(unittest.TestCase):
    def test_resolve_signer(self):
        r = capture.resolve_signer
        self.assertEqual(r(None, None, {}), (None, None, None))
        self.assertEqual(r("19", "홍길동", {}), ("REAL19", "홍길동", {"REAL19": "홍길동"}))       # new pair: saved
        saved = {"REAL19": "홍길동"}
        self.assertEqual(r("19", None, saved), ("REAL19", "홍길동", None))                      # ID only: saved name
        self.assertEqual(r(None, "홍길동", saved), ("REAL19", "홍길동", None))                  # known name: its ID
        self.assertEqual(r(None, "김철수", saved), ("REAL20", "김철수", {"REAL19": "홍길동", "REAL20": "김철수"}))
        self.assertEqual(r(None, "김철수", {}), ("REAL19", "김철수", {"REAL19": "김철수"}))      # first own ID is 19
        with self.assertRaises(SystemExit):
            r("19", "김철수", saved)                                                            # ID taken by someone else
        with self.assertRaises(SystemExit):
            r("20", "홍길동", saved)                                                            # name already has an ID

    def test_retag_take_renames_video_sidecar_and_log_row(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp) / "no" / "normal"
            d.mkdir(parents=True)
            video = d / "no_normal_20261223_142534.mp4"
            video.write_bytes(b"v")
            video.with_suffix(".capture.json").write_text("{}", encoding="utf-8")
            log = Path(tmp) / "capture_log.csv"
            with patch.object(capture, "TAKES", tmp), patch.object(capture, "TAKE_LOG", str(log)):
                capture.write_log([{"file": "no/normal/no_normal_20261223_142534.mp4", "word": "no", "class": "normal"}])
                new = capture.retag_take(str(video), "REAL19", "홍길동")
                self.assertEqual(Path(new).name, "no_normal_REAL19_20261223_142534.mp4")
                self.assertTrue(Path(new).with_suffix(".capture.json").exists())
                self.assertFalse(video.exists())
                row = capture.read_log()["no/normal/no_normal_REAL19_20261223_142534.mp4"]
                self.assertEqual((row["signer"], row["name"]), ("REAL19", "홍길동"))
                self.assertEqual(capture.take_signer(new), "REAL19")
                self.assertEqual(capture.known_signers({"REAL21": ""}), ["REAL19", "REAL21"])
                self.assertEqual(capture.next_signer(["REAL19", "REAL21"]), "REAL22")
                self.assertEqual(capture.next_signer([]), "REAL19")
                back = capture.retag_take(new, None)                                            # 미지정
                self.assertEqual(Path(back).name, "no_normal_20261223_142534.mp4")
                self.assertIsNone(capture.take_signer(back))
                self.assertEqual(capture.read_log()["no/normal/no_normal_20261223_142534.mp4"]["signer"], "")

    def test_log_gets_signer_columns_and_old_log_is_upgraded(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "capture_log.csv"
            old = ["file", "word", "class", "frames", "seconds", "real_fps", "written_fps", "width", "height", "time"]
            log.write_text(",".join(old) + "\nno/normal/a.mp4,no,normal,10,1,10,10,640,480,t\n", encoding="utf-8-sig")
            video = Path(tmp) / "no" / "normal" / "b.mp4"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"")
            rec = {"path": str(video), "frames": 20, "t0": 0.0, "t1": 2.0, "fps": 10, "w": 640, "h": 480}
            with patch.object(capture, "TAKES", tmp), patch.object(capture, "TAKE_LOG", str(log)):
                capture.append_log(rec, "no", "normal", "REAL19", "홍길동")
                rows = capture.read_log()
        self.assertEqual(rows["no/normal/a.mp4"]["signer"], "")                                 # old row kept
        self.assertEqual((rows["no/normal/b.mp4"]["signer"], rows["no/normal/b.mp4"]["name"]), ("REAL19", "홍길동"))

if __name__ == '__main__':
    unittest.main()
