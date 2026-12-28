import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.ksl import evaluate_wrist as evaluation


class ReferenceRangeTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.settings = self.root / 'evaluation_ranges.json'
        self.reference = dict(source='data/keypoint/kr_you/REAL01/demo', fps=10,
                              frames=[dict(frame=i) for i in range(100)])
        annotation = self.root / 'data/morpheme/kr_you/REAL01/demo_morpheme.json'
        annotation.parent.mkdir(parents=True)
        annotation.write_text(json.dumps(dict(metaData=dict(duration=10), data=[dict(start=2, end=8)])),
                              encoding='utf-8')
        for name, value in [('ROOT', self.root), ('RANGE_SETTINGS', self.settings)]:
            patcher = patch.object(evaluation, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_override_and_original_fallback(self):
        self.assertEqual(evaluation.annotated_reference_range(self.reference), (20, 80))
        self.settings.write_text(json.dumps({'demo': {'end_frame': 50}}), encoding='utf-8')
        self.assertEqual(evaluation.annotated_reference_range(self.reference), (20, 50))
        self.assertEqual(evaluation.annotated_reference_range(self.reference, use_overrides=False), (20, 80))
        self.settings.write_text(json.dumps({'another_sequence': {'end_frame': 50}}), encoding='utf-8')
        self.assertEqual(evaluation.annotated_reference_range(self.reference), (20, 80))

    def test_explicit_bonus_range_without_original_annotation(self):
        self.reference["source"] = "data/keypoint/kr_what_name/REAL01/demo"
        self.assertIsNone(evaluation.annotated_reference_range(self.reference))
        self.settings.write_text(json.dumps({"demo": {"start_frame": 30, "end_frame": 60}}), encoding="utf-8")
        self.assertEqual(evaluation.annotated_reference_range(self.reference), (30, 60))
        self.assertIsNone(evaluation.annotated_reference_range(self.reference, use_overrides=False))
        self.settings.write_text(json.dumps({"demo": {"end_frame": 60}}), encoding="utf-8")
        with self.assertRaises(ValueError):
            evaluation.annotated_reference_range(self.reference)

    def test_bonus_annotation_keeps_transition_and_validates_order(self):
        self.reference['source'] = 'data/keypoint/kr_what_name/REAL01/demo'
        path = self.root / 'data/morpheme/kr_what_name/REAL01/demo_morpheme.json'
        path.parent.mkdir(parents=True)
        intervals = [dict(start=2, end=3, attributes=[dict(name='이름')]),
                     dict(start=4, end=8, attributes=[dict(name='무엇')])]
        label = dict(metaData=dict(duration=10), data=intervals)
        path.write_text(json.dumps(label), encoding='utf-8')
        self.assertEqual(evaluation.annotated_reference_range(self.reference), (20, 80))
        intervals.reverse()
        path.write_text(json.dumps(label), encoding='utf-8')
        with self.assertRaises(ValueError):
            evaluation.annotated_reference_range(self.reference)
        intervals.reverse()
        intervals[1]['start'] = 2.5
        path.write_text(json.dumps(label), encoding='utf-8')
        with self.assertRaises(ValueError):
            evaluation.annotated_reference_range(self.reference)

    def test_invalid_end_is_rejected(self):
        for end in (20, 19, 100, True, 50.5, '50', None):
            with self.subTest(end=end):
                self.settings.write_text(json.dumps({'demo': {'end_frame': end}}), encoding='utf-8')
                with self.assertRaises(ValueError):
                    evaluation.annotated_reference_range(self.reference)

    def test_start_override_and_invalid_starts(self):
        self.settings.write_text(json.dumps({'demo': {'start_frame': 30, 'end_frame': 50}}), encoding='utf-8')
        self.assertEqual(evaluation.annotated_reference_range(self.reference), (30, 50))
        self.assertEqual(evaluation.annotated_reference_range(self.reference, use_overrides=False), (20, 80))
        for start in (-1, 50, 51, True, 30.5, '30', None):
            with self.subTest(start=start):
                self.settings.write_text(json.dumps({'demo': {'start_frame': start, 'end_frame': 50}}), encoding='utf-8')
                with self.assertRaises(ValueError):
                    evaluation.annotated_reference_range(self.reference)

    def test_range_may_be_wider_than_the_label(self):
        self.settings.write_text(json.dumps({'demo': {'start_frame': 5, 'end_frame': 99}}), encoding='utf-8')
        self.assertEqual(evaluation.annotated_reference_range(self.reference), (5, 99))
        self.assertEqual(evaluation.annotated_reference_range(self.reference, use_overrides=False), (20, 80))

    def test_old_capture_cannot_silently_use_a_different_reference_interval(self):
        ref_path = self.root / 'reference.json'
        ref_path.write_text(json.dumps(self.reference), encoding='utf-8')
        self.settings.write_text(json.dumps({'demo': {'end_frame': 50}}), encoding='utf-8')
        metadata = dict(complete=True, reference='reference.json', attempt_range=[2, 6], reference_range=[20, 80])
        metadata_path = self.root / 'take.capture.json'
        attempt = dict(video=str(self.root/'take.mp4'), frames=[dict(frame=i) for i in range(10)])
        for recorded in ([20, 80], None):
            with self.subTest(recorded=recorded):
                metadata['reference_range'] = recorded
                metadata_path.write_text(json.dumps(metadata), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'interval changed'):
                    evaluation.captured_attempt_range(attempt, ref_path)
        metadata['reference_range'] = [20, 50]
        metadata_path.write_text(json.dumps(metadata), encoding='utf-8')
        self.assertEqual(evaluation.captured_attempt_range(attempt, ref_path), (2, 6))


class DtwTests(unittest.TestCase):
    def test_optional_rules_and_missing_data(self):
        points = [(i / 29, .2) for i in range(30)]
        expected_angles = [[90] * 10 for _ in range(30)]
        actual_angles = [[120] + [90] * 9 for _ in range(30)]
        rules = {'right': {'shape_joint_error_max': 20, 'height_range': [-.1, .1],
                           'amplitude_error_max': 0}}
        with patch.object(evaluation, 'trajectory', return_value=points), \
                patch.object(evaluation, 'finger_angles', side_effect=[expected_angles, actual_angles]):
            result = evaluation.compare({}, {}, ['right'], rules=rules)['right']
        self.assertEqual(result['shape_status'], 'fail')
        self.assertEqual(result['shape_joint_error_max'], 30)
        self.assertEqual(result['height_status'], 'fail')
        self.assertEqual(result['height_outside_fraction'], 1)
        self.assertEqual(result['amplitude_status'], 'pass')
        with patch.object(evaluation, 'trajectory', return_value=points), \
                patch.object(evaluation, 'finger_angles', return_value=[None] * 30):
            result = evaluation.compare({}, {}, ['right'])['right']
            self.assertEqual(result['shape_status'], 'unconfigured')
            result = evaluation.compare({}, {}, ['right'], rules=rules)['right']
            self.assertEqual(result['shape_status'], 'insufficient_data')
        with patch.object(evaluation, 'trajectory', return_value=[None] * 30), \
                patch.object(evaluation, 'finger_angles', return_value=[None] * 30):
            result = evaluation.compare({}, {}, ['right'], rules=rules)['right']
            self.assertEqual(result['height_status'], 'insufficient_data')
            self.assertEqual(result['amplitude_status'], 'insufficient_data')
        for invalid in ({'right': {'height_range': [1, -1]}}, {'right': {'amplitude_error_max': True}},
                        {'right': {'shape_joint_error_max': float('nan')}}, {'right': {'unknown': 1}}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                evaluation.validate_rules(invalid)

    def test_amplitude_separates_distance_from_direction_and_offset(self):
        expected = [(i / 29, 0) for i in range(30)]
        for actual, error in [([(2 * x + 5, y) for x, y in expected], 1 / 29),
                              ([(-x, y) for x, y in expected], 0),
                              ([(x, y + 5) for x, y in expected], 0)]:
            with self.subTest(actual=actual[-1]), \
                    patch.object(evaluation, 'trajectory', side_effect=[expected, actual]), \
                    patch.object(evaluation, 'finger_angles', return_value=[None] * 30):
                result = evaluation.compare({}, {}, ['right'])['right']
                self.assertAlmostEqual(result['amplitude_error'], error)
                self.assertAlmostEqual(result['reference_amplitude'], 1 / 29)

    def test_speed_change(self):
        reference = [(0, 0), (1, 0), (2, 0), (2, 0)]
        attempt = [(0, 0), (0, 0), (1, 0), (2, 0)]
        self.assertEqual(evaluation.dtw_error(reference, attempt), 0)
        self.assertGreater(evaluation.dtw_error(reference, list(reversed(attempt))), 0)

    def test_offset_and_missing_points(self):
        self.assertEqual(evaluation.dtw_error([(0, 0), None], [(0, 0.3)]), 0.3)
        with self.assertRaises(ValueError):
            evaluation.dtw_error([None], [(0, 0)])

    def test_compare_option_and_coverage(self):
        points = [(step / 29, 0) for step in range(30)]
        with patch.object(evaluation, "trajectory", return_value=points), \
                patch.object(evaluation, "finger_angles", return_value=[None] * 30):
            baseline = evaluation.compare({}, {}, ["right"])["right"]
            enabled = evaluation.compare({}, {}, ["right"], dtw=True)["right"]
            self.assertEqual(enabled.pop("dtw_error"), 0)
            self.assertEqual(enabled, baseline)
        with patch.object(evaluation, "trajectory", return_value=[None] * 30), \
                patch.object(evaluation, "finger_angles", return_value=[None] * 30):
            result = evaluation.compare({}, {}, ["right"], dtw=True)["right"]
            self.assertEqual(result["status"], "insufficient_data")
            self.assertNotIn("dtw_error", result)


if __name__ == "__main__":
    unittest.main()
