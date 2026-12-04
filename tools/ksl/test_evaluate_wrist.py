import unittest
from unittest.mock import patch

from tools.ksl import evaluate_wrist as evaluation


class DtwTests(unittest.TestCase):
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
