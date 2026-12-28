import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tools.ksl import cnn_baseline as cnn
from tools.ksl.test_recognize_dtw import record, line


class BaselineTests(unittest.TestCase):
    def test_missing_features_have_masks_and_finite_zeros(self):
        seq = {h: {k: None for k in cnn.DIMS} for h in ('left', 'right')}
        seq['right']['shape'] = np.full((cnn.rd.L, 10), np.pi)
        seq['right']['shape'][0, 0] = np.nan
        x = cnn.features(seq)
        self.assertEqual(x.shape, (32, 46))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(x[0], 0)
        np.testing.assert_array_equal(x[1:, 22:32], 1)
        np.testing.assert_array_equal(x[1:, 43], 1)
        seq['left']['pos'] = np.zeros((5, 2))
        with self.assertRaises(ValueError):
            cnn.features(seq)

    def test_signers_do_not_split_own_takes(self):
        self.assertEqual(cnn.signer('NIA_SL_WORD1174_REAL05_F'), 'REAL05')
        self.assertEqual(cnn.signer('OWN_no_152248_F'), cnn.signer('OWN_hello_133536_F'))
        with self.assertRaises(ValueError):
            cnn.signer('unknown')

    def test_training_reports_missing_class_fold_and_model_roundtrip(self):
        torch.set_num_threads(1)
        clip = record(line((0, 0), (.5, .2), 20))
        seq = cnn.rd.sequence(clip)
        templates = [dict(word=w, name=f'NIA_SL_{w}_REAL01_F', range=[0, 19], seq=seq)
                     for w in cnn.WORDS]
        templates += [dict(word=w, name=f'OWN_{w}_REAL19_F', range=[0, 19], seq=seq)
                      for w in cnn.WORDS if w != 'no']
        for arch in ("cnn", "gru", "cnn_gru"):
            with self.subTest(arch=arch), tempfile.TemporaryDirectory() as directory:
                self.check_training(directory, templates, clip, arch)

    def check_training(self, directory, templates, clip, arch):
        with patch.object(cnn.rd, 'load_templates', return_value=templates), \
                patch.object(cnn.rd, '_part_templates', return_value=[]):
            report = cnn.train(directory, epochs=1, arch=arch)
        self.assertEqual(report['evaluated_count'], 4)
        skipped = next(f for f in report['folds'] if f['status'] == 'not_evaluable')
        self.assertEqual(skipped['missing_training_labels'], ['no'])
        recognizer = cnn.Recognizer(Path(directory) / 'model.pt')
        expected = {"cnn": "CNNNet", "gru": "GRUNet", "cnn_gru": "CNNGRUNet"}
        self.assertEqual(type(recognizer.net).__name__, expected[arch])
        result = recognizer.predict_keypoints(clip, trimmed=True)
        self.assertIn(result['label'], cnn.WORDS)
        self.assertAlmostEqual(sum(result['probs'].values()), 1, places=6)
        with patch.object(cnn.rd, 'segment', return_value=(0, 19)) as segment:
            recognizer.predict_keypoints(clip)
            segment.assert_called_once_with(clip)
        self.assertIsNone(recognizer.predict_keypoints({'frames': []})['label'])
        clip = record(line((0, 0), (.5, .2), 20))
        for frame in clip['frames']:
            frame['left_hand'] = frame['right_hand'] = None
            frame['pose'][15] = frame['pose'][16] = None
        self.assertEqual(recognizer.predict_keypoints(clip, trimmed=True)['reason'],
                         'no_valid_hand_features')
        with self.assertRaises(ValueError):
            cnn.train(directory, epochs=1)


if __name__ == '__main__':
    unittest.main()
