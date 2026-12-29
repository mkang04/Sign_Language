import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tools.ksl import cnn_baseline as cnn
from tools.ksl.tests.test_recognize_dtw import record, line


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
        for arch in ("cnn", "cnn_gru"):
            with self.subTest(arch=arch), tempfile.TemporaryDirectory() as directory:
                self.check_training(directory, templates, clip, arch)

    def check_training(self, directory, templates, clip, arch):
        with patch.object(cnn.rd, 'load_templates', return_value=templates), \
                patch.object(cnn.rd, '_part_templates', return_value=[]):
            report = cnn.train(directory, epochs=1, gru=arch == "cnn_gru")
        self.assertEqual(report['evaluated_count'], 4)
        for row in report['predictions']:
            self.assertEqual(set(row['probs']), set(cnn.WORDS))
            self.assertAlmostEqual(sum(row['probs'].values()), 1, places=6)
        skipped = next(f for f in report['folds'] if f['status'] == 'not_evaluable')
        self.assertEqual(skipped['missing_training_labels'], ['no'])
        recognizer = cnn.Recognizer(Path(directory) / 'model.pt')
        expected = {"cnn": "CNNNet", "cnn_gru": "CNNGRUNet"}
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

    def test_augmentation_stays_in_the_source_signers_training_fold(self):
        torch.set_num_threads(1)
        seq = cnn.rd.sequence(record(line((0, 0), (.5, .2), 20)))
        clips = [dict(word=w, name=f'OWN_{w}_REAL{n}_F', range=[0, 19], seq=seq)
                 for n in (19, 20) for w in cnn.WORDS]
        clips[0]['name'] = 'NIA_SL_SEN0354_REAL01_F'
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(cnn.rd, 'load_templates', return_value=clips), \
                patch.object(cnn.rd, '_part_templates', return_value=[]), \
                patch.object(cnn, 'nia_augmentations', return_value=[(0, cnn.features(seq))] * 2):
            report = cnn.train(directory, epochs=1, augment_nia=True)
        self.assertEqual(report['evaluated_count'], len(clips))
        self.assertEqual(report['augmented_count'], 2)
        self.assertEqual({f['group']: f['train_count'] for f in report['folds']},
                         {'REAL01': 9, 'REAL19': 8, 'REAL20': 7})

    def test_no_augmentation_changes_one_hand_only(self):
        clip = record(line((0, 0), (.5, .2), 20))
        for frame in clip["frames"]:
            frame["left_hand"] = frame["right_hand"]
            frame["pose"][15] = frame["pose"][16]
        clip["frames"][10]["pose"][15] = [320, 250]
        template = dict(word="no", name="OWN_no_REAL19_F", range=[0, 19])
        original = cnn.features(cnn.rd.sequence(clip))
        with tempfile.TemporaryDirectory() as root, patch.object(cnn.rd, "OWN_REF_ROOT", Path(root)):
            path = Path(root) / "kr_no" / (template["name"] + ".json")
            path.parent.mkdir()
            path.write_text(cnn.json.dumps(clip), encoding="utf8")
            for mode in ("gap", "timing"):
                [(index, changed)] = cnn.own_no_augmentations([template], mode)
                self.assertEqual(index, 0)
                self.assertFalse(np.array_equal(original[:, :18], changed[:, :18]))
                np.testing.assert_array_equal(original[:, 18:36], changed[:, 18:36])

    def test_trainings_get_the_next_number(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(cnn.new_model_dir('first', directory).name, 'ksl_02_first')          # 1 = DTW
            for name in ('ksl_02_first', 'ksl_09_x', 'ksl_other', 'en_v3'):
                (Path(directory) / name).mkdir()
            self.assertEqual(cnn.new_model_dir('next', directory).name, 'ksl_10_next')
            self.assertEqual([n for n, _ in cnn.numbered_models(directory)], [2, 9])
            with self.assertRaises(ValueError):
                cnn.new_model_dir('../x', directory)

    def test_pieces_are_movements_outside_the_sign_with_a_hand(self):
        track = [None] * 5 + [(0, .9 - .1 * i) for i in range(10)] + [(0, -.1)] * 15 + [(0, .1 * i) for i in range(10)]
        clip = record([p or (0, .95) for p in track])
        for frame in clip['frames'][:5]:
            frame['right_hand'] = None
        clip['frames'][20]['pose'][3] = None                              # a point seen too poorly
        found = dict(cnn.pieces(clip, (5, 29)))
        self.assertEqual(set(found), {'after', 'raise_hold', 'raise_lower'})          # nothing before: no hand there
        self.assertEqual(len(found['after']['frames']), 10)
        for piece in found.values():
            self.assertEqual([f['frame'] for f in piece['frames']], list(range(len(piece['frames']))))
            self.assertTrue(piece['frames'][0]['right_hand'] and piece['frames'][-1]['right_hand'])

    def test_velocity_is_zero_where_a_hand_appears_or_stays_still(self):
        net = cnn.VelNet(46, 6, 32).eval()
        seen = {}
        net.net.register_forward_pre_hook(lambda _, args: seen.update(x=args[0]))
        x = torch.zeros(1, 32, 46)
        x[0, 10:, 0], x[0, 20:, 0], x[0, 10:, 36] = 1., 1.5, 1.              # left x: appears at 10, moves at 20
        net(x)
        self.assertEqual(torch.nonzero(seen['x'][0, :, 46:]).tolist(), [[20, 0]])
        self.assertAlmostEqual(float(seen['x'][0, 20, 46]), .5 * cnn.VEL_SCALE)

    def test_every_kind_of_network_can_be_loaded_again(self):
        for arch, network in cnn.ARCHS.items():
            with self.subTest(arch=arch), tempfile.TemporaryDirectory() as directory:
                net = network(46, 5, ch=cnn.CHANNELS)
                self.assertEqual(net(torch.zeros(2, 32, 46)).shape, (2, 5))
                path = Path(directory) / 'model.pt'
                torch.save({'state_dict': net.state_dict(), 'labels': list(cnn.WORDS), 'arch': arch,
                            'feature_version': 'dtw_features_v1', 'length': 32, 'f_in': 46, 'channels': cnn.CHANNELS}, path)
                loaded = cnn.Recognizer(path).net
                x = torch.rand(2, 32, 46)
                torch.testing.assert_close(loaded(x), net.eval()(x))

    def test_none_class_is_scored_apart_from_the_words(self):
        torch.set_num_threads(1)
        seq = cnn.rd.sequence(record(line((0, 0), (.5, .2), 20)))
        clips = [dict(word=w, name=f'OWN_{w}_REAL{n}_F', range=[0, 19], seq=seq) for w in cnn.WORDS for n in (19, 20)]
        nones = [dict(word=cnn.NONE, name=f'OWN_no_REAL{n}_F', phase='after', range=[0, 19], seq=seq) for n in (19, 20)]
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(cnn.rd, 'load_templates', return_value=clips), \
                    patch.object(cnn.rd, '_part_templates', return_value=[]), \
                    patch.object(cnn, 'none_clips', return_value=nones):
                report = cnn.train(directory, epochs=1, none=True, gru=True)
            self.assertEqual((report['evaluated_count'], report['total_count'], report['none']['count']), (10, 10, 2))
            self.assertLessEqual(report['accuracy_with_threshold'], report['accuracy_evaluated_only'])
            self.assertEqual(cnn.Recognizer(Path(directory) / 'model.pt').labels, [*cnn.WORDS, cnn.NONE])


class AddedClassTests(unittest.TestCase):
    """Photos / videos recorded in live_demo.py as "not a sign", and the record of what each model changed."""

    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.clip = record(line((0, 0), (.5, .2), 20))
        self.records = {}
        for patcher in (patch.object(cnn, 'EXAMPLES', self.root / 'example'), patch.object(cnn, 'MODELS', self.root / 'models'),
                        patch.object(cnn.model_record, 'MODELS', self.root / 'models'),
                        patch.object(cnn, 'example_record', lambda p: self.records.get(p.stem, self.clip))):
            patcher.start()
            self.addCleanup(patcher.stop)
        (self.root / 'models').mkdir()

    def take(self, name):
        word, rest = name.split('_', 1)
        path = self.root / 'example' / word / rest.split('_REAL')[0].split('_2026')[0] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def train(self, name, words=cnn.WORDS, **options):
        seq = cnn.rd.sequence(self.clip)
        clips = [dict(word=w, name=f'OWN_{w}_REAL{n}_F', range=[0, 19], seq=seq) for w in words for n in (19, 20)]
        nones = [dict(word=cnn.NONE, name=f'OWN_no_REAL{n}_F', phase='after', range=[0, 19], seq=seq) for n in (19, 20)]
        with patch.object(cnn.rd, 'load_templates', return_value=clips), \
                patch.object(cnn.rd, '_part_templates', return_value=options.pop('more', [])), \
                patch.object(cnn, 'none_clips', return_value=nones):
            return cnn.train(None, epochs=1, none=True, vel=True, name=name, **options)

    def test_a_photo_is_a_hand_held_still_and_a_video_is_cut(self):
        self.records['what_paper_REAL19_20261229_100000'] = {**self.clip, 'frames': self.clip['frames'][:1]}
        for name in ('what_paper_REAL19_20261229_100000.jpg', 'no_paper_REAL20_20261229_100001.mp4', 'no_paper_REAL20_20261229_100001.capture.json'):
            self.take(name)
        with patch.object(cnn.rd, 'segment', return_value=(3, 15)):
            clips, skipped = cnn.example_clips(['paper'])
        self.assertEqual([(t['phase'], t['range'], t['class'], t['word']) for t in clips],
                         [('video', [3, 15], 'paper', 'none'), ('photo', [0, 29], 'paper', 'none')])
        photo = cnn.features(clips[1]['seq'])
        self.assertTrue(photo[:, 36:].any())
        np.testing.assert_allclose(photo, np.repeat(photo[:1], len(photo), 0), atol=1e-6)
        self.assertEqual(skipped, [])

    def test_takes_that_cannot_be_used_are_reported(self):
        with self.assertRaisesRegex(ValueError, 'paper'):
            cnn.example_clips(['paper'])                                  # nothing recorded
        self.take('what_paper_20261229_100000.jpg')
        with self.assertRaisesRegex(ValueError, '수어자 번호가 없는 파일이 1개'):
            cnn.example_clips(['paper'])
        for path in (self.root / 'example/what/paper').iterdir():
            path.unlink()
        empty = {**self.clip, 'frames': [{'frame': 0, 'pose': self.clip['frames'][0]['pose'], 'left_hand': None, 'right_hand': None}]}
        self.records['what_paper_REAL19_20261229_100001'] = empty
        self.take('what_paper_REAL19_20261229_100001.jpg')
        with self.assertRaisesRegex(ValueError, '손이 보이는'):
            cnn.example_clips(['paper'])
        self.take('what_paper_REAL19_20261229_100002.jpg')
        clips, skipped = cnn.example_clips(['paper'])
        self.assertEqual((len(clips), skipped), (1, ['what_paper_REAL19_20261229_100001.jpg']))

    def test_every_model_records_what_changed(self):
        first = self.train('plain')
        self.take('what_paper_REAL21_20261229_100000.jpg')
        more = [dict(word='what', name='OWN_what_new_REAL22_F', range=[0, 19], seq=cnn.rd.sequence(self.clip))]
        report = self.train('paper', extra=['paper'], note='open | palm', more=more)
        self.assertEqual(first['extra'], {})
        self.assertEqual(report['extra'], {'paper': {'photos': 1, 'videos': 0, 'signers': ['REAL21']}})
        self.assertEqual(report['none']['count'], 2)                      # the added class is counted apart
        models = self.root / 'models'
        old, new = ((models / f / 'CHANGES.md').read_text(encoding='utf-8') for f in ('ksl_02_plain', 'ksl_03_paper'))
        self.assertIn('첫 학습 모델', old)
        for text in ('- 메모: open | palm', '비교한 모델: 2번 plain', '- what 1개 추가', '- 수어 아님: paper 1개 추가',
                     '- what_paper_REAL21_20261229_100000', '- OWN_what_new_REAL22_F', '한 사람만 찍은 클래스'):
            self.assertIn(text, new)
        self.assertNotIn('no: ', new)
        table = (models / 'KSL_MODELS.md').read_text(encoding='utf-8')
        self.assertIn('what +1; paper +1', table)
        self.assertIn('open / palm', table)
        (models / 'ksl_03_paper' / 'CHANGES.md').write_text('my notes', encoding='utf-8')
        self.train('again')                                               # without the class
        self.assertEqual((models / 'ksl_03_paper' / 'CHANGES.md').read_text(encoding='utf-8'), 'my notes')
        self.assertIn('paper 1개 제외', (models / 'ksl_04_again' / 'CHANGES.md').read_text(encoding='utf-8'))

    def test_a_failed_training_leaves_no_numbered_folder(self):
        for options in (dict(extra=['paper']), dict(name='../x')):
            with self.assertRaises(ValueError):
                self.train(**{'name': 'x', **options})
        with self.assertRaises(ValueError):
            cnn.train(None, name='x', extra=['paper'])                    # needs the none class
        self.assertEqual(list((self.root / 'models').iterdir()), [])

    def test_folds_in_other_processes_give_the_same_answers(self):
        self.assertEqual(self.train('one')['predictions'], self.train('two', workers=2)['predictions'])


if __name__ == '__main__':
    unittest.main()
