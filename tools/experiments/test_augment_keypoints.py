import json
import math
import unittest

import numpy as np

from tools.experiments.augment_keypoints import augment
from tools.ksl import recognize_dtw as rd
from tools.experiments.run_augmentation_experiments import cases, mask_metrics, summarize, review_numbers


def record():
    frames = []
    for i in range(12):
        pose = [None] * 33
        pose[11], pose[12] = [0, 0], [100, 0]
        pose[14], pose[16] = [110, 40], [90+i, 70]
        points = [[90+i+j, 70-j] for j in range(21)]
        frames.append({'frame': i, 'source_frame': i+40, 'pose': pose,
                       'right_hand': points, 'left_hand': None,
                       'face_anchors': {'chin': [50, -10]}})
    return {'frames': frames, 'fps': 30}


class AugmentationTests(unittest.TestCase):
    def test_no_mask_diagnostic_requires_both_hands(self):
        original = record()
        result = mask_metrics(original, 'no')
        self.assertEqual(set(result['내부프레임']), {'left', 'right'})
        self.assertEqual(result['내부프레임']['left'], 0)
        self.assertFalse(result['통과'])

    def test_no_mutation_reproducible_noise_and_dropout(self):
        original = record()
        snapshot = json.dumps(original)
        a = augment(original, '검출', .01, 42)
        self.assertEqual(a, augment(original, '검출', .01, 42))
        self.assertNotEqual(a, augment(original, '검출', .01, 43))
        self.assertEqual(snapshot, json.dumps(original))
        identity = augment(original, '검출', 0, 0, dropout=0)
        self.assertEqual(identity['frames'][0]['pose'][16], original['frames'][0]['pose'][16])
        self.assertEqual(identity['frames'][0]['right_hand'], original['frames'][0]['right_hand'])
        missing = augment(original, '검출', 0, 0, dropout=1)
        self.assertTrue(all(f['right_hand'] is None and f['pose'][16] is None for f in missing['frames']))

    def test_rigid_transform_preserves_normalized_positions(self):
        original = record()
        scaled = augment(original, '전체', 1.3, 0, translation=(-.4, .3))
        np.testing.assert_allclose(rd.sequence(original)['right']['pos'],
                                   rd.sequence(scaled)['right']['pos'], atol=1e-6)

    def test_arm_and_finger_bone_lengths_and_pivots(self):
        original = record()
        for kind in ('높이', '손모양'):
            altered = augment(original, kind, 15, 0)
            for f, g in zip(original['frames'], altered['frames']):
                for i, j in rd.ew.HAND_EDGES:
                    self.assertAlmostEqual(math.dist(f['right_hand'][i], f['right_hand'][j]),
                                           math.dist(g['right_hand'][i], g['right_hand'][j]))
                self.assertEqual(f['pose'][12], g['pose'][12])
                if kind == '높이':
                    for i,j in ((12,14),(14,16)):
                        self.assertAlmostEqual(math.dist(f['pose'][i],f['pose'][j]),
                                               math.dist(g['pose'][i],g['pose'][j]))

    def test_temporal_order_and_cutting(self):
        original = record()
        self.assertEqual(len(augment(original, '속도', .5, 0)['frames']), 24)
        self.assertEqual(len(augment(original, '속도', 1.5, 0)['frames']), 8)
        reversed_clip = augment(original, '구간', 0, 0, action='역순')
        self.assertEqual(reversed_clip['frames'][0]['source_frame'], 51)
        cut = augment(original, '구간', .5, 0, action='앞제거')
        self.assertEqual([f['frame'] for f in cut['frames']], list(range(6)))
        self.assertEqual(cut['frames'][0]['source_frame'], 46)

    def test_suite_is_deterministic_and_phrase_only_tests_are_scoped(self):
        self.assertEqual(cases('what_name',42),cases('what_name',42))
        for word in ('hello','no','yes','you','what','name'):
            self.assertFalse(any(c['options'].get('action') in ('이름만','무엇만') for c in cases(word,42)))

    def test_extreme_fingers_are_excluded_without_changing_case_numbers(self):
        suite=cases('what_name',42)
        self.assertEqual(len(suite),37)
        for spec in suite:
            if spec['kind']=='손모양' and abs(spec['value'])>20:
                self.assertTrue(spec['excluded'])
        with self.assertRaises(ValueError):
            augment(record(),'손모양',60,0)

    def test_quality_excluded_source_is_not_counted_as_a_failed_original(self):
        report={'설정':{'words':['yes']},'원본':[
            {'단어':'yes','최종통과':True},
            {'단어':'yes','excluded':True,'최종통과':None}],
            '사례':[{'단어':'yes','kind':'속도','value':.5,'excluded':True,
                     'exclusion_kind':'reference_quality'}],'오류':[]}
        text=summarize(report)
        self.assertIn('|맞다|1/1|',text)
        self.assertIn('실제 평가 0건',text)
        groups,_=review_numbers(report)
        self.assertFalse(any(groups.values()))


if __name__ == '__main__':
    unittest.main()
