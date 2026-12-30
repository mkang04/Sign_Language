import unittest
from unittest.mock import patch
import numpy as np

from tools.ksl import recognize_dtw as rd
from tools.ksl.sign_rules import (MIN_SEEN, WAVE_STILL_MIN, PhraseOrder, check_frames, no_thumb_offsets, sweep_hint,
                                  tune_segmenter, wave_moves)


class NoThumbTests(unittest.TestCase):
    def test_final_direction_and_mirror(self):
        for mirror in (1, -1):
            frames = []
            for x in [-30] * 6 + [30] * 3:
                frames.append({"pose": [None] * 11 + [[100 * mirror, 0], [0, 0]],
                               "left_hand": [[0, 0], None, None, None, [x * mirror, 0]],
                               "right_hand": [[0, 0], None, None, None, [x * mirror, 0]]})
            self.assertEqual(no_thumb_offsets(frames, rd.ew.pose_point), {"left": .3, "right": -.3})
            self.assertEqual(no_thumb_offsets(frames[:6], rd.ew.pose_point), {})


def clip(values):
    frames=[]
    for x,y in values:
        pose=[None]*33
        pose[13],pose[15]=[0.,0.],[100.,0.]
        hand=[None]*21
        hand[0]=[x*100,y*100]
        frames.append({'pose':pose,'right_hand':hand})
    return frames


class WaveTests(unittest.TestCase):
    def moves(self, xs, side='right', scale=1.):
        """xs: index fingertip per frame in % of the shoulder width (None: no hand)."""
        pose = [None] * 33
        pose[11], pose[12] = [100. * scale, 0.], [0., 0.]
        frames = [{'pose': pose, f'{side}_hand': None if x is None else [[0., 0.]] * 8 + [[x * scale, 5.]] + [[0., 0.]] * 12}
                  for x in xs]
        return wave_moves(frames, lambda f, i: f['pose'][i], side)

    def test_every_change_of_direction_is_one_move(self):
        once = [15, -10, -44, -10, 24]
        self.assertEqual(self.moves(once), 2)                          # there and back
        self.assertEqual(self.moves(once + [0, -37, -10, 11]), 4)      # twice
        self.assertEqual(self.moves(once + [0, -37, -10, 11], 'left', 3.), 4)
        self.assertEqual(self.moves([15, None, -44, None, None, 24]), 2)

    def test_still_jitter_and_one_way_do_not_count_as_a_wave(self):
        self.assertEqual(self.moves([0, 2, -2, 1, -1, 2] * 5), 0)
        self.assertEqual(self.moves([0, 10, 20, 40, 41, 39, 40]), 1)
        self.assertIsNone(self.moves([]))
        self.assertIsNone(self.moves([None, None]))

    def test_only_the_waiting_words_change_the_segmenter(self):
        from live_demo import Segmenter
        plain = Segmenter()
        for word in ('name', 'yes', 'you', 'what_name'):
            seg = tune_segmenter(Segmenter(), word)
            self.assertEqual((seg.still_tips, seg.still_min), (plain.still_tips, plain.still_min), word)
        for word in ('what', 'hello', 'no'):
            seg = tune_segmenter(Segmenter(), word)
            self.assertEqual((seg.still_tips, seg.still_min), (True, WAVE_STILL_MIN), word)


class HelloSweepTests(unittest.TestCase):
    def check(self, values):
        return check_frames(clip(values),lambda f,i:f['pose'][i])['passed']

    def test_wrist_not_fingertip_controls_sweep(self):
        frames = clip([(.5, .1), (1., .1)])
        for f in frames:
            f["right_hand"][8] = [50, 100]
        self.assertTrue(check_frames(frames, rd.ew.pose_point)["passed"])
        for f in frames:
            f["pose"][16] = [50, 100]
            f["right_hand"][8] = f["right_hand"][0]
        self.assertFalse(check_frames(frames, rd.ew.pose_point)["passed"])

    def test_sweep_and_speed_duplicates_pass(self):
        self.assertTrue(self.check([(.5,.1),(.7,.1),(1.,.1)]))
        self.assertTrue(self.check([(.5,.1)]*5+[(.7,.1)]*5+[(1.,.1)]*5))

    def test_missing_static_far_and_reverse_reject(self):
        for values in ([],[(.5,.1)]*10,[(.5,1.),(1.,1.)],[(1.,.1),(.5,.1)]):
            self.assertFalse(self.check(values))

    def test_translation_and_scale_invariant(self):
        frames=clip([(.5,.1),(1.,.1)])
        for f in frames:
            for key in ('pose','right_hand'):
                f[key]=[None if p is None else [p[0]*2+500,p[1]*2+200] for p in f[key]]
        self.assertTrue(check_frames(frames,lambda f,i:f['pose'][i])['passed'])

    def test_hint_says_short_or_far_and_stays_silent_when_unsure(self):
        def hint(values, side='right'):
            frames = clip(values)
            if side == 'left':                                         # the left hand sweeps the right arm
                for f in frames:
                    f['pose'][14], f['pose'][16] = f['pose'][13], f['pose'][15]
                    f['pose'][13] = f['pose'][15] = None
                    f['left_hand'], f['right_hand'] = f['right_hand'], None
            return sweep_hint(frames, lambda f, i: f['pose'][i])
        still, far, swept = [(.5, .1)] * MIN_SEEN, [(.5, 2.)] * MIN_SEEN, [(.3, .1), (.9, .1)] * MIN_SEEN
        self.assertEqual(hint(still), ('sweep_short', 'right', 0.))
        self.assertEqual(hint(far), ('sweep_far', 'right', 0.))
        self.assertEqual(hint(still, 'left'), ('sweep_short', 'left', 0.))
        self.assertIsNone(hint(swept))
        self.assertIsNone(hint(swept, 'left'))                         # either hand may sweep
        self.assertIsNone(hint(still[1:]))                             # too few frames with the hand and arm in view
        self.assertIsNone(hint([]))

    def test_recognizer_only_blocks_hello_and_exposes_reason(self):
        from tools.ksl import recognize_dtw as rd
        from tools.ksl.tests.test_recognize_dtw import record, line
        for word in ('hello','yes'):
            templates=[{'word':word,'name':str(i),
                        'seq':rd.sequence(record(line((i*.01,0),(i*.01,-.5),20)))} for i in range(2)]
            templates.append({'word':'you','name':'other',
                              'seq':rd.sequence(record(line((1.,0),(1.,-.5),20),curl=1.))})
            model=rd.DTWRecognizer(templates=templates,words=(word,'you'),weights_file=None)
            result=model.predict_sequence(templates[0]['seq'])
            if word=='hello':
                self.assertFalse(result['recognized'])
                self.assertEqual(result['reason'],'hello_sweep_missing')
            else:
                self.assertTrue(result['recognized'])


def phase(x):
    empty={key:None for key in rd.FEATURES}
    return {'left':dict(empty),'right':{**empty,'pos':np.tile([x,0.],(rd.L,1))}}


class OrderTests(unittest.TestCase):
    def setUp(self):
        self.rule=PhraseOrder.__new__(PhraseOrder)
        self.rule.rd=rd
        self.rule._spreads={}
        self.rule.templates=[{'name':str(i),'part_ranges':[(0,8),(12,25)],
                              'parts':[phase(-.5+i*.01),phase(.5+i*.01)]} for i in range(3)]
        self.weights={key:float(key=='pos') for key in rd.FEATURES}

    def sequence(self, first, second, boundary=10):
        seq=phase(first)
        seq['right']['pos'][boundary:,0]=second
        return seq

    def test_forward_variable_boundary_passes_reverse_and_single_phase_fail(self):
        for split in (6,10,22):
            self.assertTrue(self.rule.check(self.sequence(-.5,.5,split),self.weights)['passed'])
        result=self.rule.check(self.sequence(.5,-.5),self.weights)
        self.assertFalse(result['passed'])
        self.assertEqual(result['reason'],'phrase_order_reverse')
        for value in (-.5,.5):
            self.assertFalse(self.rule.check(phase(value),self.weights)['passed'])

    def test_hand_raise_before_name_is_skipped_but_order_still_matters(self):
        # 앱 구간 앞쪽의 손 올리기 (이름·무엇 어디에도 안 맞는 위치)
        raised=self.sequence(-.5,.5,16)
        raised['right']['pos'][:6,0]=2.
        self.assertTrue(self.rule.check(raised,self.weights)['passed'])
        with patch('tools.ksl.sign_rules.MAX_LEAD',0):
            self.assertFalse(self.rule.check(raised,self.weights)['passed'])
        reverse=self.sequence(.5,-.5,16)
        reverse['right']['pos'][:6,0]=2.
        result=self.rule.check(reverse,self.weights)
        self.assertFalse(result['passed'])
        self.assertEqual(result['reason'],'phrase_order_reverse')

    def test_excluded_references_are_not_used_for_scales_or_matching(self):
        result=self.rule.check(self.sequence(-.5,.5),self.weights,exclude=lambda t:t['name']=='0')
        self.assertNotIn('0',result['reference_ranges'])
        self.assertEqual(self.rule.check(phase(0),self.weights,exclude=lambda t:t['name']!='0')['reason'],
                         'phrase_order_unavailable')


if __name__ == '__main__':
    unittest.main()
