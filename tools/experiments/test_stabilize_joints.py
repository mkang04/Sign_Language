from copy import deepcopy
import unittest

import numpy as np

from tools.experiments.stabilize_joints import stabilize


def clip():
    hand = [[i*5.,i%4*7.,.3,1.] for i in range(21)]
    frames=[]
    for t in range(7):
        pose=[None]*33
        pose[16]=[5.,6.,.1,.9]
        frames.append({'frame':t,'right_hand':deepcopy(hand),'left_hand':deepcopy(hand),'pose':pose})
    return {'fps':30,'frames':frames}


class JointTests(unittest.TestCase):
    def test_isolated_joints_on_both_hands_are_weakly_corrected_without_mutation(self):
        for joint in range(21):
            source=clip()
            for h in ('left','right'):
                source['frames'][3][h+'_hand'][joint][0]+=40
            snapshot=deepcopy(source)
            out,stats=stabilize(source)
            self.assertEqual(source,snapshot)
            for h in ('left','right'):
                p=out['frames'][3][h+'_hand'][joint]
                self.assertLess(p[0],source['frames'][3][h+'_hand'][joint][0])
                self.assertGreater(p[0],snapshot['frames'][2][h+'_hand'][joint][0])
                self.assertEqual(p[2:],[.3,1.])
            self.assertTrue(stats['changed_points'])
            self.assertEqual(stats['changed_points'],2)

    def test_stationary_and_fast_coherent_motion_stay_unchanged(self):
        for fast in (False,True):
            source=clip()
            if fast:
                for t,f in enumerate(source['frames']):
                    for h in ('left','right'):
                        for p in f[h+'_hand']: p[0]+=t*t*30
            out,stats=stabilize(source)
            self.assertEqual(out,source)
            self.assertEqual(stats['changed_points'],0)

    def test_missing_gaps_and_endpoints_are_not_filled(self):
        source=clip()
        source['frames'][3]['right_hand'][2]=None
        source['frames'][4]['left_hand']=None
        source['frames'][0]['right_hand'][1][0]+=40
        source['frames'][-1]['right_hand'][1][0]+=40
        out,_=stabilize(source)
        self.assertIsNone(out['frames'][3]['right_hand'][2])
        self.assertIsNone(out['frames'][4]['left_hand'])
        self.assertEqual(out['frames'][0],source['frames'][0])
        self.assertEqual(out['frames'][-1],source['frames'][-1])

    def test_monotone_finger_motion_and_sustained_changes_are_not_erased(self):
        for sustained in (False,True):
            source=clip()
            for t,f in enumerate(source['frames']):
                f['right_hand'][1][0]+=(40 if 2<=t<=4 else 0) if sustained else t*t*3
            out,stats=stabilize(source)
            self.assertEqual(out,source)
            self.assertEqual(stats['changed_points'],0)

    def test_independently_detected_pose_wrist_is_unchanged_and_strength_is_capped(self):
        source=clip()
        source['frames'][3]['right_hand'][0][0]+=1000
        out,stats=stabilize(source)
        hand_delta=np.array(out['frames'][3]['right_hand'][0][:2])-source['frames'][3]['right_hand'][0][:2]
        self.assertGreater(np.linalg.norm(hand_delta),0)
        self.assertEqual(out['frames'][3]['pose'],source['frames'][3]['pose'])
        for c in stats['changes']:
            self.assertLessEqual(c['correction_pixels'],.06*c['hand_size']+1e-9)


if __name__=='__main__': unittest.main()
