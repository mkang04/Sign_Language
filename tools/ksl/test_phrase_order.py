import unittest
import numpy as np

from tools.ksl import recognize_dtw as rd
from tools.ksl.phrase_order import PhraseOrder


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

    def test_excluded_references_are_not_used_for_scales_or_matching(self):
        result=self.rule.check(self.sequence(-.5,.5),self.weights,exclude=lambda t:t['name']=='0')
        self.assertNotIn('0',result['reference_ranges'])
        self.assertEqual(self.rule.check(phase(0),self.weights,exclude=lambda t:t['name']!='0')['reason'],
                         'phrase_order_unavailable')


if __name__ == '__main__':
    unittest.main()
