import unittest
import numpy as np

from tools.experiments.measure_reference_motion import stats,rigid_residual,array


class MotionMeasurements(unittest.TestCase):
    def test_stats_and_missing_points(self):
        self.assertEqual(stats([1,2,np.nan,3]),{'count':3,'min':1.,'median':2.,'max':3.})
        self.assertIsNone(stats([np.nan]))
        self.assertTrue(np.isnan(array([None])[0]).all())

    def test_rigid_motion_is_removed_but_independent_point_jump_is_measured(self):
        before=np.zeros((21,2))
        before[0]=[0,0]
        before[5]=[1,1]
        before[9]=[2,1]
        before[13]=[3,1]
        before[17]=[4,0]
        before[1]=[1,-1]
        rotation=np.array([[0,-1],[1,0]])
        after=before@rotation+[7,10]
        self.assertAlmostEqual(rigid_residual(before,after,1),0)
        after[1]+=[3,4]
        self.assertAlmostEqual(rigid_residual(before,after,1),5)


if __name__=='__main__': unittest.main()
