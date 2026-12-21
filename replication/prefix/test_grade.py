import unittest
import numpy as np
from grade import errors, probability, pairscore, grid, stats

class GradeTest(unittest.TestCase):
    def test_bias_floor(self):
        y=np.array([[[64.,68,72,76],[72,76,80,84]]])
        p=np.array([[[68.,72,76,80],[74,74,74,74]]])
        r=errors(y,p)
        np.testing.assert_array_equal(r['mse'],[[16,36]])
        np.testing.assert_array_equal(r['shared'],[[16,16]])
        np.testing.assert_array_equal(r['contrast'],[[0,20]])
        np.testing.assert_array_equal(r['floor'],[32])
        np.testing.assert_array_equal(r['common_floor'],[52])

    def test_order_and_grid(self):
        y=np.array([[[64.,68,72,76],[64,68,72,76]]])
        p=np.array([[[64.,68,72,76],[74,74,74,74]]])
        r=errors(y,p)
        np.testing.assert_array_equal(r['order'],[[1,0]])
        np.testing.assert_array_equal(r['pair'],[[1,0]])
        np.testing.assert_array_equal(grid(np.array([39,41,43,178])),[40,40,44,172])
        self.assertAlmostEqual(pairscore(y,probability(y)).item(),0)

    def test_pair_probability(self):
        y=np.array([[[64.,68,72,76],[76,72,68,64]]])
        np.testing.assert_allclose(pairscore(y,probability(y)),[.5])
        self.assertEqual(stats(np.ones(12)),[1.,1.,1.])
