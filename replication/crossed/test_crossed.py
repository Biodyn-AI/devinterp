import unittest
import numpy as np
from run import dates, components, agreement, forecast

class CrossedTests(unittest.TestCase):
    def test_grid_reset_and_miss(self):
        accuracy = np.zeros((35,4))
        accuracy[:3,0]=.85
        accuracy[[0,1,3,4,5],1]=1
        accuracy[-3:,2]=1
        np.testing.assert_array_equal(dates(accuracy),[40,52,168,172])
    def test_components(self):
        # The first factor adds +1/-1 and the second +2/-2.
        a = np.array([1.,-1.])[:,None]
        b = np.array([2.,-2.])[None,:]
        y = (a+b)[None,:,:,None]
        np.testing.assert_allclose(components(y),[[2,8,10]])
        np.testing.assert_allclose(components((a*b)[None,:,:,None]),[[8,8,0]])
    def test_ties(self):
        y = np.array([[[[1,2],[2,3]],[[2,2],[3,3]]]])
        np.testing.assert_array_equal(agreement(y),[[0,1,0]])
    def test_published_coefficients(self):
        np.testing.assert_allclose(forecast(np.full((2,4),2.62904)),103.0547)
        self.assertEqual(forecast(np.zeros((1,4)))[0,0],40)
if __name__=='__main__': unittest.main()
