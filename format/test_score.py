"""Small exact checks for the follow-up audit."""
import unittest
import numpy as np
from score import inclusion, expected, simulate

class Tests(unittest.TestCase):
    def test_fractional(self):
        np.testing.assert_array_equal(inclusion(np.array([2,1,1,0,0,0])),[1,.25,.25,0,0,0])
    def test_tied(self):
        np.testing.assert_array_equal(inclusion(np.array([1]*9)),[.25]*9)
    def test_repeated(self):
        findings=np.array([[True,True,False,False]]*16)
        np.testing.assert_allclose(expected(findings,[1,0,0,0]),(16,1))
        np.testing.assert_allclose(expected(findings,[.25]*4),(8,2*(1-.75**16)))
    def test_feedback(self):
        # Four always failing requests, one check per job. Demotion finds them all.
        findings=np.ones((16,4),bool)
        estimates=simulate(findings,np.array([2,1,1,1]),8021,1000)
        self.assertEqual(estimates['contrast']['distinct'],4)
        self.assertEqual(estimates['random']['distinct'],4)
        self.assertEqual(estimates['contrast']['events'],16)
    def test_nothing(self):
        estimates=simulate(np.zeros((16,9),bool),np.arange(9),107,1000)
        self.assertEqual(estimates['contrast']['events'],0)
        self.assertEqual(estimates['random']['distinct'],0)

if __name__=='__main__':unittest.main()
