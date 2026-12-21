"""Independent checks for the post-lock diagnostic."""
import unittest
from itertools import permutations
import numpy as np
from limits import contrast_energy, bound, references, gain, first_three

class BoundTest(unittest.TestCase):
    def test_uniform_orbit(self):
        y=np.array(list(permutations([2.,0.,5.,1.])))
        d=contrast_energy(y).mean()
        self.assertAlmostEqual(bound(y,1),0)
        self.assertAlmostEqual(bound(y,2),3)  # Highest coordinate 5 vs remaining mean 1.
        self.assertAlmostEqual(bound(y,5),d)
        self.assertAlmostEqual(gain(y,y).mean(),d)

    def test_opposite_futures(self):
        y=np.array([[[1.,2.,3.,4.],[4.,3.,2.,1.]]])
        self.assertEqual(references(y)[0],-1.25)
        self.assertEqual(references(y)[1],0.)
        # A finite pair estimate can turn negative even though the population cap cannot.

    def test_independent_reconstruction(self):
        x=np.zeros((35,4))
        x[:2,:]=1
        x[7:10,1]=1
        x[32:,2]=1
        x[:,3]=.85
        np.testing.assert_array_equal(first_three(x),[172,68,168,40])

    def test_interpolation(self):
        from limits import fine
        x=np.zeros((35,4))
        x[2:5,:]=1
        x[1,:]=.7
        np.testing.assert_allclose(fine(x),46)
        x[1:,:]=0
        np.testing.assert_allclose(fine(x),172)

    def test_order_collision_bounds(self):
        from limits import ceiling,collision_interval
        for n in (3,24,75):
            self.assertAlmostEqual(ceiling(1/n,n),1/n,places=7)
            self.assertAlmostEqual(ceiling(1,n),1)
            p=np.arange(1,n+1,dtype=float)
            p=p/p.sum()
            self.assertGreaterEqual(ceiling(np.sum(p*p),n),p.max())
        a,b=collision_interval(15,128)
        self.assertTrue(a<15/128<b)

    def test_rank_discordance(self):
        from limits import mode
        r=np.array([[0,2,1,3],[1,0,2,3],[0,2,1,3]])
        y=r*4+32
        np.testing.assert_allclose(mode(y,r,r),y)
