import unittest
import numpy as np
from forecast import dates, components, fit, stack, extrapolate, kernel, GRID

class ForecastTest(unittest.TestCase):
    def test_persistent_hit_dates(self):
        curves=np.zeros((2,35,2,4))
        curves[:,0:2,0]=1
        curves[:,2,0]=.78
        curves[0,4:7,0,2]=.87
        curves[0,10:,0,2]=.9
        curves[0,1,1,2]=.7
        out=dates(curves)
        self.assertEqual(out.shape,(2,4,4))
        np.testing.assert_array_equal(out[0,:,2],[56,36,80,40])
        self.assertTrue((out[1,:3]==172).all())

    def test_permutation_and_mean(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(64,8,4))
        y=90+3*x[:,7]-5*x[:,4].mean(1,keepdims=True)
        a,b=components(x,y,x,0.,0.)
        np.testing.assert_allclose(a+b,y,atol=1e-10)
        np.testing.assert_allclose(b.sum(1),0,atol=1e-10)
        p=[1,3,2,0]
        u,v=components(x,y,x[:,:,p],.2,.1)
        w,z=components(x,y,x,.2,.1)
        np.testing.assert_allclose(u,w)
        np.testing.assert_allclose(v,z[:,p])
        np.testing.assert_allclose((a+b).mean(1),y.mean(1))

    def test_extrapolation(self):
        x=np.tile((3-.025*GRID)[None,:,None],(3,1,4))
        np.testing.assert_allclose(extrapolate(x,4,.5),108)
        self.assertTrue((extrapolate(x*0+2,4,.5)==172).all())

    def test_no_query_pool_leakage(self):
        rng=np.random.default_rng(213)
        x=rng.normal(size=(32,8,4)); y=rng.uniform(40,150,(32,4))
        f=fit(x,y)
        z=rng.normal(size=(16,8,4))
        np.testing.assert_allclose(f(z)[0],f(z[:1])[0])
        self.assertEqual(kernel(x,y,z,'own').shape,(16,4))
        self.assertEqual(stack(x,'own').shape,(128,8))

    def test_compressed_codes(self):
        from forecast import ranks,ordinal
        x=np.array([[[.3,.1,.4,.2]],[[.2,.3,.1,.4]]])
        r=ranks(x,123)
        np.testing.assert_array_equal(r,[[2,0,3,1],[1,2,0,3]])
        y=40+4*r
        q=np.array([[0,1,2,3]])
        np.testing.assert_allclose(ordinal(r,y,q,4),[[40,44,48,52]])
        np.testing.assert_allclose(ordinal(r,y,q,1),[[40,48,48,48]])
        np.testing.assert_allclose(ordinal(r,y,r[:,[1,2,3,0]],4),y[:,[1,2,3,0]])

    def test_total_tree_observer(self):
        rng=np.random.default_rng(411)
        x=rng.random((64,8,4))
        np.testing.assert_allclose(stack(x,'total'),stack(x[:,:,[2,0,3,1]],'total'))
