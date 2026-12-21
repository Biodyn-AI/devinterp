import unittest
from witness import *

class Witness(unittest.TestCase):
    def test_exact(self):
        exact_check()

    def test_common_and_linear(self):
        h=.003
        base=prefix(0.,h)
        for c in (-.6,.4):
            path=prefix(c,h)
            for x,y in zip(path,base):
                np.testing.assert_allclose(x[0]@x[1].T,y[0]@y[1].T,atol=2e-14)
            for d in (0.,.42):
                actual=read(path[-1],h,d)-read(base[-1],h,d)
                np.testing.assert_allclose(actual,c*response(base,h,d),atol=2e-14,rtol=0)

    def test_limit(self):
        # Independent check of the quadrature by the original limiting ODE.
        from scipy.integrate import solve_ivp
        def rhs(t,u):
            x,p,r=u
            return [(1-x)*(p+2*r),4*x*(1-x),2*x*(1-x)]
        def event(t,u):return u[0]-.4
        ode=solve_ivp(rhs,[0,.3],[0,2.4,1.6],events=event,rtol=1.e-11,atol=1.e-13)
        self.assertAlmostEqual(ode.t_events[0][0],limit(.4,2)[0],places=9)
