import numpy as np
from precision import solve, directions

def test():
    m=np.array([.02,-.01,0.])
    v=np.array([.04,.01,0.])
    g=np.array([[.4,.01,0.],[.2,-.4,0.],[-.8,-.25,0.]])
    u=directions(m,v,g,8)
    a,b,ok=solve(u,g,8)
    assert list(ok)==[True,True,False]
    np.testing.assert_allclose(a[:2],m[:2],atol=1e-10)
    np.testing.assert_allclose(b[:2],v[:2],atol=1e-10)

if __name__=='__main__':test()
