import numpy as np
from score import rules, read, rms, derivative
from history import C, AXIS

rng = np.random.default_rng(14000)
b = rng.normal(size=(6, 32, 4))
J = rng.normal(size=(6, 32, 4, 3))
p = np.stack([[b - J[..., k] * AXIS, b + J[..., k] * AXIS] for k in range(3)])
np.testing.assert_allclose(derivative(p), np.einsum("tpij,i->tpj", J, C), atol=2.0e-12)
x = np.eye(3) * 0.01
z = b + np.einsum("tpij,bj->btpi", J, x)
for key, indices, T in rules(b, derivative(p)):
    method, mode, k = key
    assert len(indices) == k and np.max(indices) < 16
    if mode == "double" and k >= 3:
        dx = read(z, b, indices, mode)
        np.testing.assert_allclose(dx @ T.T, x, atol=2.0e-11)
assert rms(np.array([3.0, 4.0])) == np.sqrt(12.5)
print("coefficient and noiseless tangent checks pass")
