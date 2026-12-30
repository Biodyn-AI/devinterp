from refine import correction
import numpy as np

rng = np.random.default_rng(42)
J = rng.normal(size=(5, 6))
x = np.linalg.svd(J)[2][-1] * 0.01
z = rng.normal(size=6) * 0.0001
a, scale = correction(x + z, J, J @ z)
assert scale == 1 and np.linalg.norm(J @ a) < 1.0e-13
assert abs((a - x - z) @ x) < 1.0e-14
b, scale = correction(x * 5, J, np.zeros(5))
assert scale < 1 and np.isclose(np.linalg.norm(b.reshape(2, -1), axis=1).max(), 0.012)
print("correction checks passed")
