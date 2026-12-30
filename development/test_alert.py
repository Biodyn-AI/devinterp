from alert import arm, stats
import numpy as np

rng = np.random.default_rng(2026)
center = rng.normal(size=(7, 32, 4))
J = rng.normal(size=(3, 7, 32, 4))
path = center + np.array([-1, 1])[None, :, None, None, None] * 0.002 * J[:, None]
e, T, B, ix = arm(center, path)
assert e[0] < 1.0e-14 and e[2] < 1.0e-14
path[:, :, -1, 16:, 0] += 3
np.testing.assert_allclose(arm(center, path)[0][0], 3.0)
np.testing.assert_allclose(stats(np.arange(8), np.arange(8))[:4], [1, 2 / 40320, 85 / 140, 1])
print("warning checks passed")
