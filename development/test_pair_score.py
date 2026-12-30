from pair_score import measures
import numpy as np

x = np.zeros((2, 7, 32, 4))
ix = np.arange(6)
x[0, np.arange(6), ix, 0] = [1, -1, 1, -1, 1, -5]
x[1, 6, 16:, 0] = -2
expected = np.r_[np.zeros(5), -4, 2 * np.ones(16)]
m = measures(x, ix, expected)
np.testing.assert_allclose(m, [1, 5, 2, 0.5, 0, 1, 1, np.sqrt(5) / 2, 1, 5 / np.sqrt(5), 0])
x[1, 1, 8, 2] = 100
np.testing.assert_allclose(m, measures(x, ix, expected))
print("pair score checks passed")
