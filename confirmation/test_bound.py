import numpy as np
from bounds import metrics

M = np.vstack((np.eye(6), np.zeros((10, 6))))
x = np.array([[0.0] * 6, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
y = x @ M.T
np.testing.assert_allclose(metrics(x, y, M, 0.1), [0, 0.125, 0, 0.25, 0.025, 1])
assert not metrics(x, y, M, 0.5)[-1]
x[1, 0] = 1.0
assert not metrics(x, y, M, 0.01)[-1]
print("checked midpoint, tolerance, boundary, necessary overlap")
