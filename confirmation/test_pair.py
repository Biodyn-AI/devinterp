from pair import design
import numpy as np

rng = np.random.default_rng(23)
j = rng.normal(size=(7, 32, 6))
ix, v = design(j)
assert len(ix) == 6 and np.isclose(max(np.linalg.norm(v.reshape(2, -1), axis=1)), 1)
a = j[np.arange(6), ix]
assert abs(a[-1] @ v) > 1e-6 and np.linalg.norm(a[:-1] @ v) < 1e-10
for k in range(6):
    q = np.linalg.qr(a[:k].T, mode="reduced")[0]
    assert ix[k] == np.argmax(np.linalg.norm(j[k, :16] @ (np.eye(6) - q @ q.T), axis=1))
j[-1] = 0
np.testing.assert_array_equal(design(j)[0], ix)
np.testing.assert_allclose(design(j)[1], v)
print("six-direction numerical checks passed")
