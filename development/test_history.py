import numpy as np
from history import weights, rates, batch_number, dirs

for i in range(16):
    assert batch_number(i) in (7, 15)
    assert len(rates(i)) == 24 and min(rates(i)) > 0.0
    samples = dirs(i)
    for z in samples * 0.04:
        w = weights(z)
        assert np.isclose(w.sum(), 1.0) and min(w) > 0
        np.testing.assert_allclose(np.linalg.norm(4 * w - 1), 0.04)
    assert np.linalg.matrix_rank(samples) == 3
    np.testing.assert_allclose(weights(np.zeros(3)), 0.25)
print("normalized weight perturbations, directions and rates passed")
