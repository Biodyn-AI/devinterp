from timing import choose
import numpy as np

rng = np.random.default_rng(755)
J = rng.normal(size=(6, 16, 6))
ix = np.arange(6)
v = np.linalg.svd(J[np.arange(5), ix[:5]])[2][-1]
selected = choose(J, ix)
assert selected.shape == (6,) and all(selected[:5] != ix[:5])
for k in range(6):
    raw = abs(J[k] @ v)
    if k < 5:
        raw[ix[k]] = 0
    assert selected[k] == np.argmax(raw)
print("sixth-probe controls passed")
