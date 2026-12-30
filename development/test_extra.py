"""Synthetic tests only. No model or experiment records are loaded."""

import numpy as np
from extra import (
    AXIS,
    RADII,
    REFERENCE,
    best_pair,
    derivative,
    designs,
    design_rows,
    dirs,
    evaluate,
    forward_derivative,
    greedy_prefixes,
    summarize,
)

rng = np.random.default_rng(140462)
base = rng.normal(size=(6, 32, 4))
J = rng.normal(size=(6, 32, 3))


def trajectories(z):
    out = np.broadcast_to(base, (len(z), *base.shape)).copy()
    out[..., 0] += np.einsum("tpi,di->dtp", J, z)
    return out


axes = AXIS * np.eye(3)
paths = np.stack([trajectories(-axes), trajectories(axes)], axis=1)
np.testing.assert_allclose(derivative(paths), J, atol=1e-12)
np.testing.assert_allclose(forward_derivative(base, paths[:, 1]), J, atol=1e-12)

# A future-aware design recovers this target from two readings. The greedy pair misses it.
toy = np.zeros_like(J)
toy[0, 0] = [1, 0, 0]
toy[1, 0] = [0, 2, 0]
toy[1, 1] = [0, 0, 1]
toy[2, 0] = [0, 0, 1]
target = np.tile([0.0, 0.0, 1.0], (16, 1))
ix, dec = best_pair(toy, target, (0, 1))
np.testing.assert_array_equal(ix, [0, 1])
np.testing.assert_allclose(target @ dec @ toy[[0, 1], ix], target)
greedy, _ = greedy_prefixes(base, toy)
np.testing.assert_array_equal(greedy[0], [0, 0])

# An independent enumeration checks every time pair, including repeated prompts.
plan = list(designs(base, paths))
assert len(plan) == 33 and len(list(design_rows(0, plan))) == 33
for h, name, count, times, ix, dec, B, model, jac in plan:
    if name.startswith("pair"):
        assert max(times) < 3 and np.all(ix < 16)
        residual = np.linalg.norm(B - B @ dec @ jac[np.array(times), ix])
        best = np.inf
        for a in range(16):
            for b in range(16):
                A = np.stack([jac[times[0], a], jac[times[1], b]])
                best = min(best, np.linalg.norm(B - B @ np.linalg.pinv(A) @ A))
        np.testing.assert_allclose(residual, best, atol=1e-12)
    if name.startswith("rank1"):
        assert np.linalg.matrix_rank(model) == 1
    if name.startswith("mean"):
        np.testing.assert_allclose(model, np.broadcast_to(B.mean(0), B.shape))

# A change to all three negative axes cannot affect the four-path coefficients.
other = paths.copy()
other[:, 0] += rng.normal(size=other[:, 0].shape)
compare = list(designs(base, other))
for a, b in zip(plan, compare):
    if a[2] == 4:
        np.testing.assert_array_equal(a[4], b[4])
        np.testing.assert_array_equal(a[5], b[5])
        np.testing.assert_array_equal(a[7], b[7])

# Poison unused readings and all probe-site future scores. Pair (1,3) must ignore both.
d = next(record for record in plan if record[:2] == (24, "pair13"))
z = dirs(0)
truth = np.stack([trajectories(r * z) for r in RADII])


def measure(data):
    sample = dict(ref=base, dirs=z, truth=data)
    return list(evaluate(0, base, [d], sample))


clean = measure(truth)
masked = np.full_like(truth, np.nan)
masked[:, :, -1, 16:] = truth[:, :, -1, 16:]
for time, probe in zip(d[3], d[4]):
    masked[:, :, time, probe] = truth[:, :, time, probe]
assert measure(masked) == clean

rows = []
for i in range(16):
    z = dirs(i)
    truth = np.stack([trajectories(r * z) for r in RADII])
    test = dict(ref=base, dirs=z, truth=truth)
    panel = list(evaluate(i, base, plan, test))
    assert len(panel) == 132
    for _, h, name, view, r, signal, err, relative, share in panel:
        assert 0 <= share <= 1
        if name in (REFERENCE, "forward3"):
            assert err < 1e-11
        if view == "centered" and name.startswith("mean"):
            assert relative == 1.0
    rows.extend(panel)
summary = list(summarize(rows))
assert len(summary) == 132
for h, name, view, r, *v in summary:
    if name == REFERENCE:
        np.testing.assert_allclose(v[-3:], [1.0, 1.0, 1.0])
print(
    "Synthetic checks passed for all pair searches, reduced calibration, projections and summaries"
)
