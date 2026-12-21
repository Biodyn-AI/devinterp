"""Public observation model and forecasters. No direct factor trajectories."""
import numpy as np
from scipy.optimize import brentq

BETA, COUPLING, CUBIC, DELTA = .45, .21, .15, .08
LOW, HIGH = .016, .064
PMIN, PMAX = .92 ** 2, 1.08 ** 2


def counts(steps):
    """Prefix counts of high rates including a zero row at initialization."""
    if len(steps) >= 65536:
        raise ValueError("use a wider prefix count")
    prefix = np.zeros((len(steps) + 1, *steps.shape[1:]), dtype=np.uint16)
    np.cumsum(steps, axis=0, dtype=np.uint16, out=prefix[1:])
    return prefix


def block_log(p, high, length, sign=1):
    """Log multiplier for squared growing (+) or contracting (−) endpoints."""
    return 2 * ((length - high) * np.log1p(sign * BETA * LOW * p)
                + high * np.log1p(sign * BETA * HIGH * p))


def imbalance(p, z, high, length):
    """V D / X(L), evaluated using z = X(0) / X(L), clipped at balance."""
    a = block_log(p, high, length)
    d = block_log(p, high, length, -1)
    return np.maximum(1 - np.exp(a) * z, 0) / np.expm1(a - d)


def ratio_log(p, z, prefix, length):
    """Monotone predicted log ratio. The two gain blocks can differ."""
    high = prefix[2 * length] - prefix[length]
    e, f = block_log(p, high, length), block_log(p, high, length, -1)
    return e + np.log1p(-np.expm1(f - e) * imbalance(p, z, prefix[length], length))


def invert(x, prefix, length, assumption="observed"):
    """Bisection with projection onto the public product interval."""
    x0, x1, x2 = x
    z = np.maximum(0, x0 / x1)
    if assumption == "zero":
        z = 0.0
    elif assumption == "balanced":
        z = 1.0  # Forces clipping at balance for every candidate.
    elif assumption != "observed":
        raise ValueError(assumption)
    lo, hi = PMIN, PMAX
    observed = np.log(x2 / x1)
    for _ in range(52):
        p = .5 * (lo + hi)
        left = ratio_log(p, z, prefix, length) < observed
        lo, hi = np.where(left, p, lo), np.where(left, hi, p)
    p = .5 * (lo + hi)
    log_u = (np.log(x1) - block_log(p, prefix[length], length)
             + np.log1p(imbalance(p, z, prefix[length], length)))
    return p, .5 * (np.log(DELTA) - log_u)


def stage_residual(k):
    if k == 0:
        return BETA
    # By symmetry the k selected skills have equal equilibrium output.
    y = brentq(lambda x: x + CUBIC * x ** 3 - BETA - (k - 1) * COUPLING * x, 0, 1)
    return BETA + k * COUPLING * y


def rate_table(p):
    residual = np.array([stage_residual(k) for k in range(p.shape[1])])
    return np.log1p(residual[:, None, None, None] * p[None, :, :, None] * [LOW, HIGH])


def mean_clock(p, budget, prefix=None):
    """Continuous clock with mean log growth. Correct for observed slow/fast draws."""
    rates = rate_table(p)
    mean = rates.mean(axis=-1)
    residual = budget.copy()
    if prefix is not None:
        length = len(prefix) - 1
        residual += (length / 2 - prefix[-1]) * (rates[0, :, :, 1] - rates[0, :, :, 0])
    now = np.zeros((len(p), 1))
    hits = np.zeros_like(p)
    rows = np.arange(len(p))
    for k in range(p.shape[1]):
        durations = np.maximum(residual / mean[k], 0)
        first = np.argmin(durations, axis=1)
        duration = durations[rows, first, None]
        now += duration
        residual -= mean[k] * duration
        residual[rows, first] = np.inf
        hits[rows, first] = now[:, 0]
    return hits


def schedule_clock(p, budget, prefix, interactions=True):
    """Discrete clock using integer binary search on each constant-set interval."""
    rates = rate_table(p)
    rows, cols = np.indices(p.shape)
    residual = budget.copy()
    hits = np.zeros_like(p, dtype=int)
    now = np.zeros((len(p), 1), dtype=int)
    for k in range(p.shape[1]):
        low, high = rates[k if interactions else 0].transpose(2, 0, 1)
        initial = prefix[now, rows, cols]

        def spent(t):
            fast = prefix[t, rows, cols] - initial
            return low * (t - now) + (high - low) * fast

        left = now - 1  # Budgets already reached at a tied event need zero time.
        right = np.full_like(hits, len(prefix) - 1)
        while np.any(right - left > 1):
            middle = np.maximum(now, (left + right) // 2)
            below = spent(middle) < residual
            left, right = np.where(below, middle, left), np.where(below, right, middle)
        right[hits > 0] = len(prefix)
        first = np.argmin(right, axis=1)
        row = rows[:, 0]
        end = right[row, first, None]
        residual -= spent(end)
        if np.any(residual[row, first] > 1e-10):
            raise ValueError("insufficient gain history")
        hits[row, first] = end[:, 0]
        now = end
    return hits
