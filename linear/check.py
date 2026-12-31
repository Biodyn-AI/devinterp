"""Check the rank formula against a direct reconstruction of all prefix constraints."""
from math import isqrt
from collections import Counter
import numpy as np

PRIME = 16777213
assert all(PRIME % i for i in range(2, isqrt(PRIME) + 1))
SEED = 374610


def test():
    # Detect a zero pivot, dependency and exact wraparound under field arithmetic.
    assert rank(np.array([[0, 3], [0, 6], [PRIME, 1]])) == 1
    assert rank(np.array([[0, 3], [2, 6], [1, 1]])) == 2
    assert list(predicted(6, np.tile(np.eye(6, dtype='int64'), (3, 1, 1)), False)) == [6, 1, 0]
    assert list(predicted(6, np.tile(np.eye(6, dtype='int64'), (3, 1, 1)), True)) == [6, 0, 0]
    orth = [np.diag([1, 0]), np.diag([0, 1]), np.diag([0, 1])]
    assert list(predicted(2, orth, True)) == [3, 1, 0]
    # At zero residual every Gram perturbation is hidden. Genericity matters.
    stacked = np.arange(16, dtype='int64').reshape(4, 4) + np.eye(4, dtype='int64')
    assert list(observed(stacked, stacked[:2] @ stacked[2:].T, orth, True)) == [6, 6, 6]


def rank(matrix):
    rows = matrix.copy() % PRIME
    pivot = 0
    for col in range(rows.shape[1]):
        choices = np.flatnonzero(rows[pivot:, col])
        if choices.size:
            i = pivot + choices[0]
            rows[[pivot, i]] = rows[[i, pivot]]
            rows[pivot] = rows[pivot] * pow(int(rows[pivot, col]), -1, PRIME) % PRIME
            below = rows[pivot + 1:]
            below[:] = (below - below[:, [col]] * rows[pivot]) % PRIME
            pivot += 1
    return pivot


def d(n):
    return n * (n + 1) // 2


def predicted(p, covariances, switch):
    r = len(covariances[0])
    resolves = switch and np.any(covariances[0] @ covariances[1] % PRIME)
    total = 0
    for j, covariance in enumerate(covariances, 1):
        batch_rank = rank(covariance)
        total += batch_rank
        covered = rank(np.vstack(covariances[:j]))
        extra = batch_rank if j == 1 else int(j == 2 and not resolves)
        yield d(max(p-total, 0)) + d(r-covered) + extra


def observed(stacked, teacher, covariances, switch):
    p, r = teacher.shape
    m = d(p) + d(r)
    # Last member of this batch propagates the true Gram as a cross-check.
    hidden = np.zeros((m+1, p+r, p+r), dtype='int64')
    pairs = [*zip(*np.triu_indices(p)), *zip(*(np.array(np.triu_indices(r)) + p))]
    for k, (i, j) in enumerate(pairs):
        hidden[k, i, j] = hidden[k, j, i] = 1
    hidden[m] = stacked @ stacked.T % PRIME
    a, b = stacked[:p], stacked[p:]
    blocks = []
    for j, covariance in enumerate(covariances):
        g = ((a @ b.T % PRIME - teacher) @ covariance) % PRIME
        alpha, beta = j+1, (j+1) * (2 if switch and j else 1)
        transform = np.eye(p+r, dtype='int64')
        transform[:p, p:], transform[p:, :p] = -alpha*g % PRIME, -beta*g.T % PRIME
        hidden = ((transform @ hidden % PRIME) @ transform.T) % PRIME
        a, b = (a - alpha*(g @ b % PRIME)) % PRIME, (b - beta*(g.T @ a % PRIME)) % PRIME
        assert np.array_equal(hidden[m, :p, p:], a @ b.T % PRIME)
        blocks.append(hidden[:m, :p, p:].reshape(m, -1).T)
        yield m - rank(np.vstack(blocks))


def designs(r):
    eye = np.eye(r, dtype='int64')
    yield 'identity', [eye]*6
    if r < 2:
        return
    half = r//2
    first = np.diag([1]*half + [0]*(r-half))
    second = eye - first
    yield 'repeat', [first]*6
    yield 'orthogonal', [first, second]*3
    yield 'coordinate', [np.outer(row, row) for row in eye[np.arange(6) % r]]
    # Each batch contains a repeated vector. Adjacent ranges overlap.
    bank = eye + 1
    batches = [bank[[j % r, (j+1) % r, j % r]] for j in range(6)]
    yield 'overlap', [z.T @ z for z in batches]
    yield 'mixed', [first, first, second, eye, first, second]


if __name__ == '__main__':
    test()
    rng = np.random.default_rng(SEED)
    counts = Counter()
    for p,r in [(2,1), (2,2), (3,2), (4,3), (4,4), (6,3), (6,6), (7,4)]:
        assert (p+r) * PRIME**2 < 2**63
        for rep in range(8):
            stacked = rng.integers(-500, 501, size=(p+r,p+r))
            assert rank(stacked) == p+r
            teacher = rng.integers(-500, 501, size=(p,r))
            for name, covariances in designs(r):
                for switch in [False, True]:
                    actual = list(observed(stacked, teacher, covariances, switch))
                    expected = list(predicted(p, covariances, switch))
                    assert actual == expected, (p, r, rep, name, switch, actual, expected)
                    counts[name] += len(actual)
    print(f'{sum(counts.values())} prefix checks, {sum(counts.values())//6} trajectories, seed {SEED}, prime {PRIME}')
    print(counts)
