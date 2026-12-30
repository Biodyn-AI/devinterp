"""Numerical review of the stored fresh panels. Requires Python and NumPy.

Pass the folder containing the fresh records/ and tables/ directories.
No training or network access. The alternatives are post hoc.
Run with Python assertions enabled.
"""
import csv
from pathlib import Path
import sys
import numpy as np

DELTA = 6e-5
C = np.array([1.0, -1.0, 0.5, -0.5])
NAMES = ("greedy", "blind", "static", "same_time")
BUDGETS = (1e-5, 5e-5, DELTA, 1e-4)
norm = np.linalg.norm


def bound(readings, targets, decoder):
    b = norm(readings[0, :5] - readings[1, :5]) / 2
    half_gap = norm(targets[0] - targets[1]) / 8
    bias = norm(targets - readings @ decoder.T, axis=1).max() / 4
    gain = norm(decoder, ord=2) / 4
    return b, half_gap, bias, gain


def random_pair(derivatives, target_map, readings, targets):
    """Five readings with unknown branch. Fit each of the two models separately."""
    residuals, predictions = [], []
    for start in (0, 3):
        cols = slice(start, start + 3)
        rows = derivatives[:5, cols]
        coords = np.linalg.lstsq(rows, readings[:, :5].T, rcond=None)[0]
        residuals.append(norm(rows @ coords - readings[:, :5].T, axis=0))
        predictions.append((target_map[:, cols] @ coords).T)
    # A sign change on the second branch is just a coordinate change.
    selected = np.argmin(residuals, axis=0)
    forecast = np.array(predictions)[selected, np.arange(2)]
    gaps = np.abs(np.diff(residuals, axis=0)).ravel()
    assert np.array_equal(selected, [0, 1]) and gaps.min() > 2 * DELTA
    joint = readings @ np.linalg.solve(derivatives.T, target_map.T)
    return [norm(targets), norm(forecast - targets), norm(joint - targets), gaps.min()]


def inspect(root):
    with (root / "tables/bounds.csv").open(newline="") as stream:
        saved = {(int(r["history"]), r["design"], float(r["budget"])): r
                 for r in csv.DictReader(stream)}
    assert len(saved) == 128
    successes = np.zeros((4, 4), dtype=int)
    squared_bound_successes = np.zeros_like(successes)
    random_errors, margins, ratios = [], [], []
    print("Panel | b5, L5, U6 in millionths | mean-removed* U/L | scalar index, U/L |"
          " first-step index, margin/delta, forecast error/L")
    print("* Projection subtracts each vector's arithmetic mean.")
    for i in range(8):
        def read(prefix):
            with np.load(root / f"records/{prefix}{i:02}.npz") as f:
                return dict(f)
        cal, design, test = map(read, ("paircal", "pairplan", "pairtest"))
        np.testing.assert_array_equal(cal["ref"], test["ref"])
        cov = (cal["paths"][:, 1] - cal["paths"][:, 0]) @ C
        jac = cov.transpose(1, 2, 0) / .004
        jac[..., 3:] *= -1
        future = jac[-1, 16:]
        response = (test["truth"][0] - test["ref"]) @ C
        logits = test["truth"][0, 0, :, -1, 16:]
        assert np.array_equal(np.sign(logits[0] @ C), np.sign(logits[1] @ C))
        assert np.array_equal(logits[0].argmax(1), logits[1].argmax(1))
        for k, name in enumerate(NAMES):
            times, probes = design["clock"][k], design["indices"][k]
            rows = jac[times, probes]
            assert np.linalg.matrix_rank(rows) == 6 and design["valid"][k]
            decoder = np.linalg.lstsq(rows.T, future.T, rcond=None)[0].T
            np.testing.assert_allclose(decoder, design["maps"][k], rtol=2e-6, atol=1e-7)
            changes = response[(0, 1, 2, 0)[k]]
            x, y = changes[:, times, probes], changes[:, -1, 16:]
            b, half_gap, bias, gain = bound(x, y, decoder)
            for column, delta in enumerate(BUDGETS):
                row = saved[i, name, delta]
                upper = bias + delta * gain
                actual = [b, half_gap, bias, gain, upper]
                keys = ("threshold", "lower", "bias", "gain", "upper")
                np.testing.assert_allclose(actual, [float(row[f]) for f in keys],
                                           rtol=2e-6, atol=2e-10)
                passed = b <= delta and upper < half_gap
                assert int(row["success"]) == passed
                successes[k, column] += passed
                # Expand squared error before bounding the linear and quadratic terms.
                tight = max(np.sqrt(e @ e + 2 * delta * norm(decoder.T @ e)
                                    + (4 * delta * gain)**2) for e in y - x @ decoder.T) / 4
                assert tight <= upper + 1e-12
                squared_bound_successes[k, column] += b <= delta and tight < half_gap
            if name == "blind":
                random_errors.append(random_pair(rows, future, x, y))
            if name != "greedy":
                continue

            # Three exploratory checks on the same pair, keeping all eight panels.
            v = design["dirs"][0]
            projection = np.eye(16) - np.ones((16, 16)) / 16
            _, centered_gap, err, op = bound(x, y @ projection, projection @ decoder)
            centered_ratio = (err + DELTA * op) / centered_gap
            j = int(np.argmax(abs(future @ v)))
            err = abs(y[:, j] - x @ decoder[j]).max()
            scalar_ratio = (err + DELTA * norm(decoder[j])) / (abs(y[0, j] - y[1, j]) / 2)
            # Known candidate perturbations, no information about which one occurred.
            def estimates(matrix):
                return .01 * np.stack([matrix[..., :3] @ v[:3], -matrix[..., 3:] @ v[3:]])
            probe = int(design["indices"][3, -1])
            assert probe == np.argmax(abs(jac[0, :16] @ v))
            p = estimates(jac[0, probe])
            margin = np.min(np.sign(p - p.mean()) * (changes[:, 0, probe] - p.mean()))
            ratio = norm(estimates(future) - y, axis=1).max() / (4 * half_gap)
            margins.append(margin / DELTA)
            ratios.append(ratio)
            print(i, "|", np.round(1e6 * np.array([b, half_gap, bias + DELTA * gain]), 3),
                  "|", round(centered_ratio, 4), "|", j, round(scalar_ratio, 4),
                  "|", probe, round(margin / DELTA, 4), round(ratio, 4))
    print("Pass counts in order", NAMES, "and columns", BUDGETS)
    print(successes)
    assert np.array_equal(successes, [[6, 7, 7, 5], [0, 0, 0, 0], [2, 2, 2, 1], [6] * 4])
    print("Pass counts from separately bounding squared terms")
    print(squared_bound_successes)
    assert np.array_equal(squared_bound_successes[:, 2], successes[:, 2])
    print("Single probe, min margin/delta, min and max error/L", min(margins), min(ratios), max(ratios))
    signal, five, six, gaps = np.array(random_errors).T
    print("Random pairs, min residual gap / (2 delta)", gaps.min() / (2 * DELTA))
    print("Pooled relative errors, branch fit with five, joint inverse with six",
          norm(five) / norm(signal), norm(six) / norm(signal))
    print("Panel wins by five-score branch fit", np.count_nonzero(five < six))
    print("Median panel errors", np.median(five / signal), np.median(six / signal))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("Run python empirical.py PATH_TO_FRESH_VALIDATION_DIRECTORY")
    inspect(Path(sys.argv[1]))
