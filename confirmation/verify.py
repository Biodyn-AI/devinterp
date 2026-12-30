"""Independent record-only validation. Run with Python and NumPy, without -O."""

from pathlib import Path
import csv
import numpy as np

root = Path.cwd()
budgets = (6e-5, 1e-5, 5e-5, 1e-4)
designs = ("greedy", "blind", "static", "same_time")


def contrast(scores):
    return scores[..., 0] - scores[..., 1] + 0.5 * (scores[..., 2] - scores[..., 3])


def check_design(i, cal, plan):
    paths = cal["paths"]
    assert paths.shape == (6, 2, 7, 32, 4)
    jacobian = contrast(paths[:, 1] - paths[:, 0]).transpose(1, 2, 0) / 0.004
    jacobian[..., 3:] *= -1
    chosen = []
    for time in range(6):
        probes = jacobian[time, :16]
        previous = jacobian[np.arange(time), np.array(chosen, dtype=int)]
        orthogonal, _ = np.linalg.qr(previous.T, mode="complete")
        gains = np.linalg.norm(probes @ orthogonal[:, time:], axis=1)
        chosen.append(int(gains.argmax()))
    rows = jacobian[np.arange(6), chosen]
    for matrix, v in [(rows[:5], plan["dirs"][0]), (jacobian[:5, 0], plan["dirs"][2])]:
        null = np.linalg.qr(matrix.T, mode="complete")[0][:, -1]
        null *= np.sign(v @ null)
        np.testing.assert_allclose(null, v / np.linalg.norm(v), rtol=1e-6, atol=1e-7)
    v = plan["dirs"][0]
    assert v[np.argmax(abs(v))] > 0
    random = np.random.default_rng(3115380 + i).normal(size=6)
    np.testing.assert_allclose(
        plan["dirs"][1], random / np.linalg.norm(random.reshape(2, 3), axis=1).max()
    )
    radii = np.linalg.norm(plan["dirs"].reshape(3, 2, 3), axis=2)
    np.testing.assert_allclose(radii.max(1), np.ones(3))
    gains = abs(jacobian[0, :16] @ v)
    gains[chosen[0]] = -1
    indices = [chosen, chosen, [0] * 6, [*chosen[:5], gains.argmax()]]
    times = [list(range(6))] * 3 + [[0, 1, 2, 3, 4, 0]]
    np.testing.assert_array_equal(indices, plan["indices"])
    np.testing.assert_array_equal(times, plan["clock"])
    return jacobian, indices, times


def compute():
    result = {}
    conditions = []
    sign_changes = decisions = 0
    for i in range(8):
        with (
            np.load(root / f"records/paircal{i:02}.npz") as cal,
            np.load(root / f"records/pairplan{i:02}.npz") as plan,
            np.load(root / f"records/pairtest{i:02}.npz") as test,
        ):
            J, ix, t = check_design(i, cal, plan)
            np.testing.assert_array_equal(cal["ref"], test["ref"])
            assert test["truth"].shape == (1, 3, 2, 7, 32, 4)
            response = contrast(test["truth"][0]) - contrast(test["ref"])
            logits = test["truth"][0, 0, :, -1, 16:]
            scores = contrast(logits)
            sign_changes += np.count_nonzero(np.sign(scores[0]) != np.sign(scores[1]))
            decisions += np.count_nonzero(logits[0].argmax(1) != logits[1].argmax(1))
            for k, name in enumerate(designs):
                A = J[t[k], ix[k]]
                B = J[6, 16:]
                # Solve in the singular-vector basis, independently of the saved map.
                left, values, right = np.linalg.svd(A)
                assert values.min() > 6 * np.finfo(float).eps * values.max() and plan["valid"][k]
                conditions.append(values.max() / values.min())
                decoder = ((B @ right.T) / values) @ left.T
                np.testing.assert_allclose(decoder, plan["maps"][k], atol=1e-5, rtol=1e-5)
                z = response[[0, 1, 2, 0][k]]
                x, y = z[:, t[k], ix[k]], z[:, 6, 16:]
                half = np.sqrt(np.sum((x[0, :5] - x[1, :5]) ** 2)) / 2
                lower = np.sqrt(np.mean((y[0] - y[1]) ** 2)) / 2
                bias = max(np.sqrt(np.mean((decoder @ a - b) ** 2)) for a, b in zip(x, y))
                gain = np.sqrt(np.linalg.eigvalsh(decoder.T @ decoder)[-1] / 16)
                for budget in budgets:
                    upper = bias + budget * gain
                    first = abs(z[0, 0, 0] - z[1, 0, 0]) / 2 > budget
                    sixth = abs(x[0, 5] - x[1, 5]) / 2 > budget
                    result[i, name, budget] = [
                        half,
                        lower,
                        bias,
                        gain,
                        upper,
                        half <= budget and upper < lower,
                        first,
                        sixth,
                        True,
                    ]
    print("Calibration condition range", min(conditions), max(conditions))
    print("Greedy changes in contrast sign and winning class", sign_changes, decisions)
    return result


def report(result):
    print("Design, budget, overlap, success, first, sixth, success indices")
    for name in designs:
        for budget in budgets:
            data = np.array([result[i, name, budget] for i in range(8)])
            print(
                name,
                budget,
                sum(data[:, 0] <= budget),
                *data[:, 5:8].sum(0).astype(int),
                np.flatnonzero(data[:, 5]),
            )
    primary = np.array([result[i, "greedy", 6e-5] for i in range(8)])
    print("Primary medians of thresholds, lower bounds, biases, gains and upper bounds")
    print(np.median(primary[:, :5], axis=0))
    print("Upper bounds divided by half the future RMS gap", primary[:, 4] / primary[:, 1])
    with (root / "tables/bounds.csv").open() as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == len(result) == 128
    differences = []
    for row in table:
        actual = np.array(result.pop((int(row["history"]), row["design"], float(row["budget"]))))
        saved = np.array(
            [
                float(row[k])
                for k in "threshold lower bias gain upper success first sixth valid".split()
            ]
        )
        np.testing.assert_array_equal(actual[5:], saved[5:])
        differences.append(abs(actual[:5] - saved[:5]) / (1 + abs(saved[:5])))
    assert not result and np.max(differences) < 1e-6
    print(
        "Verified 128 rows, maximum discrepancy divided by one plus magnitude", np.max(differences)
    )


if __name__ == "__main__":
    report(compute())
