"""Recompute three secondary comparisons using development data only."""

import numpy as np
from score import derivative, read, rms, rules, save
from history import C


def affine_floor(y):
    # The six predictions of a fixed affine decoder of two readings lie in a plane.
    singular = np.linalg.svd(y - y.mean(axis=0), compute_uv=False)
    return np.linalg.norm(singular[2:]) / np.sqrt(y.size)


def known_time():
    rows = []
    for i in range(16):
        with np.load(f"records/cal{i:02}.npz") as cal, np.load(f"records/test{i:02}.npz") as test:
            J = derivative(cal["paths"])
            base = cal["ref"]
            _, ix, T = next(row for row in rules(base, J) if row[0] == ("greedy", "double", 3))
            for j, radius in enumerate((0.04, 0.01)):
                x = test["truth"][j]
                estimates = read(x, base, ix, "double") @ T.T
                truth = radius * test["dirs"]
                future = x[:, -1, 16:] @ C - base[-1, 16:] @ C
                rows.append(
                    [
                        i,
                        radius,
                        affine_floor(truth),
                        rms(estimates - truth),
                        affine_floor(future),
                        rms(estimates @ J[-1, 16:].T - future),
                    ]
                )
    save("affine", "panel radius state_floor state_three future_floor future_three", rows)
    for radius in (0.04, 0.01):
        x = np.array([row[2:] for row in rows if row[1] == radius])
        print(
            "Three below affine floor, state and forecast",
            radius,
            (x[:, 1] < x[:, 0]).sum(),
            (x[:, 3] < x[:, 2]).sum(),
        )
        print(
            "Maximum panel share of squared forecast error",
            radius,
            x[:, 3].max() ** 2 / (x[:, 3] @ x[:, 3]),
        )


def unknown_time():
    rows = []
    for i in range(8):
        with (
            np.load(f"records/paircal{i:02}.npz") as cal,
            np.load(f"records/pairplan{i:02}.npz") as plan,
            np.load(f"records/pairtest{i:02}.npz") as test,
            np.load(f"records/refined{i:02}.npz") as refined,
        ):
            J = derivative(cal["paths"])
            J[..., 3:] *= -1
            ix = plan["ix"]
            target = J[-1, 16:]
            decoder = np.linalg.solve(J[np.arange(6), ix].T, target.T).T
            # The budget came from the initial designed pairs before residual correction.
            x = (test["truth"][1, 0] - cal["ref"]) @ C
            probes = x[:, np.arange(6), ix]
            future = x[:, -1, 16:]
            lower = np.linalg.norm(future[0] - future[1]) / 8
            bias = max(np.linalg.norm(probes @ decoder.T - future, axis=1)) / 4
            gain = np.linalg.norm(decoder, ord=2) / 4
            start = np.linalg.norm(probes[0, :5] - probes[1, :5]) / 2
            stop = (lower - bias) / gain
            # Use absolute contrasts, then round once. The historical table additionally
            # requires a distinct sixth reading to count a match.
            z = (refined["truth"][1] @ C).astype(np.float32)
            separate = z[0] != z[1]
            matched = not separate[np.arange(5), ix[:5]].any() and separate[5, ix[5]]
            others = separate[:5, :16].copy()
            others[np.arange(5), ix[:5]] = False
            rows.append(
                [i, start, stop, int(start <= 6e-5 < stop), int(matched), int(others.sum())]
            )
    save(
        "development_checks",
        "panel budget_min budget_max_exclusive passed rounded_match other_distinct",
        rows,
    )
    passed = np.array([row for row in rows if row[3]])
    print(
        "Development overlaps passing at 0.00006",
        len(passed),
        "shared interval",
        passed[:, 1].max(),
        passed[:, 2].min(),
    )
    matched = [row for row in rows if row[4]]
    print(
        "After correction",
        len(matched),
        "rounded matches. Unselected readings separating these pairs",
        sum(row[5] for row in matched),
        "of",
        len(matched) * 75,
    )


if __name__ == "__main__":
    known_time()
    unknown_time()
