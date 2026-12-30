"""Post hoc check on whether a sixth score can be collected much earlier."""

import numpy as np
from score import save, contrast, derivative


def choose(J, ix):
    v = np.linalg.svd(J[np.arange(5), ix[:5]])[2][-1]
    strength = abs(J[:6, :16] @ v)
    strength[np.arange(5), ix[:5]] = -1
    return np.argmax(strength, axis=1)


def main():
    rows = []
    for i in range(8):
        f = np.load(f"records/pairplan{i:02}.npz")
        cal = np.load(f"records/paircal{i:02}.npz")["paths"]
        J = derivative(cal)
        J[:, :, 3:] *= -1
        ix = f["ix"]
        extra = choose(J, ix)
        assert ix[5] == extra[5]
        for group, x in [
            ("original", np.load(f"records/pairtest{i:02}.npz")["truth"][1, 0]),
            ("corrected", np.load(f"records/refined{i:02}.npz")["truth"][1]),
        ]:
            y = contrast(x)
            d = abs(y[0] - y[1])
            pressure = np.linalg.norm(d[np.arange(5), ix[:5]])
            for k, t in enumerate((1, 2, 3, 4, 8, 12)):
                gap = d[k, extra[k]]
                eligible = np.delete(d[k, :16], ix[k]) if k < 5 else d[k, :16]
                rows.append(
                    [
                        i,
                        group,
                        t,
                        extra[k],
                        gap,
                        pressure,
                        gap > pressure,
                        np.mean(eligible > pressure),
                        np.median(eligible),
                        y[0, k, extra[k]].astype("f") != y[1, k, extra[k]].astype("f"),
                    ]
                )
    save(
        "timing", "panel group time ix gap norm separates random_fraction random_median fp32", rows
    )
    for group in ("original", "corrected"):
        for t in (1, 2, 3, 4, 8, 12):
            z = np.array([r[4:] for r in rows if r[1:3] == [group, t]])
            print(
                group,
                t,
                "median gap",
                np.median(z[:, 0]),
                "wins",
                sum(z[:, 2]),
                "uniform extra fraction",
                np.mean(z[:, 3]),
                "median of medians",
                np.median(z[:, 4]),
                "FP32 distinct",
                sum(z[:, 5]),
            )


if __name__ == "__main__":
    main()
