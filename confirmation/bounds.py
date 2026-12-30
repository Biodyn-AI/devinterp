"""One prespecified upper versus lower bound per history, method and noise budget."""

import numpy as np
import csv
from pair import freeze, C


def metrics(x, y, M, budget):
    half = np.linalg.norm(x[0, :5] - x[1, :5]) / 2
    lower = np.linalg.norm(y[0] - y[1]) / 8
    bias = np.linalg.norm(y - x @ M.T, axis=1).max() / 4
    gain = np.linalg.norm(M, 2) / 4
    upper = bias + budget * gain
    return [half, lower, bias, gain, upper, int(half <= budget and upper < lower)]


if __name__ == "__main__":
    rows = []
    for i in range(8):
        cal = np.load(f"records/paircal{i:02}.npz")
        plan = np.load(f"records/pairplan{i:02}.npz")
        for k, v in freeze(i).items():
            # A null vector from a singular value decomposition is defined up to sign.
            if k == "dirs" and v[2] @ plan[k][2] < 0:
                v[2] *= -1
            np.testing.assert_allclose(v, plan[k], rtol=1e-6, atol=1e-8)
        test = np.load(f"records/pairtest{i:02}.npz")
        np.testing.assert_array_equal(test["ref"], cal["ref"])
        a = (test["truth"][0] - cal["ref"]) @ C
        assert a.shape == (3, 2, 7, 32)
        for k, design in enumerate(["greedy", "blind", "static", "same_time"]):
            z = a[k if k < 3 else 0]
            x = z[:, plan["clock"][k], plan["indices"][k]]
            y = z[:, -1, 16:]
            for budget in (6.0e-5, 1.0e-5, 5.0e-5, 1.0e-4):
                out = metrics(x, y, plan["maps"][k], budget)
                if not plan["valid"][k]:
                    out[-1] = 0
                rows.append(
                    [
                        i,
                        design,
                        budget,
                        *out,
                        int(abs(z[0, 0, 0] - z[1, 0, 0]) > 2 * budget),
                        int(abs(x[0, 5] - x[1, 5]) > 2 * budget),
                        int(plan["valid"][k]),
                    ]
                )
    with open("tables/bounds.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            "history design budget threshold lower bias gain upper success first sixth valid".split()
        )
        writer.writerows(rows)
    for k in ["greedy", "blind", "static", "same_time"]:
        for h in (6.0e-5, 1.0e-5, 5.0e-5, 1.0e-4):
            q = np.array([r[3:] for r in rows if r[1] == k and r[2] == h])
            print(k, h, "overlap, success, first, sixth, valid", sum(q[:, 0] <= h), q[:, 5:].sum(0))
