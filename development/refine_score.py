from score import save, rms
from refine import correction, C, AXIS
import numpy as np


def compare(z, ix):
    p = z[:, np.arange(6), ix]
    y = z[:, -1, 16:]
    delta = (p @ C)[0] - (p @ C)[1]
    future = y @ C
    changes = np.sum(np.sign(future[0]) != np.sign(future[1]))
    pred = np.argmax(y, axis=-1)

    def fp(x):
        return x.astype("f").astype(float)

    def match(a):
        return np.array_equal(a[0, :5], a[1, :5]) and a[0, 5] != a[1, 5]

    return np.array(
        [
            np.linalg.norm(delta[:5]),
            abs(delta[5]),
            rms(future[0] - future[1]),
            int(match(fp(p @ C))),
            int(match(fp(p) @ C)),
            changes,
            np.sum(pred[0] != pred[1]),
        ]
    )


def report():
    rows = []
    for i in range(8):
        f = np.load(f"records/pairplan{i:02}.npz")
        x = np.load(f"records/pairtest{i:02}.npz")["truth"][1]
        q = np.load(f"records/refined{i:02}.npz")
        ix = f["ix"]
        v = 0.01 * f["dirs"][0]
        paths = np.load(f"records/paircal{i:02}.npz")["paths"]
        y = paths[:, :, np.arange(5), ix[:5]] @ C
        J = (y[:, 1] - y[:, 0]).T / (2 * AXIS)
        J[:, 3:] *= -1
        for z, actual in zip((x[0], q["truth"][0]), q["v"]):
            prv = z[:, np.arange(5), ix[:5]] @ C
            v, scale = correction(v, J, prv[0] - prv[1])
            np.testing.assert_allclose(v, actual, rtol=1e-6, atol=1e-10)
        base = compare(x[0], ix)
        for k, z, scale in zip((-1, 0, 1, 2), [x[1], x[0], *q["truth"]], [1, 1, *q["scale"]]):
            d = compare(z, ix)
            ratio = d[:3] / base[:3]
            rows.append(
                [
                    i,
                    k,
                    scale,
                    *d,
                    *ratio,
                    int(ratio[0] <= 0.1 and min(ratio[1:]) >= 0.5),
                    int(d[0] < 1.0e-6 and d[1] > 1.0e-4),
                ]
            )
    save(
        "refine",
        "panel iteration scale norm sixth future contrast separate flips decisions ratioP ratioS ratioF preserved tight",
        rows,
    )
    for k in (-1, 0, 1, 2):
        a = np.array([r for r in rows if r[1] == k])
        print(
            k,
            "medians P S F and ratios",
            np.median(a[:, [3, 4, 5, 10, 11, 12]], axis=0),
            "clips",
            np.sum(a[:, 2] < 1),
            "totals FP32 signs decisions preserved tight",
            a[:, [6, 7, 8, 9, 13, 14]].sum(0),
        )


if __name__ == "__main__":
    report()
