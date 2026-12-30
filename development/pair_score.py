"""History-level near-collision scores for frozen pairs, with rounded sensitivity."""

from score import rms, save
from pair import freeze, C, RADII
import numpy as np


def measures(x, ix, pred):
    xx = x @ C
    gap = xx[0] - xx[1]
    obs = gap[np.arange(6), ix]
    fut = gap[-1, 16:]
    prefix = rms(obs[:5])
    sixth = abs(obs[5])
    target = rms(fut)
    noise = np.linalg.norm(obs[:5]) / 2
    return np.array(
        [
            prefix,
            sixth,
            target,
            prefix / target,
            rms(fut - pred[6:]) / target,
            abs(pred[5] - obs[5]),
            float(obs[5] * pred[5] > 0),
            noise,
            target / 2,
            sixth / (2 * noise),
            rms(fut - fut.mean()),
        ]
    )


def report():
    rows = []
    for i in range(8):
        f = np.load(f"records/pairplan{i:02}.npz")
        for k, v in freeze(i).items():
            np.testing.assert_allclose(v, f[k], rtol=1e-6, atol=1e-8)
        a = np.load(f"records/pairtest{i:02}.npz")
        np.testing.assert_array_equal(a["ref"], np.load(f"records/paircal{i:02}.npz")["ref"])
        assert a["truth"].shape == (2, 2, 2, 7, 32, 4)
        for k, design in enumerate(("matched", "blind")):
            for mode in ("double", "separate"):
                m = []
                for j, r in enumerate(RADII):
                    x = a["truth"][j, k]
                    if mode == "separate":
                        x = x.astype("f").astype(float)
                    m.append(measures(x, f["ix"], r * f["gap"][k]))
                with np.errstate(divide="ignore", invalid="ignore"):
                    slopes = np.log(m[0][:3] / m[1][:3]) / np.log(4)
                for r, z in zip(RADII, m):
                    rows.append((i, design, mode, r, *z, *slopes))
    save(
        "joint",
        "panel design mode r prefix sixth future ratio rel sixth_error right noise lower sep_factor centered_gap slopeP slopeS slopeF",
        rows,
    )
    for mode in ("double", "separate"):
        for r in RADII:

            def sel(d):
                return np.array([row[4:] for row in rows if row[1:4] == (d, mode, r)])

            m, b = sel("matched"), sel("blind")
            for name, z in [("matched", m), ("blind", b)]:
                print(mode, r, name, "medians", *[format(v, ".5g") for v in np.median(z, axis=0)])
                print(
                    "sixth larger",
                    sum(z[:, 1] > z[:, 0]),
                    "exceeds full prefix norm",
                    sum(z[:, 9] > 1),
                    "right sign",
                    sum(z[:, 6]),
                    "relative<.1",
                    sum(z[:, 4] < 0.1),
                )
            print("matched lower prefix/future ratio", sum(m[:, 3] < b[:, 3]))


if __name__ == "__main__":
    report()
