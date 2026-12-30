"""Calibrated linear decoder for normalized reweighting in an earlier batch."""

import csv, sys
import numpy as np
from collections import defaultdict
from history import C, AXIS, dirs, READS
from scipy.stats import spearmanr


def save(name, field, rows):
    with open(f"tables/{name}.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(field.split())
        writer.writerows(rows)


def rms(x, axis=None):
    return np.sqrt(np.mean(x * x, axis=axis))


def contrast(x):
    return x @ C


def derivative(p):
    z = contrast(p)
    return np.moveaxis((z[:, 1] - z[:, 0]) / (2 * AXIS), 0, -1)


def spread(b, mode):
    def ulp(x):
        return np.spacing(np.abs(x).astype("f")).astype(float)

    if mode == "double":
        return np.ones(b.shape[:-1])
    if mode == "contrast":
        return ulp(contrast(b)) / np.sqrt(6)
    return np.linalg.norm(ulp(b) * C, axis=-1) / np.sqrt(6)


def read(x, b, ix, mode):
    xx = x[:, np.arange(len(ix)), ix]
    bb = b[np.arange(len(ix)), ix]

    def fp(v):
        return v.astype("f").astype(float)

    if mode == "double":
        return contrast(xx) - contrast(bb)
    if mode == "contrast":
        return fp(contrast(xx)) - fp(contrast(bb))
    if mode == "separate":
        return contrast(fp(xx)) - contrast(fp(bb))
    raise ValueError(mode)


def rules(b, J):
    # For post-threshold choices, use a small relative floor and finite posterior variance.
    B = J[-1, 16:]
    for mode in ("double", "contrast", "separate"):
        noise = spread(b, mode)
        for method in (
            ("greedy", "static", "rotation") if mode == "double" else ("greedy", "weighted")
        ):
            scale = noise if method == "weighted" else np.ones_like(noise)
            # Added rows for ordinary designs use a scale-free 1e-6 damping relative to largest row.
            penalty = (
                np.sqrt(3) / 0.01
                if method == "weighted"
                else 1.0e-6 * np.linalg.norm(J[:5, :16], axis=-1).max()
            )
            D = np.empty((0, 3))
            selected = []
            for j in range(5):
                probes = J[j, :16] / scale[j, :16, None]
                if method == "static":
                    ix = 0
                elif method == "rotation":
                    ix = j
                elif j < 3:
                    gain = np.linalg.norm(probes @ (np.eye(3) - np.linalg.pinv(D) @ D), axis=-1)
                    ix = int(np.argmax(gain))
                else:
                    _, sing, V = np.linalg.svd(D, full_matrices=False)
                    P = V.T @ ((1 / (sing**2 + penalty**2))[:, None] * V)
                    R = probes @ P
                    gain = np.sum((R @ B.T) ** 2, axis=1) / (1 + np.sum(R * probes, axis=1))
                    ix = int(np.argmax(gain))
                selected.append(ix)
                D = np.vstack([D, probes[ix]])
                k = j + 1
                den = scale[np.arange(k), selected]
                if method == "weighted":
                    T = np.linalg.pinv(np.vstack([D, penalty * np.eye(3)]))[:, :k] / den
                else:
                    T = np.linalg.pinv(D)
                yield (method, mode, k), np.array(selected), T


def designs():
    for i in range(16):
        p = np.load(f"records/cal{i:02}.npz")
        for key, ix, T in rules(p["ref"], derivative(p["paths"])):
            yield i, *key, " ".join(map(str, ix)), " ".join(map(str, T.ravel()))


def freeze():
    save("forecast", "panel method mode k probes coefficients", designs())


def run(i):
    p = np.load(f"records/cal{i:02}.npz")
    t = np.load(f"records/test{i:02}.npz")
    b = p["ref"]
    np.testing.assert_array_equal(t["ref"], b)
    np.testing.assert_allclose(t["dirs"], dirs(i), rtol=1e-12, atol=1e-14)
    J = derivative(p["paths"])
    B = J[-1, 16:]
    for j, r in enumerate((0.04, 0.01)):
        u = r * t["dirs"]
        x = t["truth"][j]
        y = contrast(x[:, -1, 16:])
        base = contrast(b[-1, 16:])
        ref = y - base
        changes = np.sum(np.sign(y) != np.sign(base))

        def row(method, mode, k, err, state=np.nan, gamma=np.nan, condition=np.nan):
            return (
                i,
                method,
                mode,
                k,
                r,
                rms(ref),
                rms(err),
                rms(err) / rms(ref),
                state,
                gamma,
                condition,
                changes,
                np.sum(np.sign(y - err) != np.sign(y)),
            )

        yield row("zero", "double", 0, ref)
        yield row("known", "double", 0, ref - u @ B.T)
        for key, ix, T in rules(b, J):
            method, mode, k = key
            z = read(x, b, ix, mode)
            if method == "greedy" and mode == "double":
                yield row("carry", mode, k, ref - z[:, -1, None])
            uhat = z @ T.T
            A = J[np.arange(k), ix]
            yield row(
                *key,
                ref - uhat @ B.T,
                rms(uhat - u) / rms(u),
                rms(B - B @ T @ A) / rms(B),
                np.linalg.cond(A),
            )


def report():
    with open("tables/forecast.csv") as f:
        assert list(csv.reader(f))[1:] == [list(map(str, row)) for row in designs()]
    rows = [row for i in range(16) for row in run(i)]
    save(
        "panels",
        "panel method mode k radius signal error ratio hidden linear condition flips misses",
        rows,
    )
    groups = defaultdict(list)
    for i, method, mode, k, r, *v in rows:
        groups[method, mode, k, r].append(v)
    summary = []
    all_i = np.arange(16)
    strata = {
        "all": all_i,
        "fixed": all_i[:8],
        "changed": all_i[8:],
        "late": all_i[all_i // 2 % 2 == 0],
        "early": all_i[all_i // 2 % 2 == 1],
        "business": all_i[::2],
        "nature": all_i[1::2],
    }
    for group, idx in strata.items():
        for key, v in groups.items():
            method, mode, k, r = key
            a = np.array(v)[idx]
            v2 = np.array(groups["greedy", "double", 2, r])[idx]
            s, e, relative, state, gamma, cond, flips, miss = a.T
            large = np.array(groups[method, mode, k, 0.04])[idx, 1]
            small = np.array(groups[method, mode, k, 0.01])[idx, 1]
            slope = np.log(large / small) / np.log(4)
            rec = (
                group,
                *key,
                len(a),
                rms(s),
                rms(e),
                rms(e) / rms(s),
                np.median(relative),
                np.median(e),
                np.median(state),
                np.median(slope),
                sum(e < v2[:, 1]),
                sum(relative < 0.10),
                np.median(gamma),
                np.median(cond),
                int(sum(flips)),
                int(sum(miss)),
            )
            summary.append(rec)
            if (
                group == "all"
                and r == 0.01
                and (method == "greedy" and mode == "double" or k == 3 or k == 0)
            ):
                print(
                    *key,
                    "resp",
                    round(rec[6], 7),
                    "RMSE",
                    round(rec[7], 7),
                    "ratio med abs state slope wins pass",
                    np.round(rec[8:15], 5),
                )
    save(
        "summary",
        "group method mode k radius n signal error ratio medrel mederr state slope wins pass linear cond flips misses",
        summary,
    )
    rng = np.random.default_rng(140461)
    ix = rng.integers(16, size=(25000, 16))

    def select(k, j=1, r=0.01):
        return np.array(groups["greedy", "double", k, r])[:, j]

    out = []
    for k in (2, 3, 5):
        e = select(k)
        stats = [
            np.median(select(k, 2)[ix], axis=1),
            np.median((np.log(select(k, 1, 0.04) / e) / np.log(4))[ix], axis=1),
            rms(e[ix], 1) / rms(select(2)[ix], 1),
        ]
        out.append((k, *np.quantile(stats, [0.025, 0.975], axis=1).T.ravel()))
    save("bootstrap", "k rel_lo rel_hi slope_lo slope_hi pooled_vs_two_lo pooled_vs_two_hi", out)
    print("two-reading gamma vs relative", spearmanr(select(2, 4), select(2, 2)).statistic)


if __name__ == "__main__":
    {"freeze": freeze, "report": report}[sys.argv[1]]()
