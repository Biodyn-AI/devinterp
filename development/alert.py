"""Frozen warning for blind pairs using the even part of calibration responses."""

import sys, itertools
import numpy as np
from scipy.stats import rankdata, spearmanr
from score import contrast, rms, rules, read, derivative, save

names = ["even", "odd", "early_even", "gain"]


def arm(center, path):
    z = contrast(path) - contrast(center)
    odd = (z[:, 1] - z[:, 0]) / 2
    even = (z[:, 1] + z[:, 0]) / 2
    J = derivative(path)
    B = J[-1, 16:]
    _, ix, T = next(v for v in rules(center, J) if v[0] == ("greedy", "double", 3))
    return (
        np.array(
            [
                rms(even[:, -1, 16:]),
                rms(odd[:, -1, 16:]),
                rms(even[:, 2, :16]),
                np.linalg.norm(B @ T),
            ]
        ),
        T,
        B,
        ix,
    )


def calibration(i):
    p = np.load(f"records/paircal{i:02}.npz")
    arms = [arm(p["ref"], x) for x in np.split(p["paths"], 2)]
    return rms(np.stack([v[0] for v in arms]), axis=0), arms, p["ref"]


def freeze():
    save("warning", "panel " + " ".join(names), [[i, *calibration(i)[0]] for i in range(8)])


def stats(proxy, error):
    a = rankdata(proxy)
    b = rankdata(error)
    a -= a.mean()
    b -= b.mean()
    k = np.argmax(error)
    corr = spearmanr(proxy, error).statistic
    p = np.mean(abs(np.array(list(itertools.permutations(a))) @ b) >= abs(a @ b))
    top = np.argsort(proxy)[-2:]
    share = np.sum(error[top] ** 2) / np.sum(error**2)
    return corr, p, share, spearmanr(np.delete(proxy, k), np.delete(error, k)).statistic, *top


def evaluate():
    Z = np.loadtxt("tables/warning.csv", delimiter=",", skiprows=1)[:, 1:]
    out = []
    rows = []
    for j, r in enumerate((0.04, 0.01)):
        for i in range(8):
            estimates, arms, center = calibration(i)
            np.testing.assert_array_equal(estimates, Z[i])
            x = np.load(f"records/pairtest{i:02}.npz")["truth"][j, 1]
            v = np.load(f"records/pairplan{i:02}.npz")["dirs"][1].reshape(2, 3)
            errors = []
            for w, raw, (_, T, B, ix) in zip(v, x, arms):
                y = contrast(raw[-1, 16:]) - contrast(center[-1, 16:])
                estimate = T @ read(raw[None], center, ix, "double")[0]
                errors.append([rms(y - B @ estimate), rms(y - B @ (r * w)), rms(y)])
            rows.append([i, r, *rms(np.array(errors), axis=0)])
        err = np.array(rows[-8:])[:, 2:]
        for name, z in zip(names, Z.T):
            out.append([r, name, *stats(z, err[:, 0]), spearmanr(z, err[:, 1]).statistic])
            print(*out[-1])
    save("warn_error", "panel radius error privileged signal", rows)
    save("warn_summary", "radius method rank p share deleted second first privileged_rank", out)


if __name__ == "__main__":
    {"freeze": freeze, "evaluate": evaluate}[sys.argv[1]]()
