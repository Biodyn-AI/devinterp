"""Supplementary known-time forecasts. Run with 'freeze' for calibration-only decisions."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from score import AXIS, READS, contrast, derivative, dirs, rms, rules, save

RADII = (0.04, 0.01)
PAIR_TIMES = ((0, 1), (0, 2), (1, 2))
HORIZONS = (4, 8, 24)
REFERENCE = "greedy3"


def forward_derivative(base, positive):
    """Uses the reference and the three positive-axis paths alone."""
    return np.moveaxis((contrast(positive) - contrast(base)) / AXIS, 0, -1)


def greedy_prefixes(base, jac):
    for (method, mode, k), ix, decoder in rules(base, jac):
        if method == "greedy" and mode == "double" and k in (2, 3):
            yield ix, decoder
            if k == 3:
                return


def best_pair(jac, target, times):
    """Search only in the calibration. np.indices enumerates lexicographically."""
    pairs = np.indices((16, 16)).reshape(2, -1).T
    A = jac[np.array(times), pairs]
    inverse = np.linalg.pinv(A)
    mapping = target @ inverse
    residual = np.linalg.norm(target - mapping @ A, axis=(1, 2))
    gain = np.linalg.norm(mapping, axis=(1, 2))
    i = np.lexsort((np.arange(len(A)), gain, residual))[0]
    return pairs[i], inverse[i]


def ratio(a, b):
    return a / b if b > 0 else np.nan


def designs(base, paths):
    central = derivative(paths)
    forward = forward_derivative(base, paths[:, 1])
    for jac, count in ((central, 7), (forward, 4)):
        prefixes = list(greedy_prefixes(base, jac))
        for horizon in HORIZONS:
            B = jac[READS.index(horizon), 16:]
            left, _, _ = np.linalg.svd(B, full_matrices=False)
            lead = left[:, :1]
            for ix, decoder in prefixes:
                k = len(ix)
                name = ("greedy" if count == 7 else "forward") + str(k)
                times = tuple(range(k))
                yield horizon, name, count, times, ix, decoder, B, B, jac
                if count == 7:
                    mean = np.broadcast_to(B.mean(axis=0), B.shape)
                    rank1 = lead @ (lead.T @ B)
                    yield horizon, f"mean{k}", count, times, ix, decoder, B, mean, jac
                    yield horizon, f"rank1_{k}", count, times, ix, decoder, B, rank1, jac
            if count == 7:
                for times in PAIR_TIMES:
                    ix, decoder = best_pair(jac, B, times)
                    name = "pair" + "".join(str(READS[t]) for t in times)
                    yield horizon, name, count, times, ix, decoder, B, B, jac


def design_rows(panel, plan):
    def pack(a):
        return " ".join(map(str, np.ravel(a)))

    for horizon, name, count, times, ix, decoder, B, target, jac in plan:
        A = jac[np.array(times), ix]
        mapping = target @ decoder
        sing = np.linalg.svd(B, compute_uv=False)
        yield (
            panel,
            horizon,
            name,
            count,
            pack([READS[t] for t in times]),
            pack(ix),
            pack(decoder),
            pack(mapping),
            np.linalg.cond(A),
            np.linalg.norm(mapping),
            ratio(rms(B - mapping @ A), rms(B)),
            ratio(sing[-1], np.linalg.norm(sing)),
            ratio(sing[0] ** 2, sing @ sing),
        )


def freeze():
    plans = []
    rows = []
    for i in range(16):
        with np.load(f"records/cal{i:02}.npz") as p:
            b = p["ref"]
            plan = list(designs(b, p["paths"]))
        rows.extend(design_rows(i, plan))
        plans.append((b, plan))
    dest = Path("tables/extra_design.csv")
    fields = (
        "panel horizon method paths times probes decoder forecast_map cond gain "
        "linear_relative two_row_floor lead_share"
    )
    if dest.exists():
        with dest.open() as f:
            if list(csv.reader(f)) != [fields.split()] + [list(map(str, row)) for row in rows]:
                raise ValueError(f"Calibration design differs from {dest}")
    else:
        save("extra_design", fields, rows)
    return plans


def evaluate(panel, base, plan, test):
    np.testing.assert_array_equal(test["ref"], base)
    np.testing.assert_allclose(test["dirs"], dirs(panel), rtol=1e-12, atol=1e-14)
    for radius, paths in zip(RADII, test["truth"], strict=True):
        for horizon, name, count, times, ix, decoder, B, target, jac in plan:
            t = np.array(times)
            h = READS.index(horizon)
            obs = contrast(paths[:, t, ix]) - contrast(base[t, ix])
            response = contrast(paths[:, h, 16:]) - contrast(base[h, 16:])
            prediction = (obs @ decoder.T) @ target.T
            common = response.mean(axis=1, keepdims=True)
            share = ratio(rms(common) ** 2, rms(response) ** 2)
            centered = prediction - prediction.mean(axis=1, keepdims=True)
            if name.startswith("mean"):
                centered.fill(0.0)
            for view, y, estimate in [
                ("all", response, prediction),
                ("centered", response - common, centered),
            ]:
                error = rms(y - estimate)
                yield (
                    panel,
                    horizon,
                    name,
                    view,
                    radius,
                    rms(y),
                    error,
                    ratio(error, rms(y)),
                    share,
                )


def summarize(rows):
    groups = defaultdict(list)
    for i, h, name, view, r, *v in rows:
        group = groups[h, name, view, r]
        assert len(group) == i
        group.append(v)
    sample = np.random.default_rng(140462).integers(16, size=(25000, 16))
    for (h, name, view, r), values in groups.items():
        signal, error, relative, share = np.array(values).T
        baseline = np.array(groups[h, REFERENCE, view, r])[:, 1]
        big, small = [np.array(groups[h, name, view, rate])[:, 1] for rate in RADII]
        slope = (
            np.median(np.log(big / small) / np.log(4))
            if np.all((big > 0) & (small > 0))
            else np.nan
        )
        den = rms(baseline[sample], 1)
        ci = (
            np.quantile(rms(error[sample], 1) / den, [0.025, 0.975])
            if np.all(den > 0)
            else (np.nan, np.nan)
        )
        yield (
            h,
            name,
            view,
            r,
            rms(signal),
            rms(error),
            ratio(rms(error), rms(signal)),
            np.median(relative),
            slope,
            np.median(share),
            int(np.sum(baseline < error)),
            ratio(rms(error), rms(baseline)),
            *ci,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=["freeze", "report"], default="report")
    action = parser.parse_args().action
    plans = freeze()
    if action == "freeze":
        return
    rows = []
    for i, (base, plan) in enumerate(plans):
        with np.load(f"records/test{i:02}.npz") as t:
            rows.extend(evaluate(i, base, plan, t))
    save(
        "extra_panels", "panel horizon method view radius signal error relative common_share", rows
    )
    summary = list(summarize(rows))
    save(
        "extra_summary",
        "horizon method view radius signal error relative median_relative "
        "median_slope median_common_share greedy3_wins ratio_vs_three lo hi",
        summary,
    )
    for h, name, view, r, *v in summary:
        if h == 24 and r == 0.01:
            print(
                name,
                view,
                "median relative, slope, greedy3 wins, ratio, CI",
                np.round([v[3], v[4], *v[6:]], 5),
            )


if __name__ == "__main__":
    main()
