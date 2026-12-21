"""Simulate only the measurement window, save forecasts, then score full training."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from forecast import (
    BETA, COUPLING, CUBIC, DELTA, LOW, HIGH, block_log, counts, invert,
    mean_clock, rate_table, schedule_clock,
)

RUNS = 768
SCALES = (64, 256)
WINDOWS = (1, 4, 16)
FAMILIES = ("variable", "race")
SHIFTS = np.array([-.04, 0, .04])
NOISE = .01


def direct(factors, draws, readings=()):
    """Independent simultaneous updates. With readings, stop at the final probe."""
    a, b, p, q = (z.copy() for z in np.moveaxis(factors, -1, 0))
    x = a * b * p * q
    monitor = {0: x} if 0 in readings else {}
    first = np.zeros(x.shape, dtype=np.int32)
    assert np.all(x < DELTA)
    for t, draw in enumerate(draws, 1):
        direction = BETA + COUPLING * (x.sum(axis=1, keepdims=True) - x) - x - CUBIC * x ** 3
        step = (LOW + (HIGH - LOW) * draw) * direction
        a, b, p, q = (a + step * b * p * q, b + step * a * p * q,
                      p + step * a * b * q, q + step * a * b * p)
        x = a * b * p * q
        if readings:
            if t in readings:
                monitor[t] = x
                if len(monitor) == len(readings):
                    return monitor
        else:
            first[(x >= DELTA) & (first == 0)] = t
            if np.all(first):
                return first
    raise ValueError("insufficient steps")


def panel(family, scale):
    seed = np.random.SeedSequence([2026121884, FAMILIES.index(family), scale])
    rng, future, sensor = map(np.random.default_rng, seed.spawn(3))
    shape = (RUNS, 3)
    if family == "race":
        p = rng.uniform(.94, 1.06, shape)
        q = 1 / p
        budget = np.broadcast_to(scale + np.sqrt(scale) * SHIFTS, shape)
    else:
        p, q = rng.uniform(.92, 1.08, (2, *shape))
        budget = scale * rng.uniform(.6, 1.2, shape)
    # Each triplet has one balanced, one zero and one intermediate pair.
    imbalance = rng.permuted(np.column_stack([np.zeros(RUNS), np.ones(RUNS),
                                              rng.uniform(0, 1, RUNS)]), axis=1)
    w = np.sqrt(DELTA / (p * q)) * np.exp(-budget)
    factors = np.stack([w * (1 - imbalance), w * (1 + imbalance), p, q], axis=-1)
    draws = future.integers(2, size=(128 * scale, *shape), dtype=np.uint8)
    return factors, draws, sensor


def public_predictions(x, length, prefix):
    """The public input includes the continuation only for pathwise forecasts."""
    y = (x[0], x[length], x[2 * length])
    logged = prefix[:2 * length + 1]
    p, b = invert(y, logged, length)
    pb, bb = invert(y, logged, length, "balanced")
    pz, bz = invert(y, logged, length, "zero")
    start = length // 2
    late = (x[start], x[5 * length // 4], x[2 * length])
    pl, bl = invert(late, logged[start:] - logged[start], 3 * length // 4)
    bl += .5 * block_log(pl, logged[start], start)
    slope = np.log(y[2] / y[1]) / length
    assert np.all(slope > 0)

    return dict(
        product=p, budget=b,
        mean=mean_clock(p, b, logged),
        slope=length + np.log(DELTA / y[1]) / slope,
        known=schedule_clock(p, b, prefix),
        constant=schedule_clock(p, b, prefix, interactions=False),
        balanced=schedule_clock(pb, bb, prefix),
        midpoint=schedule_clock(np.sqrt(pb * pz), .5 * (bb + bz), prefix),
        delayed=schedule_clock(pl, bl, prefix),
    )


def predict(family, scale):
    factors, draws, sensor = panel(family, scale)
    prefix = counts(draws)
    lengths = [m * int(np.sqrt(scale)) for m in WINDOWS]
    readings = sorted({t for h in lengths for t in (0, h // 2, h, 5 * h // 4, 2 * h)})
    x = direct(factors, draws[:max(readings)], readings)
    assert max(np.max(v) for v in x.values()) < 1e-12
    noisy = {t: y * np.exp(sensor.uniform(-NOISE, NOISE, y.shape)) for t, y in x.items()}
    # Save the public measurements. The two oracle controls alone see these labels.
    saved = {f"x_{t}": y for t, y in noisy.items()}
    p = factors[..., 2] * factors[..., 3]
    b = .5 * np.log(DELTA / p) - np.log(factors[..., :2].mean(axis=-1))
    saved.update(oracle=schedule_clock(p, b, prefix), product_true=p, budget_true=b)
    for m, length in zip(WINDOWS, lengths):
        forecasts = public_predictions(noisy, length, prefix)
        forecasts["mean_oracle"] = mean_clock(p, b, prefix[:2 * length + 1])
        saved.update({f"{name}_{m}": y for name, y in forecasts.items()})
    np.savez_compressed(f"pred_{family}_{scale}.npz", **saved)


def offsets(directions):
    """Directional clock at a three-way tie. Compute by sorting budget shifts."""
    mean = rate_table(np.ones((1, 3)))[:, 0, 0].mean(axis=1)
    order = np.argsort(directions)
    gaps = np.diff(np.sort(directions), prepend=0)
    ordered_times = np.cumsum(gaps / mean, axis=1)
    return np.take_along_axis(ordered_times, np.argsort(order), axis=1)


def agreement(x, y):
    return np.mean(np.all((x == x.min(axis=1, keepdims=True))
                          == (y == y.min(axis=1, keepdims=True)), axis=1))


def summarize(x):
    return {"mae": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x)))}


def limit():
    """Unfitted critical-window law, independent of all held-out draws."""
    rng = np.random.default_rng(128164388)
    h = np.log1p(BETA * np.array([LOW, HIGH]))
    shape = (300000, 3)
    shifts = SHIFTS - rng.standard_normal(shape) * h.std() / np.sqrt(h.mean())
    truth = offsets(shifts)
    perturbation = np.diff(rng.uniform(-NOISE, NOISE, (2, *shape)), axis=0)[0]
    rows = {}
    for m in WINDOWS:
        change = perturbation / (2 * m * h.mean())
        forecasts = dict(mean=offsets(SHIFTS - change), known=offsets(shifts - change))
        rows[m] = {}
        for name, times in forecasts.items():
            rows[m][name] = dict(**summarize(np.abs(times - truth).mean(axis=1)),
                                 first=agreement(times, truth))
    Path("limit.json").write_text(json.dumps(rows, indent=2) + "\n")


def evaluate(family, scale):
    factors, draws, _ = panel(family, scale)
    actual = direct(factors, draws)
    np.save(f"actual_{family}_{scale}.npy", actual)
    summary = {}
    with np.load(f"pred_{family}_{scale}.npz") as pred:
        for m in WINDOWS:
            def at(key):
                return pred["oracle" if key == "oracle" else f"{key}_{m}"]

            row = dict(median=float(np.median(actual)),
                       product_mae=np.abs(at("product") - pred["product_true"]).mean(),
                       budget_mae=np.abs(at("budget") - pred["budget_true"]).mean())
            base = np.abs(at("known") - actual).mean(axis=1)
            for key in ("known", "oracle", "slope", "constant", "balanced", "midpoint",
                        "delayed", "mean", "mean_oracle"):
                errors = np.abs(at(key) - actual).mean(axis=1)
                row[key] = dict(**summarize(errors), first=agreement(at(key), actual),
                                difference=summarize(errors - base))
            summary[m] = row
    return summary


def verify(filename):
    for line in Path(filename).read_text().splitlines():
        checksum, name = line.split()
        assert checksum == hashlib.sha256(Path(name).read_bytes()).hexdigest(), name


if __name__ == "__main__":
    verify("design.sha256")
    if sys.argv[1:] == ["predict"]:
        limit()
        for family in FAMILIES:
            for scale in SCALES:
                predict(family, scale)
    elif sys.argv[1:] == ["score"]:
        verify("predictions.sha256")
        rows = {f"{family}_{scale}": evaluate(family, scale)
                for family in FAMILIES for scale in SCALES}
        Path("scores.json").write_text(json.dumps(rows, indent=2) + "\n")
    else:
        raise SystemExit("use predict or score")
