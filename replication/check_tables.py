"""Recalculate selected reported results directly from saved study arrays."""
from pathlib import Path
import csv
import json

import numpy as np


ROOT = Path(__file__).resolve().parent


def partial_maps():
    # Empirical CRPS equals E|X−y| − E|X−X'|/2 for independent forecast draws.
    folder = ROOT / "partial"
    with (folder / "ensemble_pooled.csv").open() as stream:
        scores = [row for row in csv.DictReader(stream)
                  if row["metric"] == "crps" and row["reference"] == "oracle"]
    for row in scores:
        crps, brier = [], []
        for n in (4, 6):
            with np.load(folder / f"q{n}_forecasts.npz") as forecasts:
                x = forecasts[row["method"]].astype(float)
            with np.load(folder / f"q{n}_outcomes.npz") as outcomes:
                y = outcomes["outcomes"]
            crps.append(abs(x[:, :, None] - y[:, None]).mean()
                        - 0.5 * abs(x[:, :, None] - x[:, None]).mean())
            i, j = np.triu_indices(n, 1)
            p = (x[..., i] <= x[..., j]).mean(axis=1, keepdims=True)
            brier.append(((p - (y[..., i] <= y[..., j]))**2).mean())
        np.testing.assert_allclose(np.mean(crps), float(row["value"]), atol=1e-12, rtol=0)
        print(f'{row["method"]}: CRPS {np.mean(crps):.5f}, pair Brier {np.mean(brier):.5f}')


def branches():
    # Only the m=16 forecasts appear in the main three-branch table.
    for stem, expected in {
        "variable_64": (6.52, 119.09, 23.05), "variable_256": (9.58, 504.91, 44.97),
        "race_64": (5.63, 7.38, 25.57), "race_256": (9.92, 16.73, 48.93),
    }.items():
        y = np.load(ROOT / "branches" / f"actual_{stem}.npy")
        with np.load(ROOT / "branches" / f"pred_{stem}.npz") as f:
            errors = [abs(f[k] - y).mean() for k in ("known_16", "constant_16", "mean_16")]
        np.testing.assert_allclose(errors, expected, atol=.005, rtol=0)
        print(stem, "mean absolute error (known, fixed, law)", np.round(errors, 2))


def adamw():
    counts = np.zeros(5, dtype=int)
    folder = ROOT / "adamw"
    with np.load(folder / "actual.npz") as actual, np.load(folder / "predictions.npz") as predictions:
        for cell, observed in actual.items():
            forecasts = [predictions[cell + "_" + k] for k in ("nominal", "static", "replay")]
            correct = np.sign(np.diff(forecasts, axis=-1)) == np.sign(np.diff(observed, axis=-1))
            same, buffers, replay = correct[..., 0]
            counts += [same.size, same.sum(), buffers.sum(), replay.sum(), (~same & replay).sum()]
            errors = np.sqrt(np.mean((forecasts - observed)**2, axis=(1, 2)))
            print(cell, "RMSE (unchanged, buffers, replay)", np.round(errors, 3))
    np.testing.assert_array_equal(counts, [1920, 1850, 1882, 1918, 69])
    print("AdamW reversals detected", counts[-1], "of", counts[0] - counts[1])


def steering():
    for dataset, expected in (("digits", [48, 45, 39, 0]), ("kana", [24, 0, 0, 96])):
        # Index 0 is the five-step method. Group four classes into each task.
        shards = sorted((ROOT / "behavior").glob(f"outcomes-{dataset}-*.npz"))
        panels = []
        for shard in shards:
            with np.load(shard) as archive:
                panels.append(archive["test"][:, 0, :, :, 0, :])
        accuracy = np.concatenate(panels).reshape(-1, 2, 57, 2, 4).mean(-1)
        passed = np.lib.stride_tricks.sliding_window_view(accuracy, 5, axis=2).min(-1) >= .8
        dates = np.where(passed.any(axis=2), 4 * (passed.argmax(axis=2) + 4), 225)
        gaps = np.stack((dates[:, 0, 1] - dates[:, 0, 0],
                         dates[:, 1, 0] - dates[:, 1, 1]), axis=-1)
        valid = (dates < 225).all(axis=(1, 2))
        counts = [len(dates), (valid & (gaps.min(-1) > 0)).sum(),
                  (valid & (gaps.min(-1) >= 20)).sum(), (dates == 225).sum()]
        np.testing.assert_array_equal(counts, expected)
        print(dataset, "starts, reversals, leads ≥20, missed dates", np.array(counts))


def attention():
    # Only summary scores are available here. Check transcription, not raw predictions.
    scores = json.loads((ROOT / "attention/forecast_scores.json").read_text())
    matches = [round(scores[rate]["midpoint"]["same_as_exhaustive"] * 192)
               for rate in ("0.01", "0.06")]
    np.testing.assert_array_equal(matches, [192, 185])
    print("Monitor matches (reported fractions × 192)", matches)


if __name__ == "__main__":
    partial_maps()
    branches()
    adamw()
    steering()
    attention()
