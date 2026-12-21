"""Recount the gaps and orders in Sections 5.3–5.5 and Appendix K."""
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PREFIX = ROOT / "prefix"


def times(accuracy):
    """First time a third consecutive score reaches 85% or more."""
    windows = np.lib.stride_tricks.sliding_window_view(accuracy, 3, axis=-2)
    passed = windows.min(axis=-1) >= 0.85
    # The historical reference contains two misses, scored one grid step past 168.
    # Checks begin at update 32, so the first window ends at update 40.
    return np.where(passed.any(axis=-2), 40 + 4 * passed.argmax(axis=-2), 172)


def gaps(dates):
    first, second = np.triu_indices(dates.shape[-1], k=1)
    return dates[..., second] - dates[..., first]


def check_errors(dates, forecasts, expected):
    # A common historical mean for every task predicts a zero gap for every pair.
    observed = gaps(dates)
    errors = [np.sqrt(np.mean(residual**2)) for residual in (observed, observed - gaps(forecasts))]
    np.testing.assert_allclose(errors, expected, rtol=0, atol=0.005)
    print("Gap RMSE in updates, historical mean and four readings", np.round(errors, 2))


def check_counts(matches, expected):
    complete = matches.all(axis=-1)
    counts = (matches.sum(), matches.size, complete.sum(), complete.size)
    np.testing.assert_array_equal(counts, expected)
    print(f"Pair agreement {counts[0]}/{counts[1]}, complete orders {counts[2]}/{counts[3]}")


def check_disagreements(first, second, expected):
    """Count complete orders, strict reversals, and changes involving only ties."""
    identical = (first == second).all(axis=-1)
    reversed_pair = (first * second < 0).any(axis=-1)
    tie_change = ~(identical | reversed_pair)
    counts = [int(mask.sum()) for mask in (identical, reversed_pair, tie_change)]
    np.testing.assert_array_equal(counts, expected)
    print("Same order, any reversal, ties only", counts)
    return reversed_pair


def check_table(dates, forecasts, names):
    # Table 5 uses the same four tasks for every method, with two futures per start.
    for name, target in {"prior": 18.07, "index_prior": 17.98, "line": 51.08,
                         "total_tree": 18.64, "latest": 14.83, "relative": 14.75,
                         "pooled_tree": 14.94}.items():
        errors = forecasts[:, names.index(name), None] - dates
        rms = np.sqrt(np.mean(gaps(errors)**2))
        np.testing.assert_allclose(rms, target, atol=.005, rtol=0)


def check_brier(dates, predictions, residuals, historical):
    # A joint draw preserves the dependence of the four dates within one run.
    sample = np.clip(np.rint((predictions[:, None] + residuals) / 4) * 4, 40, 172)
    outcomes = np.sign(gaps(dates))[..., None] == [-1, 0, 1]

    def score(draws):
        frequencies = (np.sign(gaps(draws))[..., None] == [-1, 0, 1]).mean(axis=1)
        return ((frequencies[:, None] - outcomes)**2).sum(axis=-1).mean(axis=(1, 2))

    before = score(historical[None])
    after = score(sample)
    change = before - after
    indices = np.random.default_rng(9073217).integers(len(dates), size=(10000, len(dates)))
    interval = np.quantile(change[indices].mean(axis=1), [.025, .975])
    np.testing.assert_allclose([before.mean(), after.mean(), change.mean(), *interval],
                               [.583, .474, .109, .084, .133], atol=.0005, rtol=0)
    print("Three-category Brier scores", before.mean(), after.mean())


def check_branch_orders():
    base = ROOT / "branches"
    for regime, expected in (("variable", [765, 762, 754]), ("race", [651, 649, 236])):
        observed = np.sign(gaps(np.load(base / f"actual_{regime}_256.npy").astype(float)))
        with np.load(base / f"pred_{regime}_256.npz") as forecasts:
            counts = [int((np.sign(gaps(forecasts[key].astype(float))) == observed).all(-1).sum())
                      for key in ("known_16", "constant_16", "mean_16")]
        np.testing.assert_array_equal(counts, expected)
        print(regime, "complete orders in Appendix K", counts)


if __name__ == "__main__":
    with np.load(PREFIX / "out-2.npz") as runs, np.load(PREFIX / "frozen.npz") as frozen:
        dates = times(runs["curves"][..., 0, :])
        names = frozen["methods"].tolist()
        latest = names.index("latest")
        point = frozen["point"][:len(dates)]
        predictions = point[:, latest]
        check_table(dates, point, names)
        with np.load(PREFIX / "donors.npz") as donors:
            historical = times(donors["curves"][..., 0, :])
            np.testing.assert_equal((historical == 172).sum(), 2)
            np.testing.assert_equal((dates == 172).sum(), 0)
            check_brier(dates, predictions, frozen["residual"][:, latest], historical)
    with np.load(PREFIX / "logs-2.npz") as log:
        losses = log["logs"][:, -1] / 100
    jitter = np.random.default_rng(7992).uniform(-.001, .001, size=losses.shape)
    for ordering, expected in ((losses, 23), (losses + jitter, 24)):
        matches = np.sign(gaps(dates)) == np.sign(gaps(ordering))[:, None]
        np.testing.assert_equal(matches.all(-1).sum(), expected)
    check_branch_orders()
    check_errors(dates, predictions[:, None], [18.07, 14.83])
    # Round dates before taking differences. A tie must match a tie.
    orders = np.sign(gaps(dates))
    forecast_orders = np.sign(gaps(np.rint(predictions / 4)))
    check_counts(orders == forecast_orders[:, None], [891, 1536, 19, 256])
    check_counts(orders[:, 0] == orders[:, 1], [524, 768, 15, 128])
    check_disagreements(orders[:, 0], orders[:, 1], [15, 73, 40])

    with np.load(ROOT / "crossed/scores.npz") as runs, np.load(ROOT / "crossed/forecast.npz") as frozen:
        dates = times(runs["accuracy"])
        np.testing.assert_equal((dates == 172).sum(), 0)
        check_errors(dates, frozen["dates"][:, None, None], [18.85, 15.88])
    orders = np.sign(gaps(dates))
    reversals = check_disagreements(orders[:, :, 0], orders[:, :, 1], [43, 93, 56])
    np.testing.assert_equal(reversals.any(axis=1).sum(), 62)
    example = dates[0, 0][:, [0, 2]]
    np.testing.assert_array_equal(example, [[104, 108], [108, 92]])
    print("First checkpoint, first training run, gaps on the two panels", example[:, 1] - example[:, 0])
