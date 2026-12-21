"""Small deterministic tests. No holdout seeds or checkpoint generators."""
import unittest

import numpy as np

from forecast import (
    BETA, DELTA, HIGH, LOW, PMAX, PMIN, counts, invert, mean_clock,
    rate_table, ratio_log, schedule_clock,
)


class InverseTest(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[.9, 1.0, 1.1], [1.01, .98, 1.1]])
        self.u = np.array([[.001, .2, .5], [.9, .4, .2]]) * 1e-110
        self.v = self.u * [[0, 1, .2], [.98, .5, 1]]
        self.steps = np.random.default_rng(4332).integers(2, size=(2400, 2, 3))
        self.prefix = counts(self.steps)

    def test_exact_from_irregular_gains(self):
        for spacing in (1, 3, 110, 1200):
            x = [self.u - self.v]
            for t in (spacing, 2 * spacing):
                gains = np.where(self.steps[:t], HIGH, LOW)
                a = np.prod((1 + gains * BETA * self.p) ** 2, axis=0)
                d = np.prod((1 - gains * BETA * self.p) ** 2, axis=0)
                x.append(a * self.u - d * self.v)
            product, budget = invert(x, self.prefix, spacing)
            np.testing.assert_allclose(product, self.p, rtol=2e-10)
            np.testing.assert_allclose(budget, .5 * np.log(DELTA / self.u), atol=1e-9)

    def test_ratio_monotone_even_for_infeasible_readings(self):
        for spacing in (1, 8, 200):
            for z in (0, .1, .5, .99, 2):
                previous = -np.inf
                for p in np.linspace(PMIN, PMAX, 65):
                    current = ratio_log(p, z, self.prefix, spacing)
                    self.assertTrue((current > previous).all())
                    previous = current

    def test_no_negative_budget_from_tiny_noisy_signals(self):
        # The noisy initial observation overshoots x(L) on purpose.
        p, b = invert([self.u * 1.001, self.u, self.u * .99], self.prefix, 1)
        np.testing.assert_allclose(p, PMIN)
        self.assertTrue((b > 100).all())


class ClockTest(unittest.TestCase):
    def test_tied_clocks_and_stage_change(self):
        p = np.ones((1, 3))
        h = rate_table(p).mean(axis=-1)
        budget = np.array([[2, 2, 3]]) * h[0, 0, 0]
        np.testing.assert_allclose(mean_clock(p, budget),
                                   [[2, 2, 2 + h[0, 0, 0] / h[2, 0, 0]]])

    def test_binary_search_matches_naive_recurrence(self):
        rng = np.random.default_rng(48)
        steps = rng.integers(2, size=(3000, 9, 3))
        p = rng.uniform(PMIN, PMAX, (9, 3))
        remaining = rng.uniform(1, 8, (9, 3))
        expected = np.zeros_like(remaining, dtype=int)
        forecast = schedule_clock(p, remaining, counts(steps))
        table = rate_table(p)
        for t, draw in enumerate(steps, 1):
            stage = (expected > 0).sum(axis=1)
            if np.all(stage == 3):
                break
            rates = table[np.minimum(stage, 2)[:, None], np.arange(9)[:, None],
                          np.arange(3), draw]
            remaining -= rates
            expected[(expected == 0) & (remaining <= 0)] = t
        np.testing.assert_array_equal(expected, forecast)


if __name__ == "__main__":
    unittest.main()
