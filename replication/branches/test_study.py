"""Cross-check the reference dynamics on a tiny independent problem."""
import unittest
import numpy as np

from forecast import BETA, COUPLING, CUBIC, DELTA, LOW, HIGH, rate_table
from study import direct, offsets


class StudyTest(unittest.TestCase):
    def test_reference_step_preserves_old_values(self):
        factors = np.array([[[0., .1, 1., 1.05], [.3, .04, 1., 1.], [.4, .11, .96, .92]]])
        draws = np.array([[[0, 1, 1]]])
        x = factors.prod(axis=2)
        gradient = BETA + COUPLING * (x.sum() - x) - x - CUBIC * x ** 3
        after = np.empty_like(factors)
        for k in range(4):
            step = np.where(draws[0], HIGH, LOW)
            after[..., k] = (factors[..., k] + step * gradient
                             * np.delete(factors, k, axis=2).prod(axis=2))
        np.testing.assert_allclose(direct(factors, draws, (0, 1))[1], after.prod(axis=2))

    def test_threshold_times_match_monitor(self):
        factors = np.array([[[0., .1, 1., 1.05], [.3, .04, 1., 1.], [.4, .11, .96, .92]]])
        draws = np.zeros((500, 1, 3), dtype=int)
        history = direct(factors, draws, range(501))
        times = direct(factors, draws)
        np.testing.assert_array_equal(times, (np.array(list(history.values())) >= DELTA).argmax(0))

    def test_tied_directional_derivative(self):
        mu = rate_table(np.ones((1, 3)))[:, 0, 0].mean(axis=-1)
        np.testing.assert_allclose(offsets(np.array([[.3, -.1, .3]])),
                                   [[-.1 / mu[0] + .4 / mu[1], -.1 / mu[0],
                                     -.1 / mu[0] + .4 / mu[1]]])


if __name__ == "__main__":
    unittest.main()
