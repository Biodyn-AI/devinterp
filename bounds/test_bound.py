"""Regression checks for the three-update observation-error certificate."""
from fractions import Fraction as Q
import unittest
from mpmath import iv
from bound import evaluate, cases, decimal_log


class TestBounds(unittest.TestCase):
    def test_rounding(self):
        for value in ("0.01234534", "-0.01234534", "0.01234577"):
            logged = decimal_log(iv.mpf(value), 6)
            self.assertTrue(abs(logged - iv.mpf(value)) < iv.mpf("5e-7"))

    def test_reference(self):
        # Independent check of each reading from exact rational AdamW buffers.
        beta, gamma = Q(9, 10), Q(999, 1000)
        def interval(q):
            return iv.mpf(q.numerator) / q.denominator
        for third, places in cases:
            row = evaluate(third, places)
            m = v = Q(1, 10)
            for i, g in enumerate((1, -1, Q(third)), start=1):
                m = beta * m + (1 - beta) * g
                v = gamma * v + (1 - gamma) * g * g
                denominator = (iv.sqrt(interval(v)) +
                               iv.sqrt(interval(1 - gamma ** (8 + i))) / 10**8)
                response = interval(m / beta**i) * iv.sqrt(interval(gamma**i)) / denominator
                self.assertTrue(abs(response - row[f"b{i}"]) * 10**places < iv.mpf("0.5"))

    def test_certificates(self):
        rows = [evaluate(*case) for case in cases]
        expected = [("3.45e-7", "3.46e-7", "1.61e-6"),
                    ("0.0534", "0.0535", None),
                    ("8.40e-7", "8.41e-7", "2.81e-5"),
                    ("0.1057", "0.1058", None),
                    ("2.28e-5", "2.29e-5", "2.87e-4")]
        for row, (lower, upper, limit) in zip(rows, expected, strict=True):
            self.assertTrue(iv.mpf(lower) < row["error"] < iv.mpf(upper))
            if limit:
                self.assertTrue(row["error"] < row["bound"] < iv.mpf(limit))
                self.assertTrue(row["sigma_min"] > row["D"])
            else:
                self.assertIsNone(row["bound"])
                self.assertTrue(row["sigma_min"] < row["D"])
        self.assertTrue(rows[0]["condition"] < 10)
        self.assertTrue(rows[-1]["condition"] > 10**10)


if __name__ == "__main__":
    unittest.main()
