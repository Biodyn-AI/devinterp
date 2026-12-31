"""Known gradients and rounded observations. Run with Python 3.11 and mpmath 1.3.0."""
import csv
import sys
from mpmath import iv

iv.dps = 70
num = iv.mpf
# Each tuple gives the third gradient and number of decimal places retained.
cases = [("-1", 6), ("0.00001", 6), ("0.00001", 10), ("0", 6), ("0", 14)]


def decimal_log(response, places):
    """The candidate integer is accepted only with a strict interval check."""
    unit = 10 ** places
    candidate = round(float((response * unit).mid))
    assert abs(response * unit - candidate) < num("0.5")
    return num(candidate) / unit


def norm(*values):
    return iv.sqrt(sum(x * x for x in values))


def evaluate(third, places):
    beta, gamma, eps = map(num, ("0.9", "0.999", "1e-8"))
    m, v = map(num, ("0.1", "0.1"))
    # Since g1 = 1, g2 = -1 and |g3| <= 1, the common scale d is one.
    assert abs(num(third)) <= 1
    radius = num("0.5") / 10 ** places
    p = q = num(0)
    rows, budgets, logs = [], [], []
    for i, g in enumerate((num(1), num(-1), num(third)), start=1):
        p += (1 - beta) * g / beta ** i
        q += (1 - gamma) * g * g / gamma ** i
        e = eps * iv.sqrt(1 / gamma ** i - gamma ** 8)
        b = (m + p) / (iv.sqrt(v + q) + e)
        logged = decimal_log(b, places)
        logs.append(logged)
        a = e * logged - p
        rows.append((-2 * a, -logged ** 2, q * logged ** 2 - a ** 2))
        A = e * radius
        B = (2 * abs(logged) + radius) * radius
        C = q * B + (2 * abs(a) + A) * A
        budgets.append((2 * A, B, C))

    def difference(i):
        return tuple(x - y for x, y in zip(rows[i], rows[0]))

    a, b, f = difference(1)
    c, d, g = difference(2)
    det = a * d - b * c
    assert abs(det) > 0
    m_est, v_est = (d * f - b * g) / det, (a * g - c * f) / det
    # Compute the small singular value via the determinant to avoid cancellation.
    largest = (norm(a + d, b - c) + norm(a - d, b + c)) / 2
    smallest = abs(det) / largest
    D = norm(*(budgets[i][j] + budgets[0][j] for i in (1, 2) for j in (0, 1)))
    L = norm(*(budgets[i][2] + budgets[0][2] for i in (1, 2)))
    error = norm(m_est - m, v_est - v)
    bound = None
    if smallest > D:
        # Exact solution of the rounded system, so its mathematical residual is zero.
        bound = (L + D * norm(m_est, v_est)) / (smallest - D)
        assert error < bound
    else:
        assert smallest < D
    return dict(g3=third, places=places, b1=logs[0], b2=logs[1], b3=logs[2],
                m_est=m_est, v_est=v_est, condition=largest / smallest, sigma_min=smallest,
                D=D, L=L, error=error, bound=bound)


if __name__ == "__main__":
    reports = [evaluate(*case) for case in cases]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(reports[0].keys())
    for row in reports:
        writer.writerow("inconclusive" if value is None else str(value) for value in row.values())
