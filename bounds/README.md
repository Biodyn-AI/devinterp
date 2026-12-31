# Scalar observation-error check

Run with Python 3.11 and mpmath 1.3.0, with assertions enabled.

    python3.11 -B test_bound.py
    python3.11 -B bound.py > reproduced.csv

The script checks five deterministic examples of the posterior error bound in the paper. These use decimal rounding of three rescaled responses with known exact gradients. No training data or hardware-specific optimizer is involved. The examples were selected to contrast benign conditioning, failure of the sufficient test and recovery of a bound at finer precision. They do not measure performance on random inputs.

The CSV contains the three logged observations, the two reconstructed moments, the spectral condition number and smaller singular value of the observed matrix, the two perturbation budgets, Euclidean estimation error and bound. The condition, singular value, estimates, budgets, error and bound are evaluated with mpmath interval arithmetic at 70 decimal digits. The script proposes a nearest integer using a floating-point midpoint and accepts it only after verifying the rounding inequality on the entire interval. The tests independently construct the moments with exact rational arithmetic and check the claimed decimal rounding and tabulated error ranges. The residual vanishes for the mathematical solution of the rounded linear system. The printed intervals convey working precision. The tests use the in-memory intervals. An inconclusive row means the smaller singular value did not exceed the perturbation budget.
