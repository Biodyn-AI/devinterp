# Fully trainable rotary decoder test

This is a numerical test of the vocabulary-response theorem. The architectural assumptions and evaluation design are recorded in [PLAN.md](PLAN.md). The note about optional three-token training windows in that file did not apply. All training and continuation steps used the same batch of three length-four input sequences. The three-token sequences were evaluation inputs only. We tied the output and input embedding, used exact GELU and applied a common full-parameter SGD step except for the doubled query rate on continuation. The model was trained from random initialization with no dropout.

With PyTorch 2.5.0, SciPy 1.14.0, NumPy 2.0.1 and Python 3.11.9 on CPU, run

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    shasum -a 256 -c code.sha256
    python -B report_toy.py

To regenerate the raw CSV, use a fresh directory as the runner opens the output in exclusive mode.

    work="$(mktemp -d)"
    cp toy.py report_toy.py "$work/"
    cd "$work"
    python -B toy.py
    python -B report_toy.py

No external models or data are required. The observer sees the reference factors before the hidden positive scaling. It computes a single reference gradient, then uses the transformed update for each trial value of the 18 log scales. Neither the fitted observer nor the unit-scale baseline sees the true training coordinates. The leading matrix is the derivative with respect to the 36 independent per-plane update multipliers and the remaining-parameter multiplier. The unclipped system retains only the first 36 rows and columns. The analytic response is a linear combination of these columns, with coefficients that depend on the scales and any global clipping multiplier. We fit the exact finite-step model, with the log-ratio residual vector divided by the known step size.

Each row in [toy.csv](toy.csv) gives a seed, clipping indicator, step size, noise standard deviation, numerical rank, least-to-largest singular value ratio, applied clipping multiplier, the maximum discrepancy between simulated and transformed one-step measurements, SciPy solver status and function evaluation count, log-scale RMSE, relative held-out forecast error and relative error of the unit-scale prior. The implementation always computes the extra singleton contrast for the direct update check but omits it from fitting when clipping is off. The 64 paired noisy comparisons share 16 initializations. No seed or stalled solve was discarded. The hashes verify file integrity only. Small numerical differences are expected across software and hardware.
