# Optimizer-switch falsification
Use first four distinct texts in FP32_PLAN.md (trial 0 through 3) and the
same evaluation prompts. Double precision. Three steps at .0001 using
identical SGD streams. Compare unmodified weights with copies rotated
simultaneously on every Q and K plane by pi/4, and by pi/2 as a symmetry
control. Record worst held-out log probability RMS discrepancy across
times 0–3. One AdamW step from zero moments at 1e-5, epsilon 1e-8, weight
decay .01. Compare training loss, derivative of the loss in the update
direction, post-step held-out log probabilities. Compare a plane-shared
second moment on Q/K, usual coordinatewise rule elsewhere. Recompute
gradients in every trajectory. Predicted direction: only pi/4 followed by
elementwise AdamW should give a measurable discrepancy. Check the scalar
AdamW rule against PyTorch. No claim of independent replication.
