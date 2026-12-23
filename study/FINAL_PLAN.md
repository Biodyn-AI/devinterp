# All-layer final-only experiment on the same SmolLM2 trials
Exploratory extension after the attention experiments, written before testing
the all-layer Jacobian. Try the entire theorem instead of the planned
top-layer exercise. Reuse 64 three-token strings, 90 new output rows vs z.
Evaluate the full 5760 x 5760 derivative matrix for the 2880 scales and
reciprocals at zero step, rank at cutoff 1e-12, and try reconstructing
from final log odds alone. Use local linearization with refinement based on
known updated reference. Measure held-out forecasts as in PLAN.md. Check
the Jacobian by directional differences on the complete checkpoint.
Report failed fits. If needed, try extra prompts and regularized estimation.
