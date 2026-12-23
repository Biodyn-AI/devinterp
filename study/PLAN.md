# Prospective numerical checks on SmolLM2-135M
Local design written before the first full checkpoint run. No external registration.
Use the actual pretrained weights as the unknown state. The supplied reference
equalizes the norm of the query and key in each rotary plane (query RMS
across the three heads sharing a key). This fixes a unique gauge up to
rotations. Verify function agreement, raw model parity and gradient covariance.
One step of full next-token mean cross-entropy SGD on original text, eta=0.0001.
Check ranks of the stated 64 strings at one head per group. Also use a
redundant set of attention odds from all heads and multiple positions for
numerical recovery. Fit positive scales on log scale from zero (balanced),
test both exact and float32-rounded log odds. Track worst log errors, and
forecast final logits on unseen text after 1, 2 and 4 total steps. Compare
against blindly using the balanced gauge. Retain all groups, even failures.
Use at least two training texts for replication if feasible.
Separately try to fit hidden final-block scales with post-step final
vocabulary odds alone. Treat new techniques/settings as exploratory.
The smaller independent experiments test the full simultaneous final-output
claim. Everything is local. No pretrained weights redistributed.
