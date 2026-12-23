# Longer horizons for the optimizer-switch law
After seeing the one-step results, reuse the two rotations chosen by the
target-gradient grid at the first pre-switch state (range0). Full training,
same new batch at every step, exact first and second moments initialized to
zero. Compare trajectories at 1, 4, 16, 32 steps with h=1e-6 and 1e-7.
Test the leading-order prediction gap(n)=n h times the initial grid
derivative width, with no refitting. Expect deterioration at larger
physical time. One checkpoint only, exploratory. No external registration.
