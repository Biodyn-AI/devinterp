# A two-block test of paired directions

Use Python 3.11, PyTorch 2.5.0 and NumPy 2.0.1. The source runs on CPU and sets one PyTorch thread. Run commands from this directory. Generated CSV files use exclusive creation.

    shasum -a 256 -c experiment-design.sha256
    python3 -B test_transformer.py
    python3 -B report_transformer.py
    work="$(mktemp -d)"
    cp transformer.py test_transformer.py report_transformer.py "$work/"
    cd "$work"
    python3 -B transformer.py
    python3 -B report_transformer.py

The initial tests compare the factored and effective forward passes, original factor gradients against the chain rule, and recovery of both hidden responses at three ranks. In transformer.py the simulator differentiates all original parameters. The observer function receives the non-head weights before training, a list of effective product snapshots, and training inputs and labels. It recomputes all gradients from those snapshots. Its recovered factors are used in a fresh replay. Shortcuts using true hidden Gram matrices occur only in the evaluation functions that check rank and build alternative models.

Each matrix in the embeddings, positional embeddings, feedforward layers, attention projections and readout is drawn independently from a centered Gaussian of variance reciprocal input width, using width 16 for embeddings. Layer normalization gains start at one and all biases at zero. Attention projections and vocabulary readout have no biases. The tables use SGD with no dropout or weight decay. Positions are learned additive vectors. No parameters are tied. The architecture and design are in experiment-plan.md. The test record and local hashes are not an external timestamp.

- trajectory.csv contains one row per start, head product and prefix. The name is zero-based layer, q for query–key or v for value–output, then zero-based head. grad_rank is relative numerical rank with a 1e-10 cutoff. total sums the ranks. q is the rank of the concatenated projected columns and inverse-weighted projected rows, computed using orthonormal gradient frames at relative cutoff 1e-9. expected is the theorem's predicted nullity. observed is the independently propagated product-record Jacobian nullity at relative cutoff 1e-9. retained and discarded are its edge singular values divided by its largest value. A zero discarded value indicates no discarded directions.
- forecast.csv contains one row per start. margin is the minimum over products and steps of the least singular value of the two orthonormal gradient frames projected outside the initial product spaces. forecast divides the stacked fifth map error by the true stacked fifth increment norm. gram is the largest relative Frobenius error over all 16 recovered initial Gram blocks. prefix_gap is the largest absolute product discrepancy through update three for the constructed alternative. next_gap is the discrepancy in the selected fourth product divided by that product's true fourth increment norm. logit_gap is the Euclidean logit difference on the independent readout after the fourth update.
- The alternative changes only the first value–output head of the final block. It uses the last available right singular vector of the transpose of the visited columns. Linear algebra backends can choose a different vector in the two-dimensional complementary subspace. Changes in the twin's fourth update are expected under such differences. The exact prefix agreement and rank counts are the substantive checks.

For the projected response solve, write G = U_g Σ V_gᵀ. The projection of V_g outside col V has full column rank on these paths. Right-project the observed response outside col V, then right-invert its projected V_gᵀ factor and divide by Σ. This recovers P₀ U_g. Transpose the calculation to obtain R₀ V_g. The known increments in the diagonal Gram blocks are advanced directly by the quadratic update. The observer never forms products of the unknown factors. Forecast accuracy can deteriorate substantially with sensor noise.
