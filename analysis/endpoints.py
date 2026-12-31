"""Recheck the earlier 48-step test on stored initial and final logits."""
from pathlib import Path
import numpy as np

# Each of eight panels has 48 examples and four choices. Argmax selects
# the lowest class index in a tie, as specified by the local plan.
expected = dict(pair32=1, one32=10, second=12, pair16=21, one16=10, scaled16=5)
with np.load(Path(__file__).with_name("endpoints.npz"), allow_pickle=False) as traces:
    def logits(method):
        values = np.stack([traces[f"{panel}_{method}"] for panel in range(8)])
        assert values.shape == (8, 2, 48, 4) and np.isfinite(values).all()
        return values

    reference = logits("truth")
    start, end = reference.argmax(-1).transpose(1, 0, 2)
    changed = start != end
    assert changed.sum() == 45
    for name, count in expected.items():
        branch = logits(name)
        np.testing.assert_array_equal(branch[:, 0], reference[:, 0])
        wrong = branch[:, 1].argmax(-1) != end
        assert wrong.sum() == count
        if name == "pair32":
            assert wrong[changed].sum() == 1
        print(f"{name}: {wrong.sum()}/384 endpoint disagreements, "
              f"{wrong[changed].sum()}/45 on changed choices.")

