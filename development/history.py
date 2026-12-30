"""Ordinary Pythia training paths from a change to one past batch."""

from pathlib import Path
import numpy as np
import sys, time, gc

BASE = 4.0e-5
AXIS = 0.002
READS = [1, 2, 3, 4, 8, 24]
C = np.array([1.0, -1.0, 0.5, -0.5])
U = np.array([[1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, 1.0]]) / 2


def batch_number(i):
    return 7 if i // 2 % 2 else 15


def weights(z):
    return (1 + U @ z) / 4


def rates(i):
    change = [1.4, 0.6, 1.25, 0.75, 0.5, 1.5, 1.0, 0.8]
    return BASE * (np.ones(24) if i < 8 else np.array(change * 3))


def dirs(i):
    x = np.random.default_rng(3011380 + i).normal(size=(6, 3))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def panel(i, phase):
    from training import optimizer, backup, restore, load_model, torch

    torch.manual_seed(3012380 + i)
    f = np.load(f"records/items{i:02}.npz")
    x, y = [torch.tensor(f[k]) for k in ("items", "labels")]
    batches = x[:160].reshape(40, 4, -1)
    q = x[160:]
    model = load_model()
    opt = optimizer(model)

    def step(b, lr, w=None):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = float(lr)
        a = model.base_model(b, use_cache=False).last_hidden_state[:, -1]
        loss = torch.nn.functional.cross_entropy(
            model.get_output_embeddings()(a), y, reduction="none"
        )
        (loss.mean() if w is None else loss @ torch.from_numpy(w)).backward()
        opt.step()

    @torch.no_grad()
    def score():
        a = model.base_model(q, use_cache=False).last_hidden_state[:, -1]
        return (a @ model.get_output_embeddings().weight[y].T).numpy().copy()

    j = batch_number(i)
    for b in batches[:j]:
        step(b, BASE)
    opt.zero_grad(set_to_none=True)
    start = backup(model, opt)

    def roll(z):
        restore(model, opt, start)
        step(batches[j], BASE, weights(z))
        for b in batches[j + 1 : 16]:
            step(b, BASE)
        out = []
        for k, (b, lr) in enumerate(zip(batches[16:], rates(i)), 1):
            step(b, lr)
            if k in READS:
                out.append(score())
        return np.stack(out)

    ref = roll(np.zeros(3))
    if phase == "cal":
        paths = np.stack([[roll(-v), roll(v)] for v in AXIS * np.eye(3)])
        return dict(ref=ref, paths=paths)
    np.testing.assert_array_equal(ref, np.load(f"records/cal{i:02}.npz")["ref"])
    directions = dirs(i)
    return dict(
        ref=ref,
        dirs=directions,
        truth=np.stack([[roll(r * v) for v in directions] for r in (0.04, 0.01)]),
    )


if __name__ == "__main__":
    phase = sys.argv[1]
    assert phase in ("cal", "test")
    for i in range(16):
        file = Path(f"records/{phase}{i:02}.npz")
        if file.exists():
            continue
        then = time.monotonic()
        p = panel(i, phase)
        for a in p.values():
            assert np.isfinite(a).all()
        np.savez_compressed("tmp/partial.npz", **p)
        Path("tmp/partial.npz").replace(file)
        gc.collect()
        print(phase, i, round(time.monotonic() - then, 2), flush=True)
