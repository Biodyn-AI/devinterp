"""Construct competing ordinary histories with matched first-order observations."""

from pathlib import Path
import numpy as np
import sys, time, gc
from history import C, AXIS, weights, rates, BASE

TIMES = [1, 2, 3, 4, 8, 12, 24]
RADII = [0.01]


def normalize(v):
    return v / np.linalg.norm(v.reshape(2, 3), axis=1).max()


def design(J):
    rows = np.empty((0, 6))
    ix = []
    for probes in J[:6, :16]:
        gain = np.linalg.norm(probes @ (np.eye(6) - np.linalg.pinv(rows) @ rows), axis=1)
        ix.append(int(np.argmax(gain)))
        rows = np.vstack([rows, probes[ix[-1]]])
    v = normalize(np.linalg.svd(rows[:5], full_matrices=True)[2][-1])
    return np.array(ix), v if v[np.argmax(abs(v))] > 0 else -v


def freeze(i):
    p = np.load(f"records/paircal{i:02}.npz")
    jac = (p["paths"][:, 1] @ C - p["paths"][:, 0] @ C) / (2 * AXIS)
    jac[3:] *= -1
    J = np.moveaxis(jac, 0, -1)
    ix, v = design(J)
    control = normalize(np.random.default_rng(3115380 + i).normal(size=6))
    static = normalize(np.linalg.svd(J[:5, 0], full_matrices=True)[2][-1])
    dirs = np.stack([v, control, static])
    gain = abs(J[0, :16] @ v)
    gain[ix[0]] = -1
    indices = np.stack([ix, ix, np.zeros(6, int), np.r_[ix[:5], np.argmax(gain)]])
    clock = np.tile(np.arange(6), (4, 1))
    clock[3, 5] = 0
    A = J[clock, indices]
    valid = np.linalg.matrix_rank(A) == 6
    maps = np.stack(
        [
            np.linalg.solve(M.T, J[-1, 16:].T).T if ok else np.zeros((16, 6))
            for M, ok in zip(A, valid)
        ]
    )
    return dict(indices=indices, clock=clock, dirs=dirs, maps=maps, valid=valid)


def panel(i, phase):
    from training import optimizer, backup, restore, load_model, torch

    torch.manual_seed(3116380 + i)
    f = np.load(f"records/duo{i:02}.npz")
    x, y = [torch.tensor(f[k]) for k in ("items", "labels")]
    batches = x[:160].reshape(40, 4, -1)
    query = x[160:]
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
        a = model.base_model(query, use_cache=False).last_hidden_state[:, -1]
        return (a @ model.get_output_embeddings().weight[y].T).numpy().copy()

    starts = {}
    zero = weights(np.zeros(3))
    for k, b in enumerate(batches[:15]):
        if k == 7:
            starts[7] = backup(model, opt)
        step(b, BASE, zero if k == 7 else None)
    starts[15] = backup(model, opt)

    def roll(j, z):
        restore(model, opt, starts[j])
        step(batches[j], BASE, weights(z))
        for k in range(j + 1, 16):
            step(batches[k], BASE, zero if k == 15 else None)
        out = []
        for k, (b, lr) in enumerate(zip(batches[16:], rates(2 * i)), 1):
            step(b, lr)
            if k in TIMES:
                out.append(score())
        return np.stack(out)

    ref = roll(7, np.zeros(3))
    np.testing.assert_array_equal(ref, roll(15, np.zeros(3)))
    if phase == "paircal":
        paths = np.stack([[roll(k, -v), roll(k, v)] for k in (7, 15) for v in AXIS * np.eye(3)])
        return dict(ref=ref, paths=paths)
    np.testing.assert_array_equal(ref, np.load(f"records/paircal{i:02}.npz")["ref"])
    directions = np.load(f"records/pairplan{i:02}.npz")["dirs"]
    truth = np.stack(
        [[[roll(7, r * v[:3]), roll(15, r * v[3:])] for v in directions] for r in RADII]
    )
    return dict(ref=ref, truth=truth)


if __name__ == "__main__":
    phase = sys.argv[1]
    assert phase in ("paircal", "pairplan", "pairtest")
    for i in range(8):
        file = Path(f"records/{phase}{i:02}.npz")
        if file.exists():
            continue
        then = time.monotonic()
        p = freeze(i) if phase == "pairplan" else panel(i, phase)
        for a in p.values():
            assert np.isfinite(a).all()
        np.savez_compressed("tmp/pairpartial.npz", **p)
        Path("tmp/pairpartial.npz").replace(file)
        gc.collect()
        print(phase, i, round(time.monotonic() - then, 2), flush=True)
