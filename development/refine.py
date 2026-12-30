"""Two fixed corrections from five readings alone in development panels."""

import numpy as np
from pathlib import Path
import gc, time
from history import C, AXIS, weights, rates, BASE
from pair import TIMES


def correction(v, J, residual):
    updated = v - np.linalg.pinv(J) @ residual
    scale = min(1.0, 0.012 / np.linalg.norm(updated.reshape(2, -1), axis=1).max())
    return updated * scale, scale


def trainer(i):
    from training import optimizer, backup, restore, load_model, torch

    torch.manual_seed(3016380 + i)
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

    return roll


def update(i):
    plans = np.load(f"records/pairplan{i:02}.npz")
    ix = plans["ix"][:5]
    paths = np.load(f"records/paircal{i:02}.npz")["paths"]
    selected = paths[:, :, np.arange(5), ix] @ C
    J = (selected[:, 1] - selected[:, 0]).T / (2 * AXIS)
    J[:, 3:] *= -1
    v = plans["dirs"][0] * 0.01
    x = np.load(f"records/pairtest{i:02}.npz")["truth"][1, 0]
    roll = trainer(i)
    iterations = []
    for _ in range(2):
        prefix = x[:, np.arange(5), ix] @ C
        v, scale = correction(v, J, prefix[0] - prefix[1])
        assert all(min(weights(w)) > 0 for w in v.reshape(2, 3))
        x = np.stack([roll(7, v[:3]), roll(15, v[3:])])
        iterations.append((v, scale, x))
    return dict(zip(("v", "scale", "truth"), map(np.array, zip(*iterations))))


if __name__ == "__main__":
    for i in range(8):
        path = Path(f"records/refined{i:02}.npz")
        if path.exists():
            continue
        then = time.monotonic()
        p = update(i)
        assert all(np.isfinite(v).all() for v in p.values())
        np.savez_compressed("tmp/refine.npz", **p)
        Path("tmp/refine.npz").replace(path)
        gc.collect()
        print(i, round(time.monotonic() - then, 2), flush=True)
