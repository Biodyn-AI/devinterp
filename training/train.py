"""Optional CPU retraining of the sampled-coordinate and 13-step replay studies."""

import argparse
import copy
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, GPTNeoXForCausalLM

from inputs import PLANS, check_sources, rebuild

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from precision import solve
from channels import channels

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

LR, DECAY, EPS, B1, B2 = 0.0001, 0.01, 1.0e-8, 0.9, 0.999
CLOCK, N = 8, 16384


def sampled_run(cache, size, seed, batches, plan):
    """Sampled fields are for scoring. The inverse never receives the true moments."""
    torch.manual_seed(seed)
    dtype = torch.float64 if plan["group"] == "logs" else torch.float32
    model = (
        GPTNeoXForCausalLM.from_pretrained(
            cache / size, local_files_only=True, attn_implementation="eager"
        )
        .to(dtype)
        .eval()
    )
    assert all(p.requires_grad and p.dtype == dtype for p in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        betas=(B1, B2),
        eps=EPS,
        weight_decay=DECAY,
        foreach=False,
        fused=False,
    )
    batches = torch.tensor(batches)
    total = sum(p.numel() for p in model.parameters())
    indices = np.sort(
        np.random.default_rng(seed + 1000).choice(total, N, replace=False)
    )
    chunks = []
    segments = []
    offset = 0
    for key, p in model.named_parameters():
        used = indices[(indices >= offset) & (indices < offset + p.numel())] - offset
        if len(used):
            chunks.append((p, torch.tensor(used, dtype=torch.long)))
            segments.extend([key] * len(used))
        offset += p.numel()
    assert len(segments) == N

    def snapshot(key):
        if key == "weights":
            arrays = [p.detach() for p, _ in chunks]
        elif key == "grad":
            arrays = [p.grad for p, _ in chunks]
        else:
            arrays = [optimizer.state[p][key] for p, _ in chunks]
        return (
            torch.cat([x.reshape(-1)[idx] for x, (_, idx) in zip(arrays, chunks)])
            .numpy()
            .copy()
        )

    logs, grads = [], []
    u, norms = [], []
    lr = np.array([0.0001] * 9 + [0.00005, 0.000025, 0.0001])
    for step, window in enumerate(batches, 1):
        optimizer.param_groups[0]["lr"] = lr[step - 1].item()
        optimizer.zero_grad(set_to_none=True)
        scores = model(input_ids=window, use_cache=False).logits
        loss = torch.nn.functional.cross_entropy(
            scores[:, :-1].reshape(-1, scores.shape[-1]), window[:, 1:].reshape(-1)
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None for p in model.parameters())
        if seed % 2:
            norms.append(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                ).item()
            )
        if step == CLOCK + 1:
            logs.append(snapshot("weights"))
            m0 = snapshot("exp_avg")
            v0 = snapshot("exp_avg_sq")
        if step > CLOCK:
            grads.append(snapshot("grad"))
        optimizer.step()
        if step > CLOCK:
            logs.append(snapshot("weights"))
            u.append(
                snapshot("exp_avg")
                / (1 - B1**step)
                / (np.sqrt(snapshot("exp_avg_sq") / (1 - B2**step)) + EPS)
            )
    w = np.array(logs)
    directions = np.asarray(u)
    # Discard absolute weights after computing the supplied observation channels.
    return dict(
        rows=np.asarray(plan["pool_rows"]),
        clip=bool(seed % 2),
        gradients=grads,
        u=directions,
        m0=m0,
        v0=v0,
        norms=norms,
        lr=lr[8:],
        **channels(w, lr[8:], directions),
    )


# State reconstruction after three observations with a 16-step history.
a, b, h, eps = 0.9, 0.999, 4e-5, 1e-8
t = 16
cone = (1 - a) ** 2 / (1 - b) * sum((a * a / b) ** i for i in range(t))


def infer(w, g, u, channel):
    if channel == "weight":
        u = ((w[:-1] * np.float32(1 - h * 0.01)).astype("d") - w[1:].astype("d")) / h
    g = g.astype("d")
    u = u.astype("d")
    fallback = (1 - b**t) * np.mean(g * g, axis=0)
    if channel == "last":
        v = fallback
        accepted = 0
    else:
        m, v, rank = solve(u, g, t)
        ok = (
            rank
            & (v >= 0)
            & (m * m <= 1.01 * cone * v)
            & (v <= 1e4 * np.maximum(fallback, eps**2))
        )
        accepted = int(ok.sum())
        v = np.where(ok, v, fallback)
    for grad in g:
        v = b * v + (1 - b) * grad**2
    m = u[-1] * (1 - a**19) * (np.sqrt(v / (1 - b**19)) + eps)
    return m.astype("f"), v.astype("f"), accepted


def check():
    from precision import directions

    g = np.array([[0.2, -0.12], [0.45, 0.055], [0.01, -0.5]])
    m = np.array([0.01, 0.003])
    v = np.array([0.00009, 0.0014])
    u = directions(m, v, g, t)
    mm, vv, n = infer(None, g, u, "direction")
    for grad in g:
        m = a * m + (1 - a) * grad
        v = b * v + (1 - b) * grad**2
    assert n == 2
    np.testing.assert_allclose(mm, m, rtol=1e-6)
    np.testing.assert_allclose(vv, v, rtol=1e-6)


def continuation(cache, items, label_ids):
    labels = torch.tensor(label_ids)
    x = torch.tensor(items)
    q = x[128:]
    batches = x[:128].reshape(32, 4, -1)
    net = (
        AutoModelForCausalLM.from_pretrained(
            cache / "14m", local_files_only=True, attn_implementation="eager"
        )
        .float()
        .eval()
    )
    pars = list(net.parameters())
    assert all(p.requires_grad for p in pars)
    opt = torch.optim.AdamW(pars, lr=h, weight_decay=0.01, foreach=False, fused=False)

    def step(z):
        opt.zero_grad(set_to_none=True)
        logits = net(z, use_cache=False).logits[:, -1]
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        opt.step()
        return loss.item()

    def read():
        with torch.no_grad():
            return net(q, use_cache=False).logits[:, -1, labels].numpy().copy()

    def cat(key):
        def vec(p):
            if key == "g":
                return p.grad
            if key == "w":
                return p.detach()
            return opt.state[p][key]

        return torch.cat([vec(p).reshape(-1) for p in pars]).numpy()

    for z in batches[:16]:
        step(z)
    w = [cat("w")]
    g = []
    u = []
    for j, z in enumerate(batches[16:19], 17):
        step(z)
        w.append(cat("w"))
        g.append(cat("g"))
        u.append(
            cat("exp_avg")
            / (1 - a**j)
            / (np.sqrt(cat("exp_avg_sq") / (1 - b**j)) + eps)
        )
    w, g, u = map(np.stack, (w, g, u))
    saved = copy.deepcopy((net.state_dict(), opt.state_dict()))
    out = {"start": read(), "labels": labels.numpy(), "n": w.shape[1]}
    for channel in ["direction", "weight", "last", "second", "zero", "full"]:
        net.load_state_dict(saved[0])
        opt.load_state_dict(copy.deepcopy(saved[1]))
        cursor = 0
        accepted = 0
        for param in pars:
            state = opt.state[param]
            assert state["step"] == 19
            first = state["exp_avg"].view(-1)
            second = state["exp_avg_sq"].view(-1)
            if channel in ("direction", "weight", "last"):
                for lo in range(0, param.numel(), 200000):
                    hi = min(lo + 200000, param.numel())
                    s = slice(cursor + lo, cursor + hi)
                    mm, vv, k = infer(w[:, s], g[:, s], u[:, s], channel)
                    first[lo:hi].copy_(torch.from_numpy(mm))
                    second[lo:hi].copy_(torch.from_numpy(vv))
                    accepted += k
            if channel in ("zero", "second"):
                first.zero_()
            if channel == "zero":
                second.zero_()
            cursor += param.numel()
        assert cursor == w.shape[1]
        np.testing.assert_array_equal(read(), out["start"])
        values = []
        loss = []
        for z in batches[19:]:
            loss.append(step(z))
            values.append(read())
        out[channel] = np.stack(values)
        out[channel + "_loss"] = np.array(loss)
        out[channel + "_accepted"] = accepted
        assert np.isfinite(values).all()
    return out


def runs():
    for key, plan in PLANS.items():
        if plan["group"] == "continuation":
            yield key, key, "14m", Path("continuation") / (key + ".npz")
        else:
            for size in ["14m", "70m"]:
                name = f"{size}-{plan['task']}-{key}"
                yield name, key, size, Path("analysis") / plan["group"] / (
                    name + ".npz"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path, help="A new folder outside the package")
    parser.add_argument(
        "--run",
        choices=[row[0] for row in runs()],
        action="append",
        help="Choose individual runs. By default run all 56.",
    )
    args = parser.parse_args()
    chosen = [row for row in runs() if not args.run or row[0] in args.run]
    check_sources(args.cache, models={r[2] for r in chosen})
    batches = rebuild(args.cache)
    check()
    args.output.mkdir(parents=True, exist_ok=False)
    # Compare only after saving each new measurement. Never train from supplied results.
    for name, key, size, relative in chosen:
        print("Training", name, flush=True)
        if key.startswith("panel"):
            out = continuation(args.cache, *batches[key])
        else:
            out = sampled_run(args.cache, size, int(key), batches[key][0], PLANS[key])
        dest = args.output / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as target:
            np.savez_compressed(target, **out)
        with np.load(ROOT / relative) as reference:
            assert set(out) == set(reference.files)
            changed = [k for k in out if not np.array_equal(reference[k], out[k])]
            print(
                name,
                "different fields: " + ", ".join(changed) if changed else "exact match",
                flush=True,
            )
    # Reuse the same analysis programs on the new files, in an isolated output tree.
    if len(chosen) == 56:
        for path in [
            "analysis/precision.py",
            "analysis/native.py",
            "continuation/score.py",
        ]:
            dest = args.output / path
            shutil.copyfile(ROOT / path, dest)
            subprocess.run([sys.executable, "-B", str(dest)], check=True)


if __name__ == "__main__":
    main()
