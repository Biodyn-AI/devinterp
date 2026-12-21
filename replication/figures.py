"""Rebuild Figs. 1–3 from the supplied observations. Run in the supplement root."""
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

INK, BLUE, RUST, GREEN, PURPLE = "#172D3C", "#103B60", "#A64012", "#007D73", "#67418C"
GRID = "#CDD7DC"
WIDTH = 174 * 72 / 25.4  # PDF points at journal width
HEIGHT = 202


def panels(left, right, widths=(195, 188), starts=(35, 295)):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    axes = []
    for label, x, width in zip(("a   " + left, "b   " + right), starts, widths):
        ax = fig.add_axes([x / WIDTH, 36 / HEIGHT, width / WIDTH, 141 / HEIGHT])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=2.8, width=.7, pad=3)
        ax.grid(axis="y", color=GRID, lw=.5)
        ax.set_axisbelow(True)
        fig.text((x - 26) / WIDTH, 189 / HEIGHT, label, fontsize=10.4,
                 weight="bold", va="center")
        axes.append(ax)
    return fig, *axes


def export(fig, index):
    # Keep timestamps out so rerunning in the same software produces stable PDFs.
    metadata = {"CreationDate": None, "Creator": "Matplotlib", "Title": f"Figure {index}"}
    fig.savefig(f"Fig{index}.pdf", metadata=metadata)
    plt.close(fig)


def switch():
    def read(name):
        return np.genfromtxt(Path("switch") / f"{name}.csv", delimiter=",", names=True)

    theory, dates, signal = map(read, ("limits", "dates", "norms"))
    theory = theory[theory["a"] == 2]
    dates = dates[(dates["a"] == 2) & (dates["N"] == 2**16)]
    np.testing.assert_array_equal(theory["c"], dates["c"])
    assert dates["T1"][0] < dates["T2"][0] and dates["T1"][-1] > dates["T2"][-1]

    fig, left, right = panels("Time since restart", "Signal divided by noise radius")
    for task, (color, marker, style) in enumerate([(BLUE, "o", "-"), (RUST, "s", "--")], 1):
        field = f"T{task}"
        left.plot(theory["c"], theory[field], color=color, ls=style, lw=1.45)
        left.plot(dates["c"], dates[field], color=color, marker=marker, ls="none",
                  ms=4.5 if task == 1 else 6.1, mfc=color if task == 1 else "none",
                  mec="white" if task == 1 else color, mew=.5 if task == 1 else 1,
                  label=f"Task {task}")
    left.set(xlim=(-1.05, 1.05), ylim=(.07, .105), xlabel="Hidden coordinate c",
             yticks=[.07, .08, .09, .1])
    left.set_xticks([-1, -.5, 0, .5, 1], ["−1", "−0.5", "0", "0.5", "1"])
    left.legend(loc="upper left", handlelength=1, handletextpad=.45)

    right.set_yscale("log")
    right.set(xlim=(7.8, 16.2), ylim=(1e-5, 1e6), xticks=[8, 10, 12, 14, 16],
              xlabel="Grid exponent k  (step size η = 2⁻ᵏ)")
    right.set_yticks([1e-4, 1e-2, 1, 1e2, 1e4, 1e6],
                     ["10⁻⁴", "10⁻²", "1", "10²", "10⁴", "10⁶"])
    right.minorticks_off()
    right.axhline(1, color=INK, ls=":", lw=1.15)
    for d, (color, marker, style) in enumerate([(BLUE, "o", "-"), (RUST, "s", "--")]):
        rows = signal[signal["d"] == d]
        # The file stores half the endpoint distance. Noise radius is 1/N².
        ratio = rows["observed"] * rows["N"]**2
        assert np.all(ratio > 1 if d else ratio < 1)
        right.plot(np.log2(rows["N"]), ratio, color=color, ls=style, lw=1.45,
                   marker=marker, ms=5, mec="white", mew=.5)
    right.text(8.05, 9e4, "Doubled rate", color=RUST)
    right.text(8.05, 2.4e-4, "Equal rates", color=BLUE)
    export(fig, 1)


def crossing_time(accuracy, threshold, checks, first_update):
    # Each window is dated at its final assessment. All runs shown reach the target.
    windows = np.lib.stride_tricks.sliding_window_view(accuracy, checks, axis=-2)
    hit = (windows >= threshold).all(-1)
    assert hit.any(axis=-2).all()
    return first_update + 4 * (checks - 1 + hit.argmax(axis=-2))


def digits():
    trials = []
    for i in range(3):
        with np.load(f"behavior/outcomes-digits-{i}.npz") as run:
            trials.append(run["test"][..., 0, :])
    # Each task has four equally weighted digit classes. Arm 0 is the intervention,
    # arm 4 the shuffled control. The two schedules favor A and B respectively.
    accuracy = np.stack(trials, axis=1).reshape(48, 7, 2, 57, 2, 4).mean(-1, dtype=float)
    main = accuracy[:, 0]
    dates = crossing_time(main, .8, 5, 0)
    leads = (dates[..., 1] - dates[..., 0]) * [1, -1]
    assert (leads.min(1) > 0).sum() == 45 and (leads.min(1) >= 20).sum() == 39
    np.testing.assert_allclose(leads.mean(), 43.67, atol=.005)

    fig, left, right = panels("Mean test accuracy", "Lead under each schedule",
                              widths=(218, 164), starts=(31, 306))
    left.axhline(.8, color=INK, ls=":", lw=1)
    series = [
        ((main[:, 0, :, 0] + main[:, 1, :, 1]) / 2, "Favored", BLUE, "-"),
        ((main[:, 0, :, 1] + main[:, 1, :, 0]) / 2, "Competing", RUST, "--"),
        (accuracy[:, 4].mean((1, 3)), "Shuffled", GREEN, "-."),
    ]
    for trajectory, label, color, style in series:
        left.plot(np.arange(0, 225, 4), trajectory.mean(0), label=label, color=color,
                  ls=style, lw=1.45)
    left.set(xlim=(0, 224), xticks=[0, 40, 80, 120, 160, 200], ylim=(.2, 1.01),
             yticks=np.arange(.2, 1.01, .2), xlabel="Training update")
    left.legend(loc="lower right")

    for value, style in [(0, "-"), (20, ":")]:
        right.axvline(value, color=INK, lw=1, ls=style)
        right.axhline(value, color=INK, lw=1, ls=style)
    pairs, counts = np.unique(leads, axis=0, return_counts=True)
    reversed_order = pairs.min(1) > 0
    for keep, marker, color in [(reversed_order, "o", BLUE), (~reversed_order, "s", RUST)]:
        right.scatter(*pairs[keep].T, s=22 * counts[keep], color=color, marker=marker,
                      edgecolor="white", linewidth=.4, zorder=3)
    right.set(xlim=(-14, 98), ylim=(-14, 75), xlabel="Lead of A (updates)",
              ylabel="Lead of B (updates)", xticks=np.arange(0, 81, 20),
              yticks=np.arange(0, 61, 20))
    export(fig, 2)


def crossed():
    with np.load("crossed/scores.npz") as run, np.load("crossed/forecast.npz") as forecast:
        times = crossing_time(run["accuracy"], .85, 3, 32)
        prediction = forecast["dates"]
    assert times.shape == (96, 2, 2, 4)
    np.testing.assert_array_equal(times[0, 0][:, [0, 2]], [[104, 108], [108, 92]])

    fig, left, right = panels("Observed relative time (updates)", "First checkpoint",
                              starts=(31, 296), widths=(199, 186))
    mean_times = times.mean((1, 2))
    x = prediction - prediction.mean(-1, keepdims=True)
    y = mean_times - mean_times.mean(-1, keepdims=True)
    left.scatter(x.ravel(), y.ravel(), color=BLUE, alpha=.56, s=9, linewidths=0)
    left.plot([-34, 24], [-34, 24], color=RUST, lw=1.2, ls="--")
    left.set(xlim=(-34, 24), ylim=(-40, 50), xticks=np.arange(-30, 21, 10),
             yticks=np.arange(-40, 41, 20), xlabel="Predicted relative time (updates)")

    # First checkpoint in file order. Spread close points vertically only.
    rows = np.vstack((prediction[0], times[0].reshape(4, 4)))
    offsets = np.zeros_like(rows)
    for row, values in enumerate(rows):
        order = np.argsort(values, kind="stable")
        for group in np.split(order, np.flatnonzero(np.diff(values[order]) > 2.5) + 1):
            offsets[row, group] = .34 * (np.arange(len(group)) - (len(group) - 1) / 2)
    for j, (marker, color) in enumerate(zip("os^D", [BLUE, RUST, GREEN, PURPLE])):
        right.plot(rows[:, j], np.arange(4, -1, -1) + offsets[:, j], marker=marker,
                   color=color, ms=6, mec="white", mew=.45, ls="none", label=f"Q{j+1}")
    right.set_yticks([4, 3, 2, 1, 0], ["Forecast", "F1, P1", "F1, P2", "F2, P1", "F2, P2"])
    right.set(xlim=(64, 120), ylim=(-.6, 5.3), xticks=[64, 80, 96, 112],
              xlabel="Completion update")
    right.legend(loc="upper center", ncol=4, handlelength=1, handletextpad=.3,
                 columnspacing=1.1, borderaxespad=0)
    export(fig, 3)


if __name__ == "__main__":
    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "pdf.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK, "legend.frameon": False,
        "axes.labelpad": 5, "axes.linewidth": .65,
    })
    switch()
    digits()
    crossed()

