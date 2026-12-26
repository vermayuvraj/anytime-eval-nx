"""Figure 2. Keep the randomized order law and the exact subset census distinct."""

import json
import numpy as np
import pandas as pd
from matplotlib import colors
from pathlib import Path
from plot_style import BLUE, TEAL, ORANGE, NAVY, GREY, LIGHT, PURPLE, plt, save
from matplotlib.ticker import PercentFormatter
from panels import ALL as NAMES


def raw_curve(case):
    h = np.load("results/replay/reward-0-" + str(case) + ".npz")
    f = h["hit"][:, 0, 1, :]
    n = int(h["n"])
    target = h["stats"][:, 1 if case == 6 else 0]
    valid = np.stack([target <= 0, target >= 0], axis=1)
    first = np.where((f > 0) & valid, f, n + 1).min(axis=1)
    return np.bincount(first, minlength=n + 2)


def make_counts():
    pd.DataFrame({k: raw_curve(k) for k in (1, 2, 5, 6)}).to_csv(
        "results/figure2_counts.csv", index=False
    )


def risk_curve(case):
    counts = pd.read_csv("results/figure2_counts.csv")[str(case)].to_numpy()
    n = len(counts) - 2
    return np.arange(n + 1) / n, counts[:-1].cumsum() / counts.sum()


def make():
    fig = plt.figure(figsize=(9.15, 6.75))
    spec = fig.add_gridspec(
        2,
        2,
        height_ratios=[1, 1.39],
        left=0.13,
        right=0.983,
        bottom=0.04,
        top=0.934,
        hspace=0.56,
        wspace=0.29,
    )
    a = fig.add_subplot(spec[0, 0])
    b = fig.add_subplot(spec[0, 1])
    c = fig.add_subplot(spec[1, :])
    for ax in [a, b]:
        ax.grid(axis="y", color=LIGHT, lw=0.5)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.axhline(0.05, ls="--", lw=0.9, color=GREY)
    a.set_title("A   Near-tied RewardBench pairs", loc="left", pad=10)
    for k, label, col in [
        (6, "Memory", PURPLE),
        (2, "Grouped", ORANGE),
        (5, "Tags", TEAL),
        (1, "Shuffled", BLUE),
    ]:
        tx, y = risk_curve(k)
        a.plot(tx, y, color=col, label=label)
    a.legend(
        ncol=2,
        fontsize=7.5,
        loc="upper left",
        bbox_to_anchor=(0, 1.019),
        columnspacing=0.85,
        handlelength=1.45,
        handletextpad=0.35,
        borderpad=0.24,
    )
    a.set(
        ylim=(-0.007, 0.47),
        xlim=(0, 1),
        xticks=[0, 0.25, 0.50, 0.75, 1],
        yticks=[0, 0.1, 0.2, 0.3, 0.4],
        ylabel="Any wrong direction",
        xlabel="Fraction of items exposed",
    )
    a.xaxis.set_major_formatter(PercentFormatter(1, 0))
    b.set_title("B   Released order, all judge subsets", loc="left", pad=10)
    z = json.loads(Path("results/reward_certificate.json").read_bytes())
    m = [p["m"] for p in z["sizes"]]
    for key, name, color in [
        ("wrong", "Full horizon", ORANGE),
        ("by_half", "Half horizon", NAVY),
    ]:
        rate = [p[key] / p["all"] for p in z["sizes"]]
        b.plot(m, rate, color=color, label=name, ls="-" if key == "wrong" else "--")
    p = z["sizes"][18]
    b.scatter(20, p["wrong"] / p["all"], color=ORANGE, s=18, zorder=5)
    b.annotate(
        f"{p['wrong'] / p['all']:.4%} at 20",
        xy=(20, 1),
        xytext=(24, 0.69),
        color=ORANGE,
        fontsize=8,
        arrowprops=dict(arrowstyle="-", color=ORANGE, linewidth=0.7),
    )
    b.set(
        ylim=(-0.015, 1.075),
        xlim=(1, 57),
        xticks=[2, 10, 20, 30, 40, 50, 57],
        yticks=[0, 0.25, 0.5, 0.75, 1],
        xlabel="Models selected",
        ylabel="Subsets with a wrong edge",
    )
    b.legend(loc="lower right", bbox_to_anchor=(1, 0.09), fontsize=8)
    c.set_title(
        "C   Any wrong edge across 20 models, by panel and order law",
        loc="left",
        pad=31,
    )
    d = pd.concat(
        [pd.read_csv("results/family.csv"), pd.read_csv("results/external/family.csv")]
    )
    keys = [
        "R1-shuffle",
        "R2-group",
        "R2-permute",
        "R3-month",
        "R4-overlap",
        "R5-copy",
        "R6-judge",
    ]
    header = [
        "R1\nShuffle",
        "R2\nGrouped",
        "R2\nBlocks",
        "R3\nMonth",
        "R4\nOverlap",
        "R5\nMemory",
        "R6\nJudge",
    ]
    vals = (
        d.query("m==20 and alpha==.05")
        .pivot(index="panel", columns="law", values="fwer")
        .reindex(index=NAMES, columns=keys)
    )
    cmap = colors.LinearSegmentedColormap.from_list(
        "risk",
        [
            (0, "#EDF5FA"),
            (0.05, "#BAD9E9"),
            (0.051, "#FFE7BC"),
            (0.32, "#EFAC6B"),
            (0.7, "#B54713"),
            (1, "#802300"),
        ],
    )
    cmap.set_bad("#F4F4F3")
    c.imshow(vals, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    c.set_yticks(range(len(vals)), list(NAMES.values()))
    c.set_xticks(range(len(keys)), header)
    c.xaxis.set_ticks_position("top")
    c.tick_params(axis="x", pad=5, length=0)
    c.tick_params(axis="y", pad=6)
    for i in range(len(vals)):
        for j in range(len(keys)):
            v = vals.iloc[i, j]
            txt = (
                "—"
                if np.isnan(v)
                else (f"{100 * v:.2f}%" if v < 0.1 or v > 0.99 else f"{100 * v:.1f}%")
            )
            c.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=8.25,
                color="white" if v > 0.54 else NAVY,
            )
    for i in np.arange(0.5, len(vals), 1):
        c.axhline(i, lw=1, color="white")
    for i in np.arange(0.5, len(keys), 1):
        c.axvline(i, lw=1, color="white")
    for spine in c.spines.values():
        spine.set_visible(False)
    save(fig, "fig2_failure_audit")


if __name__ == "__main__":
    make()
