"""Figure 5 uses two simulated failure surfaces and an analytical ICC surface."""

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from plot_style import plt, save, NAVY, BLUE, GREY


def heat(ax, z, xt, yt, title, xlab, ylab, limit):
    cmap = LinearSegmentedColormap.from_list(
        "phase", ["#F4F8FA", "#A8D6E4", BLUE, "#123754"]
    )
    cmap.set_bad("#F2F1ED")
    ax.imshow(z, vmin=0, vmax=limit, aspect="auto", origin="lower", cmap=cmap)
    ax.set_xticks(range(len(xt)), xt)
    ax.set_yticks(range(len(yt)), yt)
    ax.set_title(title, loc="left", pad=10)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    for i, j in np.ndindex(z.shape):
        v = z[i, j]
        if np.isfinite(v):
            text = f"{100 * v:.1f}" if v < 0.1 else f"{100 * v:.0f}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if v > limit * 0.49 else NAVY,
            )
        else:
            ax.text(j, i, "–", ha="center", va="center", color=GREY)
    for x in np.arange(0.5, len(xt), 1):
        ax.axvline(x, color="white", lw=0.8)
    for y in np.arange(0.5, len(yt), 1):
        ax.axhline(y, color="white", lw=0.8)
    for sp in ax.spines.values():
        sp.set_visible(False)


def make():
    d = pd.read_csv("results/fuzz/phase.csv").query(
        "method=='unadjusted' and alpha==.05"
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(9.5, 3.2), gridspec_kw={"width_ratios": [1.22, 1, 1.05]}
    )
    fig.subplots_adjust(left=0.07, right=0.99, wspace=0.47, bottom=0.20, top=0.86)
    g = d[d.kind == "groups"].pivot(index="x", columns="y", values="risk")
    heat(
        axes[0],
        g.to_numpy(),
        [f"{v:g}" for v in g.columns],
        [f"{v:.0%}" for v in g.index],
        "A   False edges (%)",
        "Within-group ICC",
        "Largest group",
        0.11,
    )
    m = d[d.kind == "markov"].pivot(index="x", columns="y", values="risk")
    heat(
        axes[1],
        m.to_numpy(),
        [f"{v:g}" for v in m.columns],
        [f"{v / 5000:.0%}" for v in m.index],
        "B   False edges (%)",
        "Lag-one correlation",
        "Buffer share",
        0.45,
    )
    values = np.arange(6) / 5
    s, i = np.meshgrid(values, values)
    z = np.full(s.shape, np.nan)
    np.divide(
        2 * i * i,
        1 - s * s + i * i,
        out=z,
        where=(s + i <= 1.00001) & (1 - s * s + i * i > 0),
    )
    heat(
        axes[2],
        z,
        [f"{v:g}" for v in values],
        [f"{v:g}" for v in values],
        "C   Paired ICC (%)",
        "Shared difficulty",
        "Interaction",
        1.0,
    )
    save(fig, "fig5_sensitivity")


if __name__ == "__main__":
    make()
