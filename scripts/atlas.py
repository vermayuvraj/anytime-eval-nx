"""Figure 1 uses unrounded group statistics from the summary data."""

from panels import ALL as NAMES
import numpy as np
from matplotlib.ticker import PercentFormatter
import pandas as pd
from plot_style import (
    plt,
    save,
    BLUE,
    ORANGE,
    TEAL,
    LIGHT,
    GREY,
)


def atlas():
    d = pd.concat(
        [pd.read_csv("results/atlas.csv"), pd.read_csv("results/wild_atlas.csv")]
    )
    fig, ax = plt.subplots(
        1,
        4,
        figsize=(9.1, 3.60),
        gridspec_kw={"width_ratios": [1.55, 1.16, 1.15, 1.08]},
    )
    fig.subplots_adjust(left=0.15, right=0.98, top=0.82, bottom=0.22, wspace=0.28)
    y = np.arange(len(d))[::-1]
    for i, a in enumerate(ax):
        a.set_ylim(-0.6, len(d) - 0.4)
        for j in y[::2]:
            a.axhspan(j - 0.46, j + 0.46, color="#F3F6F8", lw=0, zorder=-5)
        a.set_yticks(y, [NAMES[k] for k in d.panel] if i == 0 else [])
        a.spines["left"].set_visible(False)
        a.axvline(0, color=LIGHT, lw=0.75)
        a.grid(axis="x", color=LIGHT, lw=0.38)
        a.tick_params(axis="y", pad=5)
    a = ax[0]
    a.set_title("A   Cluster ICC", loc="left", pad=12)
    for j, b, c in zip(y, d.icc, d.pair_icc):
        a.plot([b, c], [j, j], color=GREY, lw=0.85, zorder=1)
    a.scatter(d.icc, y, color=BLUE, s=24, zorder=3, label="Single model")
    a.scatter(
        d.pair_icc,
        y,
        marker="D",
        s=20,
        color=ORANGE,
        edgecolor="white",
        linewidth=0.4,
        zorder=4,
        label="Pair difference",
    )
    a.set(xlim=(-0.018, 0.22), xticks=[0, 0.05, 0.10, 0.15, 0.20])
    a = ax[1]
    a.set_title("B   Grouped lag 1", loc="left", pad=12)
    a.barh(y, d.lag1_group, height=0.33, color=BLUE)
    a.set(xlim=(-0.024, 0.223), xticks=[0, 0.1, 0.2])
    a = ax[2]
    a.set_title("C   Interaction", loc="left", pad=12)
    a.barh(y, d.interaction_ratio, height=0.33, color=ORANGE)
    a.set(xlim=(0, 0.88), xticks=[0, 0.4, 0.8])
    a = ax[3]
    a.set_title("D   Largest group", loc="left", pad=12)
    a.barh(y, d.largest_share, height=0.33, color=TEAL)
    a.set(xlim=(0, 0.52), xticks=[0, 0.25, 0.5])
    a.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax[0].legend(
        loc="upper left",
        bbox_to_anchor=(-0.07, -0.145),
        ncol=2,
        fontsize=8,
        handletextpad=0.28,
        columnspacing=1.25,
    )
    save(fig, "fig1_nonexchangeability_atlas")


if __name__ == "__main__":
    atlas()
