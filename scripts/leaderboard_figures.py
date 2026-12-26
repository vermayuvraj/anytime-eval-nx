"""Diagrams and direct-edge case studies. Figure 6 uses the first roster per panel."""

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter
from plot_style import plt, save, BLUE, TEAL, ORANGE, PURPLE, GREY, NAVY, LIGHT, GOLD


def diagram():
    fig, ax = plt.subplots(figsize=(9, 3.35))
    ax.set(xlim=(0, 9), ylim=(0, 3.35))
    ax.axis("off")
    columns = [
        (
            "Eligible tasks",
            "Choose the set $A_t$\nfrom the unpaid queue",
            "$a_t=|A_t|$",
            BLUE,
        ),
        (
            "Predictable bet",
            "Use earlier gaps and\nthe remaining reserve",
            r"$r_t=(H_t-S_{t-1}+B_{t-1})/a_t$",
            TEAL,
        ),
        (
            "Private draw",
            "Sample uniformly\nfrom $A_t$ and pay",
            r"$y_t$ and receipts",
            ORANGE,
        ),
        (
            "Update evidence",
            "Account for writes\nand judge error",
            r"$E_t(u)=\exp(L_t-Q_t-NP_tu)$",
            PURPLE,
        ),
    ]
    for i, (title, desc, formula, color) in enumerate(columns):
        x = 0.10 + i * 2.25
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.5),
                2.03,
                1.6,
                boxstyle="round,pad=.025",
                facecolor="#F4F7F9",
                edgecolor=LIGHT,
                lw=0.75,
            )
        )
        ax.text(
            x + 1.015,
            2.85,
            title,
            ha="center",
            fontsize=10,
            fontweight="bold",
            color=color,
        )
        ax.text(
            x + 1.015, 2.32, desc, ha="center", va="center", fontsize=9, linespacing=1.5
        )
        ax.text(x + 1.015, 1.75, formula, ha="center", fontsize=8.5)
        if i:
            ax.annotate(
                "",
                (x - 0.02, 2.3),
                (x - 0.19, 2.3),
                arrowprops=dict(arrowstyle="->", color=GREY, lw=1),
            )
    ax.annotate(
        "",
        (1.1, 1.49),
        (7.85, 1.49),
        arrowprops=dict(
            arrowstyle="->", color=GREY, connectionstyle="bar,fraction=-.075", lw=1.1
        ),
    )
    ax.text(
        4.47,
        0.99,
        "Carry the paid score, even after a forced payment",
        ha="center",
        va="center",
        fontsize=9,
        color=GREY,
        bbox=dict(facecolor="white", edgecolor="none", pad=2),
    )
    ax.text(
        4.5,
        0.45,
        r"One family budget   $m(m-1)/\alpha$     $\longrightarrow$     Directed edges     $\longrightarrow$     Rank intervals and Top-$K$",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
    )
    save(fig, "fig3_method")


def frontier():
    d = pd.read_csv("results/retirement.csv").query(
        "alpha==.05 and m==20 and law=='probe5'"
    )
    methods = [
        "NX",
        "Rank-F unadjusted",
        "Rank-F cached",
        "CELEUS cached",
        "Kelly cached",
        "completion",
        "offset-grid",
    ]
    styles = [
        (TEAL, "o"),
        (ORANGE, "X"),
        (BLUE, "s"),
        (PURPLE, "D"),
        (NAVY, "^"),
        (GREY, "v"),
        (GOLD, "P"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.45), sharey=True)
    fig.subplots_adjust(wspace=0.24, bottom=0.27, top=0.88, left=0.08, right=0.98)
    for ax, (key, name) in zip(
        axes,
        [
            ("reward", "RewardBench"),
            ("wild", "WILD"),
            ("swe_verified", "SWE-bench Verified"),
        ],
    ):
        part = d[d.panel == key].set_index("method")
        for method, (color, marker) in zip(methods, styles):
            v = part.loc[method]
            ax.scatter(
                v.median_saved,
                v.fwer,
                s=43,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                label=method,
                zorder=3,
            )
        ax.set_title(name, pad=9)
        # The lower inset expands the near-zero FWER points by displaying their
        # exact median savings on distinct rows.
        inset = ax.inset_axes([0.07, 0.25, 0.86, 0.41])
        inset.set_facecolor("white")
        inset.set_xlim(0, 1)
        inset.set_ylim(-0.6, 5.8)
        inset.axis("off")
        for j, (method, (color, marker)) in enumerate(zip(methods, styles)):
            if j == 1:
                continue
            y = 5 - j + int(j > 1)
            inset.scatter(0.07, y, s=23, marker=marker, color=color)
            inset.text(0.14, y, method, va="center", fontsize=7.5)
            inset.text(
                0.97,
                y,
                f"{part.loc[method].median_saved:.1%}",
                ha="right",
                va="center",
                fontsize=7.5,
            )
        ax.set(
            xlim=(0, 1),
            ylim=(-0.036, 1.035),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            yticks=[0, 0.05, 0.25, 0.5, 0.75, 1],
        )
        ax.axhline(0.05, ls="--", color=GREY, lw=0.85)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="y", lw=0.45, color=LIGHT)
        ax.set_xlabel("Median work saved")
    axes[0].set_ylabel("Any false edge in full monitoring")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        loc="lower center",
        fontsize=8.3,
        columnspacing=1.25,
        handletextpad=0.25,
    )
    save(fig, "fig4_frontier")


def export_timelines():
    from panels import load

    rows = []
    for key in ("swe_verified", "bch", "reward"):
        with np.load(f"results/retirement/{key}-0.npz") as f:
            n = int(f["n"])
            scores = load(key)[2][f["labels"][0]].sum(axis=1)
            idx = np.flatnonzero(f["cuts"] == 7600)[0]
            for k in (0, 1, 2, 5):
                h = f["example_hits"][0, 1, k, :, :, idx]
                truth = scores[:, None] > scores[None, :]
                for t in range(n + 1):
                    edges = h <= t
                    lower = 1 + edges.sum(0)
                    upper = 20 - edges.sum(1)
                    rows.append(
                        dict(
                            panel=key,
                            t=t,
                            n=n,
                            method=str(f["names"][k]),
                            correct=np.sum(edges & truth),
                            wrong=np.sum(edges & ~truth),
                            width=np.maximum(0, upper - lower).mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv("results/figure6_timeline.csv", index=False)


def timelines():
    data = pd.read_csv("results/figure6_timeline.csv")
    fig, axes = plt.subplots(2, 3, figsize=(9, 4.9), sharex=True, sharey="row")
    fig.subplots_adjust(
        left=0.09, right=0.98, top=0.91, bottom=0.17, hspace=0.25, wspace=0.17
    )
    methods = [
        ("NX", TEAL, "-"),
        ("Rank-F cached", BLUE, "--"),
        ("completion", GREY, ":"),
        ("Rank-F unadjusted", ORANGE, "-"),
    ]
    for i, (key, title) in enumerate(
        [
            ("swe_verified", "SWE-bench Verified"),
            ("bch", "BigCodeBench-Hard"),
            ("reward", "RewardBench"),
        ]
    ):
        group = data[data.panel == key]
        axes[0, i].set_title(title, pad=9)
        for method, color, style in methods:
            part = group[group.method == method]
            t = part.t / part.n
            for row, field in enumerate(["correct", "width"]):
                ax = axes[row, i]
                ax.step(
                    t,
                    part[field],
                    where="post",
                    label=method,
                    color=color,
                    ls=style,
                    lw=1.6,
                )
            if method == "Rank-F unadjusted" and part.wrong.max():
                f = part[part.wrong > 0].iloc[0]
                axes[0, i].scatter(
                    f.t / f.n, f.correct, color=ORANGE, marker="X", s=55, zorder=5
                )
                axes[0, i].annotate(
                    "First false edge",
                    (f.t / f.n, f.correct),
                    xytext=(0.35, 16),
                    fontsize=8,
                    color=ORANGE,
                    arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.75),
                )
        for ax in axes[:, i]:
            ax.grid(axis="y", color=LIGHT, lw=0.5)
            ax.set(xlim=(0, 1), xticks=[0, 0.25, 0.5, 0.75, 1])
            ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        axes[1, i].set_xlabel("Items paid")
    axes[0, 0].set_ylabel("Correct edges")
    axes[1, 0].set_ylabel("Mean rank width")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, ncol=4, loc="lower center", fontsize=8.5, columnspacing=1.4
    )
    save(fig, "fig6_timelines")


if __name__ == "__main__":
    diagram()
    frontier()
    export_timelines()
    timelines()
