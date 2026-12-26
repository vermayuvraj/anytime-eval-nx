"""Shared colors, type and deterministic vector/raster export for the manuscript."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

NAVY = "#173448"
BLUE = "#0072B2"
ORANGE = "#C6500B"
TEAL = "#007B63"
GOLD = "#E69F00"
PURPLE = "#8C5885"
GREY = "#627686"
LIGHT = "#D9E2E6"
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": NAVY,
        "text.color": NAVY,
        "axes.edgecolor": LIGHT,
        "xtick.color": GREY,
        "ytick.color": NAVY,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": False,
        "mathtext.fontset": "dejavuserif",
        "xtick.labelsize": 8,
        "ytick.labelsize": 8.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
    }
)


def save(fig, name):
    p = Path("figures") / name
    p.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(p.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.045)
    fig.savefig(
        p.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.045,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)
