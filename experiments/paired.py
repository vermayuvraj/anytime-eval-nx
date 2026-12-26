"""Monte Carlo precision for paired access and weighted-unit differences."""

import numpy as np, pandas as pd
from experiments.probes import NAMES_METHOD
from experiments.probes import LAWS, ALPHA, inputs
from scripts.panels import NAMES
from scripts.monitor import Monitor
from scipy.stats import beta
from pathlib import Path


def main():
    rows = []
    errors = []
    for panel in list(NAMES) + ["swe_cost", "wild"]:
        folder = Path("results") / ("probe" if panel in NAMES else "external_probe")
        x, _ = inputs(panel)
        n = x.shape[1]
        totals = x.sum(1)
        for b, mode in enumerate(["near", "separated"]):
            for l, law in enumerate(LAWS):
                with np.load(folder / f"{panel}-{b}-{l}.npz") as f:
                    aa, bb = f["pairs"][f["pair_idx"]].T
                    g = totals[aa] - totals[bb]
                    h = f["hit"]
                    extra = f["spent"]
                wrong = np.stack([g <= 0, g >= 0], axis=1)
                for j, alpha in enumerate(ALPHA):
                    hits = h[:, :, :, j]
                    false = ((hits <= n) & wrong[:, None, :]).any(2)
                    good = ((hits <= n) & ~wrong[:, None, :]).any(2) & ~false
                    units = {"items": 1 - np.minimum(n, hits.min(2)) / n}
                    for ix, key in enumerate(
                        (
                            ["input_tokens", "output_tokens"]
                            if panel == "wild"
                            else ["cost", "api_calls"]
                        )
                        if panel not in NAMES
                        else []
                    ):
                        units[key] = 1 - extra[:, :, j, ix]
                    for k in [3, 6, 8, 9, 10, 11]:
                        bad = false[:, k].sum()
                        errors.append(
                            dict(
                                panel=panel,
                                mode=mode,
                                law=law,
                                alpha=alpha,
                                method=NAMES_METHOD[k],
                                trials=len(h),
                                count=bad,
                            )
                        )
                    for unit, saved in units.items():
                        paid = saved * good
                        for m in [4, 6, 7, 8, 9, 10, 11]:
                            d = paid[:, 3] - paid[:, m]
                            rows.append(
                                dict(
                                    panel=panel,
                                    mode=mode,
                                    law=law,
                                    alpha=alpha,
                                    unit=unit,
                                    baseline=NAMES_METHOD[m],
                                    chosen=paid[:, 3].mean(),
                                    reference=paid[:, m].mean(),
                                    difference=d.mean(),
                                    se=d.std(ddof=1) / np.sqrt(len(d)),
                                )
                            )
    d = pd.DataFrame(rows)
    grouping = ["mode", "law", "alpha", "unit", "baseline"]
    dev = d[d.panel.isin(NAMES)].groupby(grouping)
    assert (dev.size() == 8).all()
    agg = dev[["chosen", "reference", "difference"]].mean()
    agg["se"] = dev.se.apply(lambda x: np.linalg.norm(x) / 8)
    agg = agg.reset_index()
    agg["panel"] = "dev"
    d = pd.concat([d, agg], ignore_index=True)
    d["lower"] = d.difference - 1.96 * d.se
    d["upper"] = d.difference + 1.96 * d.se
    d.to_csv("results/paired.csv", index=False, float_format="%.12g")
    z = pd.DataFrame(errors)
    z["lo"] = np.where(
        z["count"] == 0, 0, beta.ppf(0.025, z["count"], z.trials - z["count"] + 1)
    )
    z["hi"] = np.where(
        z["count"] == z.trials,
        1,
        beta.isf(0.025, z["count"] + 1, z.trials - z["count"]),
    )
    z.to_csv("results/paired_errors.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    with Monitor("paired-precision"):
        main()
