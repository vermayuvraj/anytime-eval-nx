"""Paired contrasts and pointwise Monte Carlo intervals on the matched rosters."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, norm

from experiments.retirement import ROOT, PANELS, METHODS, MS, ALPHAS, LAWS

LEVEL = norm.ppf(0.975)


def add(row, key, values):
    se = values.std(ddof=1) / np.sqrt(len(values))
    row[key] = values.mean()
    row[key + "_lo"] = row[key] - LEVEL * se
    row[key + "_hi"] = row[key] + LEVEL * se


def run():
    pairs = []
    counts = []
    for panel in PANELS:
        blocks = []
        for b in range(4):
            with np.load(ROOT / f"{panel}-{b}.npz") as f:
                blocks.append((f["data"], f["spent"]))
                n = int(f["n"])
        a, c = [np.concatenate(x) for x in zip(*blocks, strict=True)]
        del blocks
        for k, law in enumerate(LAWS):
            for i, m in enumerate(MS):
                for j, level in enumerate(ALPHAS):
                    d = a[:, k, :, i, j]
                    ok = d[:, :, 5] == 0
                    calls = (1.0 - d[:, :, 9] / (m * n)) * ok
                    mask = d[:, 0, 15] == 1
                    best = (1.0 - d[mask, :, 8] / n) * d[mask, :, 16]
                    cost = (1.0 - c[:, k, :, i, j]) * ok[:, :, None]
                    for v, name in enumerate(METHODS):
                        index = dict(
                            panel=panel, law=law, m=m, alpha=level, method=name
                        )
                        r = len(d)
                        w = int((d[:, v, 0] <= n).sum())
                        counts.append(
                            dict(
                                **index,
                                errors=w,
                                trials=r,
                                lower=(0 if w == 0 else beta.ppf(0.025, w, r - w + 1)),
                                upper=(1 if w == r else beta.ppf(0.975, w + 1, r - w)),
                            )
                        )
                        if v == 0:
                            continue
                        row = dict(**index, trials=r, unique=len(best))
                        add(row, "retirement", calls[:, 0] - calls[:, v])
                        add(row, "champion", best[:, 0] - best[:, v])
                        for p in range(cost.shape[-1]):
                            label = (
                                ("cost", "api_calls")
                                if panel == "swe_cost"
                                else ("input_tokens", "output_tokens")
                            )[p]
                            add(row, label, cost[:, 0, p] - cost[:, v, p])
                        pairs.append(row)
        del a, c
    for label, records in [("contrasts", pairs), ("risk", counts)]:
        pd.DataFrame(records).to_csv(
            Path("results") / f"retirement_{label}.csv",
            index=False,
            float_format="%.12g",
        )
    print(len(pairs), "paired roster differences,", len(counts), "intervals")


if __name__ == "__main__":
    run()
