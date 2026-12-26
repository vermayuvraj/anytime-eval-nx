"""Exhaustive grouped-order incidence, including the no-BigCode sensitivity."""

import math, json
from pathlib import Path
from experiments.census import census
from scripts.panels import load
from experiments.subsets import independent_polynomial
from scripts.monitor import Monitor
import numpy as np


def compute():
    t, _, x = load("wild")
    out = {}
    for key in ["wild", "wild25"]:
        y = (
            x
            if key == "wild"
            else np.ascontiguousarray(x[:, t.task.ne("bigcodebench").to_numpy()])
        )
        a, b = np.triu_indices(len(y), 1)
        gap = y.sum(1)[a] - y.sum(1)[b]
        mx, st, q = census(y, np.arange(y.shape[1]), a, b)
        np.savez_compressed(
            f"results/external/{key}-full.npz",
            gap=gap,
            i=a,
            j=b,
            peak=mx,
            time=st,
            prefix=q,
        )
        scores = np.maximum(mx[:, 0, 0] * (gap <= 0), mx[:, 0, 1] * (gap >= 0))
        rows = []
        for m in [2, 5, 10, 20, 30]:
            edges = np.where(scores >= m * (m - 1) / 0.05)[0]
            total = math.comb(len(y), m)
            good = independent_polynomial(len(y), zip(a[edges], b[edges]), m)[m]
            rows.append(
                dict(
                    m=m,
                    edges=len(edges),
                    good=good,
                    total=total,
                    fail=total - good,
                    incidence=(total - good) / total,
                )
            )
        out[key] = rows
        print(key, rows[3])
    Path("results/external/exact.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    with Monitor("wild-exact"):
        compute()
