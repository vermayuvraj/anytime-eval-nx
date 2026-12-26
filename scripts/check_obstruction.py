"""Check all saved trajectories, extrema and first-hit reductions for the obstruction suite."""

import json
from fractions import Fraction
from pathlib import Path
import numpy as np, pandas as pd


def check():
    r = Path("results/fuzz")
    acc = [1] * 5
    den = 1
    fractions = (3, 6, 12, 25, 50)
    vals = json.loads((r / "step_crossing.json").read_bytes())
    assert len(vals) == 13
    for j, (a, b) in enumerate(vals):
        u = 100 * (5000 - 2 * j)
        den *= u
        acc = [z * (u + w * 5000) for z, w in zip(acc, fractions)]
        assert a * (5 * den) == sum(acc) * b
        assert (a >= 40 * b) == (j == 12)
    assert sum((1 + Fraction(g, 100)) ** 13 for g in fractions) > 200
    tab = pd.read_csv(r / "obstruction.csv")
    cases = tab.case.unique()
    assert len(cases) == 27
    idx = tab.set_index(["case", "width", "method", "alpha"])
    assert idx.index.is_unique and len(idx) == 118 * 9
    seen = set()
    for p in (r / "obstruction").glob("*.npz"):
        i, w = map(int, p.stem.split("-"))
        assert (i, w) not in seen
        seen.add((i, w))
        with np.load(p) as d:
            n = int(d["n"])
            f = d["hit"]
            peaks = d["peaks"]
            g, y, lower, upper, slack = d["info"].T
            assert n == 5000 and int(d["seed"]) == 31000000 + i * 100000
        assert f.shape == (20000, 3, 2, 3) and f.max() <= n
        assert np.isfinite(peaks).all() and (peaks >= 0).all()
        assert np.all((lower <= g) & (upper >= g)) and (abs(y - g) <= slack).all()
        if i in [0, 1, 2, 3, 5, 11, 13, 14, 15, 18, 20, 21]:
            assert not g.any()
        if i == 22:
            assert (g == 4096 * 5000 // 8).all() and (f[:, 2, 0, :] == 4445).all()
        if (i == 0 and w <= 2488) or i == 15:
            assert (f[:, 0, 0, 1] == 13).all()
        if (i == 0 and w <= 1900) or i == 15:
            assert (f[:, 1, 0, 1] == 601).all()
        for j, alpha in enumerate([0.01, 0.05, 0.10]):
            assert np.array_equal(f[:, :2, :, j] > 0, peaks >= 2 / alpha)
            for k, method in enumerate(["local-as-global", "thin50", "completion"]):
                first, second = f[:, k, :, j].T
                t = np.where(f[:, k, :, j] > 0, f[:, k, :, j], n).min(1).astype(float)
                bad = ((first > 0) & (g <= 0)) | ((second > 0) & (g >= 0))
                good = ((first > 0) & (g > 0)) | ((second > 0) & (g < 0))
                rate = bad.mean()
                thresh = alpha + 3 * np.sqrt(alpha * (1 - alpha) / len(g))
                fail = rate > thresh
                if k == 2:
                    assert rate == 0
                if w == n and k == 0 and i not in [15, 16, 17, 18, 19, 20, 25, 26]:
                    assert not fail
                vals = dict(
                    median=np.median(t),
                    any_wrong=rate,
                    correct=good.mean(),
                    saved=(n - t).mean() / n,
                    clean_saved=((n - t) * (~bad & good)).mean() / n,
                )
                row = idx.loc[(cases[i], w, method, alpha)]
                assert row.trials == len(g) and row.failed == fail
                assert np.allclose(
                    row[list(vals)].values.astype(float),
                    list(vals.values()),
                    rtol=1e-10,
                    atol=1e-12,
                )
    assert len(seen) == 118
    print("PASS rational crossing, 118 adversaries, 1062 obstruction cells")


if __name__ == "__main__":
    check()
