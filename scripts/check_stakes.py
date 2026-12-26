"""Recompute stake stress risks by applying both one-sided sign and truth tests."""

from pathlib import Path
import numpy as np, pandas as pd


def check():
    root = Path("results/fuzz")
    cases = pd.read_csv(root / "obstruction.csv").case.unique()
    tab = pd.read_csv(root / "stakes.csv").set_index(
        ["case", "width", "method", "alpha"]
    )
    assert len(tab) == 1944 and tab.index.is_unique
    labels = ["quarter", "gated", "adaptive", "kelly", "probe-kelly", "mixture"]
    for k, case in enumerate(cases):
        for w in [0, -5, 4000, 1250]:
            with np.load(root / f"stakes/{k}-{w}.npz") as d:
                assert d["seed"] == 60000000 + k * 100000
                v = d["peak"]
                g = d["truth"]
            assert (
                v.shape == (20000, 6, 2, 2) and (v >= 0).all() and np.isfinite(v).all()
            )
            assert (v[:, 5] <= v[:, :5].max(1) + 1e-9).all()
            assert (v[:, 5] >= v[:, :5].max(1) - np.log(5) - 1e-9).all()
            for a in [0.01, 0.05, 0.1]:
                threshold = -np.log(a / 2)
                lower = v[:, :, 0, 0] >= threshold
                upper = v[:, :, 1, 0] >= threshold
                wrong = (lower & (g[:, None] <= 0)) | (upper & (g[:, None] >= 0))
                miss = v[:, :, :, 1].max(2) >= threshold
                assert (miss >= wrong).all()
                for m, key in enumerate(labels):
                    z = tab.loc[(case, w, key, a)]
                    assert z.trials == 20000 and not z.failed
                    assert np.isclose(z.miss, miss[:, m].mean(), atol=1.0e-12, rtol=0.0)
                    assert np.isclose(
                        z.wrong, wrong[:, m].mean(), atol=1.0e-12, rtol=0.0
                    )
                    assert z.miss <= a + 3 * np.sqrt(a * (1 - a) / len(g))
    print("PASS 1944 strategy stress cells")


if __name__ == "__main__":
    check()
