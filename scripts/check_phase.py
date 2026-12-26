"""Validate each sensitivity cell directly from first-hit and endpoint arrays."""

from pathlib import Path
import numpy as np
import pandas as pd


def check():
    base = Path("results/fuzz")
    tab = pd.read_csv(base / "phase.csv").set_index(["cell", "method", "alpha"])
    assert len(tab) == 570 and tab.index.is_unique
    cells = [
        ("groups", x, y)
        for x in (0.02, 0.1, 0.2, 0.4, 0.6, 0.8)
        for y in (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8)
    ]
    cells.extend(
        ("markov", x, y)
        for x in (250, 1250, 2500, 4000, 4500, 4750, 5000)
        for y in (0, 0.3, 0.6, 0.85, 0.95)
    )
    cells.extend(
        ("judge", x, y)
        for x in (1250, 4000, 5000)
        for y in (0, 0.01, 0.025, 0.05, 0.1, 0.2)
    )
    for i, (kind, x, y) in enumerate(cells):
        with np.load(base / f"phase/{i}.npz") as f:
            assert f["seed"] == 135000000 + i * 100000
            hit, truth, peak, err = f["hit"], f["truth"], f["peak"], f["error"]
        assert hit.shape == (20000, 2, 2, 3) and peak.shape == (20000, 2)
        assert np.all((hit > 0) & (hit <= 5001))
        assert np.isfinite(peak).all() and (peak >= 0).all()
        assert np.allclose(err, 2500 * y if kind == "judge" else 0, atol=1.0e-8, rtol=0)
        assert np.all(np.abs(truth) <= 5000)
        assert np.all(np.diff(hit.astype(int), axis=3) <= 0)
        for j, alpha in enumerate([0.01, 0.05, 0.10]):
            crossed = (np.exp(np.minimum(peak, 25)) >= 2 / alpha).any(1)
            guard = alpha + 3 * np.sqrt(alpha * (1 - alpha) / len(truth))
            assert crossed.mean() <= guard
            for k, name in enumerate(["unadjusted", "NX"]):
                row = tab.loc[i, name, alpha]
                assert row.kind == kind and row.x == x and row.y == y and not row.failed
                t1, t2 = hit[:, k, :, j].T
                wrong = ((t1 <= 5000) & (truth <= 0)) | ((t2 <= 5000) & (truth >= 0))
                correct = ~wrong & (
                    ((t1 <= 5000) & (truth > 0)) | ((t2 <= 5000) & (truth < 0))
                )
                value = np.maximum(0, 5000 - np.minimum(t1, t2).astype(int)) * correct
                if k == 1:
                    assert not (wrong & ~crossed).any()
                if (
                    k == 1
                    or (kind == "markov" and x == 5000)
                    or (kind == "judge" and x == 5000 and y == 0)
                ):
                    assert wrong.mean() <= guard
                assert row.trials == len(truth)
                assert np.allclose(
                    [row.risk, row.endpoint_miss, row.saved, row.correct],
                    [
                        wrong.mean(),
                        crossed.mean(),
                        value.sum() / len(truth) / 5000,
                        correct.mean(),
                    ],
                    rtol=1.0e-10,
                    atol=1.0e-12,
                )
    print("PASS 570 cluster, persistence and judge-sensitivity cells")


if __name__ == "__main__":
    check()
