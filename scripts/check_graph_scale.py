"""Independent endpoint and discovery-count verifier for common-look experiments."""

from pathlib import Path
import numpy as np
import pandas as pd

from check_retirement import load_input, subset


def check():
    root = Path("results/graph_scale")
    frame = pd.read_csv(root.with_suffix(".csv")).set_index(
        ["panel", "law", "m", "alpha", "method"]
    )
    assert frame.index.is_unique and len(frame) == 432
    ref = frame.to_dict("index")
    for k, panel in enumerate(("swe_verified", "reward", "wild")):
        x, _, _ = load_input(panel)
        for law in (0, 1):
            parts = []
            for i in range(4):
                with np.load(root / f"{panel}-{law}-{i}.npz") as f:
                    assert f["seed"] == 171000000 + k * 1000000 + i * 2500
                    parts.append((f["records"], f["labels"]))
            data, ids = [np.concatenate(a) for a in zip(*parts, strict=True)]
            assert data.shape == (10000, 4, 3, 6, 9)
            assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
            assert (data >= 0).all() and (data[..., 0] <= 16).all()
            assert (data[..., 1] >= data[..., 2]).all()
            assert (data[..., 3] >= data[..., 5]).all() and (
                data[..., 4] >= data[..., 6]
            ).all()
            assert (data[..., 1] <= data[..., 3] + data[..., 4]).all()
            assert np.array_equal(data[..., 0] > 0, data[..., 1] > 0)
            assert np.array_equal(data[..., 0] > 0, data[..., 3] + data[..., 4] > 0)
            assert np.all(data[..., 7] >= data[..., 8])
            assert np.all(data[..., 5:7][:, :, :, 0] <= data[..., 5:7][:, :, :, 1])
            assert np.all(data[..., 5:7][:, :, :, 1] <= data[..., 5:7][:, :, :, 2])
            assert np.all(data[..., 5:7][:, :, :, 1] <= data[..., 5:7][:, :, :, 3])
            for ix, m in enumerate([6, 10, 20, 30]):
                scores = x.sum(axis=1)[ids[:, :m]]
                positive = (scores[:, :, None] < scores[:, None, :]).sum(axis=(1, 2))
                for j, a in enumerate((0.01, 0.05, 0.1)):
                    for h, label in enumerate(
                        ("direct", "shortcut", "path", "cut", "e-Holm", "e-BH")
                    ):
                        key = (panel, law, m, a, label)
                        t, r, w, true, false, half, bad, top, miss = data[:, ix, j, h].T
                        assert np.all(true <= positive)
                        assert np.all(false <= m * (m - 1) - positive)
                        assert not np.any((miss > 0) & (bad == 0))

                        def fdp(wrong, tot):
                            return np.mean(
                                np.divide(
                                    wrong, tot, out=np.zeros(len(t)), where=tot > 0
                                )
                            )

                        row = dict(
                            trials=len(t),
                            fwer=(false > 0).mean(),
                            fdr=fdp(false, true + false),
                            first_fdr=fdp(w, r),
                            half_fdr=fdp(bad, half + bad),
                            recall=true.sum() / positive.sum(),
                            half_recall=half.sum() / positive.sum(),
                            first_fraction=np.median(np.where(t > 0, t / 16, 1.0)),
                        )
                        if h < 5:
                            row.update(top3=top.mean(), top3_miss=(miss > 0).mean())
                            risk = row["fwer"]
                        else:
                            assert not top.any() and not miss.any()
                            risk = max(row["first_fdr"], row["fdr"], row["half_fdr"])
                        assert risk <= a + 3 * np.sqrt(a * (1 - a) / len(t))
                        assert not ref[key]["failed"]
                        subset(ref, key, row)
    print("PASS 432 larger-roster cells, first, halfway and final discoveries")


if __name__ == "__main__":
    check()
