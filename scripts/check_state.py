"""Check the state replay without importing generation or betting kernels."""

from pathlib import Path
import numpy as np
import pandas as pd

from check_retirement import load_input, subset, PANELS


def check():
    root = Path("results/state")
    df = pd.read_csv(root.with_suffix(".csv")).set_index(
        ["panel", "band", "law", "mode", "method", "alpha"]
    )
    assert df.index.is_unique and len(df) == 972
    refs = df.to_dict("index")
    panels = PANELS[:-1]
    total = 0
    for k, panel in enumerate(panels):
        matrix, _, _ = load_input(panel)
        n = matrix.shape[1]
        clean = matrix.sum(1)
        a, b = np.triu_indices(len(clean), 1)
        gaps = np.abs(clean[a] - clean[b]) / n
        for j, band in enumerate(["near", "separated"]):
            valid = gaps <= 0.02 if j == 0 else (gaps >= 0.1) & (gaps <= 0.2)
            pairs = np.column_stack([a[valid], b[valid]])
            first = None
            for law in (0, 1):
                with np.load(root / f"{panel}-{j}-{law}.npz") as f:
                    assert f["seed"] == 150000000 + k * 1000000 + 100000 * j
                    assert np.array_equal(f["pairs"], pairs)
                    ids, info, hits, peaks = f["ids"], f["info"], f["hits"], f["peaks"]
                if first is None:
                    first = ids
                else:
                    assert np.array_equal(ids, first)
                assert hits.shape == (10000, 3, 3, 2, 3)
                assert np.all((hits >= 1) & (hits <= n + 1))
                assert np.all(np.diff(hits.astype(int), axis=4) <= 0)
                assert np.all(hits[:, :, 0] <= hits[:, :, 1])
                assert np.all(peaks[:, :, 0] >= peaks[:, :, 1] - 1.0e-10)
                ii, jj = pairs[ids].T
                baseline = clean[ii] - clean[jj]
                for mode, name in enumerate(("momentum", "anchoring", "biased")):
                    truth, writes, observed = info[:, mode].T
                    assert (np.abs(truth - baseline) <= writes).all()
                    assert (writes <= (n - 1) // 20).all()
                    if mode == 2:
                        assert not writes.any()
                        assert np.allclose(
                            observed - truth,
                            np.clip(observed - truth, 0, 0.1 * (n // 2)),
                            atol=1.0e-8,
                        )
                    else:
                        assert np.array_equal(truth, observed)
                    for method, label in enumerate(("NX", "forward", "unadjusted")):
                        for l, level in enumerate((0.01, 0.05, 0.1)):
                            key = (panel, band, law, name, label, level)
                            positive, negative = hits[:, mode, method, :, l].T
                            bad = ((positive <= n) & (truth <= 0)) | (
                                (negative <= n) & (truth >= 0)
                            )
                            good = ((positive <= n) & (truth > 0)) | (
                                (negative <= n) & (truth < 0)
                            )
                            value = (
                                (
                                    n
                                    - np.minimum(
                                        n, np.minimum(positive, negative).astype(int)
                                    )
                                )
                                * good
                                * (~bad)
                            )
                            row = dict(
                                trials=len(truth),
                                n=n,
                                risk=bad.mean(),
                                saved=value.sum() / len(truth) / n,
                                writes=writes.mean(),
                                changed=(truth != baseline).mean(),
                                reversed=(truth * baseline < 0).mean(),
                            )
                            assert not refs[key]["failed"]
                            if method < 2:
                                miss = peaks[:, mode, method].max(axis=1) >= np.log(
                                    2 / level
                                )
                                assert not np.any(bad & ~miss)
                                assert miss.mean() <= level + 3 * np.sqrt(
                                    level * (1 - level) / len(truth)
                                )
                                row["interval_miss"] = miss.mean()
                            else:
                                assert np.isnan(refs[key]["interval_miss"])
                            subset(refs, key, row)
                            total += 1
    print("PASS", total, "counterfactual state and judge cells")


if __name__ == "__main__":
    check()
