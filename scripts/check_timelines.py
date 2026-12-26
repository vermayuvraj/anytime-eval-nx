"""Independent histogram reduction for the first-roster case studies."""

import numpy as np
import pandas as pd


def check():
    df = (
        pd.read_csv("results/figure6_timeline.csv")
        .set_index(["panel", "method", "t"])
        .sort_index()
    )
    assert df.index.is_unique
    length = 0
    for panel in ("swe_verified", "bch", "reward"):
        data = pd.read_parquet(f"data/processed/{panel}_scores.parquet")
        data = data[data.eligible]
        with np.load(f"results/retirement/{panel}-0.npz") as d:
            n = int(d["n"])
            final = np.stack(data.score).astype(int).sum(axis=1)[d["labels"][0]]
            strict = final[:, None] > final[None, :]
            for i in (0, 1, 2, 5):
                values = d["example_hits"][0, 1, i, :, :, 8].astype(int)
                rows = df.loc[panel, str(d["names"][i])].sort_index()
                assert np.array_equal(rows.index, np.arange(n + 1))
                assert np.all(rows.n == n)
                for mask, field in [(strict, "correct"), (~strict, "wrong")]:
                    hist = np.bincount(values[mask], minlength=n + 2)
                    assert np.array_equal(hist.cumsum()[:-1], rows[field])
                counts = np.stack(
                    [
                        np.bincount(y, minlength=n + 2)
                        for y in np.vstack((values, values.T))
                    ]
                )
                width = np.maximum(
                    0, 19 - (counts[:20] + counts[20:]).cumsum(axis=1)[:, :-1]
                )
                assert np.allclose(width.sum(axis=0) / 20, rows.width)
                length += len(rows)
    assert length == len(df)
    print("PASS", length, "timeline rows")


if __name__ == "__main__":
    check()
