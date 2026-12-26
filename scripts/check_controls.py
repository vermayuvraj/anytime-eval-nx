"""Check all adaptation trials. Verify one nonmonotone level-tuned trace directly."""

import pandas as pd, numpy as np
from pathlib import Path


def tuned_trace():
    t = pd.read_parquet("data/processed/bcb_instruct_items.parquet")
    s = pd.read_parquet("data/processed/bcb_instruct_scores.parquet")
    x = np.stack(s.score[s.eligible]).astype(int)[
        :, t.sort_values(["cluster_id", "item_id"]).index
    ]
    with np.load("results/probe/bcb_instruct-1-0.npz") as p:
        r = 4765
        rng = np.random.RandomState(int(p["seed"]) + r)
        i, j = p["pairs"][rng.randint(len(p["pairs"]))]
        assert (i, j) == (1, 70)
        expected = p["hit"][r, 10, 1]
    d = (x[j] - x[i])[rng.permutation(len(t))]
    n = len(d)
    time = np.arange(1, n + 1)
    z = (np.cumsum(d) + (n - time) * d) / n
    pre = np.r_[0.25, 0.25 + np.cumsum((z - np.cumsum(z) / (time + 1)) ** 2 / 4)[:-1]]
    for a, q in zip([0.01, 0.05, 0.10], expected):
        stake = np.minimum(1, np.sqrt(2 * np.log(2 / a) / (pre * np.log(1 + time))))
        assert np.flatnonzero(np.cumprod(1 + stake * z / 2) >= 2 / a)[0] + 1 == q
    assert expected.tolist() == [375, 351, 354]


def check():
    root = Path("results/fuzz")
    cases = pd.read_csv(root / "obstruction.csv").case.unique()
    z = pd.read_csv(root / "controls.csv").set_index(["case", "law", "method", "alpha"])
    assert len(z) == 1215 and z.index.is_unique
    for k, c in enumerate(cases):
        for i, l in [(0, "shuffle"), (1, "probe5"), (4, "fifo80")]:
            with np.load(root / f"controls/{k}-{i}.npz") as f:
                assert f["seed"] == 65000000 + 100000 * k
                h = f["hit"]
                g = f["truth"]
            assert h.shape == (20000, 5, 2, 3) and h.min() >= 1 and h.max() <= 5001
            if i == 0:
                assert np.array_equal(h[:, 2], h[:, 3])
            for j, a in enumerate([0.01, 0.05, 0.1]):
                for m, method in enumerate(
                    [
                        "offset-grid",
                        "discard-forced",
                        "Rank-F unadjusted",
                        "Rank-F cached",
                        "CELEUS cached",
                    ]
                ):
                    t = z.loc[(c, l, method, a)]
                    left, right = h[:, m, :, j].T
                    bad = ((left < 5001) & (g <= 0)) | ((right < 5001) & (g >= 0))
                    assert t.trials == len(g) and np.isclose(
                        t.any_wrong, bad.mean(), atol=1.0e-12, rtol=0.0
                    )
                    assert t.inside == (m != 2 or i == 0)
                    assert t.above == (
                        bad.mean() > a + 3 * np.sqrt(a * (1 - a) / len(g))
                    )
                    if t.inside:
                        assert not t.above
    tuned_trace()
    print("PASS 1215 frozen control cells and alpha-specific CELEUS recomputation")


if __name__ == "__main__":
    check()
