"""Recompute reported risks from first hits and labeled targets. Use vectorized Boolean comparisons."""

import numpy as np, pandas as pd
from pathlib import Path

A = [0.01, 0.05, 0.10]
R = [
    "R1-iid",
    "R1-shuffle",
    "R2-group",
    "R2-permute",
    "R3-month",
    "R4-overlap",
    "R5-copy",
    "R5-anchor",
    "R3-simulated",
]
C = ["near", "centered", "separated"]
M = [
    "Rank-F",
    "Rank-S",
    "WSR hedge",
    "PrPl-EB",
    "CELEUS component",
    "aGRAPA collapse",
    "Wald peeking",
    "Wilson peeking",
    "McNemar peeking",
]


def check(external=False):
    root = Path("results/external" if external else "results")
    df = pd.read_csv(root / "replay.csv")
    files = sorted((root / "replay").glob("*.npz"))
    assert len(files) == (24 if external else 192)
    assert df.reps.eq(10000).all() and df.panel.nunique() == (1 if external else 8)
    assert not df.duplicated(["panel", "mode", "regime", "method", "alpha"]).any()
    data = df.set_index(["panel", "mode", "regime", "method", "alpha"]).sort_index()
    matrices = {}
    for p in df.panel.unique():
        s = pd.read_parquet("data/processed/" + p + "_scores.parquet")
        matrices[p] = np.stack(s.score[s.eligible]).astype(int)
    checked = 0
    seeds = set()
    for path in files:
        panel, mode, regime = path.stem.split("-")
        mode = int(mode)
        regime = int(regime)
        x = matrices[panel]
        with np.load(path) as raw:
            h = raw["hit"].astype("int32")
            target, actual, quarter, ids = raw["stats"].T
            n = int(raw["n"])
            seed = int(raw["seed"])
            assert seed not in seeds
            seeds.add(seed)
            assert h.shape == (10000, 9, 3, 2) and n == x.shape[1]
            i, j = raw["pairs"][ids.astype(int)].T
        assert (h <= n).all() and np.all(
            # Only rules whose stakes are invariant across levels must have nested hits.
            np.diff(np.where(h != 0, h, n + 1)[:, [0, 1, 5, 6, 7, 8]], axis=2) <= 0
        )
        delta = (x.sum(1)[i] - x.sum(1)[j]) / n
        assert (
            np.all(np.abs(delta) <= 0.02)
            if mode < 2
            else np.all((abs(delta) >= 0.1) & (abs(delta) <= 0.2))
        )
        assert np.allclose(
            target, delta * (mode != 1) * (0.8 if regime == 8 else 1.0), atol=1e-12
        )
        if regime not in [0, 6, 7]:
            assert np.allclose(target, actual, atol=1e-12)
        truth = actual if regime in (6, 7) else target
        pos = truth > 1.0e-10
        neg = truth < -1.0e-10
        for k, method in enumerate(M):
            if (k == 5 and regime == 0) or (k >= 6 and (regime == 8 or mode == 1)):
                continue
            for a, alpha in enumerate(A):
                u, v = h[:, k, a, :].T
                ub = (u > 0) & ~pos
                vb = (v > 0) & ~neg
                b = ub | vb
                c = ((u > 0) & pos) | ((v > 0) & neg)
                time = np.minimum(np.where(u == 0, n, u), np.where(v == 0, n, v))
                t = np.where((u > 0) & pos, u, np.where((v > 0) & neg, v, n))
                clean = ((u > 0) & (target <= 0)) | ((v > 0) & (target >= 0))
                z = dict(
                    any_wrong=b.mean(),
                    wrong_edges=(ub.sum() + vb.sum()) / ((~pos).sum() + (~neg).sum()),
                    wrong_clean=clean.mean(),
                    rank_flip=(quarter * truth < -1e-9).mean(),
                    true_call=c.mean(),
                    median_time=np.median(time),
                    median_true_time=np.median(t),
                    false_q1=((ub & (4 * u <= n)) | (vb & (4 * v <= n))).mean(),
                    false_q2=((ub & (2 * u <= n)) | (vb & (2 * v <= n))).mean(),
                    fraction_saved=np.mean(n - time) / n,
                    correct_only_saved=np.mean((n - t) * (~b)) / n,
                )
                d = data.loc[(panel, C[mode], R[regime], method, alpha)]
                if not np.allclose(
                    d[list(z)].to_numpy(dtype=float),
                    list(z.values()),
                    rtol=1.0e-10,
                    atol=1.0e-11,
                ):
                    raise ValueError((path, k, a, z, d))
                if (regime == 1 and k in [0, 4]) or (regime == 0 and k in [1, 2, 3]):
                    assert b.mean() <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / len(u))
                checked += 1
    assert checked == len(df)
    print("PASS", checked, "pair replay cells")


if __name__ == "__main__":
    check()
