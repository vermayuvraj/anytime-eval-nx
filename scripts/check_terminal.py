"""Recompute every terminal risk and savings figure from per-trajectory maxima/times."""

from pathlib import Path
import numpy as np, pandas as pd
import math


def check():
    root = Path("results/fuzz")
    df = pd.read_csv(root / "terminal.csv")
    cases = pd.read_csv(root / "obstruction.csv").case.unique()
    tab = df.set_index(["case", "width", "method", "alpha"])
    assert len(tab) == 1296 and tab.index.is_unique and len(cases) == 27
    N = 5000
    count = 0
    for k, case in enumerate(cases):
        for w in (0, 64, 4096, -5):
            with np.load(root / f"terminal/{k}-{w}.npz") as z:
                f = z["hit"].astype(int)
                mx = z["peak"]
                at = z["when"]
                g, y, cp, cm, refund, judge = z["info"].T
                assert z["seed"] == 41000000 + k * 100000 and z["n"] == N
            assert f.shape == (20000, 4, 2, 3) and mx.shape == (20000, 4, 2, 2)
            assert np.isfinite(mx).all() and np.all(mx >= 0) and at.max() <= N
            assert np.array_equal(mx > 0, at > 0) and np.all(
                np.diff(mx[:, :3], axis=1) >= -1e-10
            )
            assert (abs(y - g) <= judge).all() and (refund >= 0).all()
            assert np.all((cp == 0) | (g > 0)) and np.all((cm == 0) | (g < 0))
            assert f.max() <= N and np.all(
                np.diff(np.where(f == 0, N + 1, f), axis=3) <= 0
            )
            if k in [0, 1, 2, 3, 5, 11, 13, 14, 15, 18, 20, 21]:
                assert not g.any()
            if k in [15, 16]:
                # Large movement allowances still permit late hits once the sign is deterministic.
                deterministic = np.stack([cp, cm], axis=1)[:, None, :, None]
                assert np.all((f == 0) | ((deterministic > 0) & (f >= deterministic)))
            for j, level in enumerate([0.01, 0.05, 0.1]):
                cut = math.log(2 / level)
                assert np.array_equal(f[:, :, :, j] > 0, mx[:, :, :, 0] >= cut)
                for m, label in enumerate(["reserve", "refund", "chord", "adaptive"]):
                    item = tab.loc[(case, w, label, level)]
                    fail = (mx[:, m, 0, 1] >= cut) | (mx[:, m, 1, 1] >= cut)
                    a, b = f[:, m, :, j].T
                    p = (a > 0) | (cp > 0)
                    q = (b > 0) | (cm > 0)
                    bad = (p & (g <= 0)) | (q & (g >= 0))
                    win = (p & (g > 0)) | (q & (g < 0))
                    assert not (bad & ~fail).any()
                    assert item.trials == len(g) and not item.failed
                    assert fail.mean() <= level + 3 * math.sqrt(
                        level * (1 - level) / len(g)
                    )
                    e = np.minimum(np.where(a, a, N + 1), np.where(b, b, N + 1))
                    c = np.minimum(np.where(cp, cp, N + 1), np.where(cm, cm, N + 1))
                    stop = np.minimum(N, np.minimum(e, c))
                    z = dict(
                        interval_miss=fail.mean(),
                        any_wrong=bad.mean(),
                        correct=win.mean(),
                        before_completion=(e < c).mean(),
                        median=np.median(stop),
                        saved=(N - stop).mean() / N,
                        clean_saved=((N - stop) * (win & ~bad)).mean() / N,
                    )
                    assert np.allclose(
                        item[list(z)].values.astype(float),
                        list(z.values()),
                        rtol=1e-10,
                        atol=1e-12,
                    )
                    count += 1
    assert count == len(tab)
    print("PASS", count, "terminal interval, edge, completion and power cells")


if __name__ == "__main__":
    check()
