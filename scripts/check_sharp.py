"""Independent occupancy and hypergeometric calculation of the access boundary."""

from pathlib import Path
from functools import lru_cache
import numpy as np, pandas as pd
from scipy.stats import hypergeom
from math import sqrt, log

N = 5000
LEVELS = (0.01, 0.05, 0.1)
WIDTHS = (64, 512, 2500, 5000)


def cutoffs(w, m, big, k):
    # Once all good labels have entered the buffer, count distinct good slots
    # touched by uniform draws with replacement. The last B-1 draws are a permutation.
    prefix = max(0, big - w + 1)
    good = big - prefix
    end = N - w + 1
    r = np.ones(N + 1)
    if k >= N - m:
        return r
    vec = np.zeros(good + 1)
    vec[0] = 1.0
    prob = np.arange(good, -1, -1) / w
    for t in range(prefix + 1, min(end, m + k) + 1):
        inc = vec * prob
        vec -= inc
        vec[1:] += inc[:-1]
        r[t] = vec[max(0, t - prefix - k) :].sum()
        if r[t] < 0.00001:
            r[t + 1 :] = 0.0
            return r
    if end < m + k:
        keep = vec > 0
        found = np.flatnonzero(keep)
        for t in range(end + 1, m + k + 1):
            r[t] = vec[keep] @ hypergeom.sf(
                t - k - prefix - found - 1, w - 1, good - found, t - end
            )
            if r[t] < 0.00001:
                r[t + 1 :] = 0.0
                return r
    r[m + k + 1 :] = 0.0
    return r


@lru_cache(None)
def audit(w, z, D, K):
    m = N * 4 // (4 + z)
    big = min(N, (N + D) * 4 // (4 + z))
    r = cutoffs(w, m, big, K)
    ts = np.array([next(iter(np.flatnonzero(r <= a)), N + 1) for a in LEVELS])
    return ts, r


def alt_time(w, z, D, K):
    t = np.arange(N)
    a = np.minimum(w, N - t)
    raw = (D + N - t - a - z * t / 4) / a
    b = np.maximum(-0.99, raw)
    lam = np.where((t > 0) & (z / 4 > raw), 0.25 / (1 + b), 0.0)
    values = np.cumsum(np.log(1 + lam * (z / 4 - b)) + lam * (b - raw))
    p = np.cumsum(lam / a)
    deriv = lam / (1 - lam * (1 + b))
    values -= 2 * K * (p + np.maximum.accumulate(deriv - p))
    done = (1 + z / 4) * np.maximum(0, t + 1 - K) > N
    return [
        next(iter(np.flatnonzero(done | (values >= log(2 / v)))), N) + 1 for v in LEVELS
    ]


def check():
    root = Path("results/fuzz")
    nulls = pd.read_csv(root / "sharp_null.csv")
    nc = nulls.set_index(["width", "delta", "D", "K", "alpha"])
    pop = pd.read_csv(root / "sharp_pop.csv")
    pc = pop.set_index(["case", "width", "alpha"])
    cases = pd.read_csv(root / "obstruction.csv").case.unique()
    assert nc.index.is_unique and pc.index.is_unique
    assert len(pc) == 324 and len(nc) == 240
    for j, c in enumerate(cases):
        for w in WIDTHS:
            with np.load(root / f"sharp/pop-{j}-{w}.npz") as data:
                stop = data["stop"]
                fail = data["fail"]
                peak = data["peak"]
                g = data["truth"]
                assert data["seed"] == 50000000 + j * 100000 and g.shape == (20000,)
            D = (
                N
                if j == 15
                else N * (N - 1)
                if j == 16
                else 498
                if j in (17, 19, 25)
                else 0
            )
            K = 2500 if j in (18, 20, 26) else 0
            for l, a in enumerate(LEVELS):
                row = pc.loc[(c, w, a)]
                assert (
                    row.D == D
                    and row.K == K
                    and row.trials == len(g)
                    and not row.failed
                )
                t = stop[:, :, l]
                wrong = ((t[:, 0] <= N) & (g <= 0)) | ((t[:, 1] <= N) & (g >= 0))
                miss = peak.max(1) >= log(2 / a)
                assert (miss >= wrong).all()
                calls = np.minimum(N, t.min(1))
                z = dict(
                    miss=miss.mean(),
                    gated=wrong.mean(),
                    median=np.median(calls),
                    saved=(N - calls).mean() / N,
                )
                for i, key in enumerate(["quarter", "one"]):
                    ts, _ = audit(w, [1, 4][i], D, K)
                    z[key] = ((g <= 0) & (ts[l] < fail[:, 0, i])).mean()
                assert np.allclose(
                    row[list(z)].values.astype(float),
                    list(z.values()),
                    atol=1e-10,
                    rtol=1e-11,
                )
                assert max(
                    z[q] for q in ["quarter", "one", "miss", "gated"]
                ) <= a + 3 * sqrt(a * (1 - a) / len(g))
    for h, z in enumerate([1, 4]):
        for D in (0, 250):
            for w in WIDTHS:
                for K in (0, 1, 4, 16, 64):
                    with np.load(
                        root / f"sharp/witness-{w}-{z * 1024}-{D}-{K}.npz"
                    ) as data:
                        assert data["seed"] == 55000000 + 1000000 * h + 1000 * D
                        stop = data["stop"]
                        fail = data["fail"]
                        peak = data["peak"]
                    ts, risks = audit(w, z, D, K)
                    gate = alt_time(w, z, D, K)
                    for j, a in enumerate(LEVELS):
                        row = nc.loc[(w, z / 4, D, K, a)]
                        t = ts[j]
                        assert len(fail) == row.trials == 20000 and not row.failed
                        assert row.m == N * 4 // (4 + z) and row.M == (N + D) * 4 // (
                            4 + z
                        )
                        assert row.threshold == t and row.risk <= a < row.previous
                        assert np.allclose(
                            [row.risk, row.previous],
                            risks[[t, t - 1]],
                            rtol=1.0e-9,
                            atol=1.0e-12,
                        )
                        assert row.gated == gate[j]
                        assert np.array_equal(
                            peak.max(1) >= log(2 / a), stop[:, :, j].min(1) <= N
                        )
                        rates = [(fail > t).mean(), (peak.max(1) >= log(2 / a)).mean()]
                        assert np.allclose(
                            rates,
                            [row.empirical, row.gated_error],
                            rtol=1e-11,
                            atol=1e-12,
                        )
                        assert max(rates) <= a + 3 * sqrt(a * (1 - a) / len(fail))
    print(
        "PASS 324 FIFO cells and 240 extremizing nulls via occupancy and hypergeometric law"
    )


if __name__ == "__main__":
    check()
