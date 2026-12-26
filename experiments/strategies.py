"""Stress-test stake strategies and their equal mixture using directional log capital."""

import numpy as np, numba as nb, math
from experiments.adversary import trace, N, Q
from src.anytime_nx._stakes import choose, RULES


@nb.njit(cache=True, inline="always")
def log_average(v):
    largest = max(v[0], v[1], v[2], v[3], v[4])
    return largest + math.log(
        (
            math.exp(v[0] - largest)
            + math.exp(v[1] - largest)
            + math.exp(v[2] - largest)
            + math.exp(v[3] - largest)
            + math.exp(v[4] - largest)
        )
        * 0.2
    )


@nb.njit(cache=True)
def peaks(y, a, c, b, j, truth):
    # Capital peaks at zero and at the actual terminal value, including start.
    n = len(y)
    out = np.zeros((6, 2, 2))
    for k in range(2):
        side = 1 - 2 * k
        l = np.zeros(5)
        p = np.zeros(5)
        v = np.zeros(5)
        tval = np.zeros(5)
        loss = np.full(5, -math.inf)
        s = s2 = sa = pr = pa = 0.0
        pn = 0
        for t in range(n):
            r = (n - t - a[t] - s + b[t] / Q) / a[t]
            # No stake on a forced label. A released allowance can still increase capital.
            refund = (c[t] + b[t] - c[t + 1] - b[t + 1]) / Q
            for m in range(5):
                z, lam = choose(m, r, s, s2, sa, t, pr, pa, pn)
                if a[t] == 1:
                    lam = 0.0
                x = side * y[t] / Q
                p[m] += lam / a[t]
                l[m] += math.log1p(lam * (x - z)) + lam * (z - r) + p[m] * refund
                if j[t + 1] > 0:
                    h = lam / (1 - lam * (1 + z))
                    h = math.log1p(h * (1 + x)) / (1 + x) if x > -1 else 0.0
                    loss[m] = max(loss[m], h - p[m])
                    v[m] = l[m] - j[t + 1] / Q * (p[m] + loss[m])
                else:
                    v[m] = l[m]
                tval[m] = v[m] - p[m] * side * truth / Q
                out[m, k, 0] = max(out[m, k, 0], v[m])
                out[m, k, 1] = max(out[m, k, 1], tval[m])
            out[5, k, 0] = max(out[5, k, 0], log_average(v))
            out[5, k, 1] = max(out[5, k, 1], log_average(tval))
            x = side * y[t] / Q
            s += x
            s2 += x * x
            sa += abs(x)
            if a[t] > 1:
                pr += x
                pa += abs(x)
                pn += 1
    return out


@nb.njit(cache=True, parallel=True)
def simulate(k, w, reps, seed):
    result = np.empty((reps, 6, 2, 2))
    g = np.empty(reps, np.int64)
    for i in nb.prange(reps):
        y, d, a, c, b, j = trace(k, N, w, seed + i)
        g[i] = d.sum()
        result[i] = peaks(y, a, c, b, j, g[i])
    return result, g


def suite():
    from pathlib import Path
    import pandas as pd
    from experiments.adversary import CASES, REPS
    from scripts.monitor import Monitor

    folder = Path("results/fuzz/stakes")
    folder.mkdir(exist_ok=True, parents=True)
    simulate(2, 0, 6, 0)
    rows = []
    for k, case in enumerate(CASES):
        with Monitor("stakes-" + case):
            for w in (0, -5, 4000, 1250):
                seed = 60000000 + k * 100000
                dst = folder / f"{k}-{w}.npz"
                if not dst.exists():
                    v, g = simulate(k, w, REPS, seed)
                    np.savez_compressed(dst, peak=v, truth=g, seed=seed)
                else:
                    with np.load(dst) as f:
                        v = f["peak"]
                        g = f["truth"]
                        assert int(f["seed"]) == seed
                for m, name in enumerate(RULES):
                    for a in [0.01, 0.05, 0.1]:
                        hit = v[:, m] >= np.log(2 / a)
                        miss = hit[:, :, 1].any(1)
                        bad = (hit[:, :, 0] & np.stack((g <= 0, g >= 0), axis=1)).any(1)
                        assert np.all(~bad | miss)
                        violated = miss.mean() > a + 3 * np.sqrt(a * (1 - a) / len(g))
                        row = dict(
                            case=case,
                            width=w,
                            method=name,
                            alpha=a,
                            trials=len(g),
                            miss=miss.mean(),
                            wrong=bad.mean(),
                            failed=violated,
                        )
                        if violated:
                            print("INVESTIGATE", row, flush=True)
                        rows.append(row)
        pd.DataFrame(rows).to_csv(
            folder.parent / "stakes.csv", index=False, float_format="%.12g"
        )
    print(pd.DataFrame(rows).groupby(["method", "alpha"]).miss.max())
