"""Census of pairwise calls under specified deterministic orders. These fractions are descriptive."""

import numpy as np, numba as nb, pandas as pd, math
from pathlib import Path
from experiments.kernels import rank_step, pair_step
from scripts.panels import load, orders, NAMES
from scripts.monitor import Monitor

METHODS = ["Rank-F", "Rank-S", "WSR hedge", "PrPl-EB", "CELEUS component"]
ALPHA = 0.05


@nb.njit(cache=True, parallel=True)
def census(x, idx, ii, jj):
    n = len(idx)
    result = np.zeros((len(ii), 5, 2), np.float64)
    time = np.zeros((len(ii), 5, 2), np.int32)
    q = np.zeros((len(ii), 3))
    limit = 2 / ALPHA
    for k in nb.prange(len(ii)):
        a = ii[k]
        b = jj[k]
        gf = np.ones(5)
        gr = np.ones(5)
        sf = np.ones(5)
        sr = np.ones(5)
        S = 0.0
        v = 0.25
        cv = 0.25
        cz = 0.0
        wh = 1.0
        rh = 1.0
        eb = 0.0
        rb = 0.0
        ce = 1.0
        rc = 1.0
        for i in range(n):
            d = x[a, idx[i]] - x[b, idx[i]]
            f = rank_step(gf, d, -S / (n - i))
            r = rank_step(gr, -d, S / (n - i))
            fs = rank_step(sf, d, 0.0)
            rs = rank_step(sr, -d, 0.0)
            lp, lm, hp, hm, cp, cm = pair_step(d, i + 1, n, S, v, cv, math.log(limit))
            wh = min(wh * hp, 1.0e140)
            rh = min(rh * hm, 1.0e140)
            eb += lp
            rb += lm
            ce = min(ce * cp, 1.0e140)
            rc = min(rc * cm, 1.0e140)
            vals = (
                f,
                r,
                fs,
                rs,
                wh,
                rh,
                math.exp(min(eb, 300.0)),
                math.exp(min(rb, 300.0)),
                ce,
                rc,
            )
            for j in range(10):
                method = j // 2
                side = j % 2
                if vals[j] > result[k, method, side]:
                    result[k, method, side] = vals[j]
                if vals[j] >= limit and time[k, method, side] == 0:
                    time[k, method, side] = i + 1
            z = (S + (n - i) * d) / n
            cz += z
            cv += 0.25 * (z - cz / (i + 2)) ** 2
            S += d
            v += 0.25 * (d - S / (i + 2)) ** 2
            if i + 1 == n // 10:
                q[k, 0] = S
            if i + 1 == n // 4:
                q[k, 1] = S
            if i + 1 == n // 2:
                q[k, 2] = S
    return result, time, q


def info(means, ii, jj, peak, stops, prefix, n, keep, alpha=0.05):
    gap = means[ii] - means[jj]
    wrong = np.column_stack([gap <= 0, gap >= 0])
    w = np.max(np.where(wrong, peak, 0), axis=1)
    c = np.max(np.where(~wrong, peak, 0), axis=1)
    f = w >= 2 / alpha
    true = c >= 2 / alpha
    return dict(
        pairs=int(keep.sum()),
        wrong=int(f[keep].sum()),
        correct=int(true[keep].sum()),
        any_wrong=f[keep].mean(),
        correct_share=true[keep].mean(),
        premature_by_quarter=(((stops > 0) & (stops <= n // 4) & wrong).any(1))[
            keep
        ].mean(),
        prefix_flip_q1=(prefix[:, 1][keep] * gap[keep] < 0).mean(),
        max_wrong_e=w[keep].max(),
        false_family20=int((w[keep] >= 380 / alpha).sum()),
    )


def all_panels():
    out = Path("results/census")
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    evidence = []
    sensitivity = []
    for key in NAMES:
        t, s, x = load(key, True)
        n = x.shape[1]
        elig = s.eligible.to_numpy()
        a, b = np.triu_indices(len(x), 1)
        means = x.astype(float).mean(1)
        gap = x.sum(1)[a] - x.sum(1)[b]
        keep = elig[a] & elig[b]
        for order, idx in orders(t).items():
            mx, st, q = census(x, idx, a, b)
            assert np.isfinite(mx).all()
            np.savez_compressed(
                out / f"{key}-{order}.npz",
                peak=mx,
                times=st,
                prefix=q,
                i=a,
                j=b,
                gap=gap,
                keep=keep,
                idx=idx,
            )
            for j, method in enumerate(METHODS):
                for split, take in [
                    ("all", keep),
                    ("near", keep & (np.abs(gap) <= n * 0.02)),
                    ("ties", keep & (gap == 0)),
                    ("unfiltered", np.ones(len(keep), dtype=bool)),
                ]:
                    if not take.any():
                        continue
                    rows.append(
                        dict(
                            panel=key,
                            order=order,
                            method=method,
                            subset=split,
                            **info(means, a, b, mx[:, j], st[:, j], q, n, take),
                        )
                    )
            # At least this many families fail even under Bonferroni across all ordered edges.
            for M in [2, 5, 10, 20, 30]:
                if M > elig.sum():
                    continue
                H = M * (M - 1)
                for j, method in enumerate(METHODS):
                    bad = (
                        np.maximum(
                            np.where(gap <= 0, mx[:, j, 0], 0),
                            np.where(gap >= 0, mx[:, j, 1], 0),
                        )
                        >= H / 0.05
                    ) & keep
                    evidence.append(
                        dict(
                            panel=key,
                            order=order,
                            method=method,
                            M=M,
                            qualifying_pairs=int(bad.sum()),
                            n_pairs=int(keep.sum()),
                        )
                    )
            if order in ("group", "source", "chronological"):
                ids = np.flatnonzero(keep)[
                    np.argsort(
                        -np.maximum(
                            np.where(gap <= 0, mx[:, 0, 0], 0),
                            np.where(gap >= 0, mx[:, 0, 1], 0),
                        )[keep]
                    )[:5]
                ]
                for k in ids:
                    di = (
                        0
                        if gap[k] < 0 or (gap[k] == 0 and mx[k, 0, 0] >= mx[k, 0, 1])
                        else 1
                    )
                    i, j = (a[k], b[k]) if di == 0 else (b[k], a[k])
                    sensitivity.append(
                        dict(
                            panel=key,
                            ordering=order,
                            model_a=s.model[i],
                            model_b=s.model[j],
                            n=n,
                            gap=means[i] - means[j],
                            first=int(st[k, 0, di]),
                            peak=mx[k, 0, di],
                        )
                    )
        print(key, len(s), int(keep.sum()), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/census.csv", index=False, float_format="%.12g")
    pd.DataFrame(evidence).to_csv("results/census_thresholds.csv", index=False)
    pd.DataFrame(sensitivity).to_csv("results/extreme_examples.csv", index=False)
    print(
        df.query("subset=='near' and method=='Rank-F'")
        .pivot(index="panel", columns="order", values="any_wrong")
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    census(np.zeros((2, 10), np.int8), np.arange(10), np.array([0]), np.array([1]))
    with Monitor("census"):
        all_panels()
