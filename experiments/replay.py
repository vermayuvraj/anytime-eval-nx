"""Pairwise audits. Save both directional first-hit times for every path."""

import math
from pathlib import Path
from scipy.stats import norm, binom
import numpy as np, pandas as pd, numba as nb
from experiments.kernels import rank_step, pair_step, agrapa_rate, ALPHA
from experiments.streams import NREP, RNG0, REGIMES, setup, sets, available, pair_stream
from scripts.monitor import Monitor
from scripts.panels import NAMES

METHODS = [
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
MODES = ["near", "centered", "separated"]
BASE = Path("results/replay")


def fixed_cut(n):
    # Columns by discordance count, alpha, then method. Test both directions.
    arr = np.full((n + 1, 3, 3), n + 1, dtype=np.int32)
    k = np.arange(1, n + 1)
    for j, a in enumerate(ALPHA):
        z = norm.isf(a / 2)
        arr[1:, j, 0] = np.ceil((k + z * k / np.sqrt(k + z * z)) * 0.5).astype(int)
        arr[1:, j, 1] = np.ceil((k + z * np.sqrt(k)) * 0.5).astype(int)
        arr[1:, j, 2] = (binom.isf(a / 2, k, 0.5) + 1).astype(int)
    return arr


@nb.njit(cache=True, inline="always")
def record(out, j, val, rev, t):
    for k in range(3):
        cutoff = 2.0 / ALPHA[k]
        if val >= cutoff and out[j, k, 0] == 0:
            out[j, k, 0] = t
        if rev >= cutoff and out[j, k, 1] == 0:
            out[j, k, 1] = t


@nb.njit(cache=True)
def path(d, order, g, counts, cut, binary, collapse):
    n = len(d)
    out = np.zeros((9, 3, 2), np.int32)
    gf = np.ones(5)
    gr = np.ones(5)
    sf = np.ones(5)
    sr = np.ones(5)
    s = 0.0
    v = 0.25
    cv = 0.25
    cz = 0.0
    wh = 1.0
    rh = 1.0
    eb = 0.0
    rb = 0.0
    ce = 1.0
    rc = 1.0
    w = 0
    l = 0
    q = np.zeros(len(counts))
    q2 = np.zeros(len(counts))
    p = np.zeros_like(counts)
    sg = ss = var = inv = 0.0
    ng = df = 0
    ap = am = 1.0
    quarter = 0.0
    for i in range(n):
        z = d[i]
        t = i + 1
        f = rank_step(gf, z, -s / (n - i))
        r = rank_step(gr, -z, s / (n - i))
        record(out, 0, f, r, t)
        fs = rank_step(sf, z, 0.0)
        rs = rank_step(sr, -z, 0.0)
        record(out, 1, fs, rs, t)
        lp, lm, hp, hm, cp, cm = pair_step(z, t, n, s, v, cv, math.log(40.0))
        wh = min(wh * hp, 1.0e140)
        rh = min(rh * hm, 1.0e140)
        eb += lp
        rb += lm
        ce = min(ce * cp, 1.0e140)
        rc = min(rc * cm, 1.0e140)
        record(out, 2, wh, rh, t)
        for j in range(3):
            if eb >= math.log(2 / ALPHA[j]) and out[3, j, 0] == 0:
                out[3, j, 0] = t
            if rb >= math.log(2 / ALPHA[j]) and out[3, j, 1] == 0:
                out[3, j, 1] = t
        record(out, 4, ce, rc, t)
        if collapse:
            h = g[order[i]]
            q[h] += z
            q2[h] += z * z
            p[h] += 1
            if p[h] == counts[h]:
                J = counts[h]
                m = q[h] / J
                a = agrapa_rate(ng, sg, ss, var, df, inv, J)
                b = agrapa_rate(ng, -sg, ss, var, df, inv, J)
                ap *= 1 + a * m
                am *= 1 - b * m
                record(out, 5, ap, am, t)
                # The within-group sum of squares enters only after this step.
                ng += 1
                sg += m
                ss += m * m
                inv += 1 / J
                df += J - 1
                var += q2[h] - J * m * m
        if binary:
            w += int(z > 0.0)
            l += int(z < 0.0)
            for j in range(3):
                for k in range(3):
                    if w >= cut[w + l, j, k] and out[6 + k, j, 0] == 0:
                        out[6 + k, j, 0] = t
                    if l >= cut[w + l, j, k] and out[6 + k, j, 1] == 0:
                        out[6 + k, j, 1] = t
        y = (s + (n - i) * z) / n
        cz += y
        cv += 0.25 * (y - cz / (i + 2)) ** 2
        s += z
        v += 0.25 * (z - s / (i + 2)) ** 2
        if t == n // 4:
            quarter = s
    return out, s / n, quarter


@nb.njit(parallel=True, cache=True)
def simulate(x, g, month, tags, pairs, mode, regime, cut, reps, seed):
    counts = np.bincount(g)
    hit = np.empty((reps, 9, 3, 2), np.int32)
    stats = np.empty((reps, 4))
    for r in nb.prange(reps):
        np.random.seed(seed + r)
        d, order, target, p = pair_stream(x, g, month, tags, pairs, mode, regime)
        h, actual, quarter = path(
            d, order, g, counts, cut, mode != 1 and regime != 8, regime != 0
        )
        hit[r] = h
        stats[r, 0] = target
        stats[r, 1] = actual
        stats[r, 2] = quarter
        stats[r, 3] = p
    return hit, stats


def summarize(panel, mode, regime, h, s, n):
    base = s[:, 0]
    observed = s[:, 1]
    truth = base if regime not in [6, 7] else observed
    truth = np.where(np.abs(truth) < 1.0e-10, 0.0, truth)
    counts = np.column_stack([truth <= 0, truth >= 0])
    rows = []
    for method, name in enumerate(METHODS):
        if method == 5 and regime == 0:
            continue
        if method > 5 and (mode == 1 or regime == 8):
            continue
        for j, alpha in enumerate(ALPHA):
            t = h[:, method, j, :]
            wrong = (t > 0) & counts
            right = (t > 0) & ~counts
            wrong_time = np.where(wrong, t, n + 1).min(1)
            done = np.where(t > 0, t, n).min(1)
            first = np.minimum(np.where(right, t, n + 1).min(1), n)
            rows.append(
                dict(
                    panel=panel,
                    mode=MODES[mode],
                    regime=REGIMES[regime],
                    method=name,
                    alpha=alpha,
                    reps=len(t),
                    any_wrong=wrong.any(1).mean(),
                    wrong_edges=wrong.sum() / counts.sum(),
                    wrong_clean=(
                        ((t[:, 0] > 0) & (base <= 0)) | ((t[:, 1] > 0) & (base >= 0))
                    ).mean(),
                    rank_flip=(s[:, 2] * truth < -1.0e-9).mean(),
                    true_call=right.any(1).mean(),
                    false_q1=(wrong_time <= n // 4).mean(),
                    false_q2=(wrong_time <= n // 2).mean(),
                    median_time=np.median(done),
                    median_true_time=np.median(first),
                    fraction_saved=1.0 - done.mean() / n,
                    correct_only_saved=np.where(
                        wrong.any(1), 0.0, 1 - first / n
                    ).mean(),
                )
            )
    return rows


def run():
    BASE.mkdir(exist_ok=True, parents=True)
    records = []
    for ki, panel in enumerate(NAMES):
        x, g, month, tags = setup(panel)
        n = len(g)
        cut = fixed_cut(n)
        for mode in range(3):
            pairs = sets(x, mode)
            for regime in available(panel):
                seed = RNG0 + ki * 1000000 + mode * 200000 + regime * 20000
                dst = BASE / f"{panel}-{mode}-{regime}.npz"
                if dst.exists():
                    with np.load(dst) as d:
                        h = d["hit"]
                        s = d["stats"]
                        assert d["seed"] == seed and len(s) == NREP
                else:
                    h, s = simulate(
                        x, g, month, tags, pairs, mode, regime, cut, NREP, seed
                    )
                    np.savez_compressed(
                        dst,
                        hit=h.astype(np.uint16),
                        stats=s,
                        seed=seed,
                        n=n,
                        pairs=pairs,
                    )
                records.extend(summarize(panel, mode, regime, h, s, n))
            print(panel, MODES[mode], len(records), flush=True)
        pd.DataFrame(records).to_csv(
            "results/replay.csv", index=False, float_format="%.12g"
        )


if __name__ == "__main__":
    x, g, month, tags = setup("swe_lite")
    simulate(x, g, month, tags, sets(x, 0), 0, 1, fixed_cut(len(g)), 10, 0)
    with Monitor("pair-replay"):
        run()
