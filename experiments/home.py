"""Source-assumption controls. Keep path statistics, not just printed rates."""

import math, json
from pathlib import Path
import numpy as np, numba as nb
from scipy.stats import binom, norm, t as tdist
from scripts.monitor import Monitor
from experiments.kernels import ALPHA, rank_step, pair_step, agrapa_rate, bb_pair

LABELS = [
    "PrPl-EB",
    "WSR hedged",
    "RankCS-S exact (3)",
    "RankCS-S shortcut (3)",
    "RankCS-F exact (3)",
    "RankCS-F shortcut (3)",
    "CELEUS pool adaptive",
    "CELEUS population bound",
    "aGRAPA clusters",
    "BB-EDGE full panels",
    "CELEUS pool uniform",
    "McNemar fixed",
    "Bonferroni fixed",
    "Holm fixed",
    "Wald fixed",
    "Wilson fixed",
    "CR1 fixed",
    "block bootstrap fixed",
]
APPROX = {"Wald fixed", "Wilson fixed", "CR1 fixed", "block bootstrap fixed"}
REPS = 40000
SEED = 182457


@nb.njit(cache=True)
def ranked(x, finite):
    n = len(x)
    e = np.ones((3, 3, 5))
    pair = np.zeros((3, 3))
    tot = np.zeros(3)
    peak = 0.0
    shortcut = 0.0
    for i in range(n):
        avg = 0.0
        for j in range(3):
            for k in range(3):
                if j == k:
                    continue
                b = (tot[k] - tot[j]) / (n - i) if finite else 0.0
                val = rank_step(e[j, k], x[i, j] - x[i, k], b)
                pair[j, k] = val
                avg += val
        peak = max(peak, avg / 6.0)
        for j in range(3):
            tot[j] += x[i, j]
            for k in range(3):
                if j == k:
                    continue
                l = 3 - j - k
                shortcut = max(
                    shortcut, (pair[j, k] + min(pair[j, l], pair[l, k])) / 6.0
                )
    return peak, shortcut


@nb.njit(cache=True)
def adaptive_pool(n):
    # Two labeled strata. The proxy gives 3 times the score to the upper stratum.
    remain = np.array([n // 2, n // 2])
    pos = np.array([n // 8, 3 * n // 8])
    paid = 0.0
    signal = np.empty(n)
    for t in range(n):
        p = 0.4 * remain[0] / (n - t) + 0.6 * remain[0] / (remain[0] + 3 * remain[1])
        j = int(np.random.random() >= p)
        q = (p if j == 0 else 1.0 - p) / remain[j]
        y = int(np.random.random() < pos[j] / remain[j])
        signal[t] = (
            paid + 0.25 * remain[0] + 0.75 * remain[1] + (y - 0.25 - 0.5 * j) / q
        ) / n
        paid += y
        remain[j] -= 1
        pos[j] -= y
    return signal


@nb.njit(cache=True)
def ce_peak(signal, m, a, b):
    v = 0.25
    tot = 0.0
    plus = np.ones(3)
    minus = np.ones(3)
    mx = np.ones(3)
    for i in range(len(signal)):
        z = (signal[i] - a) / (b - a)
        for j in range(3):
            f = math.sqrt(2 * math.log(2 / ALPHA[j]) / (v * math.log(i + 2)))
            plus[j] *= 1 + min(f, 1 / (m + 0.5)) * (z - m)
            minus[j] *= 1 - min(f, 1 / (1.5 - m)) * (z - m)
            mx[j] = max(mx[j], (plus[j] + minus[j]) * 0.5)
        tot += z
        v += (z - (tot + 0.5) / (i + 2)) ** 2
    return mx


@nb.njit(cache=True)
def iid_peaks(d):
    n = len(d)
    V = 0.25
    S = 0.0
    eb = np.zeros((3, 2))
    h = np.ones((3, 2))
    peak = np.ones((2, 3))
    for i in range(n):
        for j in range(3):
            p, m, r, s, _, _ = pair_step(
                d[i], i + 1, n, S, V, 0.25, math.log(2 / ALPHA[j])
            )
            eb[j, 0] += p
            eb[j, 1] += m
            h[j, 0] *= r
            h[j, 1] *= s
            peak[0, j] = max(
                peak[0, j], 0.5 * math.exp(min(300.0, max(eb[j, 0], eb[j, 1])))
            )
            peak[1, j] = max(peak[1, j], 0.5 * max(h[j, 0], h[j, 1]))
        S += d[i]
        V += (0.5 * (d[i] - S / (i + 2))) ** 2
    return peak


@nb.njit(cache=True)
def cluster_path(groups):
    s = ss = var = inv = 0.0
    df = 0
    e = 1.0
    ep = 1.0
    peak = 1.0
    for n in range(groups):
        j = (
            10
            if n < 25
            else min(
                40,
                max(
                    1,
                    int(
                        round(
                            math.sqrt(
                                10
                                * max(1e-10, var / df)
                                / max(
                                    1e-10,
                                    (ss - s * s / n) / (n - 1) - var / df * inv / n,
                                )
                            )
                        )
                    ),
                ),
            )
        )
        a = agrapa_rate(n, s, ss, var, df, inv, j)
        b = agrapa_rate(n, -s, ss, var, df, inv, j)
        p = 0.8 if np.random.random() < 0.5 else 0.2
        y = 2 * np.random.binomial(j, p) / j - 1.0
        e *= 1 + a * y
        ep *= 1 - b * y
        peak = max(peak, 0.5 * max(e, ep))
        s += y
        ss += y * y
        var += j * (1.0 - y * y)
        df += j - 1
        inv += 1 / j
    return peak


@nb.njit(parallel=True, cache=True)
def simulate(reps, n, seed):
    out = np.ones((reps, 11, 3))
    for r in nb.prange(reps):
        np.random.seed(seed + r)
        x = np.empty((n, 3))
        for i in range(n):
            p = 0.8 if np.random.random() < 0.5 else 0.2
            for j in range(3):
                x[i, j] = int(np.random.random() < p)
        ps, sc = ranked(x, False)
        d = x[:, 0] - x[:, 1]
        out[r, :2, :] = iid_peaks(d)
        # Population event upper bound. Apply two error budgets at half level.
        u = x[:, 0]
        mu = u.mean()
        signal = np.empty(n)
        sumx = 0.0
        for i in range(n):
            signal[i] = (sumx + (n - i) * u[i]) / n
            sumx += u[i]
        # Evaluate alpha-specific capital for the exact random pool mean.
        V = 0.25
        ss = 0.0
        lp = np.ones(3)
        lm = np.ones(3)
        emax = np.ones(3)
        for t in range(1, n + 1):
            z = signal[t - 1]
            for j in range(3):
                f = math.sqrt(2 * math.log(4 / ALPHA[j]) / (V * math.log1p(t)))
                lp[j] *= 1 + min(f, 1 / (mu + 0.5)) * (z - mu)
                lm[j] *= 1 - min(f, 1 / (1.5 - mu)) * (z - mu)
                emax[j] = max(emax[j], 0.5 * (lp[j] + lm[j]))
            ss += z
            V += (z - (0.5 + ss) / (t + 1)) ** 2
        for j in range(3):
            out[r, 7, j] = max(0.5 * emax[j], math.exp(2 * n * (mu - 0.5) ** 2) / 4.0)
        # Uniform permutation of equal-total rows.
        idx = np.random.permutation(n)
        for i in range(n):
            for j in range(3):
                x[i, j] = int(idx[i] % 6 == j or idx[i] % 6 >= 4)
        pf, sf = ranked(x, True)
        y = np.empty(n)
        paid = 0.0
        for i in range(n):
            y[i] = (paid + (n - i) * x[i, 0]) / n
            paid += x[i, 0]
        ce = ce_peak(y, 0.5, 0.0, 1.0)
        h = (1 - 0.4 / n) / 0.4
        ca = ce_peak(adaptive_pool(n), 0.5, -h, 1 + h)
        ag = cluster_path(256)
        # 4 independent blocks sized 4,2,1,1. Shifted means .2,-.4,0,0 average to zero.
        blocks = np.empty((96, 4))
        for i in range(96):
            for j in range(4):
                p = 0.6 if j == 0 else (0.3 if j == 1 else 0.5)
                blocks[i, j] = 2 * int(np.random.random() < p) - 1
        w = bb_pair(blocks, np.array([0.5, 0.25, 0.125, 0.125]))
        # Two directions only. The e-Holm first-hit threshold is their average.
        bb = np.max((w[:, 0] + w[:, 1]) * 0.5)
        for j in range(3):
            out[r, 2, j] = ps
            out[r, 3, j] = sc
            out[r, 4, j] = pf
            out[r, 5, j] = sf
            out[r, 6, j] = ca[j]
            out[r, 8, j] = ag
            out[r, 9, j] = bb
            out[r, 10, j] = ce[j]
    return out


def fixed(reps, seed):
    rng = np.random.default_rng(seed)
    n = 10000
    y = rng.binomial(n, 0.5, size=reps)
    z = (y - 0.5 * n) / np.sqrt(n * 0.25)
    p = y / n
    wald = 2 * norm.sf(np.abs(z) * np.sqrt(0.25 / (p * (1 - p))))
    wilson = 2 * norm.sf(np.abs(z))
    discord = rng.binomial(n, 0.4, size=(reps, 10))
    wins = rng.binomial(discord, 0.5)
    p = np.minimum(1.0, 2 * binom.cdf(np.minimum(wins, discord - wins), discord, 0.5))
    # Matched all-null family, Holm and Bonferroni have the same first rejection.
    bon = np.minimum(1.0, 10 * np.min(p, axis=1))
    g = 4096
    j = rng.binomial(g, 0.5, size=reps)
    v = j / g
    cr1 = 2 * tdist.sf(np.abs(v - 0.5) / np.sqrt(v * (1 - v) / (g - 1)), g - 1)
    # Infinite-bootstrap equal-size block percentile test. Strict exclusion of the boundary.
    boot = 2 * binom.cdf(g // 2, g, np.maximum(v, 1 - v))
    return np.column_stack([p[:, 0], bon, bon, wald, wilson, cr1, boot])


def main():
    with Monitor("home-regimes"):
        peaks = simulate(REPS, 480, SEED)
        p = fixed(REPS, SEED + REPS)
        evidence = np.concatenate(
            [peaks, np.repeat(1 / p[:, :, None], 3, axis=2)], axis=1
        )
        np.savez_compressed(
            "results/home.npz",
            evidence=evidence,
            alphas=ALPHA,
            labels=LABELS,
            seed=SEED,
        )
        observed = (evidence >= 1 / np.asarray(ALPHA)).mean(axis=0)
        summary = {
            name: dict(zip(map(str, ALPHA), value))
            for name, value in zip(LABELS, observed)
        }
        Path("results/home.json").write_text(json.dumps(summary, indent=2))
        for k, v in zip(LABELS, observed):
            print(f"{k:32}", v)


if __name__ == "__main__":
    main()
