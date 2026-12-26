"""Nested roster replay. All scoring and withdrawals use only first exposed edge times."""

import math
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

from experiments.family import MS, ALPHAS, CUTS, WHERE, FIELDS, summarize_one, table
from experiments.kernels import rank_step
from experiments.probes import inputs, schedule, LAWS, NREP
from scripts.monitor import Monitor
from scripts.panels import ALL
from src.anytime_nx._stakes import choose
from src.anytime_nx.coupling import _global_order

ROOT = Path("results/retirement")
PANELS = tuple(ALL) + ("swe_cost",)
METHODS = (
    "NX",
    "Rank-F unadjusted",
    "Rank-F cached",
    "CELEUS cached",
    "Kelly cached",
    "completion",
    "offset-grid",
)
EXTRA = ("half_true", "true_clock", "unique_best", "early_correct", "retire_winner")
C = len(CUTS)
LOGCUT = np.log(CUTS)
USE = np.array(
    [[a in WHERE[[m > j for m in MS]].ravel() for a in range(C)] for j in range(20)]
)
D = len(FIELDS) + len(EXTRA)
V = len(METHODS)


@nb.njit(cache=True, inline="always")
def stake(raw, s, ab, t, d):
    b, lam = choose(3, raw, s, 0.0, ab, t, 0.0, 0.0, 0)
    return math.log1p(lam * (d - b)) + lam * (b - raw)


@nb.njit(cache=True)
def prefix(x, y, upper):
    # Pure uniform-order paths. Rows 0,1,2 are Rank-F, CELEUS and Kelly.
    n = len(x)
    dest = np.full((3, 2, C), n + 1, np.int32)
    grid = np.ones((2, 5))
    ce = np.ones((2, C))
    kel = np.zeros(2)
    i = np.zeros(2, np.int64)
    j = np.zeros(2, np.int64)
    relevant = np.flatnonzero(USE[upper])
    s = ab = zs = 0.0
    var = 0.25
    for t in range(n):
        d = x[t] - y[t]
        r = n - t
        off = -s / r
        signal = (s + r * d) / n
        denom = var * math.log(t + 2.0)
        for l in relevant:
            if dest[1, 0, l] <= n and dest[1, 1, l] <= n:
                continue
            temp = 0.5 * min(1.0, math.sqrt(2 * LOGCUT[l] / denom)) * signal
            if dest[1, 0, l] > n:
                ce[0, l] = min(1.0e140, ce[0, l] * (1 + temp))
                if ce[0, l] >= CUTS[l]:
                    dest[1, 0, l] = t + 1
            if dest[1, 1, l] > n:
                ce[1, l] = min(1.0e140, ce[1, l] * (1 - temp))
                if ce[1, l] >= CUTS[l]:
                    dest[1, 1, l] = t + 1
        zs += signal
        var += 0.25 * (signal - zs / (t + 2)) ** 2
        for a in range(2):
            sign = 1 - 2 * a
            if i[a] < C:
                z = rank_step(grid[a], sign * d, sign * off)
                while i[a] < C and z >= CUTS[i[a]]:
                    dest[0, a, i[a]] = t + 1
                    i[a] += 1
            if j[a] < C and r > 1 and sign * off < 1:
                kel[a] += stake(sign * off, sign * s, ab, t, sign * d)
                while j[a] < C and kel[a] >= LOGCUT[j[a]]:
                    dest[2, a, j[a]] = t + 1
                    j[a] += 1
        s += d
        ab += abs(d)
    return dest


@nb.njit(cache=True)
def actual(x, y, access, cached, release, uniform):
    n = len(x)
    dest = np.full((V, 2, C), n + 1, np.int32)
    grid = np.ones((2, 5))
    naive = np.ones((2, 5))
    kel = np.zeros(2)
    i = np.zeros(2, np.int64)
    j = np.zeros(2, np.int64)
    k = np.zeros(2, np.int64)
    s = ab = 0.0
    for t in range(n):
        d = x[t] - y[t]
        r = n - t
        a = access[t]
        if not uniform:
            for side in range(2):
                sign = 1 - 2 * side
                obs = sign * d
                prev = sign * s
                if i[side] < C:
                    z = rank_step(naive[side], obs, -prev / r)
                    while i[side] < C and z >= CUTS[i[side]]:
                        dest[1, side, i[side]] = t + 1
                        i[side] += 1
                if a > 1:
                    raw = (r - a - prev) / a
                    if raw < 1:
                        if j[side] < C:
                            kel[side] += stake(raw, prev, ab, t, obs)
                            while j[side] < C and kel[side] >= LOGCUT[j[side]]:
                                dest[0, side, j[side]] = t + 1
                                j[side] += 1
                        if k[side] < C:
                            z = rank_step(grid[side], obs, raw)
                            while k[side] < C and z >= CUTS[k[side]]:
                                dest[6, side, k[side]] = t + 1
                                k[side] += 1
        s += d
        ab += abs(d)
        if abs(s) > r - 1:
            winner = 0 if s > 0 else 1
            dest[5, winner, :] = t + 1
            # The deterministic sign persists. The losing NX and Rank-F offsets
            # then exceed one, so neither wealth can increase on the paid path.
            break
    for a in range(2):
        for u in range(C):
            for b in range(3):
                dest[2 + b, a, u] = release[cached[b, a, u]]
            if uniform:
                dest[0, a, u] = dest[4, a, u]
                dest[1, a, u] = dest[2, a, u]
                # On r=1 a ternary payoff with raw in [-.99,1) cannot
                # certify a previously undecided sign unless completion fires.
                dest[6, a, u] = dest[2, a, u]
            for b in range(V):
                dest[b, a, u] = min(dest[b, a, u], dest[5, a, u])
    return dest


@nb.njit(cache=True)
def withdrawal(h, score, n):
    """Stop every live system at its first live defeat, using simultaneous drops."""
    m = len(h)
    end = np.full(m, n, np.int32)
    live = np.ones(m, np.bool_)
    left = m
    best = score.max()
    while left > 1:
        t = n + 1
        for a in range(m):
            for b in range(m):
                if live[a] and live[b] and h[a, b] < t:
                    t = h[a, b]
        if t > n:
            return end, 0
        new = live.copy()
        for a in range(m):
            for b in range(m):
                if live[a] and new[b] and h[a, b] == t:
                    end[b] = t
                    new[b] = False
                    left -= 1
        live = new
    for a in range(m):
        if live[a]:
            end[a] = t
            return end, 1 if score[a] == best else -1
    return end, 0


@nb.njit(cache=True)
def one(x, price, seed, record, labels, paid, keep, perms, details, coupled=False):
    np.random.seed(seed)
    models = np.random.permutation(len(x))[:20]
    labels[:] = models
    n = x.shape[1]
    np.random.seed(seed + 500000)
    perm = np.random.permutation(n)
    z = np.empty((20, n), np.int8)
    total = np.empty(20, np.int64)
    for a in range(20):
        z[a, :] = x[models[a], perm]
        total[a] = z[a].sum()
    cached = np.empty((20, 20, 3, 2, C), np.int32)
    if not coupled:
        for a in range(20):
            for b in range(a + 1, 20):
                cached[a, b] = prefix(z[a], z[b], b)
    bill = np.zeros((len(price), 20, n + 1))
    for law in range(len(LAWS)):
        if coupled and law not in (3, 4):
            continue
        np.random.seed(seed + 500000)
        ids, access, _ = schedule(n, law)
        if coupled:
            np.random.seed(seed + 9000000 + law * 100000)
            coins = np.empty(n, np.int64)
            for k in range(n):
                coins[k] = np.random.randint(k + 1)
            perm = _global_order(ids, access[0], coins)
            for a in range(20):
                z[a, :] = x[models[a], perm]
            for a in range(20):
                for b in range(a + 1, 20):
                    cached[a, b] = prefix(z[a], z[b], b)
            if keep:
                perms[law - 3] = perm
        when = np.empty(n, np.int32)
        release = np.zeros(n + 2, np.int32)
        release[n + 1] = n + 1
        for r in range(n):
            when[ids[r]] = r + 1
        for r in range(n):
            release[r + 1] = max(release[r], when[perm[r]])
        for a in range(20):
            z[a, :] = x[models[a], ids]
            for q in range(len(price)):
                for r in range(n):
                    bill[q, a, r + 1] = bill[q, a, r] + price[q, models[a], ids[r]]
        if keep:
            perms[law] = ids
        all_hits = np.full((V, 20, 20, C), n + 1, np.int32)
        for a in range(20):
            for b in range(a + 1, 20):
                first = actual(z[a], z[b], access, cached[a, b], release, law == 0)
                for u in range(V):
                    for ix in range(C):
                        all_hits[u, a, b, ix] = first[u, 0, ix]
                        all_hits[u, b, a, ix] = first[u, 1, ix]
        if keep:
            details[law] = all_hits
        for i in range(len(MS)):
            m = MS[i]
            score = total[:m]
            unique = int((score == score.max()).sum() == 1)
            for l in range(3):
                for u in range(V):
                    h = all_hits[u, :m, :m, WHERE[i, l]]
                    g = summarize_one(h, score, n)
                    arr = record[law, u, i, l]
                    for f in range(13):
                        arr[f] = g[f]
                    t_half = clock = 0
                    for a in range(m):
                        for b in range(m):
                            if score[a] > score[b]:
                                t_half += int(2 * h[a, b] <= n)
                                clock += min(n, h[a, b])
                    arr[13] = t_half
                    arr[14] = clock
                    arr[15] = unique
                    arr[16] = int(g[7] and unique and not g[5] and g[8] < n)
                    stop, win = withdrawal(h, score, n)
                    assert stop.sum() == g[9] and int(win == 1) == g[7]
                    arr[17] = win
                    for q in range(len(price)):
                        part = full = 0.0
                        for a in range(m):
                            part += bill[q, a, stop[a]]
                            full += bill[q, a, n]
                        paid[law, u, i, l, q] = part / full


@nb.njit(parallel=True, cache=True)
def many(x, price, seed, reps, ncheck, coupled=False):
    records = np.zeros((reps, len(LAWS), V, 4, 3, D), np.int32)
    costs = np.empty((reps, len(LAWS), V, 4, 3, len(price)))
    labels = np.empty((reps, 20), np.int32)
    q = np.empty((ncheck, len(LAWS), x.shape[1]), np.int32)
    raw = np.empty((ncheck, len(LAWS), V, 20, 20, C), np.uint16)
    for r in nb.prange(reps):
        slot = r % ncheck
        one(
            x,
            price,
            seed + r,
            records[r],
            labels[r],
            costs[r],
            r < ncheck,
            q[slot],
            raw[slot],
            coupled,
        )
    return records, labels, costs, q, raw


def summary(panel, record, paid, n):
    out = []
    for l, law in enumerate(LAWS):
        for u, name in enumerate(METHODS):
            rows = table(panel, law, n, record[:, l, u, :, :, :13])
            for ij, row in enumerate(rows):
                i, j = divmod(ij, 3)
                m = MS[i]
                a = record[:, l, u, i, j]
                correct = a[:, 5] == 0
                savings = 1.0 - a[:, 9] / (n * m)
                unique = a[:, 15].astype(bool)
                possible = len(a) * m * (m - 1) - a[:, 11].sum()
                row.update(
                    method=name,
                    true_by_half=a[:, 13].sum() / possible,
                    true_edge_time=a[:, 14].sum() / (n * possible),
                    median_saved=np.median(savings),
                    clean_saved=(savings * correct).mean(),
                    best_is_unique=unique.mean(),
                    champion_pre_end=a[unique, 16].mean(),
                    champion_saved=((1.0 - a[unique, 8] / n) * a[unique, 16]).mean(),
                    wrong_sole=(a[:, 17] < 0).mean(),
                    trials_unique=unique.sum(),
                    clean_se=(savings * correct).std(ddof=1) / np.sqrt(len(a)),
                )
                for q in range(paid.shape[-1]):
                    label = (
                        ("cost", "api_calls")
                        if panel == "swe_cost"
                        else ("input_tokens", "output_tokens")
                    )[q]
                    row[label] = ((1.0 - paid[:, l, u, i, j, q]) * correct).mean()
                out.append(row)
    return out


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    x, price = inputs("swe_lite")
    many(x, price, 1, 4, 2)
    out = []
    for panel in (
        "reward",
        "swe_verified",
        "swe_lite",
        "bcb",
        "bch",
        "bcb_instruct",
        "bch_instruct",
        "swe_cost",
        "wild",
        "mmlu",
    ):
        x, price = inputs(panel)
        seed = 90000000 + PANELS.index(panel) * 1000000
        portions = []
        n = x.shape[1]
        for b in range(4):
            f = ROOT / f"{panel}-{b}.npz"
            first = seed + b * (NREP // 4)
            if f.exists():
                with np.load(f) as z:
                    assert int(z["seed"]) == first and int(z["n"]) == n
                    arr = z["data"]
                    spent = z["spent"]
            else:
                with Monitor("roster-" + panel + "-" + str(b)):
                    arr, labels, spent, ids, hits = many(x, price, first, NREP // 4, 3)
                np.savez_compressed(
                    f,
                    data=arr,
                    labels=labels,
                    spent=spent,
                    seed=first,
                    n=n,
                    fields=FIELDS + list(EXTRA),
                    law=LAWS,
                    names=METHODS,
                    example_orders=ids,
                    example_hits=hits,
                    cuts=CUTS,
                )
            portions.append((arr, spent))
        whole, bills = [np.concatenate(v) for v in zip(*portions, strict=True)]
        out.extend(summary(panel, whole, bills, n))
        tab = pd.DataFrame(out)
        tab.to_csv(ROOT.with_suffix(".csv"), index=False, float_format="%.12g")
        print(
            panel,
            tab[
                (tab.panel == panel)
                & (tab.law == "probe5")
                & (tab.m == 20)
                & (tab.alpha == 0.05)
            ][
                ["method", "fwer", "clean_saved", "champion_saved", "true_by_half"]
            ].to_string(index=False),
            flush=True,
        )
        del whole, bills, portions


if __name__ == "__main__":
    run()
