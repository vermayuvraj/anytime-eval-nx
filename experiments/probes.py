"""Static frozen-panel pilot. Model contrasts and order coins matched across methods."""

from pathlib import Path
import math
import numpy as np, pandas as pd, numba as nb
from scripts.panels import load, orders, NAMES
from scripts.monitor import Monitor
from experiments.streams import sets, NREP
from experiments.adversary import order_fifo
from experiments.kernels import rank_step, ALPHA
from src.anytime_nx._stakes import choose, RULES

BASE = Path("results/probe")
NAMES_METHOD = RULES + (
    "offset-grid",
    "discard-forced",
    "Rank-F unadjusted",
    "Rank-F cached",
    "CELEUS cached",
    "completion",
)
LAWS = ("shuffle", "probe5", "probe20", "fifo25", "fifo80", "fixed")
M = len(NAMES_METHOD)
LEVELS = (200.0, 40.0, 20.0)
LOGLEVELS = (math.log(200.0), math.log(40.0), math.log(20.0))


@nb.njit(cache=True)
def schedule(n, law):
    # Global slots consume the next unpaid item of a hidden uniform permutation.
    perm = np.random.permutation(n)
    if law == 0:
        return perm, np.arange(n, 0, -1), perm
    a = np.ones(n, np.int64)
    if law == 1 or law == 2:
        stride = 5 if law == 1 else 20
        paid = np.zeros(n, np.bool_)
        first = p = 0
        x = np.empty(n, np.int64)
        for t in range(n):
            if t % stride == 0:
                while paid[perm[p]]:
                    p += 1
                i = perm[p]
                a[t] = n - t
            else:
                while paid[first]:
                    first += 1
                i = first
            x[t] = i
            paid[i] = True
        return x, a, perm
    if law == 5:
        return np.arange(n), a, perm
    width = max(1, n // 4 if law == 3 else (4 * n) // 5)
    for t in range(n):
        a[t] = min(width, n - t)
    return order_fifo(n, width), a, perm


@nb.njit(cache=True, inline="always")
def record(hit, k, val, t):
    for j in range(3):
        if val >= LEVELS[j] and hit[k, j] > t:
            hit[k, j] = t


@nb.njit(cache=True)
def path(d, ids, access, perm):
    n = len(d)
    result = np.full((M, 2, 3), n + 1, np.int32)
    paid_at = np.empty(n, np.int32)
    for t in range(n):
        paid_at[ids[t]] = t + 1
    for side in range(2):
        hit = result[:, side, :]
        sign = 1 - 2 * side
        total = sq = ab = pr = pa = 0.0
        pn = 0
        capital = np.zeros(5)
        naive = np.ones(5)
        grid = np.ones(5)
        discard = np.ones(5)
        blind = np.ones(5)
        ptime = 0
        cached_sum = 0.0
        ce = np.ones(3)
        v = 0.25
        zsum = 0.0
        for t in range(n):
            a = access[t]
            r = n - t
            # Hidden prefix benchmark. Its label values are released on the calendar
            # only when every label up to this uniform-permutation position has been paid.
            i = perm[t]
            ptime = max(ptime, paid_at[i])
            v0 = sign * d[i]
            record(hit, 9, rank_step(blind, v0, -cached_sum / r), ptime)
            signal = (cached_sum + r * v0) / n
            for j in range(3):
                bet = min(1.0, math.sqrt(2 * LOGLEVELS[j] / (v * math.log(t + 2.0))))
                ce[j] = min(1.0e140, ce[j] * (1 + 0.5 * bet * signal))
                if ce[j] >= LEVELS[j] and hit[10, j] > ptime:
                    hit[10, j] = ptime
            zsum += signal
            v += 0.25 * (signal - zsum / (t + 2)) ** 2
            cached_sum += v0
            # Primary methods see only actual paid scores, counts and pre-draw history.
            y = sign * d[ids[t]]
            record(hit, 8, rank_step(naive, y, -total / r), t + 1)
            if a > 1:
                raw = (r - a - total) / a
                conservative = (r - a - pr + (t - pn)) / a
                if conservative < 1:
                    record(hit, 7, rank_step(discard, y, conservative), t + 1)
                if raw < 1:
                    record(hit, 6, rank_step(grid, y, raw), t + 1)
                    mix = 0.0
                    for k in range(5):
                        anchor, lam = choose(k, raw, total, sq, ab, t, pr, pa, pn)
                        capital[k] += math.log1p(lam * (y - anchor)) + lam * (
                            anchor - raw
                        )
                        s = math.exp(min(50.0, capital[k]))
                        mix += s
                        record(hit, k, s, t + 1)
                    record(hit, 5, 0.2 * mix, t + 1)
                pr += y
                pa += abs(y)
                pn += 1
            total += y
            sq += y * y
            ab += abs(y)
            if total > n - 1 - t and hit[11, 0] > n:
                for j in range(3):
                    hit[11, j] = t + 1
        for m in range(M - 1):
            for j in range(3):
                hit[m, j] = min(hit[m, j], hit[11, j])
    return result


@nb.njit(parallel=True, cache=True)
def simulate(x, pairs, law, seed, reps, cost):
    n = x.shape[1]
    hit = np.empty((reps, M, 2, 3), np.int32)
    indices = np.empty(reps, np.int32)
    spent = np.empty((reps, M, 3, cost.shape[0]))
    for h in nb.prange(reps):
        np.random.seed(seed + h)
        ix = np.random.randint(len(pairs))
        indices[h] = ix
        i, j = pairs[ix]
        ids, a, perm = schedule(n, law)
        d = x[i] - x[j]
        f = path(d, ids, a, perm)
        hit[h] = f
        for q in range(cost.shape[0]):
            units = np.zeros(n + 1)
            for t in range(n):
                units[t + 1] = units[t] + cost[q, i, ids[t]] + cost[q, j, ids[t]]
            for m in range(M):
                for l in range(3):
                    stop = min(n, f[m, 0, l], f[m, 1, l])
                    spent[h, m, l, q] = units[stop] / units[n]
    return hit, indices, spent


def inputs(panel):
    key = "swe_verified" if panel == "swe_cost" else panel
    t, s, x = load(key)
    order = orders(t)["group"] if key != "wild" else np.arange(len(t))
    if panel == "swe_cost":
        keep = s.cost.notna() & s.api_calls.notna()
        s = s[keep]
        x = x[keep]
    if panel in ("swe_cost", "wild"):
        keys = (
            ["cost", "api_calls"]
            if panel == "swe_cost"
            else ["input_tokens", "output_tokens"]
        )
        cost = np.stack([np.stack(s[k]).astype(float) for k in keys])
        assert np.isfinite(cost).all() and (cost >= 0).all() and (cost.sum(2) > 0).all()
    else:
        cost = np.empty((0, *x.shape))
    return np.ascontiguousarray(x[:, order]), np.ascontiguousarray(cost[:, :, order])


def reduce(panel, mode, law, truth, hit, spent, n):
    null = np.column_stack([truth <= 0, truth >= 0])
    labels = []
    for k, name in enumerate(NAMES_METHOD):
        for j, level in enumerate(ALPHA):
            t = hit[:, k, :, j]
            stop = np.minimum(n, t.min(1))
            bad = ((t <= n) & null).any(1)
            correct = ((t <= n) & ~null).any(1)
            good = correct & ~bad
            clean = (1 - stop / n) * good
            row = dict(
                panel=panel,
                mode=mode,
                law=LAWS[law],
                method=name,
                alpha=level,
                n=n,
                trials=len(t),
                wrong=bad.mean(),
                correct=correct.mean(),
                median=np.median(stop),
                saved=(1 - stop / n).mean(),
                clean_saved=clean.mean(),
                clean_se=clean.std(ddof=1) / np.sqrt(len(t)),
                pre_half=((stop <= n // 2) & good).mean(),
            )
            if spent.shape[-1] > 0:
                for i, key in enumerate(
                    ["cost", "api_calls"]
                    if panel == "swe_cost"
                    else ["input_tokens", "output_tokens"]
                ):
                    row[key] = ((1 - spent[:, k, j, i]) * good).mean()
            labels.append(row)
    return labels


def run(external=False):
    key = "external_probe" if external else "probe"
    dest = Path("results") / key
    dest.mkdir(exist_ok=True, parents=True)
    x, c = inputs("swe_lite")
    simulate(x, sets(x, 0), 1, 1, 10, c)
    out = []
    for panel in ["wild", "swe_cost"] if external else NAMES:
        kid = (list(NAMES) + ["wild", "swe_cost"]).index(panel)
        x, c = inputs(panel)
        totals = x.sum(1)
        with Monitor("probe-" + panel):
            for ix, name in enumerate(["near", "separated"]):
                pairs = sets(x, 2 * ix)
                seed = 70000000 + kid * 100000 + ix * 20000
                for law in range(len(LAWS)):
                    dst = dest / f"{panel}-{ix}-{law}.npz"
                    if dst.exists():
                        with np.load(dst) as z:
                            hit = z["hit"]
                            labels = z["pair_idx"]
                            spent = z["spent"]
                            assert int(z["seed"]) == seed and np.array_equal(
                                z["pairs"], pairs
                            )
                    else:
                        hit, labels, spent = simulate(x, pairs, law, seed, NREP, c)
                        np.savez_compressed(
                            dst,
                            hit=hit.astype(np.uint16),
                            pair_idx=labels,
                            spent=spent,
                            seed=seed,
                            pairs=pairs,
                            n=x.shape[1],
                        )
                    aa, bb = pairs[labels].T
                    out.extend(
                        reduce(
                            panel,
                            name,
                            law,
                            totals[aa] - totals[bb],
                            hit,
                            spent,
                            x.shape[1],
                        )
                    )
        d = pd.DataFrame(out)
        d.to_csv("results/" + key + ".csv", index=False, float_format="%.12g")
    print(
        d.query("alpha==.05")
        .groupby(["method", "law"])
        .clean_saved.mean()
        .unstack()
        .round(4)
    )


if __name__ == "__main__":
    import sys

    run("--external" in sys.argv)
