"""Sensitivity analysis with exact terminal truth for each replay."""

from pathlib import Path
import math
import numpy as np
import numba as nb
import pandas as pd

from experiments.adversary import N, REPS, order_fifo
from experiments.kernels import rank_step
from src.anytime_nx._stakes import choose
from scripts.monitor import Monitor

ROOT = Path("results/fuzz/phase")
LEVELS = (0.01, 0.05, 0.1)
WIDTHS = (250, 1250, 2500, 4000, 4500, 4750, 5000)
PERSIST = (0.0, 0.3, 0.6, 0.85, 0.95)
SKEW = (0.02, 0.1, 0.2, 0.4, 0.6, 0.8)
CORR = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8)
EPS = (0.0, 0.01, 0.025, 0.05, 0.1, 0.2)
CELLS = [("groups", skew, icc) for skew in SKEW for icc in CORR]
CELLS += [("markov", float(b), rho) for b in WIDTHS for rho in PERSIST]
CELLS += [("judge", float(b), eps) for b in (1250, 4000, 5000) for eps in EPS]


@nb.njit(cache=True)
def population(kind, x, y):
    d = np.empty(N, np.float64)
    if kind == 0:
        # 50 clusters with one large cluster. Conditional signs have mean +/-sqrt(ICC).
        giant = int(round(N * x))
        prob = math.sqrt(y)
        group = 0
        for t in range(N):
            k = 0 if t < giant else 1 + (t - giant) * 49 // (N - giant)
            if k != group or t == 0:
                sign = 1 if np.random.random() < 0.5 else -1
                group = k
            d[t] = sign if np.random.random() < 0.5 * (1 + prob) else -sign
    elif kind == 1:
        sign = 1 if np.random.random() < 0.5 else -1
        for t in range(N):
            if np.random.random() > (1 + y) * 0.5:
                sign = -sign
            d[t] = sign
    else:
        # Neutral paired score with a small lead in half the paths.
        bias = 0.6 if np.random.random() < 0.5 else 0.0
        for t in range(N):
            d[t] = 0.5 if np.random.random() < (1 + bias) / 2 else -0.5
    return d


@nb.njit(cache=True)
def evaluate(d, order, b, eps):
    # Columns are terminal truth, first hits, maximum log evidence at truth,
    # and the measured total absolute judge error.
    truth = d.sum()
    peak = np.zeros(2)
    first = np.full((2, 2, 3), N + 1, np.int32)
    log_cut = (math.log(200.0), math.log(40.0), math.log(20.0))
    s = mass = 0.0
    capital = np.zeros(2)
    prices = np.zeros(2)
    hmax = np.zeros(2)
    rank = np.ones((2, 5))
    judge = 0.0
    for t in range(N):
        a = min(b, N - t)
        raw_score = d[order[t]]
        observed = raw_score + (eps if t < N // 2 else 0.0)
        judge += abs(raw_score - observed)
        receipt = eps * min(t + 1, N // 2)
        for side in range(2):
            v = 1 - 2 * side
            obs = v * observed
            old = v * s
            naive = rank_step(rank[side], obs, -old / (N - t))
            raw = (N - t - a - old) / a
            if a > 1 and raw < 1:
                anchor, bet = choose(3, raw, old, 0.0, mass, t, 0.0, 0.0, 0)
                capital[side] += math.log1p(bet * (obs - anchor)) + bet * (anchor - raw)
                prices[side] += bet / a
                if eps > 0 and obs > -1:
                    slope = bet / (1 - bet * (1 + anchor))
                    h = math.log1p(slope * (1 + obs)) / (1 + obs)
                    hmax[side] = max(hmax[side], h - prices[side])
            current = capital[side] - receipt * (prices[side] + hmax[side])
            peak[side] = max(peak[side], current - prices[side] * v * truth)
            certain = old + obs > N - t - 1 + receipt + 1.0e-9
            for j in range(3):
                if first[0, side, j] > N and (naive >= 2 / LEVELS[j] or certain):
                    first[0, side, j] = t + 1
                if first[1, side, j] > N and (current >= log_cut[j] or certain):
                    first[1, side, j] = t + 1
        s += observed
        mass += abs(observed)
    return truth, first, peak, judge


@nb.njit(cache=True, parallel=True)
def simulate(kind, x, y, seed, count):
    hits = np.empty((count, 2, 2, 3), np.uint16)
    total = np.empty(count)
    peaks = np.empty((count, 2))
    errors = np.empty(count)
    for r in nb.prange(count):
        np.random.seed(seed + r)
        d = population(kind, x, y)
        width = 2500 if kind == 0 else int(x)
        np.random.seed(seed + r + 100000000)
        order = order_fifo(N, width)
        truth, f, pk, j = evaluate(d, order, width, y if kind == 2 else 0.0)
        hits[r] = f
        total[r] = truth
        peaks[r] = pk
        errors[r] = j
    return hits, total, peaks, errors


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    simulate(0, 0.2, 0.4, 1, 4)
    rows = []
    for i, (name, x, y) in enumerate(CELLS):
        kind = ("groups", "markov", "judge").index(name)
        seed = 135000000 + i * 100000
        file = ROOT / f"{i}.npz"
        if not file.exists():
            with Monitor("phase-" + str(i)):
                h, g, p, e = simulate(kind, x, y, seed, REPS)
            np.savez_compressed(file, hit=h, truth=g, peak=p, error=e, seed=seed)
        else:
            with np.load(file) as f:
                assert f["seed"] == seed
                h, g, p, e = f["hit"], f["truth"], f["peak"], f["error"]
        null = np.stack([g <= 0, g >= 0], axis=1)
        for j, level in enumerate(LEVELS):
            miss = (p.max(1) >= np.log(2 / level)).mean()
            for m, method in enumerate(["unadjusted", "NX"]):
                called = h[:, m, :, j] <= N
                wrong = (called & null).any(1)
                valid = (called & ~null).any(1) & ~wrong
                saved = (1 - np.minimum(N, h[:, m, :, j].min(1)) / N) * valid
                fail = (
                    m == 1
                    or (kind == 1 and x == N)
                    or (kind == 2 and x == N and y == 0)
                ) and max(miss, wrong.mean()) > level + 3 * np.sqrt(
                    level * (1 - level) / REPS
                )
                row = dict(
                    cell=i,
                    kind=name,
                    x=x,
                    y=y,
                    alpha=level,
                    method=method,
                    trials=REPS,
                    risk=wrong.mean(),
                    endpoint_miss=miss,
                    saved=saved.mean(),
                    correct=valid.mean(),
                    failed=fail,
                )
                rows.append(row)
                if fail:
                    print("INVESTIGATE", row)
        pd.DataFrame(rows).to_csv(
            ROOT.parent / "phase.csv", index=False, float_format="%.12g"
        )
    print(
        pd.DataFrame(rows)
        .groupby(["kind", "method", "alpha"])[["risk", "endpoint_miss"]]
        .max()
    )


if __name__ == "__main__":
    run()
