"""Counterfactual writes and judge error on frozen real-panel contrasts."""

from pathlib import Path
import math
import numpy as np
import numba as nb
import pandas as pd

from experiments.streams import sets, setup, NREP
from experiments.probes import schedule, inputs
from experiments.kernels import rank_step
from scripts.panels import ALL, load, orders
from scripts.monitor import Monitor
from src.anytime_nx._stakes import choose

ROOT = Path("results/state")
ALPHAS = (0.01, 0.05, 0.10)
LEVELS = (math.log(200.0), math.log(40.0), math.log(20.0))
MODES = ("momentum", "anchoring", "biased")
METHODS = ("NX", "forward", "unadjusted")


def prepare(panel):
    x, _ = inputs(panel)
    items, _, _ = load(panel)
    _, _, _, tags = setup(panel)
    order = np.arange(len(items)) if panel == "wild" else orders(items)["group"]
    tags = tags[order]
    groups = [[] for _ in range(tags.max() + 1)]
    for i, row in enumerate(tags):
        for tag in row:
            if tag >= 0:
                groups[tag].append(i)
    ends = np.cumsum([0] + [len(v) for v in groups])
    flat = np.array([i for group in groups for i in group], np.int64)
    return x, tags, ends, flat


@nb.njit(cache=True)
def generate(d, tags, ends, flat, ids, mode):
    n = len(d)
    paid = np.zeros(n, np.bool_)
    next_pos = ends[:-1].copy()
    potential = d.copy()
    y = np.empty(n)
    reserve = np.zeros(n + 1)
    credit = np.zeros(n)
    receipt = np.zeros(n + 1)
    writes = 0
    clean = 0
    cap = (n - 1) // 20
    if mode < 2:
        reserve[0] = cap
    for t in range(n):
        i = ids[t]
        paid[i] = True
        obs = potential[i]
        clean += obs
        y[t] = obs
        reserve[t + 1] = reserve[t]
        if mode == 2:
            if t < n // 2:
                y[t] = 0.95 * obs + 0.05
            receipt[t + 1] = 0.1 * min(t + 1, n // 2)
        elif (t + 1) % 20 == 0 and t + 1 < n:
            reserve[t + 1] -= 1
            credit[t] = 1
            if obs != 0 and np.random.random() < 0.85:
                best = n
                for tag in tags[i]:
                    if tag < 0:
                        break
                    p = next_pos[tag]
                    while p < ends[tag + 1] and paid[flat[p]]:
                        p += 1
                    next_pos[tag] = p
                    if p < ends[tag + 1]:
                        best = min(best, flat[p])
                if best < n:
                    # One target gap can move at most one unit toward the desired sign.
                    writes += 1
                    credit[t] = 0
                    potential[best] = _write(potential[best], obs, mode)
    return y, reserve, credit, receipt, clean, writes


@nb.njit(cache=True, inline="always")
def _write(old, obs, mode):
    # A discordance sets the next gap to a tie or to the observed sign.
    # Targets with existing discordance of the opposite sign move to zero.
    sign = obs if mode == 0 else -obs
    if old == 0:
        return sign
    if old == sign:
        return old
    return 0


@nb.njit(cache=True)
def evaluate(y, a, b, credit, j, truth):
    n = len(y)
    first = np.full((3, 2, 3), n + 1, np.int32)
    peak = np.zeros((2, 2))
    for side in range(2):
        sign = 1 - 2 * side
        grid = np.ones(5)
        s = mass = p = capital = refund = loss = 0.0
        for t in range(n):
            raw = (n - t - a[t] - s + b[t]) / a[t]
            anchor, bet = choose(3, raw, s, 0.0, mass, t, 0.0, 0.0, 0)
            if a[t] == 1:
                bet = 0.0
            obs = sign * y[t]
            p += bet / a[t]
            capital += math.log1p(bet * (obs - anchor)) + bet * (anchor - raw)
            refund += p * credit[t]
            if j[t + 1] > 0 and obs > -1:
                h = bet / (1 - bet * (1 + anchor))
                loss = max(loss, math.log1p(h * (1 + obs)) / (1 + obs) - p)
            current = capital - j[t + 1] * (loss + p)
            naive = rank_step(grid, obs, -s / (n - t))
            s += obs
            mass += abs(obs)
            cert = s > n - t - 1 + j[t + 1] + 1.0e-9
            for m in range(2):
                z = current + (refund if m == 0 else 0.0)
                peak[m, side] = max(peak[m, side], z - p * sign * truth)
                for k in range(3):
                    if first[m, side, k] > n and (cert or z >= LEVELS[k]):
                        first[m, side, k] = t + 1
            for k in range(3):
                if first[2, side, k] > n and (cert or naive >= 2 / ALPHAS[k]):
                    first[2, side, k] = t + 1
    return first, peak


@nb.njit(cache=True, parallel=True)
def simulate(x, pairs, tags, ends, flat, seed, law, count):
    n = x.shape[1]
    hits = np.empty((count, 3, 3, 2, 3), np.uint16)
    peaks = np.empty((count, 3, 2, 2))
    totals = np.empty((count, 3, 3))
    chosen = np.empty(count, np.int32)
    for r in nb.prange(count):
        np.random.seed(seed + r)
        index = np.random.randint(len(pairs))
        chosen[r] = index
        i, j = pairs[index]
        d = x[i] - x[j]
        ids, a, _ = schedule(n, law)
        for mode in range(3):
            np.random.seed(seed + r + 100000000)
            y, b, c, error, g, w = generate(d, tags, ends, flat, ids, mode)
            hits[r, mode], peaks[r, mode] = evaluate(y, a, b, c, error, g)
            totals[r, mode] = np.array([g, w, y.sum()])
    return hits, peaks, totals, chosen


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    x, tags, ends, flat = prepare("swe_lite")
    simulate(x, sets(x, 0), tags, ends, flat, 4, 1, 6)
    rows = []
    for panel in ALL:
        x, tags, ends, flat = prepare(panel)
        n = x.shape[1]
        for k, band in enumerate(["near", "separated"]):
            pairs = sets(x, 2 * k)
            seed = 150000000 + list(ALL).index(panel) * 1000000 + 100000 * k
            for law in (0, 1):
                f = ROOT / f"{panel}-{k}-{law}.npz"
                if not f.exists():
                    with Monitor(f"state-{panel}-{k}-{law}"):
                        hits, peaks, info, ids = simulate(
                            x, pairs, tags, ends, flat, seed, law, NREP
                        )
                    np.savez_compressed(
                        f,
                        hits=hits,
                        peaks=peaks,
                        info=info,
                        ids=ids,
                        seed=seed,
                        pairs=pairs,
                    )
                else:
                    with np.load(f) as z:
                        hits, peaks, info, ids = (
                            z["hits"],
                            z["peaks"],
                            z["info"],
                            z["ids"],
                        )
                        assert z["seed"] == seed
                clean = x.sum(1)
                a, b = pairs[ids].T
                original = clean[a] - clean[b]
                for v, name in enumerate(MODES):
                    g, w, y = info[:, v].T
                    null = np.stack([g <= 0, g >= 0], axis=1)
                    for m, method in enumerate(METHODS):
                        for j, level in enumerate(ALPHAS):
                            h = hits[:, v, m, :, j]
                            bad = ((h <= n) & null).any(1)
                            good = ((h <= n) & ~null).any(1) & ~bad
                            saved = (1 - np.minimum(n, h.min(1)) / n) * good
                            miss = (
                                (peaks[:, v, min(m, 1)].max(1) >= LEVELS[j]).mean()
                                if m < 2
                                else np.nan
                            )
                            failed = m < 2 and max(
                                bad.mean(), miss
                            ) > level + 3 * np.sqrt(level * (1 - level) / len(g))
                            rows.append(
                                dict(
                                    panel=panel,
                                    band=band,
                                    law=law,
                                    mode=name,
                                    method=method,
                                    alpha=level,
                                    trials=len(g),
                                    n=n,
                                    risk=bad.mean(),
                                    interval_miss=miss,
                                    saved=saved.mean(),
                                    writes=w.mean(),
                                    changed=(g != original).mean(),
                                    reversed=(g * original < 0).mean(),
                                    failed=failed,
                                )
                            )
                            if failed:
                                print("INVESTIGATE", rows[-1])
        pd.DataFrame(rows).to_csv(
            ROOT.with_suffix(".csv"), index=False, float_format="%.12g"
        )
    print(
        pd.DataFrame(rows)
        .query("alpha==.05")
        .groupby(["mode", "method"])[["risk", "saved"]]
        .mean()
    )


if __name__ == "__main__":
    run()
