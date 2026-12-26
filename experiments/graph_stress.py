"""Three-system stress for full vector evidence, graph implications and stopped FDR."""

import math
import numpy as np, numba as nb, pandas as pd
from pathlib import Path
from experiments.adversary import N, Q, REPS, trace, make_order, population, CASES
from scripts.monitor import Monitor
from src.anytime_nx._stakes import choose
from src.anytime_nx._graph import path_value, bh_update

A = (0.01, 0.05, 0.10)
L = (2, 4, 0, 5, 1, 3)
R = (5, 3, 4, 1, 2, 0)
METRICS = (
    "envelope",
    "direct",
    "shortcut",
    "cut",
    "path",
    "holm",
    "static_envelope",
    "fdp_first",
    "fdp_last",
    "fdp_peak",
    "bh_any",
    "bh_share",
)


@nb.njit(cache=True)
def assess(k, w, seed, full=False):
    y, d, a, c, b, j = trace(k, N, w, seed)
    # Reconstruct only the generator's order. Third system is fixed in label space.
    np.random.seed(seed + 1000000000)
    ids, _ = make_order(N, w)
    np.random.seed(seed + 300000000)
    z = population(k if k not in (15, 16, 17, 19, 25) else 4, N)[ids]
    u = d.sum() / Q
    v = z.sum() / Q
    truth = (u, -u, (u - v) * 0.5, (v - u) * 0.5, (-u - v) * 0.5, (v + u) * 0.5)
    count = 0
    for m in range(6):
        if truth[m] <= 0:
            count += 1
    P = np.zeros(6)
    capital = np.zeros(6)
    evidence = np.ones(6)
    logs = np.zeros(6)
    loss = np.full(6, -math.inf)
    total = np.zeros(6)
    mass = np.zeros(6)
    out = np.zeros((3, len(METRICS)))
    accepted = np.zeros((3, 6), np.bool_)
    for t in range(N):
        if a[t] == 1 and c[t] + b[t] == c[t + 1] + b[t + 1] and j[t] == j[t + 1]:
            x = y[t] / Q
            zz = z[t] / Q
            gap = (
                x,
                -x,
                0.5 * (x - zz),
                0.5 * (zz - x),
                -0.5 * (x + zz),
                0.5 * (zz + x),
            )
            for m in range(6):
                total[m] += gap[m]
                mass[m] += abs(gap[m])
            continue
        x = y[t] / Q
        zz = z[t] / Q
        gap = (x, -x, 0.5 * (x - zz), 0.5 * (zz - x), -0.5 * (x + zz), 0.5 * (zz + x))
        bound = static = highest = 0.0
        for m in range(6):
            scale = 1.0 / Q if m < 2 else 0.5 / Q
            raw = (N - t - a[t] - total[m] + b[t] * scale) / a[t]
            anchor, lam = choose(3, raw, total[m], 0.0, mass[m], t, 0.0, 0.0, 0)
            if a[t] == 1:
                lam = 0.0
            obs = gap[m]
            total[m] += obs
            mass[m] += abs(obs)
            P[m] += lam / a[t]
            capital[m] += (
                math.log1p(lam * (obs - anchor))
                + lam * (anchor - raw)
                + P[m] * scale * (c[t] + b[t] - c[t + 1] - b[t + 1])
            )
            score = capital[m]
            if j[t + 1] > 0:
                h = lam / (1 - lam * (1 + anchor))
                h = math.log1p(h * (1 + obs)) / (1 + obs) if obs > -1 else 0.0
                loss[m] = max(loss[m], h - P[m])
                score -= j[t + 1] * scale * (P[m] + loss[m])
            logs[m] = score
            evidence[m] = math.exp(min(score, 50.0))
            bound += math.exp(min(50.0, score - P[m] * truth[m]))
            if truth[m] <= 0:
                static += evidence[m]
            highest = max(highest, evidence[m])
        # For every false claim the full cost at truth is a common upper bound.
        # All decisions below remain shadow evaluations, with no influence on data or stakes.
        if highest >= 10.0:
            for ix in range(3):
                lev = A[ix]
                prev = out[ix, 11]
                if prev == 1.0:
                    continue
                r = bh_update(evidence, accepted[ix], lev)
                if r > 0 and r / 6.0 > prev:
                    wrong = 0
                    for m in range(6):
                        if accepted[ix, m] and truth[m] <= 0:
                            wrong += 1
                    frac = wrong / r
                    if prev == 0.0:
                        out[ix, 7] = frac
                    out[ix, 8] = frac
                    out[ix, 9] = max(out[ix, 9], frac)
                    out[ix, 10] = max(out[ix, 10], int(wrong > 0))
                    out[ix, 11] = r / 6.0
        for ix in range(3):
            lev = A[ix]
            if static >= count / lev:
                out[ix, 6] = 1.0
                limit = 1.0 / lev
                for h in range(6):
                    limit += max(0.0, 1.0 / lev - evidence[h])
                for h in range(6):
                    if truth[h] <= 0 and evidence[h] >= limit:
                        out[ix, 5] = 1.0
            if bound >= 6.0 / lev:
                out[ix, 0] = 1.0
        # Below the smallest global envelope threshold no false graph edge is possible.
        if not full and bound < 60.0:
            continue
        base = 0.0
        for m in range(0, 6, 2):
            base += min(evidence[m], evidence[m + 1])
        for m in range(6):
            if truth[m] > 0:
                continue
            h = L[m]
            g = R[m]
            shortcut = evidence[m] + min(evidence[h], evidence[g])
            cut = (
                base
                + max(0.0, evidence[m] - evidence[m ^ 1])
                + min(
                    max(0.0, evidence[h] - evidence[h ^ 1]),
                    max(0.0, evidence[g] - evidence[g ^ 1]),
                )
            )
            path = evidence[m] + path_value(logs[h], P[h], logs[g], P[g])
            for ix in range(3):
                limit = 6.0 / A[ix]
                if evidence[m] >= limit:
                    out[ix, 1] = 1.0
                if shortcut >= limit:
                    out[ix, 2] = 1.0
                if cut >= limit:
                    out[ix, 3] = 1.0
                if path >= limit:
                    out[ix, 4] = 1.0
    return out


@nb.njit(cache=True, parallel=True)
def many(k, w, reps, seed, full=False):
    arr = np.empty((reps, 3, len(METRICS)))
    for i in nb.prange(reps):
        arr[i] = assess(k, w, seed + i, full)
    return arr


def two_pass():
    suite()
    direct()


def suite():
    root = Path("results/fuzz/graph")
    root.mkdir(exist_ok=True, parents=True)
    many(0, 0, 4, 7)
    rows = []
    for k, name in enumerate(CASES):
        with Monitor("graph-stress-" + name):
            for width in (0, -5, 4000):
                seed = 80000000 + k * 100000
                dst = root / f"{k}-{width}.npz"
                if dst.exists():
                    with np.load(dst) as s:
                        vals = s["metrics"]
                        assert s["seed"] == seed
                else:
                    vals = many(k, width, REPS, seed)
                    np.savez_compressed(dst, metrics=vals, seed=seed, fields=METRICS)
                for ix, a in enumerate(A):
                    summary = dict(zip(METRICS, vals[:, ix].mean(0)))
                    fixed = k not in [15, 16, 17, 19, 25]
                    tests = [
                        "envelope",
                        "direct",
                        "shortcut",
                        "cut",
                        "path",
                        "fdp_first",
                        "fdp_last",
                    ]
                    if fixed:
                        tests += ["holm", "static_envelope"]
                    fail = max(summary[u] for u in tests) > a + 3 * np.sqrt(
                        a * (1 - a) / REPS
                    )
                    r = dict(
                        case=name,
                        width=width,
                        alpha=a,
                        trials=REPS,
                        fixed=fixed,
                        failed=fail,
                        **summary,
                    )
                    rows.append(r)
                    if fail:
                        print("INVESTIGATE", r, flush=True)
        pd.DataFrame(rows).to_csv(
            root.parent / "graph.csv", index=False, float_format="%.12g"
        )
    print(pd.DataFrame(rows).groupby("alpha")[list(METRICS)].max())


def direct():
    root = Path("results/fuzz/graph")
    dest = Path("results/fuzz/graph_all")
    dest.mkdir(exist_ok=True, parents=True)
    many(0, 0, 4, 7, True)
    for k, name in enumerate(CASES):
        with Monitor("graph-direct-" + name):
            for width in (0, -5, 4000):
                seed = 80000000 + k * 100000
                path = dest / f"{k}-{width}.npz"
                if path.exists():
                    with np.load(path) as f:
                        copy = f["metrics"]
                        assert f["seed"] == seed
                else:
                    copy = many(k, width, REPS, seed, True)
                    np.savez_compressed(path, metrics=copy, seed=seed, fields=METRICS)
                with np.load(root / path.name) as f:
                    assert np.array_equal(f["metrics"], copy)
    print("PASS unscreened replay", flush=True)


if __name__ == "__main__":
    direct()
