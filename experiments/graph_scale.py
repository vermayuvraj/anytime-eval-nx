"""Matched common-time comparisons of simultaneous guarantees and stopped discovery lists."""

from pathlib import Path
import math
import numpy as np
import pandas as pd
import numba as nb

from experiments.probes import inputs, schedule, NREP
from scripts.monitor import Monitor
from src.anytime_nx._stakes import choose
from src.anytime_nx._graph import bh_update, close, path_value
from src.anytime_nx.certificates import _flow_at_least

ROOT = Path("results/graph_scale")
SIZES = (6, 10, 20, 30)
PANELS = ("swe_verified", "reward", "wild")
ALPHA = (0.01, 0.05, 0.10)
METHODS = ("direct", "shortcut", "path", "cut", "e-Holm", "e-BH")
LOOKS = 16


@nb.njit(cache=True)
def evidence(x, ids, access):
    m, n = x.shape
    log = np.zeros((LOOKS, m, m))
    slope = np.zeros_like(log)
    for i in range(m):
        for j in range(i + 1, m):
            total = mass = 0.0
            l = r = p = q = 0.0
            ix = 0
            for t in range(n):
                d = x[i, ids[t]] - x[j, ids[t]]
                a = access[t]
                if a > 1:
                    for v in range(2):
                        sign = 1 - 2 * v
                        offset = (n - t - a - sign * total) / a
                        if offset >= 1:
                            continue
                        b, k = choose(
                            3, offset, sign * total, 0.0, mass, t, 0.0, 0.0, 0
                        )
                        incr = math.log1p(k * (sign * d - b)) + k * (b - offset)
                        if v == 0:
                            l += incr
                            p += k / a
                        else:
                            r += incr
                            q += k / a
                total += d
                mass += abs(d)
                if t + 1 == (ix + 1) * n // LOOKS:
                    log[ix, i, j] = l
                    log[ix, j, i] = r
                    slope[ix, i, j] = p
                    slope[ix, j, i] = q
                    ix += 1
    return log, slope


@nb.njit(cache=True)
def graph_values(l, p):
    m = len(l)
    w = np.exp(np.minimum(l, 50.0))
    caps = np.zeros((m, m))
    base = 0.0
    for i in range(m):
        w[i, i] = 0.0
        for j in range(i):
            z = min(w[i, j], w[j, i])
            base += z
            caps[i, j] = w[i, j] - z
            caps[j, i] = w[j, i] - z
    stats = np.empty((3, m, m))
    stats[0] = w
    for i in range(m):
        for j in range(m):
            short = high = w[i, j]
            if i != j:
                for k in range(m):
                    if k != i and k != j:
                        short += min(w[i, k], w[k, j])
                        high += path_value(l[i, k], p[i, k], l[k, j], p[k, j])
            stats[1, i, j] = short
            stats[2, i, j] = high
    return stats, caps, base


@nb.njit(cache=True)
def metrics(log, p, truth):
    m = len(truth)
    h = m * (m - 1)
    accepted = np.zeros((3, 6, m, m), np.bool_)
    bh = np.zeros((3, h), np.bool_)
    out = np.zeros((3, 6, 9), np.int32)
    for t in range(LOOKS):
        stats, caps, base = graph_values(log[t], p[t])
        directed = np.empty(h)
        q = 0
        for i in range(m):
            for j in range(m):
                if i != j:
                    directed[q] = stats[0, i, j]
                    q += 1
        for a in range(3):
            level = ALPHA[a]
            threshold = h / level
            holm = 1.0 / level
            for k in range(h):
                holm += max(0.0, 1 / level - directed[k])
            bh_update(directed, bh[a], level)
            q = 0
            for i in range(m):
                for j in range(m):
                    if i == j:
                        continue
                    for u in range(3):
                        if stats[u, i, j] >= threshold:
                            accepted[a, u, i, j] = True
                    if not accepted[a, 3, i, j]:
                        if stats[1, i, j] >= threshold or _flow_at_least(
                            caps, i, j, threshold - base
                        ):
                            accepted[a, 3, i, j] = True
                    if stats[0, i, j] >= holm:
                        accepted[a, 4, i, j] = True
                    accepted[a, 5, i, j] = bh[a, q]
                    q += 1
            for u in range(6):
                edges = accepted[a, u]
                correct = wrong = 0
                for i in range(m):
                    for j in range(m):
                        if edges[i, j]:
                            if truth[i] > truth[j]:
                                correct += 1
                            else:
                                wrong += 1
                record = out[a, u]
                if record[0] == 0 and correct + wrong:
                    record[0] = t + 1
                    record[1] = correct + wrong
                    record[2] = wrong
                record[3] = correct
                record[4] = wrong
                if t == LOOKS // 2 - 1:
                    record[5] = correct
                    record[6] = wrong
                    if u < 5:
                        closure = edges.copy()
                        close(closure)
                        for i in range(m):
                            rank = m - closure[i].sum()
                            if rank <= 3:
                                record[7] += 1
                                if (truth > truth[i]).sum() >= 3:
                                    record[8] += 1
    return out


@nb.njit(cache=True, parallel=True)
def replay(x, law, seed, runs):
    n = x.shape[1]
    labels = np.empty((runs, 30), np.int32)
    records = np.empty((runs, 4, 3, 6, 9), np.int32)
    for r in nb.prange(runs):
        np.random.seed(seed + r)
        models = np.random.permutation(len(x))[:30]
        labels[r] = models
        ids, a, _ = schedule(n, law)
        z = x[models]
        truth = np.empty(30, np.int64)
        for i in range(30):
            truth[i] = z[i].sum()
        logs, p = evidence(z, ids, a)
        for k in range(4):
            m = SIZES[k]
            records[r, k] = metrics(logs[:, :m, :m], p[:, :m, :m], truth[:m])
    return labels, records


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    x, _ = inputs("swe_verified")
    replay(x, 0, 0, 4)
    rows = []
    for index, panel in enumerate(PANELS):
        x, _ = inputs(panel)
        for law in (0, 1):
            seed = 171000000 + index * 1000000
            parts = []
            for block in range(4):
                f = ROOT / f"{panel}-{law}-{block}.npz"
                first = seed + block * 2500
                if not f.exists():
                    with Monitor(f"graph-scale-{panel}-{law}-{block}"):
                        ids, r = replay(x, law, first, NREP // 4)
                    np.savez_compressed(f, records=r, labels=ids, seed=first)
                else:
                    with np.load(f) as d:
                        ids, r = d["labels"], d["records"]
                        assert d["seed"] == first
                parts.append((ids, r))
            labels, data = [np.concatenate(y) for y in zip(*parts, strict=True)]
            for k, m in enumerate(SIZES):
                truth = x.sum(1)[labels[:, :m]]
                positives = (truth[:, :, None] > truth[:, None, :]).sum()
                for j, level in enumerate(ALPHA):
                    for h, method in enumerate(METHODS):
                        t, first, err, true, false, half, bad, top, miss = data[
                            :, k, j, h
                        ].T
                        fdr = (false / np.maximum(true + false, 1)).mean()
                        first_fdr = (err / np.maximum(first, 1)).mean()
                        risk = (false > 0).mean()
                        fail = (
                            max(fdr, first_fdr) if h == 5 else risk
                        ) > level + 3 * np.sqrt(level * (1 - level) / len(t))
                        row = dict(
                            panel=panel,
                            law=law,
                            m=m,
                            alpha=level,
                            method=method,
                            trials=len(t),
                            fwer=risk,
                            fdr=fdr,
                            first_fdr=first_fdr,
                            half_fdr=(bad / np.maximum(half + bad, 1)).mean(),
                            recall=true.sum() / positives,
                            half_recall=half.sum() / positives,
                            first_fraction=np.median(np.where(t == 0, LOOKS, t))
                            / LOOKS,
                            top3=top.mean() if h < 5 else np.nan,
                            top3_miss=(miss > 0).mean() if h < 5 else np.nan,
                            failed=fail,
                        )
                        if fail:
                            print("INVESTIGATE", row)
                        rows.append(row)
            df = pd.DataFrame(rows)
            df.to_csv(ROOT.with_suffix(".csv"), index=False, float_format="%.12g")
            print(
                panel,
                law,
                df.query("panel==@panel and law==@law and alpha==.05 and m==30")[
                    ["method", "fwer", "fdr", "half_recall"]
                ].to_string(index=False),
            )


if __name__ == "__main__":
    run()
