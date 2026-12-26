"""Simultaneous edge, rank and top-one retirement stress. Pair paths use no truth labels."""

import numpy as np, pandas as pd, numba as nb
from pathlib import Path
from experiments.streams import draw_order, setup, NREP
from experiments.kernels import rank_step
from scripts.panels import NAMES
from scripts.monitor import Monitor

BASE = Path("results/family")
LAWS = {
    1: "R1-shuffle",
    0: "R1-iid",
    2: "R2-group",
    3: "R2-permute",
    4: "R3-month",
    5: "R4-overlap",
    6: "R5-copy",
    9: "source",
    10: "R6-judge",
}
MS = (2, 5, 10, 20)
ALPHAS = (0.01, 0.05, 0.1)
CUTS = np.array(sorted(set(m * (m - 1) / a for m in MS for a in ALPHAS)))
WHERE = np.array([[list(CUTS).index(m * (m - 1) / a) for a in ALPHAS] for m in MS])
FIELDS = [
    "false_time",
    "n_wrong",
    "n_called",
    "rank_miss",
    "top3_wrong",
    "retire_error",
    "top_retired",
    "champion",
    "champion_time",
    "calls",
    "rank_width",
    "n_null",
    "n_top3",
]


@nb.njit(cache=True)
def first_hits(x, finite):
    m, n = x.shape
    hits = np.full((m, m, len(CUTS)), n + 1, np.int32)
    for a in range(m - 1):
        for b in range(a + 1, m):
            pos = np.ones(5)
            neg = np.ones(5)
            i = j = 0
            s = 0.0
            for t in range(n):
                d = x[a, t] - x[b, t]
                off = -s / (n - t) if finite else 0.0
                if i < len(CUTS):
                    z = rank_step(pos, d, off)
                    while i < len(CUTS) and z >= CUTS[i]:
                        hits[a, b, i] = t + 1
                        i += 1
                if j < len(CUTS):
                    z = rank_step(neg, -d, -off)
                    while j < len(CUTS) and z >= CUTS[j]:
                        hits[b, a, j] = t + 1
                        j += 1
                if i == len(CUTS) and j == i:
                    break
                s += d
    return hits


@nb.njit(cache=True)
def retire(h, score, n):
    m = len(score)
    active = np.ones(m, np.bool_)
    drop = np.zeros(m, np.bool_)
    live = m
    total = 0
    clock = 0
    bad = 0
    champ = 0
    lost = 0
    best = score.max()
    while live > 1:
        t = n + 1
        for i in range(m):
            if active[i]:
                for j in range(m):
                    if active[j]:
                        t = min(t, h[i, j])
        if t > n:
            total += live * (n - clock)
            clock = n
            break
        total += live * (t - clock)
        clock = t
        for i in range(m):
            if active[i]:
                for j in range(m):
                    if active[j] and h[i, j] == t:
                        drop[j] = True
                        if score[i] <= score[j]:
                            bad = 1
                        if score[j] == best:
                            lost = 1
        for j in range(m):
            if active[j] and drop[j]:
                active[j] = False
                live -= 1
    if live == 1:
        for j in range(m):
            if active[j] and score[j] == best:
                champ = 1
    return bad, lost, champ, clock, total


@nb.njit(cache=True)
def summarize_one(h, score, n):
    first = n + 1
    wrong = calls = miss = top = width = den = nt = 0
    m = len(score)
    for i in range(m):
        higher = lower = actual = 0
        for j in range(m):
            if j == i:
                continue
            if score[j] > score[i]:
                actual += 1
            if score[i] <= score[j]:
                den += 1
            if h[i, j] <= n:
                lower += 1
                calls += 1
                if score[i] <= score[j]:
                    first = min(first, h[i, j])
                    wrong += 1
            if h[j, i] <= n:
                higher += 1
        if higher > actual or m - lower < 1 + actual:
            miss = 1
        if m - lower <= min(m, 3):
            nt += 1
            if actual >= 3:
                top = 1
        width += max(0, m - 1 - lower - higher)
    bad, lost, champ, clock, total = retire(h, score, n)
    return (
        first,
        wrong,
        calls,
        miss,
        top,
        bad,
        lost,
        champ,
        clock,
        total,
        width,
        den,
        nt,
    )


@nb.njit(cache=True)
def make_panel(x, g, month, tags, regime, models):
    n = len(g)
    order = np.arange(n) if regime == 9 else draw_order(regime, g, month, tags)
    y = np.empty((len(models), n))
    score = np.empty(len(models), np.int64)
    if regime == 6:
        for i in range(1, n):
            if np.random.random() < 0.85:
                order[i] = order[i - 1]
    for j in range(len(models)):
        k = models[j]
        score[j] = x[k].sum()
        paid = 0
        for i in range(n):
            v = x[k, order[i]]
            paid += v
            # Exogenous seed assignment to two groups, with a transient differential bias.
            y[j, i] = 0.9 * v + 0.1 * (j % 2) if regime == 10 and i < n // 2 else v
        if regime == 6:
            score[j] = paid
    return y, score


@nb.njit(parallel=True, cache=True)
def families(x, g, month, tags, regime, runs, seed):
    n = len(g)
    records = np.empty((runs, len(MS), len(ALPHAS), 13), np.int32)
    labels = np.empty((runs, 20), np.int32)
    for r in nb.prange(runs):
        np.random.seed(seed + r)
        models = np.random.permutation(len(x))[:20]
        labels[r] = models
        y, score = make_panel(x, g, month, tags, regime, models)
        h = first_hits(y, regime != 0)
        for j in range(len(MS)):
            m = MS[j]
            for a in range(len(ALPHAS)):
                result = summarize_one(h[:m, :m, WHERE[j, a]], score[:m], n)
                for k in range(13):
                    records[r, j, a, k] = result[k]
    return records, labels


def table(panel, law, n, r):
    rows = []
    for j, m in enumerate(MS):
        for a, alpha in enumerate(ALPHAS):
            f, w, c, rank, top, err, lost, champ, clock, calls, width, den, nt = (
                r[:, j, a].astype(float).T
            )
            rows.append(
                dict(
                    panel=panel,
                    law=law,
                    m=m,
                    alpha=alpha,
                    reps=len(f),
                    n=n,
                    fwer=(f <= n).mean(),
                    false_by_half=(2 * f <= n).mean(),
                    false_edge=w.sum() / den.sum(),
                    true_edges=(c - w).sum() / (len(f) * m * (m - 1) - den.sum()),
                    rank_miss=rank.mean(),
                    top3_miss=top.mean(),
                    top3_count=nt.mean(),
                    mean_width=width.mean() / m,
                    retirement_fwer=err.mean(),
                    lost_best=lost.mean(),
                    correct_champion=champ.mean(),
                    median_time=np.median(clock),
                    mean_savings=1 - calls.mean() / (m * n),
                )
            )
    return rows


def run():
    out = []
    BASE.mkdir(exist_ok=True, parents=True)
    for panel in [
        "reward",
        "swe_verified",
        "swe_lite",
        "bcb",
        "bch",
        "bcb_instruct",
        "bch_instruct",
        "mmlu",
    ]:
        ki = list(NAMES).index(panel)
        x, g, month, tags = setup(panel)
        for regime, law in LAWS.items():
            if regime == 4 and not panel.startswith("swe"):
                continue
            dst = BASE / f"{panel}-{regime}.npz"
            seed = 15000000 + ki * 1000000 + regime * 30000
            if not dst.exists():
                with Monitor("family-" + panel + "-" + law):
                    records, labels = families(x, g, month, tags, regime, NREP, seed)
                np.savez_compressed(
                    dst,
                    records=records,
                    labels=labels,
                    seed=seed,
                    n=len(g),
                    fields=FIELDS,
                )
            else:
                with np.load(dst) as d:
                    records = d["records"]
                    assert int(d["seed"]) == seed and len(records) == NREP
            rows = table(panel, law, len(g), records)
            print(
                panel,
                law,
                "20 @ .05",
                rows[-2]["fwer"],
                rows[-2]["rank_miss"],
                rows[-2]["retirement_fwer"],
                flush=True,
            )
            out.extend(rows)
            pd.DataFrame(out).to_csv(
                "results/family.csv", index=False, float_format="%.12g"
            )


if __name__ == "__main__":
    x, g, mo, tags = setup("swe_lite")
    families(x, g, mo, tags, 1, 12, 2)
    run()
