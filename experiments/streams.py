"""Pinned order laws and seeded finite-panel replay. No stakes depend on post-hoc truth."""

import numpy as np, pandas as pd, numba as nb
from scripts.panels import load

NREP = 10000
RNG0 = 940003
REGIMES = (
    "R1-iid",
    "R1-shuffle",
    "R2-group",
    "R2-permute",
    "R3-month",
    "R4-overlap",
    "R5-copy",
    "R5-anchor",
    "R3-simulated",
)


def available(key):
    return [
        r
        for r in range(len(REGIMES))
        if not (r == 4 and not key.startswith("swe"))
        and not (r == 8 and key.startswith("swe"))
    ]


def setup(key):
    t, s, x = load(key)
    x = np.ascontiguousarray(x)
    g = pd.factorize(t.cluster_id, sort=True)[0].astype(np.int64)
    month = (
        pd.factorize(t.timestamp.str[:7], sort=True)[0].astype(np.int64)
        if "timestamp" in t
        else np.zeros(len(t), np.int64)
    )
    # A library hypergraph when available. Otherwise jointly use topic and length decile.
    if "library_set" in t:
        tags = t.library_set.tolist()
    else:
        bins = pd.qcut(t.difficulty_proxy, 10, labels=False, duplicates="drop")
        tags = [["group/" + str(c), "length/" + str(l)] for c, l in zip(g, bins)]
    label = {
        s: i for i, s in enumerate(sorted(set(k for group in tags for k in group)))
    }
    matrix = np.full((len(t), max(map(len, tags))), -1, dtype=np.int64)
    for i, v in enumerate(tags):
        for j, k in enumerate(v):
            matrix[i, j] = label[k]
    return x, g, month, matrix


def sets(x, mode):
    a, b = np.triu_indices(len(x), 1)
    gap = np.abs(x.sum(1)[a] - x.sum(1)[b])
    n = x.shape[1]
    take = gap * 50 <= n if mode != 2 else ((gap * 10 >= n) & (gap * 5 <= n))
    assert take.any()
    return np.ascontiguousarray(np.column_stack([a[take], b[take]]))


@nb.njit(cache=True)
def shuffled_groups(groups, ranks):
    n = len(groups)
    count = np.zeros(len(ranks) + 1, np.int64)
    for i in range(n):
        count[ranks[groups[i]] + 1] += 1
    for h in range(len(ranks)):
        count[h + 1] += count[h]
    idx = np.empty(n, np.int64)
    for elem in np.random.permutation(n):
        k = ranks[groups[elem]]
        idx[count[k]] = elem
        count[k] += 1
    return idx


@nb.njit(cache=True)
def draw_order(regime, g, month, tags):
    n = len(g)
    if regime == 0:
        idx = np.empty(n, np.int64)
        for j in range(n):
            idx[j] = np.random.randint(n)
        return idx
    if regime == 2:
        return shuffled_groups(g, np.arange(g.max() + 1))
    if regime == 3:
        return shuffled_groups(g, np.random.permutation(g.max() + 1))
    if regime == 4:
        return shuffled_groups(month, np.arange(month.max() + 1))
    if regime == 5:
        r = np.random.permutation(tags.max() + 1)
        group = np.empty(n, np.int64)
        for t in range(n):
            v = len(r)
            for tag in tags[t]:
                if tag < 0:
                    break
                v = min(v, r[tag])
            group[t] = v
        return shuffled_groups(group, np.arange(len(r)))
    return np.random.permutation(n)


@nb.njit(cache=True)
def pair_stream(x, g, month, tags, pairs, mode, regime):
    p = np.random.randint(len(pairs))
    a, b = pairs[p, 0], pairs[p, 1]
    n = x.shape[1]
    order = draw_order(regime, g, month, tags)
    mu = (x[a].sum() - x[b].sum()) / n
    d = np.empty(n)
    qa = qb = 0.0
    orientation = 2 * np.random.randint(2) - 1 if regime == 8 else 0
    for t in range(n):
        i = order[t]
        va = x[a, i]
        vb = x[b, i]
        if t > 0 and regime == 6 and np.random.random() < 0.85:
            va = qa
            vb = qb
        if t > 0 and regime == 7:
            if qa == 0 and np.random.random() < 0.8:
                va = 0
            if qb == 0 and np.random.random() < 0.8:
                vb = 0
        qa = va
        qb = vb
        v = va - vb
        if mode == 1:
            v = (v - mu) / (1 + abs(mu))
        if regime == 8:
            # Explicit artificial drift. The sum of the additive perturbations is zero.
            v = 0.8 * v + 0.2 * orientation * (1.0 - 2 * t / (n - 1))
        d[t] = v
    target = 0.0 if mode == 1 else mu
    if regime == 8:
        target *= 0.8
    return d, order, target, p
