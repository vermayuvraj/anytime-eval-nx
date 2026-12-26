"""Transparent reference implementations. See docs/baseline_specs.md for target and scope."""

from __future__ import annotations
from itertools import product
from functools import lru_cache
import numpy as np
from scipy import stats
from scipy.special import logsumexp

GRID = np.asarray([0.03, 0.06, 0.12, 0.25, 0.5])
BB_GRID = np.linspace(0.0, 0.95, 41)


def proportion(y, alpha=0.05, method="wilson"):
    """Two-sided fixed-look interval for a binary mean."""
    y = np.asarray(y)
    if not y.size or not np.isin(y, [0, 1]).all():
        raise ValueError("need binary data")
    n = y.size
    z = stats.norm.isf(alpha / 2)
    p = y.mean()
    if method == "wald":
        center = p
        width = z * np.sqrt(p * (1 - p) / n)
    elif method == "wilson":
        den = 1 + z * z / n
        center = (p + z * z / (2 * n)) / den
        width = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    else:
        raise ValueError(method)
    return max(0.0, center - width), min(1.0, center + width)


def mcnemar(d, alternative="two-sided"):
    """Exact conditional test for binary score differences."""
    d = np.asarray(d)
    if not np.isin(d, [-1, 0, 1]).all():
        raise ValueError("binary pairs only")
    n = int(np.count_nonzero(d))
    return (
        stats.binomtest(int((d == 1).sum()), n, 0.5, alternative=alternative).pvalue
        if n
        else 1.0
    )


def fixed_adjust(p, alpha=0.05, method="holm"):
    p = np.asarray(p)
    n = len(p)
    if method == "bonferroni":
        return p <= alpha / n
    if method != "holm":
        raise ValueError(method)
    order = np.argsort(p)
    out = np.zeros(n, dtype=bool)
    out[order] = np.logical_and.accumulate(p[order] <= alpha / np.arange(n, 0, -1))
    return out


def cluster_fixed(d, ids, alpha=0.05, seed=24, draws=9999):
    """Intercept-only CR1 with t reference and a pairs cluster percentile bootstrap."""
    d = np.asarray(d)
    g, ix = np.unique(ids, return_inverse=True)
    G = len(g)
    if G < 2 or len(ids) != len(d):
        raise ValueError("need >=2 clusters and one ID per item")
    totals = np.bincount(ix, weights=d)
    sizes = np.bincount(ix)
    mu = d.mean()
    se = np.linalg.norm(totals - sizes * mu) / len(d) * np.sqrt(G / (G - 1))
    width = stats.t.isf(alpha / 2, G - 1) * se
    rng = np.random.default_rng(seed)
    boot = np.empty(draws)
    for start in range(0, draws, 128):
        j = rng.integers(G, size=(min(draws - start, 128), G))
        boot[start : start + len(j)] = totals[j].sum(1) / sizes[j].sum(1)
    return (mu - width, mu + width), tuple(
        np.quantile(boot, [alpha / 2, 1 - alpha / 2], method="inverted_cdf")
    )


def plug(x, alpha):
    """Regularized predictable mean, variance and unconstrained stakes (WSR 15,26)."""
    x = np.asarray(x, dtype=float)
    t = np.arange(1, len(x) + 1)
    means = np.r_[0.5, (0.5 + x.cumsum()) / (t + 1)]
    var = np.r_[0.25, (0.25 + np.cumsum((x - means[1:]) ** 2)) / (t + 1)]
    lam = np.sqrt(2 * np.log(2 / alpha) / (var[:-1] * t * np.log1p(t)))
    return means[:-1], var[:-1], lam


def wsr(x, mu=0.5, alpha=0.05, c=0.5):
    """Columns are EB+, EB-, hedged+, hedged-, max-hedge, mixture-hedge. Log scale."""
    x = np.asarray(x, dtype=float)
    if not (0 < mu < 1 and 0 < c < 1 and np.all((x >= 0) & (x <= 1))):
        raise ValueError("invalid domain")
    mean, _, raw = plug(x, alpha)
    lam = np.minimum(raw, c)
    penalty = (-np.log1p(-lam) - lam) * (x - mean) ** 2
    pos = np.cumsum(lam * (x - mu) - penalty)
    neg = np.cumsum(-lam * (x - mu) - penalty)
    p = np.cumsum(np.log1p(np.minimum(c / mu, raw) * (x - mu)))
    m = np.cumsum(np.log1p(-np.minimum(c / (1 - mu), raw) * (x - mu)))
    return np.array(
        [pos, neg, p, m, np.maximum(p, m) - np.log(2), np.logaddexp(p, m) - np.log(2)]
    ).T


def celeus_signals(y, surrogate, propensity):
    """In observed order. Inputs include chosen probabilities, never an inferred propensity."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(surrogate, dtype=float)
    q = np.asarray(propensity, dtype=float)
    if np.any((q <= 0) | (q > 1)) or len(y) != len(s) or len(s) != len(q):
        raise ValueError("invalid propensity")
    residual = y - s
    return (s.sum() + np.r_[0.0, residual.cumsum()[:-1]] + residual / q) / len(y)


def celeus_q(scores, beta=0.4):
    scores = np.asarray(scores, dtype=float)
    if np.any(scores < 0) or not 0 < beta <= 1:
        raise ValueError("bad acquisition scores or beta")
    if scores.sum() <= 1e-12:
        return np.full(len(scores), 1 / len(scores))
    return beta / len(scores) + (1 - beta) * scores / scores.sum()


def celeus_lure(y, surrogate, propensity, t):
    """Fixed-look score, separate from inference."""
    y = np.asarray(y)
    s = np.asarray(surrogate)
    q = np.asarray(propensity)
    n = len(y)
    if not 1 <= t <= n:
        raise ValueError("invalid time")
    if t == n:
        return y.mean()
    v = n - np.arange(t)
    w = 1 + (n - t) / (v - 1) * (1 / (v * q[:t]) - 1)
    return s.mean() + np.mean(w * (y[:t] - s[:t]))


def celeus(
    signals,
    candidates,
    alpha1=0.05,
    a=0.0,
    b=1.0,
    c=0.5,
    theta=0.5,
    gamma=(1.0e-6, 1.0e6),
):
    """Eq. 3, conditional pool part. Axes time, candidate and plus/minus/mixture."""
    signals = np.asarray(signals)
    u = np.atleast_1d(candidates)
    z = (signals - a) / (b - a)
    m = (u - a) / (b - a)
    if np.any((z < -1e-12) | (z > 1 + 1e-12)) or np.any((m < 0) | (m > 1)):
        raise ValueError("scaling")
    t = np.arange(1, len(z) + 1)
    _, v, _ = plug(z, alpha1)
    raw = np.clip(np.sqrt(2 * np.log(2 / alpha1) / v), *gamma) / np.sqrt(
        t * np.log1p(t)
    )
    delta = z[:, None] - m
    lp = np.cumsum(np.log1p(np.minimum(raw[:, None], 1 / (m + c)) * delta), axis=0)
    lm = np.cumsum(np.log1p(-np.minimum(raw[:, None], 1 / (1 - m + c)) * delta), axis=0)
    mix = np.logaddexp(np.log(theta) + lp, np.log(1 - theta) + lm)
    return np.stack([lp, lm, mix], axis=-1)


def celeus_ci(signals, alpha=0.05, beta=0.4, points=2000, population=True):
    """Conservative cell inversion via separate monotone factors at opposite endpoints."""
    n = len(signals)
    a1 = alpha / 2 if population else alpha
    margin = np.sqrt(np.log(4 / alpha) / (2 * n)) if population else 0.0
    u = np.linspace(0, 1, points + 1)
    h = (1 - beta / n) / beta
    lv = celeus(signals, u, a1, -h, 1 + h)
    # On each cell the positive capital is decreasing and negative capital increasing.
    low = np.logaddexp(lv[:, 1:, 0], lv[:, :-1, 1]) - np.log(2)
    ok = np.maximum.accumulate(low, axis=0) < np.log(1 / a1)
    left = np.where(ok, u[None, :-1], np.inf).min(1)
    right = np.where(ok, u[None, 1:], -np.inf).max(1)
    return np.column_stack(
        (np.maximum(0, left - margin), np.minimum(1, right + margin))
    )


def agrapa(clusters, delta=0.0, eps=0.001):
    """One predictable bet per task/cluster. Returns log wealth and the stakes."""
    n = 0
    sx = sy = ss = inv = 0.0
    df = 0
    log = 0.0
    paths = []
    for raw in clusters:
        x = np.atleast_1d(np.asarray(raw, dtype=float))
        j = len(x)
        if not j or not np.all(np.abs(x) <= 1):
            raise ValueError("invalid cluster")
        stake = 0.0
        if n >= 2:
            within = max(1e-10, ss / max(1, df))
            between = max(1e-10, (sy - sx * sx / n) / (n - 1) - within * inv / n)
            gap = max(0, sx / n - delta)
            stake = min(
                (1 - eps) / (1 + delta),
                gap / (between + within / j + gap * gap + 0.05 / np.sqrt(n + 1)),
            )
        y = x.mean()
        log += np.log1p(stake * (y - delta))
        paths.append((log, stake))
        sx += y
        sy += y * y
        ss += ((x - y) ** 2).sum()
        df += j - 1
        inv += 1 / j
        n += 1
    return np.asarray(paths)


def rank_wealth(x, finite=True, grid=GRID):
    """Eqs. 2-3. Return log mixtures of shape time by ordered pairs."""
    x = np.asarray(x, dtype=float)
    n, m = x.shape
    s = np.zeros((m, m))
    K = np.zeros((m, m, len(grid)))
    out = []
    for t, z in enumerate(x):
        gap = z[:, None] - z[None, :]
        b = np.clip(-s / (n - t), -0.99, 1.0) if finite else 0.0
        K += np.log1p(((gap - b) / (1 + b))[..., None] * grid)
        s += gap
        out.append(logsumexp(K, axis=2) - np.log(len(grid)))
    return np.asarray(out)


def rank_shortcut(loge, alpha=0.05):
    """Algorithm 2, threshold at common times before carrying discoveries forward."""
    m = loge.shape[-1]
    cut = m * (m - 1) / alpha
    e = np.exp(np.minimum(loge, np.log(cut) + 1))
    a = np.arange(m)
    e[..., a, a] = 0
    pooled = e.copy()
    for k in range(m):
        pooled += np.minimum(e[..., :, k, None], e[..., None, k, :])
    pooled[..., a, a] = 0
    return np.logical_or.accumulate(pooled >= cut, axis=0)


@lru_cache(maxsize=8)
def weak_orders(m):
    if not 2 <= m <= 6:
        raise ValueError("enumeration is restricted to 2-6 models")
    v = np.array(
        [w for w in product(range(m), repeat=m) if set(w) == set(range(max(w) + 1))],
        dtype=np.int8,
    )
    nulls = v[:, :, None] <= v[:, None, :]
    nulls[:, np.arange(m), np.arange(m)] = False
    rank = 1 + (v[:, :, None] < v[:, None, :]).sum(axis=2)
    return nulls, rank


def rank_exact(loge, alpha=0.05):
    """Weak-order enumeration. Empty survivors signal contradiction, never report vacuous edges."""
    m = loge.shape[-1]
    h, r = weak_orders(m)
    active = np.ones(len(r), bool)
    for step in loge:
        e = np.exp(np.minimum(step, np.log(m * (m - 1) / alpha) + 1))
        active &= (h * e).sum((1, 2)) < h.sum((1, 2)) / alpha
        if not active.any():
            yield None
            continue
        edges = ~h[active].any(0)
        np.fill_diagonal(edges, False)
        yield edges, [set(row) for row in r[active].T]


def direct_eholm(loge, alpha=0.05):
    """Apply to a vector of directed edges excluding diagonal. No running-max replacement."""
    e = np.exp(np.minimum(loge, np.log(loge.shape[-1] / alpha) + 1))
    return e >= 1 / alpha + np.maximum(0.0, 1 / alpha - e).sum(axis=-1, keepdims=True)


def bb_edge(block_scores, weights, tau=0.0, grid=BB_GRID):
    """One update per complete replicate. Inputs (replicate, block, model) are block means."""
    x = np.asarray(block_scores, dtype=float)
    w = np.asarray(weights, dtype=float)
    R, G, m = x.shape
    if not np.isclose(w.sum(), 1) or len(w) != G or np.any(w <= 0):
        raise ValueError("weights")
    u = w[:, None] / w.max() * np.asarray(grid)[None, :]
    psi = -np.log1p(-u) - u
    mu = (1 + tau) / 2
    i, j = np.where(~np.eye(m, dtype=bool))
    log = np.zeros((len(i), len(grid)))
    out = []
    pred = np.full((G, len(i)), mu)
    for t, row in enumerate(x):
        y = (1 + row[:, i] - row[:, j]) / 2
        log += (y - mu).T @ u - ((y - pred) ** 2).T @ psi
        out.append(logsumexp(log, axis=1) - np.log(len(grid)))
        pred += (y - pred) / (t + 1)
    return np.asarray(out)
