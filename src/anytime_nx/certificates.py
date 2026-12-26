"""Simultaneous implications from a common-time terminal audit.

Rows denote the putatively better system. For a vector of terminal mean
scores x, the directional evidence at x is exp(log_e - slope*(x_i-x_j)).
The methods use *current* evidence. Never supply entrywise running maxima.
"""

from __future__ import annotations

import numpy as np
from ._stakes import njit
from ._graph import path_value


@njit(cache=True)
def _flow_at_least(capacity: np.ndarray, i: int, j: int, goal: float) -> bool:
    """Breadth-first residual augmentations. Each complete flow is a lower bound."""
    if goal <= 0:
        return True
    n = len(capacity)
    residual = capacity.copy()
    flow = 0.0
    parent = np.empty(n, np.int64)
    queue = np.empty(n, np.int64)
    while flow < goal:
        parent.fill(-1)
        queue[0] = i
        parent[i] = i
        tail = 1
        for h in range(n):
            if h == tail or parent[j] != -1:
                break
            a = queue[h]
            for b in range(n):
                if residual[a, b] > 0 and parent[b] < 0:
                    parent[b] = a
                    queue[tail] = b
                    tail += 1
        if parent[j] < 0:
            return False
        b = j
        inc = np.inf
        while b != i:
            a = parent[b]
            inc = min(inc, residual[a, b])
            b = a
        b = j
        while b != i:
            a = parent[b]
            residual[a, b] -= inc
            residual[b, a] += inc
            b = a
        flow += inc
    return True


@njit(cache=True)
def _lowerbounds(
    log_e: np.ndarray, slopes: np.ndarray, method: int, cutoff: float
) -> np.ndarray:
    n = len(log_e)
    floor = 0.0
    e = np.exp(np.minimum(log_e, 50.0))
    caps = np.zeros((n, n))
    out = np.zeros((n, n), np.bool_)
    for i in range(n):
        e[i, i] = 0.0
        for j in range(i):
            z = min(e[i, j], e[j, i])
            floor += z
            caps[i, j] = e[i, j] - z
            caps[j, i] = e[j, i] - z
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            val = e[i, j]
            if method == 3:
                out[i, j] = _flow_at_least(caps, i, j, cutoff - floor)
                continue
            if method != 0:
                for k in range(n):
                    if k == i or k == j:
                        continue
                    if method == 1:
                        val += min(e[i, k], e[k, j])
                    else:
                        val += path_value(
                            log_e[i, k], slopes[i, k], log_e[k, j], slopes[k, j]
                        )
            out[i, j] = val >= cutoff
    return out


def _inputs(log_e: np.ndarray, slopes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.ascontiguousarray(log_e, dtype=float)
    y = np.ascontiguousarray(slopes, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[0] != x.shape[1] or x.shape != y.shape:
        raise ValueError("Expected matching square matrices for at least two systems")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Need finite logs and nonnegative finite slopes")
    return x, y


def certify(
    log_e: np.ndarray, slopes: np.ndarray, alpha: float = 0.05, method: str = "path"
) -> np.ndarray:
    """Return directed edges from one look. Any union of these four methods at
    the same evidence process and level shares the same simultaneous guarantee.

    Inputs use slopes for mean differences. Each diagonal entry is ignored.
    The method may be 'direct', 'shortcut', 'path' or 'cut'. Each uses a common
    truth-vector budget. A small threshold margin guards ordinary summation noise.
    """
    x, y = _inputs(log_e, slopes)
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0,1)")
    methods = ("direct", "shortcut", "path", "cut")
    if method not in methods:
        raise ValueError("Unknown certificate")
    m = len(x)
    return _lowerbounds(
        x, y, methods.index(method), (m * (m - 1) / alpha) * (1.0 + 1e-11)
    )


def dual_bound(
    log_e: np.ndarray, slopes: np.ndarray, i: int, j: int, prices: np.ndarray
) -> float:
    """Lower bound on summed evidence when system i is no better than j.

    Any nonnegative finite price matrix is permitted. A negative bound is
    returned as zero. Severe floating-point cancellation can weaken this bound.
    """
    x, y = _inputs(log_e, slopes)
    p = np.asarray(prices, dtype=float).copy()
    n = len(x)
    if i == j or not (0 <= i < n and 0 <= j < n):
        raise ValueError("Invalid directed pair")
    if p.shape != x.shape or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Prices must be finite, nonnegative and conformable")
    np.fill_diagonal(p, 0.0)
    with np.errstate(over="raise", invalid="raise"):
        mass = y * p
        imbalance = mass.sum(1) - mass.sum(0)
        rest = imbalance.copy()
        rest[i] = rest[j] = 0.0
        support = np.maximum(0.0, rest).sum() + max(
            0.0, imbalance[j], imbalance[i] + imbalance[j]
        )
        terms = p * (1 + x - np.log(np.where(p > 0, p, 1.0)))
        allowance = 1.0e-12 * n * (np.abs(terms).sum() + 2 * mass.sum() + 1)
        return max(0.0, float(terms.sum() - support - allowance))


def tangent_bound(
    log_e: np.ndarray, slopes: np.ndarray, i: int, j: int, x: np.ndarray
) -> float:
    """Evaluate a lower certificate from a trial score vector, even before convergence."""
    log_e, slopes = _inputs(log_e, slopes)
    x = np.asarray(x, dtype=float)
    if x.shape != (len(log_e),) or not np.isfinite(x).all():
        raise ValueError("Expected a finite score vector")
    price = np.exp(np.minimum(log_e - slopes * (x[:, None] - x[None, :]), 50.0))
    return dual_bound(log_e, slopes, i, j, price)
