"""Small scalar kernels also checked against vectorized reference implementations."""

import math
import numba as nb
import numpy as np

RGRID = (0.03, 0.06, 0.12, 0.25, 0.5)
ALPHA = (0.01, 0.05, 0.10)


@nb.njit(cache=True, inline="always")
def rank_step(e, d, b):
    b = min(1.0, max(-0.99, b))
    gain = (d - b) / (1.0 + b)
    total = 0.0
    for k in range(5):
        # Saturation only reduces evidence and never causes a rejection.
        e[k] = min(1.0e140, e[k] * (1.0 + RGRID[k] * gain))
        total += e[k]
    return total * 0.2


@nb.njit(cache=True, inline="always")
def agrapa_rate(n, s, ss, var, df, inv, j):
    if n < 2:
        return 0.0
    within = max(1.0e-10, var / max(1, df))
    tau = max(1.0e-10, (ss - s * s / n) / (n - 1) - within * inv / n)
    gap = max(0.0, s / n)
    return min(0.999, gap / (tau + within / j + gap * gap + 0.05 / math.sqrt(n + 1)))


@nb.njit(cache=True, inline="always")
def pair_step(d, t, n, S, V, cv, log_alpha):
    """t starts at 1. Centered score D/2. Potentials use the history through t-1."""
    l = math.log1p(t)
    lam = min(1.0, math.sqrt(2.0 * log_alpha / (V * l)))
    eb = min(0.5, lam)
    loss = (-math.log1p(-eb) - eb) * (0.5 * (d - S / t)) ** 2
    dr = eb * d * 0.5
    # CELEUS, zero surrogate, uniform WOR. Bounds 0 and 1 follow from signal convexity.
    z = (S + (n - t + 1) * d) / n
    lc = min(1.0, math.sqrt(2.0 * log_alpha / (cv * l)))
    return (
        dr - loss,
        -dr - loss,
        1 + lam * d * 0.5,
        1 - lam * d * 0.5,
        1 + lc * z * 0.5,
        1 - lc * z * 0.5,
    )


@nb.njit(cache=True, inline="always")
def bb_grid(weights):
    g = len(weights)
    u = np.empty((g, 41))
    psi = np.empty_like(u)
    for j in range(g):
        for k in range(41):
            x = (0.95 * k / 40) * (weights[j] / np.max(weights))
            u[j, k] = x
            psi[j, k] = -math.log1p(-x) - x
    return u, psi


@nb.njit(cache=True)
def bb_pair(blocks, weights):
    """Two directions at null margin zero. Whole runs only."""
    u, psi = bb_grid(weights)
    n, g = blocks.shape
    out = np.empty((n, 2))
    pred = np.zeros(g)
    a = np.zeros(41)
    b = np.zeros(41)
    for i in range(n):
        for j in range(g):
            h = blocks[i, j] * 0.5
            cost = (h - pred[j]) ** 2
            for k in range(41):
                a[k] += u[j, k] * h - psi[j, k] * cost
                b[k] += -u[j, k] * h - psi[j, k] * cost
            pred[j] += (h - pred[j]) / (i + 1)
        r = 0.0
        s = 0.0
        for k in range(41):
            r += math.exp(min(a[k], 300.0))
            s += math.exp(min(b[k], 300.0))
        out[i, 0] = r / 41
        out[i, 1] = s / 41
    return out
