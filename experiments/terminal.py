"""Prototype scalar terminal audits. Truth enters only the external scoring code."""

import math
import numba as nb
import numpy as np
from experiments.adversary import trace, Q

METHODS = ("reserve", "refund", "chord", "adaptive")
THRESH = (math.log(200.0), math.log(40.0), math.log(20.0))


@nb.njit(cache=True, inline="always")
def stake(raw, total, sq, t, adaptive):
    if raw >= 1.0:
        return 0.0, 0.0
    b = max(-0.99, raw)
    if not adaptive:
        return b, 0.25 / (1 + b)
    # Predict the signal and use a regularized quadratic approximation to log growth.
    u = total / (t + 4)
    v = (sq + 1) / (t + 4)
    gap = u - raw
    if gap <= 0.0:
        return 0.0, 0.0
    b = min(0.95, max(-0.95, 0.5 * (raw + u)))
    lam = min(
        0.85 / (1 + b),
        gap / (max(0.0, v - 2 * b * u + b * b) + 1.0 / math.sqrt(t + 1.0)),
    )
    return b, lam


@nb.njit(cache=True, inline="always")
def score(y, r, b, lam):
    v = math.log1p(lam * (y - b))
    add = v + lam * (b - r)
    h = lam / (1 - lam * (1 + b))
    chord = 0.0 if y <= -1.0 else math.log1p(h * (1 + y)) / (1.0 + y)
    return add, h, chord


@nb.njit(cache=True)
def audit_path(y, access, C, B, J, truth):
    # Iteration follows one full reference run. Scaling is exact in binary.
    n = len(y)
    hit = np.zeros((4, 2, 3), np.int32)
    peak = np.zeros((4, 2, 2))
    when = np.zeros((4, 2, 2), np.int32)
    complete = np.zeros(2, np.int32)
    for k in range(2):
        direction = 1 - 2 * k
        total = sq = 0.0
        P = R = L = A = Z = 0.0
        maxlip = maxch = ma = -math.inf
        for t in range(n):
            a = access[t]
            r = (n - t - a - total + B[t] / Q) / a
            b, lam = stake(r, total, sq, t, False)
            pred, al = stake(r, total, sq, t, True)
            # Current score, refunds and judge budgets are revealed only here.
            v = direction * y[t] / Q
            inc, h, c = score(v, r, b, lam)
            ap, _, ac = score(v, r, pred, al)
            # Cumulative charge + future reserve can be revised after payment.
            delta = (C[t] + B[t] - C[t + 1] - B[t + 1]) / Q
            P += lam / a
            R += al / a
            L += inc
            A += P * delta
            Z += ap + R * delta
            maxlip = max(maxlip, h - P)
            maxch = max(maxch, c - P)
            ma = max(ma, ac - R)
            budget = J[t + 1] / Q
            paid = L - budget * (P + maxlip)
            x = paid + A
            tight = L + A - budget * (P + maxch)
            adaptive = Z - budget * (R + ma)
            total += v
            sq += v * v
            if total > n - t - 1 + budget and complete[k] == 0:
                complete[k] = t + 1
            vals = (paid, x, tight, adaptive)
            # No true total was used up to this point. Never exit on the basis of truth.
            for m in range(4):
                if vals[m] > peak[m, k, 0]:
                    peak[m, k, 0] = vals[m]
                    when[m, k, 0] = t + 1
                    for j in range(3):
                        if vals[m] >= THRESH[j] and hit[m, k, j] == 0:
                            hit[m, k, j] = t + 1
                bound = vals[m] - (R if m == 3 else P) * truth * direction / Q
                if bound > peak[m, k, 1]:
                    peak[m, k, 1] = bound
                    when[m, k, 1] = t + 1
    return hit, peak, when, complete


@nb.njit(parallel=True, cache=True)
def run(k, n, w, seed, reps):
    hit = np.empty((reps, 4, 2, 3), np.int32)
    peak = np.empty((reps, 4, 2, 2))
    when = np.empty((reps, 4, 2, 2), np.int32)
    info = np.empty((reps, 6), np.int64)
    for z in nb.prange(reps):
        y, d, a, C, B, J = trace(k, n, w, seed + z)
        truth = d.sum()
        f, p, t, c = audit_path(y, a, C, B, J, truth)
        hit[z] = f
        peak[z] = p
        when[z] = t
        info[z, 0] = truth
        info[z, 1] = y.sum()
        info[z, 2] = c[0]
        info[z, 3] = c[1]
        info[z, 4] = B[0] - C[-1]
        info[z, 5] = J[-1]
    return hit, peak, when, info
