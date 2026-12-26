"""FIFO lower boundary and general-purpose audit with a positive-prefix gate."""

import math
from fractions import Fraction
import heapq
import numpy as np, numba as nb
from experiments.adversary import N, Q, trace, order_fifo
from src.anytime_nx.access import RunBoundary

LEVELS = (0.01, 0.05, 0.1)
WIDTHS = (64, 512, 2500, 5000)
Ks = (0, 1, 4, 16, 64)
CONST = (Q // 4, Q)
CUT = (math.log(200.0), math.log(40.0), math.log(20.0))


def params(k):
    d = 0
    if k == 15:
        d = N
    if k == 16:
        d = N * (N - 1)
    if k in (17, 19, 25):
        d = 2 * ((N - 1) // 20)
    return d, (N // 2 if k in (18, 20, 26) else 0)


def times(w, z, D, K):
    bound = RunBoundary(N, w, Fraction(int(z), Q), D, K)
    ts = bound.thresholds(LEVELS)
    return [N + 1 if t is None else t for t in ts]


@nb.njit(cache=True)
def gated(y, w, D, K, truth):
    n = len(y)
    stop = np.full((2, 3), n + 1, np.int64)
    firstfail = np.full((2, 2), n + 1, np.int64)
    peak = np.zeros(2)
    for side in range(2):
        sign = 1 - 2 * side
        S = 0.0
        L = P = 0.0
        high = -math.inf
        budget = 0
        heap = [np.int64(0) for _ in range(0)]
        for t in range(n):
            a = min(w, n - t)
            raw = (D + n - t - a - S) / a
            b = max(-0.99, raw)
            lam = 0.25 / (1 + b) if t >= 1 and S > t * raw and raw < 1 else 0.0
            obs = sign * y[t]
            if obs < Q // 4 and firstfail[side, 0] == n + 1:
                firstfail[side, 0] = t + 1
            if obs < Q and firstfail[side, 1] == n + 1:
                firstfail[side, 1] = t + 1
            x = obs / Q
            L += math.log1p(lam * (x - b)) + lam * (b - raw)
            P += lam / a
            h = lam / (1 - lam * (1 + b))
            high = max(high, h - P)
            S += x
            if K > 0:
                if t < K:
                    heapq.heappush(heap, obs + Q)
                    budget += obs + Q
                elif obs + Q > heap[0]:
                    budget += obs + Q - heapq.heapreplace(heap, obs + Q)
            loge = L - 2 * K * (P + high)
            done = S > n - t - 1 + budget / Q
            for j in range(3):
                if stop[side, j] > n and (loge >= CUT[j] or done):
                    stop[side, j] = t + 1
            peak[side] = max(peak[side], loge - P * sign * truth / Q)
    return stop, firstfail, peak


@nb.njit(parallel=True, cache=True)
def population_run(k, w, D, K, reps, seed):
    stop = np.empty((reps, 2, 3), np.int32)
    fail = np.empty((reps, 2, 2), np.int32)
    peak = np.empty((reps, 2))
    truth = np.empty(reps, np.int64)
    for j in nb.prange(reps):
        y, d, a, C, B, J = trace(k, N, w, seed + j)
        truth[j] = d.sum()
        f, g, p = gated(y, w, D, K, truth[j])
        stop[j] = f
        fail[j] = g
        peak[j] = p
    return stop, fail, peak, truth


@nb.njit(parallel=True, cache=True)
def worst_run(w, z, D, K, reps, seed):
    m = (N * Q) // (Q + z)
    big = min(N, ((N + D) * Q) // (Q + z))
    stop = np.empty((reps, 2, 3), np.int32)
    fail = np.empty(reps, np.int32)
    peak = np.empty((reps, 2))
    for j in nb.prange(reps):
        np.random.seed(seed + j)
        labels = order_fifo(N, w)
        h = changed = 0
        y = np.empty(N, np.int64)
        first = N + 1
        for t in range(N):
            if labels[t] < big and h < m:
                y[t] = z
                h += 1
            elif changed < K:
                y[t] = z
                changed += 1
            else:
                y[t] = -Q
                first = min(t + 1, first)
        # m(1+delta)=N for both choices. A single switch at h=m clears other matches.
        f, g, p = gated(y, w, D, K, 0)
        fail[j] = first
        peak[j] = p
        stop[j] = f
    return stop, fail, peak


def demo(w, z, D, K):
    # Measure fixed, predeclared thresholds and gated two-sided decisions at the alternative.
    a = RunBoundary(N, w, Fraction(int(z), Q), D, K)
    m, big = a.caps
    assert m * (Q + z) == N * Q and (big - m) * (Q + z) <= D * Q
    ts = times(w, z, D, K)
    alt = np.full(N, z, np.int64)
    gated_t = gated(alt, w, D, K, N * z)[0][0]
    return [
        dict(
            width=w,
            delta=z / Q,
            D=D,
            K=K,
            alpha=level,
            m=m,
            M=big,
            threshold=t,
            risk=float(a.risk(min(t, N))),
            previous=float(a.risk(t - 1)),
            gated=int(gated_t[j]),
        )
        for j, (t, level) in enumerate(zip(ts, LEVELS))
    ]
