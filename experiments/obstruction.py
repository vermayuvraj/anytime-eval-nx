"""Falsification controls for a locally shuffled queue or a stateful continuation."""

import numpy as np
import numba as nb
from fractions import Fraction
from experiments.kernels import rank_step
from experiments.adversary import trace, Q


@nb.njit(parallel=True, cache=True)
def obstruction(k, n, w, seed, reps):
    # First hits at each level, max evidence, maximum interval violation, underlying truth.
    hit = np.zeros((reps, 3, 2, 3), np.int32)
    peaks = np.zeros((reps, 2, 2))
    info = np.empty((reps, 5), np.int64)
    cuts = (200.0, 40.0, 20.0)
    for z in nb.prange(reps):
        y, d, a, C, B, J = trace(k, n, w, seed + z)
        S = 0
        full = np.ones((2, 5))
        skip = np.ones((2, 5))
        top = np.zeros((2, 2))
        maxL = -n * Q
        minU = n * Q
        for t in range(n):
            for s in range(2):
                sign = 1 - 2 * s
                v = sign * y[t] / Q
                capital = rank_step(full[s], v, -sign * S / (Q * (n - t)))
                sparse = rank_step(skip[s], v, 0.0) if t % 50 == 0 else 0.0
                if capital > top[0, s]:
                    top[0, s] = capital
                    for j in range(3):
                        if capital >= cuts[j] and hit[z, 0, s, j] == 0:
                            hit[z, 0, s, j] = t + 1
                if sparse > top[1, s]:
                    top[1, s] = sparse
                    for j in range(3):
                        if sparse >= cuts[j] and hit[z, 1, s, j] == 0:
                            hit[z, 1, s, j] = t + 1
            S += y[t]
            r = (n - 1 - t) * Q + J[t + 1]
            maxL = max(maxL, S - r)
            minU = min(minU, S + r)
            for s in range(2):
                if (1 - 2 * s) * S > r and hit[z, 2, s, 0] == 0:
                    for j in range(3):
                        hit[z, 2, s, j] = t + 1
        peaks[z] = top
        info[z, 0] = d.sum()
        info[z, 1] = S
        info[z, 2] = maxL
        info[z, 3] = minU
        info[z, 4] = J[-1]
    return hit, peaks, info


def integer_crossing(n):
    fractions = [Fraction(j, 100) for j in [3, 6, 12, 25, 50]]
    components = [Fraction(1) for _ in fractions]
    out = []
    for t in range(1, n // 2 + 1):
        b = -Fraction(t - 1, n - t + 1)
        components = [
            q * (1 + f * (1 - b) / (1 + b)) for q, f in zip(components, fractions)
        ]
        v = sum(components) / 5
        out.append([v.numerator, v.denominator])
        if v >= 40:
            return out
