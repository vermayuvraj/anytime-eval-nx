"""Scalar predictable stake rules shared by the statistical loop and experiments."""

from __future__ import annotations

import math

try:
    from numba import njit
except ImportError:  # Optional acceleration for large panels.

    def njit(**kwargs):
        return lambda f: f


RULES = ("quarter", "gated", "adaptive", "kelly", "probe-kelly", "mixture")


@njit(cache=True, inline="always")
def choose(
    rule: int,
    r: float,
    total: float,
    sq: float,
    abs_sum: float,
    t: int,
    probe_sum: float,
    probe_abs: float,
    n_probe: int,
) -> tuple[float, float]:
    """Return anchor and nonnegative slope before the draw. Sums are directed."""
    if r >= 1.0:
        return 0.0, 0.0
    b = max(-0.99, r)
    if rule == 0:
        return b, 0.25 / (1 + b)
    if rule == 1:
        return b, 0.25 / (1 + b) if t > 0 and total > t * r else 0.0
    if rule == 2:
        u = total / (t + 4)
        v = (sq + 1) / (t + 4)
        gap = u - r
        if gap <= 0.0:
            return 0.0, 0.0
        b = max(-0.95, min(0.95, (r + u) * 0.5))
        lam = gap / (max(0.0, v - 2 * b * u + b * b) + 1.0 / math.sqrt(t + 1.0))
        return b, min(0.85 / (1 + b), lam)
    if rule == 4:
        total = probe_sum
        abs_sum = probe_abs
        t = n_probe
    # Predict frequencies of a bounded ternary contrast with symmetric pseudocounts.
    # The mass at +/-1 is (abs_sum +/- total + 1)/2. The neutral mass is t-abs_sum+1.
    u = total / (t + 2.0)
    q = (abs_sum + 1.0) / (t + 2.0)
    if u <= b:
        return b, 0.0
    v = q - u * b
    disc = v * v - 4 * b * (1 - q) * (u - b)
    k = min(0.94, 2 * (u - b) / max(1.0e-15, v + math.sqrt(max(0.0, disc))))
    return b, k / (1 + k * b)
