"""Graph reductions for simultaneous directional decisions."""

from __future__ import annotations
import math
import numpy as np
from ._stakes import njit


@njit(cache=True, inline="always")
def path_value(a: float, p: float, b: float, q: float) -> float:
    """Two-edge lower bound. Inputs are log capital at zero and nonnegative slopes."""
    if p <= 0 and q <= 0:
        return math.exp(min(a, 50.0)) + math.exp(min(b, 50.0))
    if p <= 0:
        return math.exp(min(a, 50.0))
    if q <= 0:
        return math.exp(min(b, 50.0))
    w = q / (p + q)
    v = p / (p + q)
    if w <= 0.0 or v <= 0.0:
        return math.exp(min(50.0, min(a, b)))
    z = w * (a - math.log(w)) + v * (b - math.log(v))
    return math.exp(min(50.0, z))


@njit(cache=True)
def close(edges: np.ndarray) -> None:
    """In-place transitive closure."""
    n = len(edges)
    for k in range(n):
        for i in range(n):
            if edges[i, k]:
                for j in range(n):
                    if edges[k, j]:
                        edges[i, j] = True


@njit(cache=True)
def bh_update(e: np.ndarray, accepted: np.ndarray, level: float) -> int:
    """Accumulate self-consistent discoveries, freezing their old values implicitly."""
    h = len(e)
    prev = 0
    candidates = 0
    for k in range(h):
        if accepted[k]:
            prev += 1
        elif e[k] >= 1 / level:
            candidates += 1
    if candidates == 0:
        return prev
    n = prev + candidates
    while n > prev:
        cut = h / (n * level)
        hits = prev
        for k in range(h):
            if not accepted[k] and e[k] >= cut:
                hits += 1
        if hits == n:
            for k in range(h):
                if e[k] >= cut:
                    accepted[k] = True
            return n
        n = hits
    return prev
