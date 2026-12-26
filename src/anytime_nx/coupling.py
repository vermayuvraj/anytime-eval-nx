"""A private coupling of a uniform shuffle and a first-B queue.

This module deals with payment times only. Reordering stored scores for inference
requires a fixed table whose scores do not depend on the order of exposure.
"""

from __future__ import annotations

from numbers import Integral
import numpy as np

from ._stakes import njit


@njit(cache=True)
def _global_order(local: np.ndarray, width: int, coins: np.ndarray) -> np.ndarray:
    """Positions in Fenwick trees are one-based. Label numbers start at zero."""
    n = len(local)
    where = np.empty(n, np.int64)
    for position in range(n):
        where[local[position]] = position + 1
    counts = np.zeros(n + 1, np.int64)
    target = np.empty(n, np.int64)
    for i in range(1, n + 1):
        pos = where[i - 1]
        prefix = 0
        j = pos
        while j > 0:
            prefix += counts[j]
            j -= j & -j
        if i <= width:
            target[i - 1] = prefix
        else:
            digit = prefix - (i - width)
            if digit < 0 or digit >= width:
                raise ValueError("Infeasible queue permutation")
            target[i - 1] = (digit * i + coins[i - 1]) // width
        j = pos
        while j <= n:
            counts[j] += 1
            j += j & -j
    # Now counts represents a list of n open positions. Choose the target
    # open position, counting from zero, then remove that position.
    out = np.empty(n, np.int64)
    step = 1
    while step * 2 <= n:
        step *= 2
    for i in range(n - 1, -1, -1):
        bit = step
        pos = 0
        left = target[i]
        while bit > 0:
            j = pos + bit
            if j <= n and counts[j] <= left:
                left -= counts[j]
                pos = j
            bit //= 2
        out[pos] = i
        j = pos + 1
        while j <= n:
            counts[j] -= 1
            j += j & -j
    return out


@njit(cache=True)
def _release(local: np.ndarray, perm: np.ndarray) -> np.ndarray:
    n = len(local)
    at = np.empty(n, np.int64)
    for i in range(n):
        at[local[i]] = i + 1
    clock = np.empty(n, np.int64)
    spent = 0
    for j in range(n):
        spent = max(spent, at[perm[j]])
        clock[j] = spent
    return clock


def couple_fifo(
    order: np.ndarray, width: int, *, seed: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return a jointly sampled uniform order and its one-based release times.

    The input must itself be a *random* first-B order of the zero-based queue
    labels, independent of the scores, with fresh uniform draws at each step.
    Feasibility of an input does not establish this distribution. The seed selects
    independent auxiliary coins. Draw a fresh seed or omit it for actual inference.
    No score is used. If costs have already been incurred, inference can be
    replayed in the returned order only on an order-invariant score table.
    """
    raw = np.asarray(order)
    if raw.ndim != 1 or raw.dtype.kind not in "iu" or len(raw) == 0:
        raise ValueError("Expected a nonempty integer permutation")
    n = len(raw)
    if (
        n > 2**31 - 1
        or isinstance(width, bool)
        or not isinstance(width, Integral)
        or not 1 <= width <= n
    ):
        raise ValueError("Need 1 <= width <= length <= 2**31-1")
    local = np.ascontiguousarray(raw, dtype=np.int64)
    if not np.array_equal(np.sort(local), np.arange(n)):
        raise ValueError("Queue labels must permute range(length)")
    if np.any(local >= np.arange(n) + int(width)):
        raise ValueError("Infeasible queue permutation")
    rng = np.random.default_rng(seed)
    u = rng.integers(0, np.arange(1, n + 1, dtype=np.int64), dtype=np.int64)
    global_order = _global_order(local, int(width), u)
    return global_order, _release(local, global_order)
