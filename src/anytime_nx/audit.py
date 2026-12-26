"""Sequential audits on a shared finite panel with a private draw at each look."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np

from ._graph import close
from ._stakes import choose, njit
from .certificates import certify


@dataclass(frozen=True)
class Snapshot:
    """Copies of the leaderboard at a single look. Rank endpoints are one-based."""

    paid: int
    edges: np.ndarray
    rank_low: np.ndarray
    rank_high: np.ndarray
    gap_low: np.ndarray
    gap_high: np.ndarray
    direct_time: np.ndarray

    def top_k(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return masks for guaranteed membership and guaranteed exclusion."""
        if (
            isinstance(k, bool)
            or not isinstance(k, Integral)
            or not 1 <= k <= len(self.edges)
        ):
            raise ValueError("k must be between one and the number of systems")
        return self.rank_high <= k, self.rank_low > k


@njit(cache=True)
def _update(
    t,
    n,
    size,
    scores,
    remaining,
    refund,
    judge,
    cutoff,
    sums,
    mass,
    logs,
    slopes,
    loss,
    first,
):
    """t counts previous payments. Only previous observations enter the stake."""
    m = len(scores)
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            gap = scores[i] - scores[j]
            s = sums[i, j]
            raw = (n - t - size - s + remaining) / size
            anchor, bet = choose(3, raw, s, 0.0, mass[i, j], t, 0.0, 0.0, 0)
            if size == 1:
                bet = 0.0
            slopes[i, j] += bet / size
            p = slopes[i, j]
            logs[i, j] += (
                math.log1p(bet * (gap - anchor)) + bet * (anchor - raw) + p * refund
            )
            if judge > 0:
                h = bet / (1.0 - bet * (1.0 + anchor))
                chord = math.log1p(h * (1.0 + gap)) / (1.0 + gap) if gap > -1.0 else 0.0
                loss[i, j] = max(loss[i, j], chord - p)
            mass[i, j] += abs(gap)
            sums[i, j] += gap
            if first[i, j] == 0:
                adjusted = logs[i, j] - judge * (p + loss[i, j])
                deterministic = sums[i, j] - judge - (n - t - 1)
                if adjusted > cutoff or deterministic > 1.0e-12 * n:
                    first[i, j] = t + 1


@njit(cache=True)
def _batch(table, order, access, cutoff, sums, mass, logs, slopes, loss, first):
    n = len(order)
    for t in range(n):
        _update(
            t,
            n,
            access[t],
            table[order[t]],
            0.0,
            0.0,
            0.0,
            cutoff,
            sums,
            mass,
            logs,
            slopes,
            loss,
            first,
        )


def _count(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _budget(value: float) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("Expected a finite nonnegative allowance")
    return result


class Audit:
    """Monitor m systems on n shared items in a predeclared continuation.

    The default draws uniformly among all unpaid labels. Set width for a FIFO
    buffer, or probe_every for a global draw every k payments starting at one
    with forced queue payments in between. Use an independent private seed.
    The queue starts at label zero. Each score must lie between zero and one.

    movement is a bound in sum units for every directed pair on cumulative
    adverse movement of unpaid potentials. The remaining allowance is debited
    by observe(). judge is a bound on cumulative positive error for every
    directed pair, including errors following the current draw.
    """

    def __init__(
        self,
        n: int,
        m: int,
        *,
        alpha: float = 0.05,
        width: int | None = None,
        probe_every: int | None = None,
        seed: int | None = None,
        movement: float = 0.0,
        judge: float = 0.0,
    ):
        self.n = _count(n, "n")
        self.m = _count(m, "m")
        if self.m < 2 or self.n > 2**31 - 1:
            raise ValueError("Need at least two systems and at most 2**31-1 labels")
        self.alpha = float(alpha)
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must lie in (0,1)")
        if probe_every is not None and width is not None:
            raise ValueError("Choose either a FIFO buffer or a probe schedule")
        self._width = self.n if width is None else _count(width, "width")
        if self._width > self.n:
            raise ValueError("width cannot exceed n")
        self._stride = (
            None if probe_every is None else _count(probe_every, "probe_every")
        )
        self._rng = np.random.default_rng(seed)
        self._remaining = _budget(movement)
        self._judge = _budget(judge)
        self._cut = math.log(self.m * (self.m - 1)) - math.log(self.alpha) + 1.0e-11
        self._paid = 0
        self._pending = None
        self._queue = np.arange(self._width, dtype=np.int64)
        self._index = np.arange(self._width, dtype=np.int64)
        self._next = 0
        shape = (self.m, self.m)
        self._sums = np.zeros(shape)
        self._mass = np.zeros(shape)
        self._logs = np.zeros(shape)
        self._slopes = np.zeros(shape)
        self._loss = np.zeros(shape)
        self._first = np.zeros(shape, dtype=np.int64)
        self._edges = np.zeros(shape, dtype=bool)

    @property
    def paid(self) -> int:
        """Number of fully observed labels."""
        return self._paid

    def ask(self) -> int:
        """Draw the next item. Pay it before asking again."""
        if self._pending is not None or self._paid == self.n:
            raise RuntimeError("A payment is outstanding or the panel is exhausted")
        t = self._paid
        size = min(self._width, self.n - t)
        if self._stride is not None and t % self._stride:
            while self._index[self._next] < 0:
                self._next += 1
            slot = self._index[self._next]
            accessible = 1
        else:
            slot = int(self._rng.integers(size))
            accessible = size
        item = int(self._queue[slot])
        if self._stride is not None:
            self._index[item] = -1
        if t + self._width < self.n:
            self._queue[slot] = t + self._width
        else:
            self._queue[slot] = self._queue[size - 1]
            if self._stride is not None and slot != size - 1:
                self._index[self._queue[slot]] = slot
        self._pending = (item, accessible)
        return item

    def observe(
        self,
        scores: np.ndarray,
        *,
        spent: float = 0.0,
        remaining: float | None = None,
        judge: float | None = None,
    ) -> None:
        """Pay the outstanding item and update all comparisons.

        spent bounds adverse movement caused by this payment. A tighter
        remaining bound can release unused reserve. judge replaces the total
        error allowance through this payment. Receipts must hold pathwise.
        """
        if self._pending is None:
            raise RuntimeError("Call ask() before observe()")
        y = np.asarray(scores, dtype=float)
        if (
            y.shape != (self.m,)
            or not np.isfinite(y).all()
            or np.any((y < 0) | (y > 1))
        ):
            raise ValueError("Expected one finite score in [0,1] per system")
        debit = _budget(spent)
        left = self._remaining - debit
        reserve = left if remaining is None else _budget(remaining)
        if left < 0 or reserve > left:
            raise ValueError(
                "Movement charge and reserve exceed the previous allowance"
            )
        if self._paid + 1 == self.n:
            reserve = 0.0
        error = self._judge if judge is None else _budget(judge)
        _update(
            self._paid,
            self.n,
            self._pending[1],
            y,
            self._remaining,
            left - reserve,
            error,
            self._cut,
            self._sums,
            self._mass,
            self._logs,
            self._slopes,
            self._loss,
            self._first,
        )
        self._remaining = reserve
        self._judge = error
        self._paid += 1
        self._pending = None

    def snapshot(self, method: str = "path") -> Snapshot:
        """Combine previous claims with current direct, path, shortcut or cut evidence."""
        if self._pending is not None:
            raise RuntimeError("Finish the outstanding payment first")
        log = self._logs - self._judge * (self._slopes + self._loss)
        slope = self.n * self._slopes
        edges = (
            self._edges | (self._first > 0) | certify(log, slope, self.alpha, method)
        )
        close(edges)
        if np.any(edges.diagonal()):
            raise RuntimeError(
                "Contradictory comparisons. Withhold ranks and inspect the audit"
            )
        self._edges = edges
        lower = (self._sums - self._judge - (self.n - self._paid)) / self.n
        with np.errstate(divide="ignore", invalid="ignore"):
            limit = np.divide(
                log - self._cut, slope, out=np.full_like(log, -np.inf), where=slope > 0
            )
        lower = np.maximum(-1.0, np.maximum(lower, limit))
        np.fill_diagonal(lower, 0.0)
        return Snapshot(
            self._paid,
            edges.copy(),
            1 + edges.sum(axis=0),
            self.m - edges.sum(axis=1),
            lower,
            -lower.T.copy(),
            self._first.copy(),
        )


def replay(
    scores: np.ndarray,
    *,
    alpha: float = 0.05,
    width: int | None = None,
    probe_every: int | None = None,
    seed: int | None = None,
    method: str = "path",
) -> Snapshot:
    """Replay a fixed item-by-system table. Only direct crossings run at every look.

    The graph method is evaluated at the final look. For intermediate graph
    claims use Audit.snapshot() after the desired payments.
    """
    table = np.asarray(scores, dtype=float, order="C")
    if (
        table.ndim != 2
        or not np.isfinite(table).all()
        or np.any((table < 0) | (table > 1))
    ):
        raise ValueError("Expected a finite item-by-system matrix in [0,1]")
    audit = Audit(
        *table.shape, alpha=alpha, width=width, probe_every=probe_every, seed=seed
    )
    order = np.empty(audit.n, np.int64)
    sizes = np.empty(audit.n, np.int64)
    for i in range(audit.n):
        order[i] = audit.ask()
        sizes[i] = audit._pending[1]
        audit._pending = None
        audit._paid += 1
    _batch(
        table,
        order,
        sizes,
        audit._cut,
        audit._sums,
        audit._mass,
        audit._logs,
        audit._slopes,
        audit._loss,
        audit._first,
    )
    return audit.snapshot(method)
