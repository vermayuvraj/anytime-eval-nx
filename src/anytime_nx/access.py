"""An exact calibration for certifying a lead along an uninterrupted run.

This module is pure Python. Conditional on the observed labels, each new item must
be uniform among the first B remaining items. All gaps are in [-1, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from collections.abc import Iterator, Iterable
from numbers import Integral

Number = int | float | str | Fraction


def _int(name: str, value: int, lo: int, hi: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not lo <= value <= hi
    ):
        raise ValueError(f"{name} must be an integer between {lo} and {hi}")
    return int(value)


@dataclass(frozen=True)
class RunBoundary:
    """Earliest level crossing for runs with every observation at least delta.

    Parameters
    ----------
    n, width
        Number of items and number of first remaining items eligible for a draw.
    delta
        Positive predeclared minimum observed gap for a run. A decimal float
        is interpreted by its shortest round-trippable decimal string.
    movement
        Upper bound on the difference of paid plus current potential total
        and terminal clean total, in *sum* units, at every step.
    replacements
        Maximum number of reported gaps changed by a judge on the entire path.

    Use a fixed, externally specified threshold. Inspecting multiple thresholds
    at the same level invalidates the guarantee. A successful test certifies a
    positive mean on the full clean continuation. Failure to certify is inconclusive.
    """

    n: int
    width: int
    delta: Number
    movement: Number = 0
    replacements: int = 0

    def __post_init__(self) -> None:
        n = _int("n", self.n, 1, 2**63 - 1)
        b = _int("width", self.width, 1, n)
        k = _int("replacements", self.replacements, 0, n)
        d = Fraction(str(self.delta))
        move = Fraction(str(self.movement))
        if d <= 0 or d > 1 or move < 0:
            raise ValueError("Need 0 < delta <= 1 and movement >= 0")
        for a, v in (
            ("n", n),
            ("width", b),
            ("replacements", k),
            ("movement", move),
            ("delta", d),
        ):
            object.__setattr__(self, a, v)

    @property
    def caps(self) -> tuple[int, int]:
        """Maximum terminal and pre-draw counts of clean gaps at least delta."""
        d = Fraction(str(self.delta))
        return self.n // (1 + d), min(
            self.n, (self.n + Fraction(str(self.movement))) // (1 + d)
        )

    def _ratios(self) -> Iterator[tuple[int, int]]:
        # Count paths by the number of nonmatches, using common denominators.
        m, big = self.caps
        k = self.replacements
        if k >= self.n - m:
            for _ in range(self.n):
                yield 1, 1
            return
        h = min(m, max(0, big - self.width + 1))
        for _ in range(h):
            yield 1, 1
        denom = 1
        counts = [1]
        for t in range(h, self.n):
            if t >= m + k:
                yield 0, 1
                continue
            width = min(self.width, self.n - t)
            new = [0] * min(len(counts) + 1, k + 1)
            for j, v in enumerate(counts):
                hits = t - j
                good = min(width, big - hits) if hits < m else 0
                new[j] += v * good
                if j + 1 < len(new):
                    new[j + 1] += v * (width - good)
            counts = new
            denom *= width
            yield sum(counts), denom

    def risk(self, t: int) -> Fraction:
        """Exact worst-case false-claim probability of a run through t observations."""
        t = _int("t", t, 0, self.n)
        if t == 0:
            return Fraction(1)
        for idx, (a, b) in enumerate(self._ratios(), 1):
            if idx == t:
                return Fraction(a, b)
        raise RuntimeError("unreachable")

    def thresholds(self, levels: Iterable[Number]) -> list[int | None]:
        """Calibrate several levels exactly in a single pass. None means impossible."""
        ps = [Fraction(str(z)) for z in levels]
        if not all(0 < z < 1 for z in ps):
            raise ValueError("Each level must lie in (0,1)")
        out: list[int | None] = [None] * len(ps)
        waiting = set(range(len(ps)))
        for t, (a, b) in enumerate(self._ratios(), 1):
            for j in tuple(waiting):
                if a * ps[j].denominator <= b * ps[j].numerator:
                    out[j] = t
                    waiting.remove(j)
            if not waiting:
                break
        return out

    def first_look(self, alpha: Number = 0.05) -> int | None:
        """Earliest possible look for certain power against a constant delta."""
        return self.thresholds([alpha])[0]
