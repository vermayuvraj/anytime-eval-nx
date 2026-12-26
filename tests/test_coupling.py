"""Exact combinatorial check of every coupling outcome through six labels."""

from collections import Counter
import itertools
import math
import numpy as np
import pytest

from src.anytime_nx.coupling import _global_order, _release, couple_fifo


@pytest.mark.parametrize("n", range(1, 7))
def test_every_atom(n):
    for b in range(1, n + 1):
        counts = Counter()
        maximum = 0
        valid = 0
        for local in itertools.permutations(range(n)):
            if any(i >= pos + b for pos, i in enumerate(local)):
                continue
            valid += 1
            x = np.array(local, dtype=np.int64)
            for suffix in itertools.product(*(range(j) for j in range(b + 1, n + 1))):
                coins = np.array((0,) * b + suffix, dtype=np.int64)
                perm = _global_order(x, b, coins)
                counts[tuple(perm)] += 1
                clock = _release(x, perm)
                assert np.array_equal(
                    clock, 1 + np.maximum.accumulate(np.argsort(x)[perm])
                )
                assert np.all(clock <= n - b + np.arange(1, n + 1))
                maximum = max(maximum, np.max(clock - np.arange(1, n + 1)))
        assert valid == math.factorial(b) * b ** (n - b)
        assert len(counts) == math.factorial(n)
        assert set(counts.values()) == {b ** (n - b)}
        assert maximum == n - b


def test_boundary_and_bad_inputs():
    x = np.array([2, 0, 1])
    y, t = couple_fifo(x, 3, seed=47)
    assert np.array_equal(x, y) and t.tolist() == [1, 2, 3]
    for a, b in [
        (x, 0),
        (x, 4),
        (x, 2),
        (x, True),
        ([1.0, 0.0], 1),
        ([1, 1], 2),
        (np.array([[0, 1]]), 1),
        ([0, 1, 3], 3),
    ]:
        with pytest.raises(ValueError):
            couple_fifo(a, b)
