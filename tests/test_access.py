"""Enumerate every underlying binary matching set and FIFO draw history for small N."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations
import numpy as np, pytest
from src.anytime_nx.access import RunBoundary
from experiments.sharp import gated, Q


def subsets(n, b):
    # Weighted enumeration of the actual paid sets, independent of any state formula.
    data = {0: 1}
    yield data
    for _ in range(n):
        next_d = defaultdict(int)
        for paid, v in data.items():
            for i in [i for i in range(n) if not paid >> i & 1][:b]:
                next_d[paid | (1 << i)] += v
        data = next_d
        yield data


def test_full_enumeration():
    for n in range(1, 9):
        for b in range(1, n + 1):
            paths = list(subsets(n, b))
            for delta in (Fraction(1), Fraction(1, 2), Fraction(1, 4)):
                for movement in [0, 1, 3]:
                    bound = RunBoundary(n, b, delta, movement)
                    m, big = bound.caps
                    for t, d in enumerate(paths):
                        for k in [0, 1, min(n, 2)]:
                            top = 0
                            for loc in combinations(range(n), big):
                                good = sum(1 << j for j in loc)
                                top = max(
                                    top,
                                    sum(
                                        count
                                        for paid, count in d.items()
                                        if min(m, (paid & good).bit_count()) >= t - k
                                    ),
                                )
                            rule = RunBoundary(n, b, delta, movement, k)
                            assert rule.risk(t) == Fraction(top, sum(d.values()))


def test_limits():
    assert RunBoundary(5000, 512, 0.25, 250, 0).first_look() == 3743
    assert RunBoundary(5000, 512, 0.25, 250, 4).first_look() == 3785
    assert RunBoundary(5000, 5000, 0.25, 250, 0).first_look() == 18
    assert RunBoundary(5000, 5000, 0.25, 250, 1000).first_look() is None
    assert RunBoundary(100, 30, 1, 100, 3).first_look() == 54
    assert RunBoundary(5, 1, 1).first_look() == 3
    assert RunBoundary(1, 1, 1).first_look() == 1
    with pytest.raises(ValueError):
        RunBoundary(5, 6, 0.2)
    with pytest.raises(ValueError):
        RunBoundary(5, 2, 0)
    with pytest.raises(ValueError):
        RunBoundary(5, 2, 1, -1)
    with pytest.raises(ValueError):
        RunBoundary(5, 2, 1).first_look(1)


def test_gated_rate_and_deterministic_endpoint():
    n = 5000
    for z in [Q // 8, Q // 4, Q // 2, Q]:
        delta = z / Q
        x = np.full(n, z, np.int64)
        for B in [32, 512, 1600, 2400]:
            for D in [0, 100, 575]:
                for K in [0, 2, 10, 70]:
                    m, big = RunBoundary(n, B, delta, D, K).caps
                    t0 = big - B + 1
                    stop, _, _ = gated(x, B, D, K, z * n)
                    for j, a in enumerate([0.01, 0.05, 0.1]):
                        k = int(
                            np.ceil(1 + np.sqrt(8 * B * (np.log(2 / a) + 11 * K / 6)))
                        )
                        assert stop[0, j] <= min(n, m + K) + 1
                        if B <= big and big < n and k <= min(B / 2, n - big):
                            assert stop[0, j] <= t0 + k
