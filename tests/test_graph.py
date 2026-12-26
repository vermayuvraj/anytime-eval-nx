import itertools
import numpy as np
from experiments.subsets import independent_polynomial
from scripts.check_census import count_avoiding


def test_exact_subset_count_against_enumeration():
    rng = np.random.default_rng(3784)
    for n in range(2, 12):
        for p in [0, 0.05, 0.2, 0.55, 1]:
            edges = [
                k for k in itertools.combinations(range(n), 2) if rng.random() <= p
            ]
            a = independent_polynomial(n, edges, n)
            b = count_avoiding(n, edges)
            for m in range(n + 1):
                c = sum(
                    not any(i in s and j in s for i, j in edges)
                    for s in itertools.combinations(range(n), m)
                )
                assert a[m] == b[m] == c
