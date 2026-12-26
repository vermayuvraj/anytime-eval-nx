import numpy as np
import pytest
from experiments.adversary import trace, Q, N, CASES, make_order


@pytest.mark.parametrize("w", [1, 6, 75, 0, -5])
def test_accessible_prefix(w):
    n = 75
    for _ in range(10):
        x, a = make_order(n, w)
        live = list(range(n))
        for t, j in enumerate(x):
            assert j in live[: a[t]]
            live.remove(j)


@pytest.mark.parametrize("case", range(len(CASES)))
def test_integer_contract(case):
    for seed in [304, 305]:
        y, d, a, c, b, j = trace(case, N, 92, seed)
        assert np.all(abs(y) <= Q) and np.all(abs(d) <= Q)
        assert np.all(np.cumsum(abs(y - d)) <= j[1:])
        assert np.all((a == np.minimum(np.arange(N, 0, -1), 92)))
        assert b[-1] == 0 and (b >= 0).all() and np.all(np.diff(b + c) <= 0)
        assert all(
            np.array_equal(u, v)
            for u, v in zip((y, d, a, c, b, j), trace(case, N, 92, seed))
        )
        e = trace(case, N, 0, seed)[1]
        if case not in (16, 17, 19, 25):
            assert d.sum() == e.sum()
