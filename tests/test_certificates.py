"""Independent small-graph enumerations, primal/dual checks and frozen step-up."""

import itertools
import math
import numpy as np
import pytest
from src.anytime_nx._graph import path_value, close, bh_update
from src.anytime_nx.certificates import (
    certify,
    dual_bound,
    tangent_bound,
    _flow_at_least,
)


def test_strict_path_improvement():
    w = np.ones((3, 3))
    w[0, 1] = 5.0
    w[0, 2] = w[2, 1] = 60.0
    logs = np.log(w)
    p = np.ones_like(w)
    assert not certify(logs, p, method="shortcut")[0, 1]
    assert certify(logs, p, method="path")[0, 1]
    assert path_value(0.0, 0.0, 0.0, 0.0) == 2.0
    assert path_value(0.0, 0.0, 0.0, 1.0) == 1.0
    assert path_value(0.0, 1.0, 0.0, 0.0) == 1.0


def test_strict_cut_improvement():
    w = np.full((6, 6), 0.001)
    for u, v in [(0, 1), (1, 2), (2, 5), (0, 3), (3, 4), (4, 5)]:
        w[u, v] = 360.0
    logs = np.log(w)
    p = np.ones_like(w)
    assert not certify(logs, p, method="shortcut").any()
    assert certify(logs, p, method="cut")[0, 5]


def brute(c, i, j):
    sets = (
        set(s) | {i}
        for r in range(len(c) - 1)
        for s in itertools.combinations(set(range(len(c))) - {i, j}, r)
    )
    return min(sum(c[u, v] for u in s for v in set(range(len(c))) - s) for s in sets)


@pytest.mark.parametrize("n", range(2, 7))
def test_flow_and_total_order(n):
    rng = np.random.default_rng(2026 + n)
    for acyclic in [False, True]:
        w = rng.integers(1, 100, size=(n, n)).astype(float)
        if acyclic:
            w = np.triu(w) + np.tril(np.ones_like(w), -1)
        np.fill_diagonal(w, 0.0)
        base = np.minimum(w, w.T)
        c = w - base
        perms = np.array(list(itertools.permutations(range(n))))
        nulls = perms[:, :, None] <= perms[:, None, :]
        cost = (w * nulls).sum(axis=(1, 2))
        logs = np.log(np.where(w == 0, 1, w))
        p = rng.uniform(0.01, 1.0, size=w.shape)
        direct, short, cut, path = (
            certify(logs, p, 0.15, m) for m in ("direct", "shortcut", "cut", "path")
        )
        assert (
            (direct <= short).all() and (short <= cut).all() and (short <= path).all()
        )
        assert not cut.diagonal().any()
        for i, j in itertools.permutations(range(n), 2):
            z = brute(c, i, j)
            assert _flow_at_least(c, i, j, z)
            assert not _flow_at_least(c, i, j, z + 0.5)
            bound = base.sum() / 2 + z
            attainable = cost[nulls[:, i, j]].min()
            assert bound <= attainable
            if acyclic:
                assert bound == attainable
            assert cut[i, j] == (bound >= (n * (n - 1) / 0.15) * (1 + 1.0e-11))


def test_price_inequality():
    rng = np.random.default_rng(101)
    for n in (2, 4, 6):
        for _ in range(100):
            log = rng.normal(size=(n, n))
            p = rng.uniform(0, 4, size=(n, n))
            x = rng.random(n)
            x[:2].sort()
            e = np.exp(log - p * (x[:, None] - x[None, :]))
            np.fill_diagonal(e, 0)
            assert dual_bound(log, p, 0, 1, rng.exponential(size=p.shape)) <= e.sum()
            assert tangent_bound(log, p, 0, 1, rng.normal(size=n)) <= e.sum()
            assert tangent_bound(log, p, 0, 1, x) <= e.sum()
    # Equal scores optimize this constrained two-point case.
    log = np.array([[0.0, math.log(5.0)], [math.log(2.0), 0.0]])
    assert tangent_bound(log, np.ones_like(log), 0, 1, np.zeros(2)) == pytest.approx(
        7.0, abs=1.0e-9
    )


@pytest.mark.parametrize("n", [2, 6, 10, 30])
def test_frozen_step_up(n):
    rng = np.random.default_rng(30 + n)
    h = n * (n - 1)
    q = 0.05
    frozen = np.zeros(h)
    seen = np.zeros(h, dtype=bool)
    for _ in range(80):
        e = np.exp(rng.normal(-1.0, 3.0, size=h))
        query = np.where(frozen > 0, frozen, e)
        ranks = np.arange(1, h + 1)
        k = max(ranks[np.sort(query)[::-1] >= h / (q * ranks)], default=0)
        accepted = query >= h / (k * q) if k else np.zeros(h, bool)
        frozen = np.where(accepted, query, 0.0)
        assert bh_update(e, seen, q) == k
        assert np.array_equal(accepted, seen)


def test_closure_and_malformed():
    edges = np.eye(4, k=1, dtype=bool)
    close(edges)
    assert np.array_equal(edges, np.triu(np.ones_like(edges), 1))
    a = np.ones((2, 2))
    for x, y in [
        (a, a[:1]),
        (a, -a),
        (np.full_like(a, np.inf), a),
        (a.ravel(), a.ravel()),
    ]:
        with pytest.raises(ValueError):
            certify(x, y)
    with pytest.raises(ValueError):
        certify(a, a, method="ambiguous")
    with pytest.raises(ValueError):
        dual_bound(a, a, 1, 1, a)
    with pytest.raises(ValueError):
        dual_bound(a, a, 0, 1, -a)
