"""The fast joint sweep and the standalone scalar implementations must agree."""

import numpy as np
import pytest

from experiments.probes import path
from experiments.family import WHERE
from experiments.retirement import many, withdrawal, actual, prefix, CUTS


def test_three_way_simultaneous_loss_and_tied_best():
    t = 11
    h = np.full((4, 4), t + 1, np.int32)
    h[0, 2] = h[1, 3] = h[2, 3] = 4
    stop, win = withdrawal(h, np.array([7, 7, 4, 2]), t)
    assert stop.tolist() == [11, 11, 4, 4] and win == 0
    h[0, 1] = h[1, 0] = 5
    stop, win = withdrawal(h, np.array([7, 7, 4, 2]), t)
    assert stop.tolist() == [5, 5, 4, 4] and win == 0


@pytest.mark.parametrize("n", [1, 2, 15, 127])
def test_many_on_all_clocks(n):
    x = np.random.default_rng(700 + n).integers(2, size=(24, n), dtype=np.int8)
    records, labels, bills, ids, raw = many(x, np.ones((1, *x.shape)), 12, 2, 2)
    for r in range(len(labels)):
        i, j = labels[r, :2]
        for l, arr in enumerate(ids[r]):
            a = np.ones(n, np.int64)
            if l <= 2:
                stride = (1, 5, 20)[l]
                a[::stride] = np.arange(n, 0, -1)[::stride]
            if l in (3, 4):
                a = np.minimum(
                    max(1, n // 4 if l == 3 else 4 * n // 5), np.arange(n, 0, -1)
                )
            hits = path(x[i] - x[j], arr, a, ids[r, 0])
            for u, v in enumerate([3, 8, 9, 10, None, 11, 6]):
                if v is not None:
                    assert np.array_equal(hits[v, 0], raw[r, l, u, 0, 1, WHERE[0]])
                    assert np.array_equal(hits[v, 1], raw[r, l, u, 1, 0, WHERE[0]])
    assert np.allclose(
        records[..., 9] / (n * np.array([2, 5, 10, 20])[:, None]), bills[..., 0]
    )


def test_future_score_changes_cannot_advance_an_earlier_decision():
    n = 1000
    rng = np.random.default_rng(123)
    x = rng.integers(0, 2, n, dtype=np.int8)
    y = rng.binomial(1, 0.20, n).astype(np.int8)
    a = np.arange(n, 0, -1)
    pay = np.arange(n + 2, dtype=np.int32)
    full = actual(x, y, a, prefix(x, y, 1), pay, False)
    assert (full[:, :, 0] < 500).any()
    assert len(CUTS) == full.shape[2]
    for s in [1, 15, 64, 127, 250, 501, 900]:
        z = x.copy()
        z[s:] = 1 - z[s:]
        w = y.copy()
        w[s:] = 1 - w[s:]
        changed = actual(z, w, a, prefix(z, w, 1), pay, False)
        assert np.array_equal(np.minimum(changed, s + 1), np.minimum(full, s + 1))
