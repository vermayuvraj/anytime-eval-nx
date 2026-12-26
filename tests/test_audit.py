"""Payment order, predictable stakes, receipts and batch agreement."""

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from src.anytime_nx import Audit, replay
from experiments.probes import path


@settings(max_examples=48, deadline=None)
@given(st.integers(1, 180), st.integers(1, 180), st.integers(0, 2**32 - 1))
def test_orders(n, b, seed):
    for options in [{"width": min(b, n)}, {"probe_every": b}, {}]:
        audit = Audit(n, 2, seed=seed, **options)
        pending = set(range(n))
        for t in range(n):
            item = audit.ask()
            assert item in pending
            if "width" in options:
                assert item in sorted(pending)[:b]
            if "probe_every" in options and t % b:
                assert item == min(pending)
            pending.remove(item)
            audit.observe([0, 0])
        assert not pending
        assert not audit.snapshot().edges.any()


@pytest.mark.parametrize(
    "options", [{}, {"width": 72}, {"width": 1}, {"probe_every": 7}]
)
def test_batch_and_direct_scalar(options):
    rng = np.random.default_rng(921)
    x = rng.integers(2, size=(160, 2), dtype=np.int8)
    x[:110, 0] = 1
    a = Audit(*x.shape, seed=123, **options)
    ids = []
    access = []
    for t in range(len(x)):
        ids.append(a.ask())
        access.append(a._pending[1])
        a.observe(x[ids[-1]])
    result = a.snapshot()
    other = replay(x, seed=123, **options)
    assert np.array_equal(other.edges, result.edges)
    assert np.array_equal(other.direct_time, result.direct_time)
    assert np.allclose(other.gap_low, result.gap_low)
    hit = path(x[:, 0] - x[:, 1], np.array(ids), np.array(access), np.array(ids))[
        3, :, 1
    ]
    assert np.array_equal(
        np.where(hit > len(x), 0, hit),
        [result.direct_time[0, 1], result.direct_time[1, 0]],
    )
    assert result.top_k(1)[0].tolist() == [True, False]


def test_bad_receipts_and_retry():
    a = Audit(4, 2, seed=35, movement=2, judge=0.25)
    with pytest.raises(RuntimeError):
        a.observe([0, 1])
    a.ask()
    for value in [[1, 2], [0, np.nan], [0], [-0.1, 1]]:
        with pytest.raises(ValueError):
            a.observe(value)
    with pytest.raises(ValueError):
        a.observe([0, 1], spent=1, remaining=2)
    with pytest.raises(RuntimeError):
        a.ask()
    with pytest.raises(RuntimeError):
        a.snapshot()
    a.observe([1, 0], spent=1, remaining=0.5)
    assert a.paid == 1
    assert a.snapshot().gap_low[0, 1] == pytest.approx(-0.5625)
    for _ in range(3):
        a.ask()
        a.observe([1, 0])
    assert a.snapshot().gap_low[0, 1] == pytest.approx(0.9375)
    with pytest.raises(RuntimeError):
        a.ask()


def test_future_mutations_and_budget_refunds():
    a = Audit(100, 2, seed=1, movement=4)
    b = Audit(100, 2, seed=1, movement=4)
    for _ in range(20):
        assert a.ask() == b.ask()
        a.observe([1, 0])
        b.observe([1, 0])
    assert np.array_equal(a._logs, b._logs)
    a.ask()
    b.ask()
    a.observe([1, 0], remaining=0)
    b.observe([1, 0])
    assert a._logs[0, 1] - b._logs[0, 1] == pytest.approx(4 * a._slopes[0, 1])
    assert np.array_equal(a._slopes, b._slopes)
