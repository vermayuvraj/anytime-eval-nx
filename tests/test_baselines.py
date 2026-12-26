"""Regression checks on raw paths, vectorized references and paper assumptions."""

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from scipy.stats import binomtest
from experiments import baselines as b
from experiments.home import iid_peaks, ranked, ce_peak
from experiments.kernels import bb_pair, agrapa_rate, rank_step


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.10])
def test_home_controls(alpha):
    raw = np.load("results/home.npz")
    j = list(raw["alphas"]).index(alpha)
    rates = (raw["evidence"][:, :, j] >= 1 / alpha).mean(0)
    assert len(raw["evidence"]) >= 20000
    limit = alpha + 3 * np.sqrt(alpha * (1 - alpha) / len(raw["evidence"]))
    assert (rates <= limit).all(), dict(zip(raw["labels"], rates))


def test_fixed():
    x = [1] * 20 + [0] * 15
    assert np.allclose(
        b.proportion(x), binomtest(20, 35).proportion_ci(method="wilson")
    )
    assert b.mcnemar([1, 1, 1, 0]) == 0.25
    assert b.mcnemar([0, 0]) == 1
    assert np.array_equal(b.fixed_adjust([0.01, 0.023, 0.06]), [1, 1, 0])
    assert np.array_equal(
        b.fixed_adjust([0.01, 0.023, 0.06], method="bonferroni"), [1, 0, 0]
    )
    cr, boot = b.cluster_fixed(np.repeat([1, -1, 1, -1], 5), np.repeat(np.arange(4), 5))
    assert cr[0] == -cr[1] and boot[0] == -boot[1]
    assert b.cluster_fixed(np.ones(20), np.repeat(np.arange(4), 5)) == (
        (1.0, 1.0),
        (1.0, 1.0),
    )


@given(st.lists(st.sampled_from([-1.0, 0.0, 1.0]), min_size=2, max_size=100))
@settings(max_examples=30, deadline=None)
def test_optimized_wsr(d):
    d = np.array(d)
    peaks = iid_peaks(d)
    for j, alpha in enumerate([0.01, 0.05, 0.10]):
        r = b.wsr((1 + d) / 2, alpha=alpha)
        assert np.allclose(
            peaks[:, j],
            [max(1.0, np.exp(r[:, :2].max()) / 2), max(1.0, np.exp(r[:, 4].max()))],
        )


def test_celeus_signal_inversion():
    a = np.array([1.0, 0.0, 1.0, 0.0])
    u = np.array([0.2, 0.5, 0.8, 0.7])
    q = b.celeus_q([0.4, 0, 0.3, 0.8])
    assert np.min(q) >= 0.1
    assert np.isclose(q @ ((u.sum() + (a - u) / q) / 4), a.mean())
    qs = 1 / np.arange(4, 0, -1)
    z = b.celeus_signals(a, np.zeros(4), qs)
    assert np.allclose(z, [1, 0.25, 0.75, 0.5])
    for t in range(1, 5):
        assert np.isclose(b.celeus_lure(a, u, qs, t), u.mean() + (a[:t] - u[:t]).mean())
        assert np.isclose(b.celeus_lure(a, np.zeros(4), qs, t), a[:t].mean())
    # Exact expectation over uniform samples of one item.
    assert np.isclose(
        np.mean([b.celeus_lure(np.roll(a, j), np.roll(u, j), qs, 1) for j in range(4)]),
        a.mean(),
    )
    X = np.random.default_rng(713).random(80)
    for j, alpha in enumerate([0.01, 0.05, 0.10]):
        mix = b.celeus(X, 0.5, alpha, -1, 2)[:, 0, 2]
        assert np.allclose(ce_peak(X, 0.5, -1, 2)[j], max(1.0, np.exp(mix).max()))
    Z = b.celeus_signals(X, np.zeros_like(X), 1 / np.arange(80, 0, -1))
    C = b.celeus_ci(Z, points=100, population=False)
    h = (1 - 0.4 / 80) / 0.4
    dense = np.linspace(0, 1, 501)
    lv = b.celeus(Z, dense, a=-h, b=1 + h)[:, :, 2]
    for (lo, hi), ok in zip(C, np.maximum.accumulate(lv, 0) < np.log(20)):
        assert (dense[ok] >= lo - 1e-12).all() and (dense[ok] <= hi + 1e-12).all()


def test_bb_reference_and_direct_eholm():
    rng = np.random.default_rng(33)
    d = rng.uniform(-1, 1, size=(32, 4))
    w = np.array([0.5, 0.25, 0.125, 0.125])
    arr = np.stack([0.5 + 0.5 * d, 0.5 - 0.5 * d], axis=2)
    ref = np.exp(b.bb_edge(arr, w))
    assert np.allclose(ref, bb_pair(d, w), rtol=1e-11)
    assert np.array_equal(
        b.direct_eholm(np.log([[50, 2, 9, 1], [79, 1, 1, 1]])).any(1), [False, True]
    )
    e = np.array([[1.0, 40.0], [20.1, 20.1], [3.0, 22.0], [0.5, 0.4]])
    assert np.array_equal(b.direct_eholm(np.log(e)).any(1), e.mean(1) >= 20)
    assert np.exp(b.bb_edge(np.tile([[[1.0, 0.0]]], (80, 1, 1)), [1]))[-1, 0] > 80


def test_rankcs_exact_and_shortcut():
    for m, count in [(2, 3), (3, 13), (4, 75), (5, 541)]:
        assert len(b.weak_orders(m)[1]) == count
    rng = np.random.default_rng(9)
    x = rng.binomial(1, [0.67, 0.55, 0.46], size=(240, 3)).astype(float)
    for finite in [True, False]:
        loge = b.rank_wealth(x, finite)
        simple = b.rank_shortcut(loge)
        for early, exact in zip(simple, b.rank_exact(loge)):
            if exact is not None:
                assert not (early & ~exact[0]).any()
        paths = np.exp(loge)
        ix, iy = np.where(~np.eye(3, dtype=bool))
        mx = paths[:, ix, iy].mean(1).max()
        p2 = max(
            (
                paths[:, i, j]
                + np.minimum(paths[:, i, 3 - i - j], paths[:, 3 - i - j, j])
            ).max()
            / 6
            for i, j in zip(ix, iy)
        )
        assert np.allclose(ranked(x, finite), [mx, p2])
        r = np.ones(5)
        s = 0.0
        for i, z in enumerate(x[:, 0] - x[:, 1]):
            value = rank_step(r, z, -s / (len(x) - i) if finite else 0.0)
            assert np.isclose(value, paths[i, 0, 1])
            s += z
    loge = b.rank_wealth(np.tile([1.0, 0.0, 0.0], (100, 1)), False)
    edges, sets = list(b.rank_exact(loge))[-1]
    assert edges[0, 1] and not edges[1, 0] and sets[0] == {1}
    assert b.rank_shortcut(loge)[-1, 0, 2]


def test_agrapa_uses_previous_clusters():
    g = [np.array([1.0, -1.0, 1.0]), np.array([1.0, 1.0]), np.array([0.0, -1.0, 0.0])]
    v = b.agrapa(g)
    assert v[0, 1] == v[1, 1] == 0
    assert np.isclose(v[2, 1], agrapa_rate(2, 4 / 3, 10 / 9, 8 / 3, 3, 5 / 6, 3))
    assert b.agrapa(g[:-1] + [-g[-1]])[-1, 1] == v[-1, 1]
    assert b.agrapa([np.ones(4)] * 50)[-1, 0] > np.log(20)


def test_no_future_in_stakes():
    x = np.random.default_rng(72).random(240)
    changed = x.copy()
    changed[93:] = 1.0 - changed[93:]
    assert np.array_equal(b.plug(x, 0.05)[2][:94], b.plug(changed, 0.05)[2][:94])
    assert np.array_equal(b.wsr(x)[:93], b.wsr(changed)[:93])
    assert np.array_equal(b.celeus(x, 0.5)[:93], b.celeus(changed, 0.5)[:93])
    y = np.ones(360)
    assert b.wsr(y)[-1, 0] > np.log(40)
    assert b.celeus(y, 0.5)[-1, 0, 2] > np.log(20)
