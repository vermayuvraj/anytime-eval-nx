"""Test the recursive implementation against direct summation and all-prefix oracles."""

import numpy as np
from hypothesis import given, settings, strategies as st
import pytest
from experiments.terminal import audit_path, stake
from experiments.adversary import Q, N, trace


def direct(y, a, c, b, j, sign, method):
    # Sum all earlier terms against the *present* admissible terminal change.
    n = len(y)
    obs = sign * y / Q
    prefix = np.cumsum(np.r_[0.0, obs])[:-1]
    squares = np.cumsum(np.r_[0.0, obs**2])[:-1]
    times = np.arange(n)
    h = n - times - a
    raw = (h - prefix + b[:-1] / Q) / a
    if method < 3:
        center = np.maximum(-0.99, raw)
        l = np.where(raw < 1, 0.25 / (1 + center), 0.0)
    else:
        mu = prefix / (times + 4)
        v = (squares + 1) / (times + 4)
        center = np.clip((mu + raw) / 2, -0.95, 0.95)
        l = np.where(
            (mu > raw) & (raw < 1),
            np.minimum(
                0.85 / (1 + center),
                (mu - raw)
                / (
                    np.maximum(0, v - 2 * mu * center + center**2)
                    + 1 / np.sqrt(times + 1)
                ),
            ),
            0,
        )
    assert (l * (1 + center) < 1).all() and (l >= 0).all()
    floor = 1 - l * (1 + center)
    log = np.log(1 + l * (obs - center))
    slope = np.cumsum(l / a)
    if method == 0:
        observed = np.cumsum(log + l * (center - raw))
    else:
        current = (b[1:] + c[1:]) / Q
        observed = (
            np.cumsum(log + l * (center + (prefix - h + c[:-1] / Q) / a))
            - slope * current
        )
    weight = (
        (l / floor)
        if method < 2
        else np.divide(log - np.log(floor), obs + 1, out=np.zeros(n), where=obs > -1)
    )
    return observed - (j[1:] / Q) * (
        slope + np.maximum.accumulate(weight - slope)
    ), slope


@pytest.mark.parametrize(
    "case", [0, 2, 3, 5, 10, 15, 16, 17, 18, 19, 20, 22, 23, 25, 26]
)
def test_vectorized_independent_reference(case):
    for w in [0, 64, 4096, -5]:
        y, d, a, c, b, j = trace(case, N, w, 41000000 + case * 100000 + 37)
        hits, pk, at, cp = audit_path(y, a, c, b, j, d.sum())
        # Changing the supplied truth is allowed to affect evaluation diagnostics alone.
        second = audit_path(y, a, c, b, j, -d.sum() + 17)
        assert np.array_equal(second[0], hits) and np.array_equal(second[3], cp)
        assert np.array_equal(second[1][:, :, 0], pk[:, :, 0])
        for side, sign in enumerate([1, -1]):
            for m in range(4):
                v, p = direct(y, a, c, b, j, sign, m)
                for i, level in enumerate([0.01, 0.05, 0.1]):
                    ids = np.flatnonzero(v >= np.log(2 / level))
                    assert hits[m, side, i] == (1 + ids[0] if len(ids) else 0)
                for u, ref in enumerate([v, v - sign * d.sum() / Q * p]):
                    extended = np.r_[0.0, ref]
                    assert np.isclose(
                        extended.max(), pk[m, side, u], atol=1e-7, rtol=1e-9
                    )
                    assert np.isclose(
                        extended[at[m, side, u]], pk[m, side, u], atol=1e-7, rtol=1e-9
                    )


@settings(max_examples=120, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=2**31 - 1),
    n=st.integers(min_value=2, max_value=64),
)
def test_pathwise_oracle_no_assumptions_on_selected_labels(seed, n):
    # Even on selected paths of tiny probability, verify the deterministic comparison.
    rng = np.random.default_rng(seed)
    x = rng.integers(-Q, Q + 1, n)
    y = []
    d = []
    a = []
    charge = [0]
    judge = [0]
    mu = []
    for r in range(n, 0, -1):
        size = int(rng.integers(1, r + 1))
        a.append(size)
        mu.append(x[:size].mean() / Q)
        # Adversarially choose a possible draw, then an adaptive corruption and state edit.
        pos = int(np.argmax(x[:size])) if seed % 2 else int(np.argmin(x[:size]))
        u = x[pos]
        d.append(u)
        x = np.delete(x, pos)
        obs = int(rng.integers(-Q, Q + 1)) if rng.random() < 0.3 else u
        y.append(obs)
        judge.append(judge[-1] + abs(obs - u))
        if len(x) and r % 7 == 0 and rng.random() < 0.5:
            z = x[0]
            x[0] = np.clip(-u, -Q, Q)
            cost = abs(z - x[0])
        else:
            cost = 0
        charge.append(charge[-1] + cost)
    y = np.array(y)
    d = np.array(d)
    a = np.array(a)
    mu = np.array(mu)
    c = np.array(charge)
    # Exact post-hoc receipts, coarse pre-draw allowance at every look.
    b = 2 * Q * (np.arange(n, -1, -1) // 7)
    j = np.array(judge)
    for method in [0, 1, 2, 3]:
        for sign in [1, -1]:
            obs, slope = direct(y, a, c, b, j, sign, method)
            total = sq = 0.0
            oracle = []
            for t in range(n):
                r = (n - t - a[t] - total + b[t] / Q) / a[t]
                z, l = stake(r, total, sq, t, method == 3)
                oracle.append(
                    np.log(
                        (1 + l * (sign * d[t] / Q - z)) / (1 + l * (sign * mu[t] - z))
                    )
                )
                total += sign * y[t] / Q
                sq += (y[t] / Q) ** 2
            assert np.all(obs - slope * (sign * sum(d) / Q) <= np.cumsum(oracle) + 1e-8)
