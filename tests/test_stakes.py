import numpy as np
from hypothesis import given, settings, strategies as st
from experiments.probes import schedule, path
from experiments.adversary import trace, Q
from experiments.strategies import peaks
from experiments.terminal import audit_path
from src.anytime_nx._stakes import choose


@settings(deadline=None, max_examples=220)
@given(seed=st.integers(0, 2**31 - 1), b=st.floats(-1.4, 1.4, allow_nan=False))
def test_kelly_derivative(seed, b):
    rng = np.random.default_rng(seed)
    y = rng.uniform(-1, 1, rng.integers(1, 500))
    p = y[rng.random(len(y)) < 0.17]
    for m in range(5):
        z, l = choose(
            m, b, y.sum(), y @ y, abs(y).sum(), len(y), p.sum(), abs(p).sum(), len(p)
        )
        assert z > -1 and l >= 0 and l * (1 + z) < 1
        if m in (3, 4) and b < 1:
            x = y if m == 3 else p
            u = x.sum() / (len(x) + 2)
            q = (abs(x).sum() + 1) / (len(x) + 2)
            k = l / (1 - z * l)
            deriv = (u - q * k) / (1 - k * k) - z / (1 + z * k)
            assert k <= 0.94 + 1e-10
            if k < 1e-10:
                assert deriv <= 1e-9
            elif k > 0.94 - 1e-10:
                assert deriv >= -1e-9
            else:
                assert abs(deriv) < 1e-9


def test_policy_inputs_and_shared_calendar():
    for k in range(6):
        n = 160
        ids, a, p = schedule(n, k)
        assert sorted(p) == sorted(ids) == list(range(n))
        paid = set()
        for t, i in enumerate(ids):
            if k <= 2 and a[t] > 1:
                assert i == next(q for q in p if q not in paid)
            else:
                assert i in [j for j in range(n) if j not in paid][: a[t]]
            paid.add(i)
        d = np.random.default_rng(k).uniform(-1, 1, n)
        out = path(d, ids, a, p)
        if k == 0:
            assert np.array_equal(out[8], out[9])
        assert np.all(out <= out[-1])
        if k == 5:
            assert np.all(out[:8] == out[-1])
        cut = n // 2
        perturbed = d.copy()
        perturbed[ids[cut:]] = 1.0
        v = path(perturbed, ids, a, p)
        assert np.array_equal(np.minimum(cut + 1, out), np.minimum(cut + 1, v))


def test_shared_truth_peak():
    for k in [2, 8, 12, 16, 17, 18, 20, 24, 25]:
        y, d, a, c, b, j = trace(k, 5000, 0, 84021)
        v = peaks(y, a, c, b, j, d.sum())
        other = peaks(y, a, c, b, j, d.sum() + 900 * Q)
        assert np.array_equal(v[:, :, 0], other[:, :, 0])
        # Both implementations can differ at the last singleton. Exclude that look.
        # A zero move at the last look lets us force the singleton slope to zero.
        b[-2:] += 10**9
        c[-2:] -= 10**9
        v = peaks(y, a, c, b, j, d.sum())
        stored = audit_path(y, a, c, b, j, d.sum())[1]
        assert np.allclose(v[[0, 2]], stored[[2, 3]], atol=1e-7)
