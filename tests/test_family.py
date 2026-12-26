import numpy as np
import pytest
from experiments.family import first_hits, summarize_one, CUTS, retire
from experiments.baselines import rank_wealth


@pytest.mark.parametrize("finite", [True, False])
def test_family_steps(finite):
    x = (
        np.random.default_rng(91)
        .binomial(1, [0.1, 0.1, 0.3, 0.7, 0.9], size=(260, 5))
        .astype(float)
    )
    L = rank_wealth(x, finite)
    fx = first_hits(np.ascontiguousarray(x.T), finite)
    z = x.sum(0)
    for j, cut in enumerate(CUTS):
        step = L >= np.log(cut)
        h = np.where(step.any(0), step.argmax(0) + 1, 261)
        assert np.array_equal(h, fx[:, :, j])
        results = summarize_one(fx[:, :, j], z, len(x))
        active = np.ones(5, bool)
        calls = 0
        error = False
        lost = False
        inc = np.zeros((5, 5), bool)
        rank = 1 + (z[:, None] > z[None, :]).sum(axis=0)
        missed = False
        for t, edges in enumerate(step, 1):
            if active.sum() > 1:
                calls += active.sum()
                take = edges & active[None, :] & active[:, None]
                error |= np.any(take & (z[:, None] <= z[None, :]))
                lost |= np.any(take[:, z == max(z)])
                active[take.any(0)] = False
                last = t
            inc |= edges
            missed |= np.any((1 + inc.sum(0) > rank) | (5 - inc.sum(1) < rank))
        assert int(missed) == results[3]
        assert np.sum(inc & (z[:, None] <= z[None, :])) == results[1]
        assert int(error) == results[5] and int(lost) == results[6]
        assert int(active.sum() == 1 and z[active][0] == max(z)) == results[7]
        assert last == results[8] and calls == results[9]


def test_simultaneous_ambiguous_elimination():
    a = np.array([[11, 4], [4, 11]], dtype=np.int32)
    assert retire(a, np.array([1, 0]), 10) == (1, 1, 0, 4, 8)
