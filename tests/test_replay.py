from pathlib import Path

import numpy as np, pytest
import pandas as pd
from scripts import panels
from scipy.stats import binom
from experiments import baselines as b
from experiments.replay import path, fixed_cut
from experiments.streams import setup, sets, pair_stream


def test_cuts():
    c = fixed_cut(1000)
    for n in [1, 2, 7, 22, 119, 972, 1000]:
        for j, a in enumerate([0.01, 0.05, 0.10]):
            w = int(c[n, j, 2])
            assert binom.sf(w - 1, n, 0.5) <= a / 2
            assert binom.sf(w - 2, n, 0.5) > a / 2


@pytest.mark.parametrize("panel", ["bch", "swe_verified"])
def test_orders_and_centered_streams(panel):
    paths = [
        Path("data/processed") / f"{panel}_{name}.parquet"
        for name in ("items", "scores")
    ]
    if not any(p.exists() for p in paths):
        pytest.skip(
            "Archived-panel integration test requires the full data reconstruction"
        )
    _assert_orders(panel)


@pytest.mark.parametrize("scheme", ["library", "dated"])
def test_orders_without_downloads(scheme, tmp_path, monkeypatch):
    """Exercise the same panel loader and ordering laws on self-contained fixtures."""
    n = 120
    t = np.arange(n)
    items = pd.DataFrame({"cluster_id": t % 7, "difficulty_proxy": (29 * t) % n})
    if scheme == "library":
        items["library_set"] = [
            [str(j % 7), str(j % 5)] if j % 4 else [str(j % 7)] for j in t
        ]
    else:
        items["timestamp"] = [f"2025-{i % 12 + 1:02}-01" for i in t]
    rows = np.stack([t % 2, (t + 1) % 2, (t % 4 < 2)]).astype(np.int8)
    rows[1, 1] = 1
    scores = pd.DataFrame({"score": list(rows), "eligible": [True, True, False]})
    items.to_parquet(tmp_path / "fixture_items.parquet")
    scores.to_parquet(tmp_path / "fixture_scores.parquet")
    monkeypatch.setattr(panels, "OUT", tmp_path)
    x, g, month, tags = setup("fixture")
    assert np.array_equal(x, rows[:2])
    assert len(np.unique(month)) == (1 if scheme == "library" else 12)
    assert (tags == -1).any() == (scheme == "library")
    _assert_orders("fixture")


def _assert_orders(panel):
    x, g, month, tags = setup(panel)
    pairs = sets(x, 1)
    for r in [1, 2, 3, 4, 5, 8]:
        d, idx, target, _ = pair_stream(x, g, month, tags, pairs, 1, r)
        assert abs(d.sum()) < 1e-8 and target == 0.0
        assert np.array_equal(np.sort(idx), np.arange(len(g)))
        if r == 2:
            assert np.all(np.diff(g[idx]) >= 0)
        if r == 4:
            assert np.all(np.diff(month[idx]) >= 0)


def test_whole_replay_against_references():
    n = 680
    g = np.repeat(np.arange(68), 10)
    rng = np.random.default_rng(137)
    for d in [
        np.r_[np.ones(200), -np.ones(n - 200)],
        rng.choice([-1.0, 0.0, 1.0], n, p=[0.29, 0.23, 0.48]),
    ]:
        idx = np.arange(n)
        h, mean, q = path(d, idx, g, np.bincount(g), fixed_cut(n), True, True)
        u = 0.5 + 0.5 * d
        w = b.wsr(u)
        z = b.celeus_signals(u, np.zeros(n), 1 / np.arange(n, 0, -1))
        a = b.celeus(z, 0.5)
        for j, sgn in enumerate([1, -1]):
            ranked = np.stack([u, 1 - u], axis=1)
            curves = [b.rank_wealth(ranked, fin)[:, j, 1 - j] for fin in [True, False]]
            curves.extend(
                [
                    w[:, 2 + j],
                    w[:, j],
                    a[:, 0, j],
                    np.repeat(b.agrapa((sgn * d).reshape(-1, 10))[:, 0], 10),
                ]
            )
            for i, c in enumerate(curves):
                for k, alpha in enumerate([0.01, 0.05, 0.10]):
                    t = np.flatnonzero(c >= np.log(2 / alpha))
                    first = 0 if not len(t) else (t[0] + (10 if i == 5 else 1))
                    assert first == h[i, k, j], (i, k, j)
