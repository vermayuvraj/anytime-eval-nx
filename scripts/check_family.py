"""Independent reduction of complete-monitor and retirement event arrays."""

from pathlib import Path
import pandas as pd, numpy as np


def wild_matrix(key):
    from check_census import interval_paths, count_avoiding
    import json, math

    s = pd.read_parquet("data/processed/wild_scores.parquet")
    x = np.stack(s.score).astype(np.int64)
    if key == "wild25":
        mask = (
            pd.read_parquet("data/processed/wild_items.parquet")
            .task.ne("bigcodebench")
            .to_numpy()
        )
        x = np.ascontiguousarray(x[:, mask])
    r = x.sum(axis=1)
    a, b = np.where((r[:, None] <= r[None, :]) & (~np.eye(len(x), dtype=bool)))
    intervals = interval_paths(x, a, b)[:, 2]
    for threshold in [
        m * (m - 1) / alpha for m in [2, 5, 10, 20, 30] for alpha in [0.01, 0.05, 0.1]
    ]:
        assert not np.any(
            (intervals[:, 0] < threshold) & (intervals[:, 1] >= threshold)
        )
    z = np.zeros((len(s), len(s)))
    z[a, b] = intervals[:, 0]
    receipt = json.loads(Path("results/external/exact.json").read_bytes())[key]
    with np.load("results/external/" + key + "-full.npz") as d:
        peak = np.maximum(
            (d["gap"] <= 0) * d["peak"][:, 0, 0], (d["gap"] >= 0) * d["peak"][:, 0, 1]
        )
        for row, m in zip(receipt, [2, 5, 10, 20, 30], strict=True):
            at = m * (m - 1) / 0.05
            idx, jdx = np.where(np.triu(np.maximum(z, z.T) >= at, k=1))
            assert np.array_equal(peak >= at, np.maximum(z, z.T)[d["i"], d["j"]] >= at)
            total = math.comb(len(s), m)
            good = count_avoiding(len(s), list(zip(idx.tolist(), jdx.tolist())))[m]
            assert row == dict(
                m=m,
                edges=len(idx),
                good=good,
                total=total,
                fail=total - good,
                incidence=(total - good) / total,
            )
    return z


def check(external=False):
    root = Path("results/external" if external else "results")
    table = pd.read_csv(root / "family.csv")
    assert (table.panel.nunique(), table.law.nunique()) == (
        (2, 8) if external else (8, 9)
    )
    assert not table.duplicated(["panel", "law", "m", "alpha"]).any()
    laws = {
        0: "R1-iid",
        1: "R1-shuffle",
        2: "R2-group",
        3: "R2-permute",
        4: "R3-month",
        5: "R4-overlap",
        6: "R5-copy",
        9: "source",
        10: "R6-judge",
    }
    source = pd.read_csv("results/subsets.csv")
    source = source[
        (source.order == "source")
        & (source.method == "Rank-F")
        & (source.scope == "eligible")
    ]
    cases = 0
    unique = set()
    for path in sorted((root / "family").glob("*.npz")):
        panel, k = path.stem.split("-")
        law = laws[int(k)]
        with np.load(path) as d:
            n = int(d["n"])
            labels = d["labels"]
            r = d["records"]
            seed = int(d["seed"])
            names = d["fields"].tolist()
        assert seed not in unique
        unique.add(seed)
        assert r.shape == (10000, 4, 3, 13) and np.all(
            np.diff(np.sort(labels, axis=1), axis=1) > 0
        )
        assert np.all(np.diff(r[:, :, :, 1], axis=2) >= 0)
        assert np.all(np.diff(r[:, :, :, 0], axis=2) <= 0)
        if external and law == "source":
            matrix = wild_matrix(panel)
            row = labels
        elif law == "source":
            with np.load(f"results/census/{panel}-source.npz") as c:
                g = c["gap"]
                idx = c["i"]
                jdx = c["j"]
                w = np.maximum(
                    c["peak"][:, 0, 0] * (g <= 0), c["peak"][:, 0, 1] * (g >= 0)
                )
            s = pd.read_parquet(f"data/processed/{panel}_scores.parquet")
            matrix = np.zeros((len(s), len(s)))
            matrix[idx, jdx] = matrix[jdx, idx] = w
            row = np.flatnonzero(s.eligible)[labels]
        for j, m in enumerate([2, 5, 10, 20]):
            if law == "source":
                peak = matrix[row[:, :m, None], row[:, None, :m]].max((1, 2))
            for a, alpha in enumerate([0.01, 0.05, 0.1]):
                vals = table[
                    (table.panel == panel)
                    & (table.law == law)
                    & (table.m == m)
                    & (table.alpha == alpha)
                ]
                assert len(vals) == 1
                summary = vals.iloc[0]
                assert summary.n == n and summary.reps == len(labels)
                t = pd.DataFrame(r[:, j, a], columns=names)
                hit = t.false_time <= n
                assert (hit == (t.n_wrong > 0)).all()
                assert (hit >= t.rank_miss).all() and (hit >= t.retire_error).all()
                assert (t.retire_error >= t.top_retired).all() and (
                    t.rank_miss >= t.top3_wrong
                ).all()
                assert (
                    t.calls.between(m, m * n).all()
                    and t.champion_time.between(1, n).all()
                )
                assert (t.n_wrong <= t.n_null).all() and (t.n_wrong <= t.n_called).all()
                z = dict(
                    fwer=hit.mean(),
                    false_by_half=(t.false_time <= n // 2).mean(),
                    false_edge=t.n_wrong.sum() / t.n_null.sum(),
                    true_edges=(t.n_called - t.n_wrong).sum()
                    / (m * (m - 1) - t.n_null).sum(),
                    rank_miss=t.rank_miss.mean(),
                    top3_miss=t.top3_wrong.mean(),
                    top3_count=t.n_top3.mean(),
                    mean_width=(t.rank_width / m).mean(),
                    retirement_fwer=t.retire_error.mean(),
                    lost_best=t.top_retired.mean(),
                    correct_champion=t.champion.mean(),
                    median_time=t.champion_time.median(),
                    mean_savings=((m * n - t.calls) / (m * n)).mean(),
                )
                assert np.allclose(
                    summary[list(z)].values.astype(float),
                    list(z.values()),
                    rtol=1.0e-10,
                    atol=1.0e-12,
                )
                if law == "source":
                    assert np.array_equal(hit.to_numpy(), peak >= m * (m - 1) / alpha)
                if law in ["R1-shuffle", "R1-iid"]:
                    assert hit.mean() <= alpha + 3 * np.sqrt(
                        alpha * (1 - alpha) / len(hit)
                    )
                cases += 1
    assert cases == len(table) == (120 if external else 792)
    print("PASS", cases, "family cells and all deterministic replay indicators")


if __name__ == "__main__":
    check()
