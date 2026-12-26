"""Independent pilot and transfer reductions. Does not import experiment or package code."""

from pathlib import Path
import pandas as pd, numpy as np, numba as nb

PANELS = [
    "swe_verified",
    "swe_lite",
    "bcb",
    "bch",
    "bcb_instruct",
    "bch_instruct",
    "mmlu",
    "reward",
    "wild",
    "swe_cost",
]
LAWS = ["shuffle", "probe5", "probe20", "fifo25", "fifo80", "fixed"]
LABELS = [
    "quarter",
    "gated",
    "adaptive",
    "kelly",
    "probe-kelly",
    "mixture",
    "offset-grid",
    "discard-forced",
    "Rank-F unadjusted",
    "Rank-F cached",
    "CELEUS cached",
    "completion",
]


@nb.njit(parallel=True, cache=True)
def calendars(x, pairs, kind, seed, hits, units):
    # Reconstruct all orderings for weighted panels, a subsample for the rest.
    n = x.shape[1]
    nr = len(hits) if len(units) > 0 else min(128, len(hits))
    cost = np.zeros((nr, 12, 3, len(units)))
    first = np.full((nr, 2), n + 1, np.int32)
    ix = np.empty(nr, np.int32)
    for r in nb.prange(nr):
        np.random.seed(seed + r)
        z = np.random.randint(len(pairs))
        ix[r] = z
        m1, m2 = pairs[z]
        u = np.random.permutation(n)
        order = np.arange(n)
        if kind == 0:
            order = u
        elif kind in (1, 2):
            available = np.ones(n, np.bool_)
            ptr = q = 0
            for t in range(n):
                if t % (5 if kind == 1 else 20) == 0:
                    while not available[u[ptr]]:
                        ptr += 1
                    p = u[ptr]
                    ptr += 1
                else:
                    while not available[q]:
                        q += 1
                    p = q
                    q += 1
                available[p] = False
                order[t] = p
        elif kind in (3, 4):
            size = n // 4 if kind == 3 else (n * 4) // 5
            for t in range(n):
                j = np.random.randint(min(size, n - t))
                p = order[j]
                order[j] = (
                    order[min(n - 1 - t, size - 1)] if t + size >= n else t + size
                )
                # Store paid IDs from the opposite end to preserve the active bag.
                order[n - 1 - t] = p
            order = order[::-1].copy()
        s = 0
        for t in range(n):
            p = order[t]
            s += int(x[m1, p]) - int(x[m2, p])
            if s > n - t - 1:
                first[r, 0] = min(first[r, 0], t + 1)
            if -s > n - t - 1:
                first[r, 1] = min(first[r, 1], t + 1)
        for c in range(len(units)):
            total = 0.0
            dollars = np.empty(n)
            for t in range(n):
                i = order[t]
                total += units[c, m1, i] + units[c, m2, i]
                dollars[t] = total
            for k in range(12):
                for j in range(3):
                    stop = min(hits[r, k, 0, j], hits[r, k, 1, j], n)
                    cost[r, k, j, c] = dollars[stop - 1] / total
    return first, ix, cost


def check(external=False):
    root = Path("results")
    fn = "external_probe" if external else "probe"
    table = pd.read_csv(root / (fn + ".csv")).set_index(
        ["panel", "mode", "law", "method", "alpha"]
    )
    assert table.index.is_unique and len(table) == (864 if external else 3456)
    count = 0
    for panel in PANELS[8:] if external else PANELS[:8]:
        name = "swe_verified" if panel == "swe_cost" else panel
        s = pd.read_parquet(f"data/processed/{name}_scores.parquet")
        t = pd.read_parquet(f"data/processed/{name}_items.parquet")
        s = s[s.eligible]
        if panel == "swe_cost":
            s = s[s.cost.notna() & s.api_calls.notna()]
        order = (
            t.sort_values(["cluster_id", "item_id"]).index.to_numpy()
            if name != "wild"
            else np.arange(len(t))
        )
        x = np.ascontiguousarray(np.stack(s.score).astype(np.int32)[:, order])
        n = len(t)
        totals = x.sum(axis=1)
        cols = (
            (
                ["cost", "api_calls"]
                if panel == "swe_cost"
                else ["input_tokens", "output_tokens"]
            )
            if external
            else []
        )
        units = (
            np.ascontiguousarray(
                np.stack([np.stack(s[k])[:, order] for k in cols]).astype(np.float64)
            )
            if cols
            else np.empty((0, *x.shape))
        )
        for i, mode in enumerate(["near", "separated"]):
            seed = 70000000 + 100000 * PANELS.index(panel) + 20000 * i
            expected = None
            for kind, law in enumerate(LAWS):
                with np.load(root / f"{fn}/{panel}-{i}-{kind}.npz") as d:
                    assert d["seed"] == seed and d["n"] == n
                    choices = d["pair_idx"]
                    pairs = d["pairs"]
                    h = d["hit"].astype(np.int32)
                    u = d["spent"]
                if expected is not None:
                    assert np.array_equal(expected, choices)
                expected = choices
                aa, bb = np.triu_indices(len(x), 1)
                gap = np.abs(totals[aa] - totals[bb])
                take = gap * 50 <= n if i == 0 else ((gap * 10 >= n) & (gap * 5 <= n))
                assert np.array_equal(pairs, np.stack((aa[take], bb[take]), axis=1))
                a, b = pairs[choices].T
                g = totals[a] - totals[b]
                assert (
                    h.shape == (10000, 12, 2, 3) and 1 <= h.min() and h.max() <= n + 1
                )
                assert np.all(np.diff(h[:, :10], axis=3) <= 0) and np.all(
                    h <= h[:, 11:12, :, :]
                )
                f, z, cost = calendars(x, pairs, kind, seed, h, units)
                assert np.array_equal(z, choices[: len(z)])
                assert np.array_equal(h[: len(f), 11, :, 0], f), (panel, kind)
                assert np.allclose(cost, u[: len(f)], atol=1e-10, rtol=1e-10)
                if kind == 0:
                    assert np.array_equal(h[:, 8], h[:, 9])
                if kind == 5:
                    assert (h[:, :8] == h[:, 11:12]).all()
                for j, alpha in enumerate([0.01, 0.05, 0.1]):
                    for k, method in enumerate(LABELS):
                        row = table.loc[(panel, mode, law, method, alpha)]
                        sa, sb = h[:, k, :, j].T
                        err = ((sa <= n) & (g <= 0)) | ((sb <= n) & (g >= 0))
                        win = ((sa <= n) & (g > 0)) | ((sb <= n) & (g < 0))
                        right = win & ~err
                        stop = np.minimum(np.minimum(sa, sb), n)
                        savings = (n - stop) * right / n
                        fields = dict(
                            wrong=err.mean(),
                            correct=win.mean(),
                            median=np.median(stop),
                            clean_saved=savings.mean(),
                            saved=(n - stop).mean() / n,
                            clean_se=np.std(savings, ddof=1) / 100,
                            pre_half=(right & (stop <= n // 2)).mean(),
                        )
                        for c, col in enumerate(cols):
                            fields[col] = np.mean((1 - u[:, k, j, c]) * right)
                        assert row.trials == 10000 and row.n == n
                        assert np.allclose(
                            row[list(fields)].values.astype(float),
                            list(fields.values()),
                            atol=1e-11,
                            rtol=1e-10,
                        )
                        if k != 8 or kind == 0:
                            assert err.mean() <= alpha + 3 * np.sqrt(
                                alpha * (1 - alpha) / len(sa)
                            )
                        count += 1
    assert count == len(table)
    print(
        "PASS", count, "paid-calendar cells", "and full cost arrays" if external else ""
    )


if __name__ == "__main__":
    check()
