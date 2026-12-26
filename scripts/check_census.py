"""Independent deterministic replay and graph counting. No experiment imports."""

from __future__ import annotations
from functools import lru_cache
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import numba as nb


@nb.njit(cache=True, parallel=True)
def interval_paths(x, first, second):
    """Outward-rounded binary64 interval products from integer numerators. Opposite signs."""
    n = x.shape[1]
    raw = np.zeros((len(first), 3, 2))
    fractions = (3, 6, 12, 25, 50)
    for h in nb.prange(len(first)):
        lower = np.ones(5)
        upper = np.ones(5)
        s = 0
        for t in range(n):
            d = int(x[first[h], t]) - int(x[second[h], t])
            r = n - t
            if 100 * s > 99 * r:
                num, den = 100 * d + 99, 1
            elif -s > r:
                num, den = d - 1, 2
            else:
                num, den = d * r + s, r - s
            lo = hi = 0.0
            for k in range(5):
                y = (100 * den + fractions[k] * num) / (100 * den)
                lower[k] = max(0.0, np.nextafter(lower[k] * np.nextafter(y, 0.0), 0.0))
                upper[k] = np.nextafter(upper[k] * np.nextafter(y, np.inf), np.inf)
                lo = np.nextafter(lo + lower[k], 0.0)
                hi = np.nextafter(hi + upper[k], np.inf)
            s += d
            for q in range(3):
                if 4 * (t + 1) <= (q + 2) * n:
                    raw[h, q, 0] = max(raw[h, q, 0], np.nextafter(lo / 5, 0.0))
                    raw[h, q, 1] = max(raw[h, q, 1], np.nextafter(hi / 5, np.inf))
            if lo > 1.0e12:
                break
    return raw


def count_avoiding(n, edges):
    """Independent oracle. Partition on an edge into neither endpoint, left, or right."""
    neighbors = [0] * n
    for i, j in edges:
        neighbors[i] |= 1 << j
        neighbors[j] |= 1 << i

    @lru_cache(maxsize=200000)
    def rec(live):
        best = 0
        root = -1
        partner = -1
        q = live
        active = 0
        while q:
            bit = q & -q
            i = bit.bit_length() - 1
            q ^= bit
            k = (neighbors[i] & live).bit_count()
            if k:
                active |= bit
            if k >= best and k > 0:
                best = k
                root = i
        if root < 0:
            return tuple(
                math.comb(live.bit_count(), j) for j in range(live.bit_count() + 1)
            )
        if live != active:
            single = (live ^ active).bit_count()
            y = list(rec(active))
            for _ in range(single):
                y = [a + b for a, b in zip(y + [0], [0] + y)]
            return tuple(y)
        q = neighbors[root] & live
        maxval = -1
        while q:
            bit = q & -q
            j = bit.bit_length() - 1
            q ^= bit
            z = (neighbors[j] & live).bit_count()
            if z > maxval:
                partner = j
                maxval = z
        remain = live ^ (1 << root) ^ (1 << partner)
        zero = rec(remain)
        left = rec(remain & ~neighbors[root])
        right = rec(remain & ~neighbors[partner])
        result = [0] * max(len(zero), len(left) + 1, len(right) + 1)
        result[: len(zero)] = zero
        for v in [left, right]:
            for j, c in enumerate(v, 1):
                result[j] += c
        return tuple(result)

    coeff = rec((1 << n) - 1)
    rec.cache_clear()
    return coeff + (0,) * (n + 1 - len(coeff))


def exact_receipt():
    cert = json.loads(Path("results/reward_certificate.json").read_bytes())
    x = []
    keys = None
    for name in cert["models"]:
        r = json.loads(Path("data/raw/reward", name + ".json").read_bytes())
        idx = list(zip(r["id"], r["subset"]))
        if keys is None:
            keys = idx
        assert keys == idx and len(set(keys)) == 2985
        x.append(r["results"])
    x = np.array(x, dtype=np.int8)
    n = len(x)
    assert x.shape == (57, 2985)
    totals = x.sum(1)
    assert len(set(totals)) == 57
    ii, jj = np.where(totals[:, None] < totals[None, :])
    ranges = interval_paths(x, ii, jj)
    cache = {}
    for row in cert["sizes"]:
        m = row["m"]
        limit = 20 * m * (m - 1)
        assert row["threshold"] == limit and row["all"] == math.comb(n, m)
        for q, key in enumerate(["by_half", "by_three_quarters", "wrong"]):
            lo = ranges[:, q, 0] >= limit
            assert np.array_equal(lo, ranges[:, q, 1] >= limit), (
                "ambiguous numeric edge"
            )
            e = tuple(zip(ii[lo].tolist(), jj[lo].tolist()))
            if e not in cache:
                cache[e] = count_avoiding(n, e)
            assert row[key] == row["all"] - cache[e][m], (m, key)
        assert row["wrong"] + row["safe"] == row["all"]
    for m, count in [(36, 35), (57, 36)]:
        part = cert["covers"][str(m)]
        assert (
            sorted(sum(part["groups"], [])) == list(range(n))
            and len(part["groups"]) == count
        )
        necessary = {
            (i, j)
            for g in part["groups"]
            for i in g
            for j in g
            if totals[i] < totals[j]
        }
        assert necessary == {(r["winner"], r["loser"]) for r in part["witnesses"]}
        for r in part["witnesses"]:
            d = x[r["winner"]] - x[r["loser"]]
            assert d.sum() == r["terminal"] < 0 and 0 < r["prefix"] < len(d)
            # Exact integer lower bound, scale 2^256. Every division rounds down.
            v = [1 << 256] * 5
            s = 0
            for t, z in enumerate(d[: r["prefix"]].tolist()):
                a = len(d) - t
                u = max(-99 * a, min(100 * a, -100 * s))
                for h, k in enumerate([3, 6, 12, 25, 50]):
                    v[h] = (
                        v[h]
                        * (100 * (100 * a + u) + k * (100 * z * a - u))
                        // (100 * (100 * a + u))
                    )
                s += z
            assert s == r["sum_prefix"]
            assert sum(v) >= (1 << 256) * 5 * 20 * m * (m - 1)
            assert abs(math.log(sum(v) / ((1 << 256) * 5)) - r["log_capital"]) < 1.0e-8
    print(
        "PASS independent 3-way counts, outward intervals and integer clique witnesses"
    )


def summaries():
    df = pd.read_csv("results/census.csv")
    ms = ["Rank-F", "Rank-S", "WSR hedge", "PrPl-EB", "CELEUS component"]
    sub = pd.read_csv(
        "results/subsets.csv", dtype={"total": str, "good": str, "fail": str}
    )
    assert len(df.panel.unique()) == 8
    for (panel, order), rows in df.groupby(["panel", "order"]):
        with np.load(f"results/census/{panel}-{order}.npz") as a:
            g = a["gap"]
            take = a["keep"]
            mx = a["peak"]
            tm = a["times"]
            q = a["prefix"]
            n = len(a["idx"])
            assert np.array_equal(np.sort(a["idx"]), np.arange(n))
            ii, jj = a["i"], a["j"]
            assert len(g) == len(ii) == len(jj)
        s = pd.read_parquet(f"data/processed/{panel}_scores.parquet")
        x = np.stack(s.score).astype(np.int64)
        assert np.array_equal(g, x.sum(1)[ii] - x.sum(1)[jj])
        assert np.array_equal(
            take, s.eligible.to_numpy()[ii] & s.eligible.to_numpy()[jj]
        )
        wrong = np.maximum(
            np.where((g <= 0)[:, None], mx[:, :, 0], 0),
            np.where((g >= 0)[:, None], mx[:, :, 1], 0),
        )
        for row in rows.itertuples():
            j = ms.index(row.method)
            ix = {
                "all": take,
                "ties": take & (g == 0),
                "unfiltered": np.ones_like(take),
                "near": take & (50 * abs(g) <= n),
            }[row.subset]
            crossing = wrong[ix, j] >= 40
            correct = ((mx[:, j, 0] >= 40) & (g > 0)) | ((mx[:, j, 1] >= 40) & (g < 0))
            first = (tm[:, j, :] > 0) & (tm[:, j, :] * 4 <= n)
            premature = (first[:, 0] & (g <= 0)) | (first[:, 1] & (g >= 0))
            assert (
                ix.sum() == row.pairs
                and crossing.sum() == row.wrong
                and correct[ix].sum() == row.correct
            )
            assert (wrong[ix, j] >= 7600).sum() == row.false_family20
            assert np.allclose(
                [
                    crossing.mean(),
                    correct[ix].mean(),
                    premature[ix].mean(),
                    (g[ix] * q[ix, 1] < 0).mean(),
                    wrong[ix, j].max(),
                ],
                [
                    row.any_wrong,
                    row.correct_share,
                    row.premature_by_quarter,
                    row.prefix_flip_q1,
                    row.max_wrong_e,
                ],
                rtol=1e-10,
                atol=1e-12,
            )
        for row in sub[(sub.panel == panel) & (sub.order == order)].itertuples():
            if row.scope == "eligible":
                v = s.eligible.to_numpy()
            elif row.scope == "unfiltered":
                v = np.ones(len(s), dtype=bool)
            elif row.scope == "no_cost":
                v = ~s.model.str.lower().str.contains("cost").to_numpy()
            elif row.scope == "top_half":
                v = np.isin(
                    np.arange(len(s)),
                    np.argsort(-x.sum(axis=1).astype(float), kind="stable")[
                        : len(s) // 2
                    ],
                )
            elif row.scope == "one_per_org":
                v = ~s.model.str.split("__").str[0].duplicated().to_numpy()
            else:
                v = s.model.str.split("__").str[0].to_numpy() != row.scope.removeprefix(
                    "without_"
                )
            assert v.sum() == row.n
            tot = math.comb(row.n, row.m)
            assert tot == int(row.total) and tot - int(row.good) == int(row.fail)
            assert abs(row.incidence - int(row.fail) / tot) < 1.0e-12
            idx = np.cumsum(v) - 1
            sel = (
                (wrong[:, ms.index(row.method)] >= row.m * (row.m - 1) / row.alpha)
                & v[ii]
                & v[jj]
            )
            assert row.edges == sel.sum()
            if row.edges == 0:
                assert int(row.fail) == 0
            elif row.m == 2:
                assert int(row.fail) == row.edges
            elif row.n == row.m:
                assert int(row.fail) == 1
            else:
                E = tuple(zip(idx[ii[sel]].tolist(), idx[jj[sel]].tolist()))
                assert count_avoiding(row.n, E)[row.m] == int(row.good)
    print("PASS all deterministic census statistics")


def check():
    summaries()
    exact_receipt()


if __name__ == "__main__":
    check()
