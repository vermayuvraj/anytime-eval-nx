"""Independent checks for the coupled prefix release theorem and roster comparisons."""

from pathlib import Path
import math
import numpy as np
import pandas as pd

from check_retirement import (
    PANELS,
    LAWS,
    SIZES,
    ALPHA,
    METHODS,
    load_input,
    subset,
    rederive,
    verify_roster,
    LOOKUP,
)


def check_clocks(complete=True):
    base = Path("results/fuzz")
    cases = pd.read_csv(base / "obstruction.csv").case.unique()
    table = pd.read_csv(base / "coupling.csv").set_index(
        ["case", "width", "alpha", "method"]
    )
    assert table.index.is_unique
    n = 5000
    count = 0
    for k, name in enumerate(cases):
        for b in (1250, 4000, 5000):
            file = base / "coupling" / f"{k}-{b}.npz"
            if not file.exists() and not complete:
                continue
            with np.load(file) as f:
                assert f["seed"] == 120000000 + k * 100000
                x, g, t = f["clocks"], f["truth"], f["hits"]
            assert x.shape == (20000, 5) and t.shape == (len(x), 3, 2, 3)
            assert (x[:, 0] <= n - b).all() and (x[:, 0] >= 0).all()
            assert (x[:, 3] >= n // 2).all() and (x[:, 3] <= n - b + n // 2).all()
            assert (t > 0).all() and (t <= n + 1).all()
            if b == n:
                assert not x[:, :3].any()
            nulls = np.stack((g <= 0, g >= 0), axis=1)
            for j, a in enumerate(ALPHA):
                z = math.log((2 * n + 1) / a)
                w = min(b, math.ceil((z * b**2) ** (1 / 3)))
                slack = math.sqrt(2 * z / w) + (math.e - 1) * (w - 1) / (2 * b) + z / w
                first = (x[:, 1] > n * (1 + math.sqrt(b * math.log(n / a) / 2))).mean()
                second = (x[:, 2] > n * b * slack).mean()
                for m, label in enumerate(("Rank-F", "CELEUS", "Kelly")):
                    key = (name, b, a, label)
                    if key not in table.index and not complete:
                        continue
                    row = table.loc[key]
                    wrong = np.count_nonzero(
                        np.any(nulls & (t[:, m, :, j] <= n), axis=1)
                    ) / len(x)
                    assert not row.failed and row.trials == len(x)
                    assert max(first, second, wrong) <= a + 3 * math.sqrt(
                        a * (1 - a) / len(x)
                    )
                    assert np.allclose(
                        [wrong, first, second, x[:, 0].max(), np.median(x[:, 3])],
                        [row.risk, row.upper, row.lower, row.lag, row.median_half],
                        rtol=1.0e-10,
                        atol=1.0e-12,
                    )
                    count += 1
    if complete:
        assert count == len(table) == 729
    print("PASS", count, "coupled release and risk cells")


def check_example(x, cost, ids, local, hidden, hits, records, spent, law):
    n = x.shape[1]
    width = n // 4 if law == 3 else 4 * n // 5
    assert np.array_equal(np.sort(hidden), np.arange(n))
    release = np.maximum.accumulate(np.argsort(local)[hidden]) + 1
    assert np.all(release <= n - width + np.arange(1, n + 1))
    truth = x[ids].sum(1)
    bill = np.cumsum(cost[:, ids][:, :, local], axis=2)
    for i, j in [(0, 1), (1, 0), (19, 4)]:
        ref = rederive(x[ids[i]] - x[ids[j]], local, hidden, law)
        for k, m in enumerate(SIZES):
            if max(i, j) < m:
                for z in LOOKUP[k]:
                    assert np.array_equal(ref[2:5, z], hits[:, i, j, z])
    for v in range(3):
        for k, m in enumerate(SIZES):
            for j, z in enumerate(LOOKUP[k]):
                verify_roster(
                    hits[v, :m, :m, z].astype(np.int32),
                    records[v, k, j],
                    truth[:m],
                    bill,
                    spent[v, k, j],
                    n,
                )


def check_rosters(panels=PANELS):
    root = Path("results/coupled")
    table = pd.read_csv(root.with_suffix(".csv")).set_index(
        ["panel", "law", "m", "alpha", "method"]
    )
    assert table.index.is_unique
    if panels == PANELS:
        assert len(table) == 720
    tab = table.to_dict("index")
    for panel in panels:
        x, prices, names = load_input(panel)
        n = x.shape[1]
        blocks = []
        for block in range(4):
            name = f"{panel}-{block}.npz"
            with (
                np.load(root / name) as f,
                np.load("results/retirement/" + name) as old,
            ):
                assert f["seed"] == old["seed"]
                arr, spent = f["data"], f["spent"]
                assert arr.shape == (2500, 2, 3, 4, 3, 18)
                hidden, hits = f["order"], f["hits"]
                local = old["example_orders"][:, 3:5]
                ids = old["labels"]
                base = old["data"][:, 3:5, 0]
                for r in range(3):
                    for k in range(2):
                        check_example(
                            x,
                            prices,
                            ids[r],
                            local[r, k],
                            hidden[r, k],
                            hits[r, k],
                            arr[r, k],
                            spent[r, k],
                            k + 3,
                        )
                blocks.append((arr, spent, base))
        arr, spent, base = [np.concatenate(part) for part in zip(*blocks, strict=True)]
        for k in range(2):
            for v in range(3):
                for i, m in enumerate(SIZES):
                    for j, a in enumerate(ALPHA):
                        b = arr[:, k, v, i, j]
                        root = Path("results/coupled")
                        key = (panel, LAWS[3 + k], m, a, METHODS[2 + v])
                        assert np.array_equal(b[:, 11], base[:, k, i, j, 11])
                        assert np.array_equal(b[:, 2] - b[:, 1], m * (m - 1) - b[:, 11])
                        error = b[:, 1] > 0
                        assert np.array_equal(error, b[:, 0] <= n)
                        assert error.mean() <= a + 3 * math.sqrt(a * (1 - a) / len(b))
                        saved = (m * n - b[:, 9]) / (m * n)
                        ok = b[:, 5] == 0
                        c = base[:, k, i, j]
                        diff = (m * n - c[:, 9]) / (m * n) * (c[:, 5] == 0) - saved * ok
                        out = dict(
                            trials=len(b),
                            fwer=error.mean(),
                            retire_error=1 - ok.mean(),
                            clean_saved=(saved * ok).mean(),
                            median_saved=np.median(saved),
                            nx_gain=diff.mean(),
                            gain_se=np.sqrt(diff.var(ddof=1) / len(b)),
                        )
                        for q, label in enumerate(names):
                            out[label] = ((1 - spent[:, k, v, i, j, q]) * ok).mean()
                        subset(tab, key, out)
    print("PASS", len(panels) * 72, "coupled rosters")


def check():
    check_clocks()
    check_rosters()


if __name__ == "__main__":
    check()
