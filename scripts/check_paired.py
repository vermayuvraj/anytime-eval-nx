"""Paired difference moments and binomial tails, using raw timing and measured spending."""

from pathlib import Path
import pandas as pd, numpy as np
from scipy.stats import binom
from check_probe import LABELS, LAWS, PANELS


def check():
    df = pd.read_csv("results/paired.csv")
    cols = ["panel", "mode", "law", "alpha", "unit", "baseline"]
    tab = df.set_index(cols)
    assert len(tab) == 3780 and tab.index.is_unique
    err = pd.read_csv("results/paired_errors.csv")
    assert (
        len(err) == 2160
        and not err.duplicated(["panel", "mode", "law", "alpha", "method"]).any()
    )
    # Direct inversion of binomial tails, independent of quantile implementation.
    bad = err["count"].to_numpy()
    assert np.all(err.trials == 10000)
    assert ((err.lo == 0) == (bad == 0)).all() and (
        (err.hi == 1) == (bad == 10000)
    ).all()
    assert np.allclose(
        binom.sf(bad[bad > 0] - 1, 10000, err.lo[bad > 0]), 0.025, atol=1.0e-8
    )
    assert np.allclose(
        binom.cdf(bad[bad < 10000], 10000, err.hi[bad < 10000]), 0.025, atol=1.0e-8
    )
    counts = err.set_index(["panel", "mode", "law", "alpha", "method"])[
        "count"
    ].to_dict()
    expected = {}
    agg = {}
    for key in PANELS:
        ref = "swe_verified" if key == "swe_cost" else key
        s = pd.read_parquet(f"data/processed/{ref}_scores.parquet")
        s = s[s.eligible]
        if key == "swe_cost":
            s = s[s.cost.notna() & s.api_calls.notna()]
        score = np.stack(s.score).astype(int).sum(axis=1)
        extra = (
            ["cost", "api_calls"]
            if key == "swe_cost"
            else ["input_tokens", "output_tokens"]
            if key == "wild"
            else []
        )
        base = Path("results") / ("external_probe" if extra else "probe")
        for i, mode in enumerate(["near", "separated"]):
            for k, law in enumerate(LAWS):
                with np.load(base / f"{key}-{i}-{k}.npz") as u:
                    h = u["hit"]
                    paid = u["spent"]
                    n = int(u["n"])
                    a, b = u["pairs"][u["pair_idx"]].T
                truth = score[a] - score[b]
                for j, alpha in enumerate([0.01, 0.05, 0.10]):
                    first, second = np.moveaxis(h[:, :, :, j], 2, 0)
                    failed = ((first <= n) & (truth[:, None] <= 0)) | (
                        (second <= n) & (truth[:, None] >= 0)
                    )
                    for m in [3, 6, 8, 9, 10, 11]:
                        assert (
                            failed[:, m].sum()
                            == counts[key, mode, law, alpha, LABELS[m]]
                        )
                    for c, unit in enumerate(["items"] + extra):
                        spent = (
                            paid[:, :, j, c - 1]
                            if c
                            else np.minimum(np.minimum(first, second), n) / n
                        )
                        net = 1 - np.where(failed, 1.0, spent)
                        lhs = net[:, 3]
                        for r in [4, 6, 7, 8, 9, 10, 11]:
                            rhs = net[:, r]
                            delta = lhs - rhs
                            var = ((delta @ delta) - delta.sum() ** 2 / 10000) / (
                                9999 * 10000
                            )
                            val = np.array(
                                [
                                    lhs.mean(),
                                    rhs.mean(),
                                    lhs.mean() - rhs.mean(),
                                    max(0.0, var) ** 0.5,
                                ]
                            )
                            suffix = (mode, law, alpha, unit, LABELS[r])
                            expected[(key, *suffix)] = val
                            if not extra:
                                agg.setdefault(suffix, []).append(val)
    for suffix, v in agg.items():
        assert len(v) == 8
        z = np.mean(v, axis=0)
        z[3] = np.sqrt(sum(r[3] ** 2 for r in v)) / 8
        expected[("dev", *suffix)] = z
    assert len(expected) == len(tab)
    actual = np.array([expected[k] for k in tab.index])
    assert np.allclose(
        actual,
        df[["chosen", "reference", "difference", "se"]],
        atol=1.0e-11,
        rtol=1e-10,
    )
    for i, side in [(-1, "lower"), (1, "upper")]:
        assert np.allclose(
            actual[:, 2] + i * 1.96 * actual[:, 3], df[side], atol=1.0e-11, rtol=1e-10
        )
    print("PASS 3780 paired precision comparisons, 2160 binomial intervals")


if __name__ == "__main__":
    check()
