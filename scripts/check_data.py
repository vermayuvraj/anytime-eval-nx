"""Second implementation for raw matrix equality and Figure 1. No imports from preparation."""

import json, hashlib
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq


def check_wild(raw, t, s, summary):
    import polars as pl

    d = pl.read_parquet(raw / "wild/data.parquet")
    cols = ["task", "subtask", "item_id"]
    models = d["model"].unique().sort().to_list()
    assert models == s.model.tolist()
    group = (
        d.group_by(*cols, "model")
        .len()
        .group_by(cols)
        .agg(pl.len().alias("models"), pl.col("len").max().alias("max"))
    )
    g = group.to_pandas()
    assert (
        len(g) == summary["distinct_keys"]
        and (g["max"] > 1).sum() == summary["duplicate_keys"]
    )
    assert (g.models < len(s)).sum() == summary["incomplete_keys"]
    a = g[(g.models == len(s)) & (g["max"] == 1)].copy()
    assert len(a) == summary["clean_keys"]
    a = a[a.task.ne("mmlu")].copy()
    assert len(a) == summary["without_mmlu"]
    a["hash"] = [
        hashlib.sha256(f"nx1|{task}|{sub}|{key}".encode()).hexdigest()
        for task, sub, key in a[cols].itertuples(index=False, name=None)
    ]
    b = a.sort_values(["task", "hash"]).groupby("task").head(256).sort_values(cols)
    assert np.array_equal(b[cols].to_numpy(), t[["task", "subtask", "key"]].to_numpy())
    assert b.task.value_counts().to_dict() == summary["task_size"]
    q = pd.read_parquet(raw / "wild/items.parquet")
    lens = (
        b[cols]
        .merge(q, how="left", on=cols, validate="one_to_one")
        .question.str.len()
        .fillna(-1)
    )
    assert np.array_equal(lens, t.difficulty_proxy)
    assert (lens < 0).sum() == summary["no_length"]
    keep = d.join(pl.from_pandas(b[cols]), on=cols, how="semi").to_pandas()
    idx = pd.MultiIndex.from_frame(b[cols])
    for name in ["score", "input_tokens", "output_tokens"]:
        z = keep.pivot(index="model", columns=cols, values=name)
        assert np.array_equal(z.loc[s.model, idx], np.stack(s[name]))
        if name != "score":
            assert (keep[name] == 0).sum() == summary["zeros"][name]


@np.errstate(invalid="ignore", divide="ignore")
def check(external=False):
    prefix = "wild_" if external else ""
    base = Path("data/processed")
    raw = Path("data/raw")
    atlas = pd.read_csv("results/" + prefix + "atlas.csv").set_index("panel")
    inventory = json.loads((base / (prefix + "inventory.json")).read_bytes())
    assert len(atlas) == len(inventory) == (1 if external else 8)
    for k, summary in inventory.items():
        t = pd.read_parquet(base / (k + "_items.parquet"))
        s = pd.read_parquet(base / (k + "_scores.parquet"))
        v = np.stack(s.score)
        assert t.item_id.is_unique and s.model.is_unique
        assert (
            v.shape == (summary["models"], summary["items"])
            and v.sum() == summary["n_solved"]
        )
        assert hashlib.sha256(v.tobytes()).hexdigest() == summary["matrix_sha256"]
        assert np.array_equal(v.mean(axis=1), s.accuracy.values)
        if k == "wild":
            check_wild(raw, t, s, summary)
        elif k[:2] == "bc":
            a = pd.read_parquet(raw / s.path.iloc[0]).set_index("Model")
            assert set(s.model) == set(a.index)
            assert np.array_equal(v, a.loc[s.model, t.item_id].values)
            aggregate = pd.read_parquet(raw / (k[:3] + "_results.parquet")).set_index(
                "model"
            )
            published = aggregate.loc[s.model, summary["protocol"]].to_numpy()
            assert np.array_equal(
                s.eligible, np.abs(s.accuracy.values * 100 - published) <= 0.050001
            )
            if k.startswith("bch"):
                full = pd.read_parquet(
                    raw / s.path.iloc[0].replace("bch_", "bcb_")
                ).set_index("Model")
                assert (
                    full.loc[:, t.item_id].values == a.loc[full.index, t.item_id].values
                ).all()
        else:
            for i, row in s.iterrows():
                f = raw / row.path
                if k.startswith("swe"):
                    doc = json.loads(f.read_bytes())
                    solved = (
                        doc["resolved"]
                        if "resolved" in doc
                        else [item for item, d in doc.items() if d["resolved"]]
                    )
                    assert set(t.item_id[v[i] == 1]) == set(solved)
                    if "resolved" not in doc:
                        assert np.array_equal(
                            row.cost, [doc[x]["cost"] for x in t.item_id]
                        )
                        assert np.array_equal(
                            row.api_calls, [doc[x]["api_calls"] for x in t.item_id]
                        )
                elif k == "mmlu":
                    j = 0
                    for p in sorted(f.glob("*.parquet")):
                        obj = pq.ParquetFile(p)
                        field = (
                            "metrics" if "metrics" in obj.schema_arrow.names else "acc"
                        )
                        dt = obj.read(
                            columns=[field, "example", "predictions"], use_threads=False
                        )
                        vals = dt[field].to_pylist()
                        truth = [b["acc"] for b in vals] if field == "metrics" else vals
                        scores = np.partition(
                            np.asarray(dt["predictions"].to_pylist()), 2, axis=1
                        )
                        assert np.array_equal(truth, v[i, j : j + len(dt)])
                        assert np.array_equal(
                            scores[:, 3] - scores[:, 2], row.margin[j : j + len(dt)]
                        )
                        h = [
                            hashlib.sha256(z.encode("utf-8")).hexdigest()
                            for z in dt["example"].to_pylist()
                        ]
                        assert h == t.question_hash.iloc[j : j + len(dt)].tolist()
                        j += len(dt)
                    assert j == len(t)
                else:
                    r = json.loads(f.read_bytes())
                    values = {
                        f"{a}#{b}": z
                        for a, b, z in zip(r["subset"], r["id"], r["results"])
                    }
                    assert len(values) == len(t) and np.array_equal(
                        t.item_id.map(values).values, v[i]
                    )
        x = v[s.eligible].astype("float64")
        assert x.shape == (summary["eligible"], len(t))
        d = atlas.loc[k]
        assert d.models == len(x) and d.n == len(t)
        idx = t.groupby("cluster_id").indices
        size = np.array(list(map(len, idx.values())))
        k0 = len(size)
        n = len(t)
        means = np.array([x[:, g].mean(axis=1) for g in idx.values()])
        # Independent between/within calculations on direct pair contrasts, in small batches.
        ii, jj = np.triu_indices(len(x), 1)
        avg = (size.sum() - (size**2).sum() / n) / (k0 - 1)

        def im(y):
            b = np.zeros(len(y))
            w = np.zeros(len(y))
            for g in idx.values():
                q = y[:, g]
                mu = q.mean(axis=1)
                b += len(g) * (mu - y.mean(axis=1)) ** 2
                w += ((q - mu[:, None]) ** 2).sum(axis=1)
            c = b / (k0 - 1)
            h = w / (n - k0)
            return b, (c - h) / (c + (avg - 1) * h)

        ss, r = im(x)
        # Use total variance identity for speed, preserving direct contrasts between group means.
        pairs = means[:, ii] - means[:, jj]
        b2 = (
            size[:, None] * (pairs - np.average(pairs, weights=size, axis=0)) ** 2
        ).sum(axis=0)
        total = []
        for z in range(0, len(ii), 256):
            total.extend(np.var(x[ii[z : z + 256]] - x[jj[z : z + 256]], axis=1) * n)
        mb = b2 / (k0 - 1)
        mw = (np.asarray(total) - b2) / (n - k0)
        p = (mb - mw) / (mb + (avg - 1) * mw)
        wgt = size @ size / n
        gap = np.diff(np.sort(x.mean(axis=1)))
        mat = np.corrcoef(x)
        expected = {
            "largest": size.max(),
            "smallest": size.min(),
            "clusters": k0,
            "gini": np.abs(size[:, None] - size[None, :]).sum() / (2 * n * k0),
            "ratio": size.max() / size.min(),
            "singletons": (size == 1).sum(),
            "giants_10pct": (size >= n * 0.1).sum(),
            "largest_share": size.max() / n,
            "median_gap": np.median(gap),
            "icc": np.nanmedian(r),
            "pair_icc": np.median(p),
            "icc_p10": np.nanquantile(r, 0.1),
            "icc_p90": np.nanquantile(r, 0.9),
            "pair_icc_p90": np.quantile(p, 0.9),
            "pair_icc_max": p.max(),
            "mean_error_correlation": np.nanmean(mat[ii, jj]),
            "interaction_ratio": np.nanmedian(b2 / (ss[ii] + ss[jj])),
            "interaction_p90": np.nanquantile(b2 / (ss[ii] + ss[jj]), 0.9),
            "kish_clusters": n / wgt,
            "design_effect": 1 + max(0, np.nanmedian(r)) * (wgt - 1),
        }
        expected["n_eff"] = n / expected["design_effect"]
        for name, cols in {
            "group": ["cluster_id", "item_id"],
            "source": ["source_order"],
            "length": ["difficulty_proxy", "item_id"],
            "alphabetic": ["alphabetic", "item_id"],
            "id": ["item_id"],
            "chronological": ["timestamp", "item_id"],
        }.items():
            if cols[0] not in t:
                continue
            ordered = x[:, t.sort_values(cols).index]
            expected["lag1_" + name] = np.nanmedian(
                [np.corrcoef(v[1:], v[:-1])[1, 0] for v in ordered]
            )
        if "library_set" in t:
            counts = t.library_set.explode().value_counts()
            libs = sorted(counts.index, key=lambda ll: (-counts[ll], ll))
            a = [
                sum(1 << (len(libs) - libs.index(ll)) for ll in tags)
                for tags in t.library_set
            ]
            ix = sorted(range(len(a)), key=lambda j: (-a[j], t.item_id[j]))
            expected["lag1_overlap"] = np.nanmedian(
                [np.corrcoef(v[1:], v[:-1])[1, 0] for v in x[:, ix]]
            )
        for name, val in expected.items():
            assert np.isclose(d[name], val, atol=1e-10, rtol=2e-11), (
                k,
                name,
                val,
                d[name],
            )
    print("PASS raw outcomes, keyed alignment, nested panels and atlas")
