"""Execute the WILD roster specification committed before fetching responses."""

import hashlib, json
import polars as pl
import numpy as np
from prepare import save, RAW, OUT
from monitor import Monitor
from audit_datasets import main as diagnose


def build():
    keys = ["task", "subtask", "item_id"]
    d = pl.read_parquet(RAW / "wild/data.parquet")
    q = pl.read_parquet(RAW / "wild/items.parquet").select(
        *keys, pl.col("question").str.len_chars().alias("length")
    )
    m = d["model"].n_unique()
    assert d["score"].is_in([0, 1]).all() and q.select(keys).n_unique() == len(q)
    r = d.group_by(keys).agg(pl.len(), pl.col("model").n_unique().alias("m"))
    ok = r.filter((pl.col("m") == m) & (pl.col("len") == m))
    ro = ok.filter(pl.col("task") != "mmlu").select(keys)
    hashes = [
        hashlib.sha256(("nx1|" + "|".join(z)).encode("utf8")).hexdigest()
        for z in ro.iter_rows()
    ]
    t = (
        ro.with_columns(h=pl.Series(hashes))
        .sort("h")
        .group_by("task", maintain_order=True)
        .head(256)
        .sort(keys)
    )
    t = t.join(q, on=keys, how="left").sort(keys)
    d = d.join(t.select(keys), on=keys, how="inner").sort(["model"] + keys)
    n = len(t)
    assert len(d) == m * n
    items = t.to_pandas()
    items["key"] = items.item_id
    items["item_id"] = items.task + "|" + items.subtask + "|" + items.key
    items["cluster_id"] = items.task
    items["domain"] = items.task + "|" + items.subtask
    items["difficulty_proxy"] = items.length.fillna(-1).astype(int)
    items["alphabetic"] = items.item_id
    records = []

    def field(name, k, typ):
        return d[name].slice(k * n, n).to_numpy().astype(typ)

    for k, model in enumerate(sorted(d["model"].unique())):
        assert (d["model"].slice(k * n, n) == model).all()
        assert d.slice(k * n, n).select(keys).equals(t.select(keys))
        records.append(
            dict(
                model=model,
                path="wild/data.parquet",
                score=field("score", k, np.uint8),
                input_tokens=field("input_tokens", k, np.int64),
                output_tokens=field("output_tokens", k, np.int64),
            )
        )
    spec = save(
        "wild",
        items,
        records,
        distinct_keys=len(r),
        duplicate_keys=int((r["len"] > r["m"]).sum()),
        incomplete_keys=int((r["m"] < m).sum()),
        clean_keys=len(ok),
        without_mmlu=len(ro),
        no_length=int(items.length.isna().sum()),
        task_size=items.task.value_counts().to_dict(),
        zeros={f: int((d[f] == 0).sum()) for f in ["input_tokens", "output_tokens"]},
    )
    print(spec)
    (OUT / "wild_inventory.json").write_text(
        json.dumps({"wild": spec}, indent=2) + "\n"
    )


if __name__ == "__main__":
    with Monitor("wild-build"):
        build()
        diagnose(["wild"], "wild_")
