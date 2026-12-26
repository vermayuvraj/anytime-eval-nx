"""Build aligned finite rosters from immutable item logs. No imputation of missing judges."""

from __future__ import annotations
import ast, hashlib, json, yaml
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq, numpy as np
from monitor import Monitor

RAW = Path("data/raw")
OUT = Path("data/processed")
DATASETS = [
    "swe_verified",
    "swe_lite",
    "bcb",
    "bch",
    "bcb_instruct",
    "bch_instruct",
    "mmlu",
    "reward",
]


def raw(path):
    return pd.read_parquet(RAW / (path + ".parquet"))


def read(p):
    return json.loads(p.read_bytes())


def write(df, p):
    df.to_parquet(OUT / (p + ".parquet"), index=False, compression="zstd")


def save(key, items, records, **notes):
    items = items.reset_index(drop=True)
    ids = items.item_id
    assert ids.nunique() == len(items)
    table = (
        pd.DataFrame(records).sort_values("model", kind="stable").reset_index(drop=True)
    )
    m, n = len(table), len(ids)
    x = np.stack(table.score)
    assert x.shape == (m, n) and table.model.is_unique and np.isin(x, [0, 1]).all()
    items["source_order"] = np.arange(n)
    # This field is descriptive only. All online ordering proxies are defined without score.
    items["observed_solve_rate"] = x.mean(axis=0)
    table["accuracy"] = x.mean(axis=1)
    if "eligible" not in table:
        table["eligible"] = True
    write(items, key + "_items")
    write(table, key + "_scores")
    spec = dict(
        models=m,
        eligible=int(table.eligible.sum()),
        items=n,
        unique_outcomes=len(np.unique(x, axis=0)),
        clusters=items.cluster_id.nunique(),
        matrix_sha256=hashlib.sha256(x.astype(np.uint8).tobytes()).hexdigest(),
        n_solved=int(x.sum()),
        accuracy_range=[table.accuracy.min(), table.accuracy.max()],
        **notes,
    )
    print(
        key,
        spec["models"],
        spec["items"],
        spec["clusters"],
        spec["accuracy_range"],
        flush=True,
    )
    return spec


def swe(key):
    d = raw(key)
    ids = d.instance_id.tolist()
    items = pd.DataFrame(
        dict(
            item_id=ids,
            cluster_id=d.repo,
            repo=d.repo,
            timestamp=d.created_at,
            year=d.created_at.str[:4],
            version=d.version.astype(str),
            solution_length=d.patch.str.len(),
            difficulty_proxy=d.problem_statement.str.len(),
            alphabetic=d.instance_id,
        )
    )
    if "difficulty" in d:
        items["difficulty_label"] = d.difficulty
    records = []
    files = list((RAW / key).glob("*.json"))
    if key == "swe_verified":
        files += list((RAW / "details").glob("*.json"))
    n_extra = 0
    discrepancies = {}
    checked = 0
    for f in sorted(files):
        r = read(f)
        extra = {}
        if f.parent.name == "details":
            assert set(ids) == r.keys()
            score = [r[i]["resolved"] for i in ids]
            extra = dict(
                cost=np.array([r[i]["cost"] for i in ids]),
                api_calls=np.array([r[i]["api_calls"] for i in ids]),
            )
            n_extra += 1
        else:
            resolved = set(r["resolved"])
            assert len(resolved) == len(r["resolved"]) and resolved <= set(ids)
            score = [i in resolved for i in ids]
            extra = dict(
                no_generation=len(r["no_generation"]), no_logs=len(r.get("no_logs", []))
            )
        mf = RAW / "metadata" / key.split("_")[1] / (f.stem + ".yaml")
        info = yaml.safe_load(mf.read_bytes()).get("info", {}) if mf.exists() else {}
        if info.get("resolved") is not None:
            rate = float(info["resolved"])
            checked += 1
            if abs(np.mean(score) * 100 - rate) > 0.050001:
                discrepancies[f.stem] = [float(np.mean(score) * 100), rate]
        records.append(
            dict(
                model=f.stem,
                eligible=f.stem not in discrepancies,
                display_name=str(info.get("name", f.stem)),
                date_code=f.stem[:8],
                score=np.asarray(score, dtype=np.uint8),
                path=f.relative_to(RAW).as_posix(),
                **extra,
            )
        )
    return save(
        key,
        items,
        records,
        trajectory_rows=n_extra,
        aggregate_differences_pp=discrepancies,
        checked_rates=checked,
        protocol="resolved over full test roster",
        order_proxy="issue text length",
    )


def bcb(key):
    bench = key[:3]
    split = "instruct" if key.endswith("instruct") else "complete"
    perf = bench + "_perf_" + split
    meta = raw(bench).set_index("task_id")
    lib = meta.libs.map(ast.literal_eval)
    domain = read(RAW / "task2domain.json")
    items = pd.DataFrame(
        dict(
            item_id=meta.index,
            cluster_id=lib.map(lambda x: x[0] if x else "(none)"),
            library_set=lib.map(lambda x: sorted(set(x))),
            domain=[domain[i][0] if domain[i] else "(none)" for i in meta.index],
            domain_set=[sorted(set(domain[i])) for i in meta.index],
            solution_length=meta.canonical_solution.str.len(),
            difficulty_proxy=meta.canonical_solution.str.len(),
            prompt_length=meta[split + "_prompt"].str.len(),
            alphabetic=meta.index,
            version="0.1.4",
        )
    )
    a = raw(perf).set_index("Model")
    assert set(a.columns) == set(meta.index)
    summary = raw(bench + "_results").set_index("model")
    missing = []
    discrepancies = {}
    records = []
    for name, x in a[meta.index].iterrows():
        row = summary.loc[name]
        value = row[split]
        if pd.isna(value):
            missing.append(name)
        elif abs(x.mean() * 100 - value) > 0.050001:
            discrepancies[name] = [float(x.mean() * 100), float(value)]
        records.append(
            dict(
                model=name,
                eligible=name not in discrepancies and name not in missing,
                submission_date=row.date,
                score=x.to_numpy(dtype=np.uint8),
                path=perf + ".parquet",
            )
        )
    return save(
        key,
        items,
        records,
        protocol=split,
        aggregate_missing=missing,
        aggregate_differences_pp=discrepancies,
        order_proxy="canonical solution character length",
    )


def mmlu():
    folders = sorted(f for f in (RAW / "mmlu").iterdir() if f.is_dir())
    ref = None
    records = []
    dropped = {}
    for folder in folders:
        files = sorted(folder.glob("*.parquet"))
        n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
        if n != 14042 or len(files) != 57:
            dropped[folder.name] = n
            continue
        ids = []
        labels = []
        lengths = []
        op = []
        ms = []
        xs = []
        hashes = []
        for f in files:
            t = pq.ParquetFile(f)
            col = "acc" if "acc" in t.schema_arrow.names else "metrics"
            r = t.read(
                columns=["example", col, "predictions"], use_threads=False
            ).to_pydict()
            pred = np.array(r["predictions"])
            assert pred.shape == (t.metadata.num_rows, 4) and np.isfinite(pred).all(), f
            values = r[col] if col == "acc" else [d["acc"] for d in r[col]]
            assert set(values) <= {0, 1}
            v = np.sort(pred, axis=1)
            ms.extend(v[:, 3] - v[:, 2])
            xs.extend(values)
            for i, q in enumerate(r["example"]):
                ids.append(f.stem + "#" + str(i).zfill(4))
                labels.append(f.stem)
                lengths.append(len(q))
                op.append(q[:48])
                hashes.append(hashlib.sha256(q.encode()).hexdigest())
        if ref is None:
            ref = (ids, hashes)
            items = pd.DataFrame(
                dict(
                    item_id=ids,
                    cluster_id=labels,
                    domain=labels,
                    difficulty_proxy=lengths,
                    alphabetic=pd.Series(op).rank(method="first").astype(int),
                    question_hash=hashes,
                )
            )
        assert ref == (ids, hashes), folder.name
        records.append(
            dict(
                model=folder.name,
                score=np.array(xs, dtype=np.uint8),
                margin=np.array(ms, dtype=float),
                path=folder.relative_to(RAW).as_posix(),
            )
        )
    return save(
        "mmlu",
        items,
        records,
        excluded_incomplete=dropped,
        protocol="archived five-shot MMLU",
        margin="largest prediction score minus second largest within row",
        order_proxy="question and answer option text length",
        repeated_text_rows=int(items.duplicated(["domain", "question_hash"]).sum()),
    )


def reward():
    t = raw("reward_items")
    idx = list(zip(t.id, t.subset))
    assert len(idx) == len(set(idx))
    items = pd.DataFrame(
        dict(
            item_id=[s + "#" + str(i) for i, s in idx],
            cluster_id=t.subset,
            domain=t.subset,
            difficulty_proxy=t.prompt.str.len(),
            solution_length=t.chosen.str.len() + t.rejected.str.len(),
            alphabetic=t.prompt.rank(method="first").astype(int),
            chosen_model=t.chosen_model,
            rejected_model=t.rejected_model,
        )
    )
    dropped = {}
    records = []
    n_score = 0
    for f in sorted((RAW / "reward").glob("*.json")):
        r = read(f)
        ix = list(zip(r.get("id", []), r["subset"]))
        if len(ix) != len(idx) or set(ix) != set(idx):
            dropped[f.stem] = "no complete (id, subset) key"
            continue
        if not set(r["results"]) <= {0, 1}:
            dropped[f.stem] = "non-binary ties"
            continue
        if f.stem == "my_model__":
            dropped[f.stem] = "unnamed model"
            continue
        loc = {j: i for i, j in enumerate(ix)}
        take = np.array([loc[j] for j in idx])
        x = np.asarray(r["results"])[take]
        margin = None
        if "scores_chosen" in r:
            m = np.asarray(r["scores_chosen"], dtype=float) - np.asarray(
                r["scores_rejected"], dtype=float
            )
            if m.ndim == 1 and np.isfinite(m).all():
                margin = m[take]
                n_score += 1
        records.append(
            dict(
                model=f.stem,
                score=x.astype(np.uint8),
                margin=margin,
                path=f.relative_to(RAW).as_posix(),
            )
        )
    return save(
        "reward",
        items,
        records,
        excluded=dropped,
        margin_rows=n_score,
        protocol="filtered, binary keyed judgments",
        order_proxy="prompt text length",
        margin="chosen minus rejected as released, scales vary",
    )


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    summary = {
        k: swe(k)
        if k.startswith("swe")
        else bcb(k)
        if k.startswith("bc")
        else mmlu()
        if k == "mmlu"
        else reward()
        for k in DATASETS
    }
    (OUT / "inventory.json").write_text(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    with Monitor("ingest"):
        main()
