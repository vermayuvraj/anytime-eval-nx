"""Pin public data once. Replay exactly from the manifest with --restore."""

from __future__ import annotations
import argparse, concurrent.futures as cf, hashlib, json, pathlib, stat, threading, time
from urllib.parse import quote
import requests
import pyarrow.parquet as pq

RAW = pathlib.Path("data/raw")
MAN = RAW / "manifest.jsonl"
LOG = pathlib.Path("logs")
HF = "https://huggingface.co"
GH = "https://api.github.com/repos/swe-bench/experiments"
REV = "40f164d5b8f1d249bf95a6df8b74b577fd8e519d"
LOCK = threading.Lock()
HTTP = threading.local()


def fetch(url):
    if not hasattr(HTTP, "s"):
        HTTP.s = requests.Session()
        HTTP.s.trust_env = False
    for k in range(6):
        try:
            r = HTTP.s.get(url, timeout=(15, 90))
            if r.status_code in (401, 403, 404):
                r.raise_for_status()
            if r.status_code == 429:
                time.sleep(1 + int(r.headers.get("Retry-After", 30)))
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            if k == 5 or (
                e.response is not None and e.response.status_code in (401, 403, 404)
            ):
                raise
            time.sleep(2**k)


def known():
    return (
        {x["path"]: x for x in map(json.loads, MAN.read_text().splitlines())}
        if MAN.exists()
        else {}
    )


def meta(name, rev=""):
    v = json.loads(
        fetch(
            f"{HF}/api/datasets/{name}"
            + ("/revision/" + rev if rev else "")
            + "?blobs=true"
        )
    )
    if v.get("gated") or v.get("private"):
        raise PermissionError(name)
    return v


def hfjob(m, f, path):
    return dict(
        path=path,
        url=f"{HF}/datasets/{m['id']}/resolve/{m['sha']}/"
        + quote(f["rfilename"], safe="/"),
        rev=m["sha"],
        bytes=f.get("size"),
        sha256=f.get("lfs", {}).get("sha256"),
    )


def download(job):
    path = RAW / job["path"]
    path.parent.mkdir(exist_ok=True, parents=True)
    b = path.read_bytes() if path.exists() else fetch(job["url"])
    h = hashlib.sha256(b).hexdigest()
    if job.get("sha256") and h != job["sha256"]:
        raise ValueError("sha256: " + job["path"])
    if job.get("bytes") and len(b) != job["bytes"]:
        raise ValueError("bytes: " + job["path"])
    if path.suffix == ".parquet":
        import io

        n = pq.ParquetFile(io.BytesIO(b)).metadata.num_rows
    else:
        a = json.loads(b)
        n = (
            len(a["results"])
            if "results" in a and isinstance(a["results"], list)
            else len(a["resolved"])
            if "resolved" in a
            else len(a)
        )
    if job.get("rows") is not None and n != job["rows"]:
        raise ValueError("row count: " + job["path"])
    if not path.exists():
        with path.open("xb") as out:
            out.write(b)
        path.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    return dict(job, bytes=len(b), sha256=h, rows=n)


def batch(jobs, workers=6, optional=False):
    prev = known()
    jobs = [prev.get(j["path"], j) for j in jobs]
    assert len(set(j["path"] for j in jobs)) == len(jobs)
    errors = []
    with cf.ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(download, j): j for j in jobs}
        for i, fut in enumerate(cf.as_completed(futures)):
            j = futures[fut]
            try:
                entry = fut.result()
                if entry["path"] not in prev:
                    with MAN.open("a", encoding="utf8") as fp:
                        fp.write(json.dumps(entry, sort_keys=True) + "\n")
            except Exception as e:
                errors.append(dict(j, reason=str(e)[:220]))
                print("skip", j["path"], str(e)[:110], flush=True)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print("checked", i + 1, "/", len(jobs), flush=True)
    if errors:
        with (LOG / "fetch_errors.jsonl").open("a") as fp:
            for e in errors:
                fp.write(json.dumps(e) + "\n")
        if not optional:
            raise RuntimeError(
                f"{len(errors)} unavailable, inspect logs/fetch_errors.jsonl"
            )


def initial():
    jobs = []
    for name, split, dst in [
        ("princeton-nlp/SWE-bench_Verified", "test", "swe_verified"),
        ("princeton-nlp/SWE-bench_Lite", "test", "swe_lite"),
        ("bigcode/bigcodebench", "v0.1.4", "bcb"),
        ("bigcode/bigcodebench-hard", "v0.1.4", "bch"),
        ("bigcode/bigcodebench-results", "train", "bcb_results"),
        ("bigcode/bigcodebench-hard-results", "train", "bch_results"),
        ("bigcode/bigcodebench-solve-rate", "complete", "bcb_rates"),
        ("bigcode/bigcodebench-hard-solve-rate", "complete", "bch_rates"),
    ]:
        m = meta(name)
        (f,) = [
            x for x in m["siblings"] if x["rfilename"].startswith("data/" + split + "-")
        ]
        jobs.append(hfjob(m, f, dst + ".parquet"))
    batch(jobs)
    jobs = []
    for s in ["verified", "lite"]:
        src = f"{GH}/contents/evaluation/{s}?ref={REV}"
        idx = download(dict(path="index_" + s + ".json", url=src, rev=REV))
        if idx["path"] not in known():
            with MAN.open("a") as fp:
                fp.write(json.dumps(idx, sort_keys=True) + "\n")
        for x in json.loads((RAW / idx["path"]).read_bytes()):
            if x["type"] != "dir":
                continue
            url = (
                f"https://raw.githubusercontent.com/swe-bench/experiments/{REV}/"
                + quote(x["path"], safe="/")
                + "/results/results.json"
            )
            jobs.append(
                dict(path="swe_" + s + "/" + x["name"] + ".json", url=url, rev=REV)
            )
    batch(jobs, 8, optional=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args()
    RAW.mkdir(exist_ok=True, parents=True)
    LOG.mkdir(exist_ok=True)
    if args.restore:
        if not known():
            raise FileNotFoundError(MAN)
        batch(list(known().values()))
    else:
        initial()
