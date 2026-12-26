"""Additional immutable cross-check against the SWE team's displayed resolution rates."""

import json, stat, hashlib, concurrent.futures as cf, pathlib
import yaml
from fetch_data import RAW, REV, fetch

MAN2 = RAW / "metadata.jsonl"


def download(x):
    f = RAW / x["path"]
    f.parent.mkdir(parents=True, exist_ok=True)
    b = f.read_bytes() if f.exists() else fetch(x["url"])
    sha = hashlib.sha256(b).hexdigest()
    if x.get("sha256") and x["sha256"] != sha:
        raise ValueError(x["path"])
    if not f.exists():
        with f.open("xb") as out:
            out.write(b)
        f.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    return dict(x, sha256=sha, bytes=len(b), rows=len(b.splitlines()))


def run():
    jobs = []
    restore = MAN2.exists()
    if restore:
        jobs = [json.loads(b) for b in MAN2.read_bytes().splitlines()]
    else:
        for s in ["verified", "lite"]:
            for x in json.loads((RAW / f"index_{s}.json").read_bytes()):
                if x["type"] != "dir":
                    continue
                jobs.append(
                    dict(
                        path="metadata/" + s + "/" + x["name"] + ".yaml",
                        url=f"https://raw.githubusercontent.com/swe-bench/experiments/{REV}/"
                        + x["path"]
                        + "/metadata.yaml",
                        rev=REV,
                    )
                )
    entries = []
    failures = []
    with cf.ThreadPoolExecutor(6) as p:
        futs = {p.submit(download, j): j for j in jobs}
        for f in cf.as_completed(futs):
            try:
                entries.append(f.result())
            except Exception as e:
                if restore:
                    raise
                failures.append(dict(futs[f], reason=str(e)))
    if not restore:
        with MAN2.open("xb") as out:
            for x in sorted(entries, key=lambda x: x["path"]):
                out.write((json.dumps(x, sort_keys=True) + "\n").encode())
        MAN2.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
        pathlib.Path("logs/metadata_gaps.json").write_text(
            json.dumps(failures, indent=2)
        )
    print("SWE metadata", len(entries), "missing", len(failures))
    for j in entries:
        try:
            yaml.safe_load((RAW / j["path"]).read_bytes())
        except yaml.YAMLError:
            print("YAML parse error", j["path"])


if __name__ == "__main__":
    run()
