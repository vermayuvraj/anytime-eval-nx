"""Locate the authors' task-by-model matrices and the alternate SWE schema."""

from fetch_data import batch, meta, known, hfjob, REV, RAW
import json


def main():
    jobs = []
    for suffix, base in [("", "bcb"), ("-hard", "bch")]:
        for kind in ["perf", "domain"]:
            m = meta(f"bigcode/bigcodebench{suffix}-{kind}")
            for f in m["siblings"]:
                if f["rfilename"].endswith(".parquet"):
                    split = f["rfilename"].split("/")[1].split("-")[0]
                    jobs.append(
                        hfjob(m, f, base + "_" + kind + "_" + split + ".parquet")
                    )
    batch(jobs)
    jobs = []
    prev = known()
    for x in json.loads((RAW / "index_verified.json").read_bytes()):
        if "swe_verified/" + x["name"] + ".json" in prev:
            continue
        url = (
            f"https://raw.githubusercontent.com/swe-bench/experiments/{REV}/"
            + x["path"]
            + "/per_instance_details.json"
        )
        jobs.append(dict(path="details/" + x["name"] + ".json", url=url, rev=REV))
    batch(jobs, 6, optional=True)


if __name__ == "__main__":
    main()
