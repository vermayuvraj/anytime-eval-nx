"""Add the fixed WILD release to the immutable raw inventory."""

from fetch_data import meta, hfjob, download, RAW
import stat, json, hashlib

REV = "fe90808058cbfe6748ce6d17f1af8e3bc087a681"
p = RAW / "external.jsonl"
if __name__ == "__main__":
    if p.exists():
        for x in map(json.loads, p.read_bytes().splitlines()):
            assert download(x) == x
    else:
        m = meta("kensho/WILD", REV)
        print([(s["rfilename"], s.get("size")) for s in m["siblings"]], flush=True)
        jobs = []
        for f in ["data.parquet", "items.parquet"]:
            (s,) = [s for s in m["siblings"] if s["rfilename"] == f]
            j = hfjob(m, s, "wild/" + f)
            assert j["sha256"] and j["rev"] == REV
            jobs.append(download(j))
            print(jobs[-1], flush=True)
        with p.open("xb") as h:
            h.writelines((json.dumps(j, sort_keys=True) + "\n").encode() for j in jobs)
        p.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    print("manifest", hashlib.sha256(p.read_bytes()).hexdigest())
