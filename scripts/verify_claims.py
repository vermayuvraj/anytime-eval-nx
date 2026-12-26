"""Independent audit entry point. Never import estimation code or read stdout as evidence."""

from __future__ import annotations
import hashlib, json, stat
from collections import Counter
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq


def require(test, message):
    if not test:
        raise AssertionError(message)


def read(p):
    return json.loads(Path(p).read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hardware():
    h = read("logs/hardware.json")
    rr = h["traces"]
    k = [16, 20, 24, 26, 28]
    require(Counter(r["workers"] for r in rr) == Counter(k * 3), "missing CPU traces")
    for w in k:
        same = [r for r in rr if r["workers"] == w]
        require(
            np.median([r["rate"] for r in same]) == h["rates"][str(w)],
            "median mismatch",
        )
        require(
            all(
                r["success"] and r["peak_ram_gb"] <= 22 and r["samples"] > 0
                for r in same
            ),
            "resources",
        )
    require(len(set(r["sum"] for r in rr)) == 1, "worker dependence")
    require(
        h["workers"] == max([24, 26], key=lambda w: h["rates"][str(w)]), "worker choice"
    )
    print("PASS hardware", h["workers"], "workers")


def sources():
    raw = Path("data/raw")
    rows = [json.loads(s) for s in (raw / "manifest.jsonl").read_bytes().splitlines()]
    rows += [json.loads(s) for s in (raw / "metadata.jsonl").read_bytes().splitlines()]
    rows += [json.loads(s) for s in (raw / "external.jsonl").read_bytes().splitlines()]
    paths = {x["path"] for x in rows}
    require(len(paths) == len(rows), "duplicate manifest path")
    for x in rows:
        path = raw / x["path"]
        require(path.resolve().is_relative_to(raw.resolve()), "unsafe path")
        require(x["rev"] in x["url"] and len(x["rev"]) == 40, "unpinned source")
        require(
            path.stat().st_size == x["bytes"] and digest(path) == x["sha256"],
            f"bad digest {path}",
        )
        require(not path.stat().st_mode & stat.S_IWUSR, f"mutable file {path}")
        if path.suffix == ".yaml":
            n = len(path.read_bytes().splitlines())
        elif path.suffix == ".json":
            obj = read(path)
            if isinstance(obj, dict) and isinstance(obj.get("results"), list):
                n = len(obj["results"])
            elif isinstance(obj, dict) and "resolved" in obj:
                n = len(obj["resolved"])
            else:
                n = len(obj)
        else:
            n = pq.ParquetFile(path).metadata.num_rows
        require(n == x["rows"], f"bad rows {path}")
    if Path("logs/sources_locked.json").exists():
        conf = read("logs/sources_locked.json")
        require(
            conf["metadata_sha256"] == digest(raw / "metadata.jsonl"), "metadata lock"
        )
        require(
            conf["files"] + conf["metadata_files"] + conf["external_files"] == len(rows)
            and conf["bytes"] + conf["metadata_bytes"] + conf["external_bytes"]
            == sum(x["bytes"] for x in rows),
            "file totals",
        )
        require(
            conf["external_sha256"] == digest(raw / "external.jsonl"), "external lock"
        )
        require(conf["manifest_sha256"] == digest(raw / "manifest.jsonl"), "raw lock")
        require(
            paths
            == {
                p.relative_to(raw).as_posix()
                for p in raw.rglob("*")
                if p.is_file()
                and p.name
                not in (
                    "manifest.jsonl",
                    "metadata.jsonl",
                    "external.jsonl",
                    "README.md",
                )
            },
            "inventory mismatch",
        )
    print("PASS", len(rows), "pinned files", sum(r["bytes"] for r in rows), "bytes")


def home():
    a = np.load("results/home.npz", allow_pickle=False)
    v = a["evidence"]
    s = read("results/home.json")
    require(
        v.shape == (40000, 18, 3) and np.isfinite(v).all() and np.all(v >= 0),
        "home paths",
    )
    require(len(s) == 18 and len(set(a["labels"])) == 18, "home methods")
    for j, alpha in enumerate(a["alphas"]):
        tol = 3 * np.sqrt(alpha * (1 - alpha) / len(v))
        for k, name in enumerate(a["labels"]):
            rate = np.count_nonzero(v[:, k, j] >= 1.0 / alpha) / len(v)
            require(rate == s[name][str(alpha)], f"home mismatch {name}")
            require(rate <= alpha + tol, f"home control {name} at {alpha}")
    print("PASS 54 calibration cells")


def main():
    if not __debug__:
        raise RuntimeError("Verification requires assertions enabled")
    hardware()
    sources()
    from check_data import check

    check()
    home()
    from check_census import check as verify_census

    verify_census()
    from check_replay import check as verify_replay

    verify_replay()
    from check_family import check as verify_family

    verify_family()
    check(external=True)
    verify_replay(external=True)
    verify_family(external=True)
    from check_obstruction import check as verify_obstruction

    verify_obstruction()
    from check_terminal import check as verify_terminal

    verify_terminal()
    from check_sharp import check as verify_sharp

    verify_sharp()
    from check_stakes import check as verify_stakes
    from check_probe import check as verify_probe
    from check_controls import check as verify_controls

    verify_stakes()
    verify_probe()
    verify_controls()
    verify_probe(external=True)
    from check_paired import check as verify_paired

    verify_paired()
    from check_graph_stress import check as verify_graph

    verify_graph()
    from check_retirement import check as verify_rosters

    verify_rosters()
    from check_coupling import check as verify_coupling

    verify_coupling()
    from check_figure2 import check as verify_figure2

    verify_figure2()
    from check_timelines import check as verify_timelines

    verify_timelines()
    from check_phase import check as verify_phase

    verify_phase()
    from check_state import check as verify_state

    verify_state()
    from check_graph_scale import check as verify_scale

    verify_scale()
    with np.load("results/package_bench.npz") as data:
        times = data["times"]
        first = data["first"]
        truth = data["truth"]
        result = read("results/package_bench.json")
        assert first.shape == (4, 20, 20) and np.all(first == first[0])
        assert np.all((first[0] > 0) == (truth[:, None] > truth[None, :]))
        assert result["items"] == 100000 and result["systems"] == 20
        assert result["first_seconds"] == times[0] and result[
            "warm_seconds"
        ] == np.median(times[1:])
        assert result["warm_runs"] == times[1:].tolist()
        print("PASS package timing and full-table decisions")
    from check_publication import check as verify_publication

    verify_publication()
    from check_release import check as verify_release

    verify_release()
    from check_paths import check as verify_paths

    verify_paths()


if __name__ == "__main__":
    main()
