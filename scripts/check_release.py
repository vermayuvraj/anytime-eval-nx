"""Verify the released package's stress results, card metadata and offline figure hashes."""

from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np
import pandas as pd


def check_stress():
    root = Path("results/fuzz")
    table = pd.read_csv(root / "package.csv").set_index(["case", "width", "alpha"])
    assert len(table) == 324 and table.index.is_unique
    cases = pd.read_csv(root / "obstruction.csv").case.unique()
    for k, name in enumerate(cases):
        for w in (0, -5, 4000, 1250):
            f = f"{k}-{w}.npz"
            with (
                np.load(root / "package" / f) as pkg,
                np.load(root / "stakes" / f) as ref,
            ):
                g = pkg["truth"]
                assert pkg["seed"] == ref["seed"] == 60000000 + k * 100000
                assert np.array_equal(g, ref["truth"])
                peak = pkg["peak"]
                delta = ref["peak"][:, 3] - peak
                first = pkg["first"]
            assert peak.shape == (20000, 2, 2) and np.isfinite(peak).all()
            assert first.shape == (20000, 2) and np.all((first >= 0) & (first <= 5000))
            assert delta.min() >= -1.0e-8
            null = np.stack([g <= 0, g >= 0], axis=1)
            for level in (0.01, 0.05, 0.10):
                row = table.loc[name, w, level]
                assert row.trials == len(peak) and not row.failed
                threshold = -np.log(level / 2)
                miss = peak[:, :, 1].max(axis=1) >= threshold
                wrong = (null & (peak[:, :, 0] >= threshold)).any(1)
                assert not (wrong & ~miss).any()
                if level == 0.05:
                    assert not ((null & (first > 0)).any(1) & ~miss).any()
                assert miss.mean() <= level + 3 * np.sqrt(
                    level * (1 - level) / len(peak)
                )
                assert np.allclose(
                    [row.miss, row.wrong, row.max_diff],
                    [miss.mean(), wrong.mean(), np.abs(delta).max()],
                    rtol=1.0e-10,
                    atol=1.0e-12,
                )
    print("PASS 324 shipped-kernel cells and their research counterparts")


def check_sources():
    sources = json.loads(Path("docs/source_terms.json").read_bytes())
    inventory = set()
    for key in ["manifest", "external"]:
        for line in Path(f"data/raw/{key}.jsonl").read_bytes().splitlines():
            r = json.loads(line)
            if r["url"].startswith("https://huggingface.co/datasets/"):
                inventory.add((r["url"].split("/resolve/")[0], r["rev"]))
    assert {(x["source"], x["revision"]) for x in sources} == inventory
    assert len(sources) == len(inventory) == 50 and all(r["found"] for r in sources)
    assert sum(x["license"] is not None for x in sources) == 3
    print("PASS 50 pinned dataset-card records")


def check_artifacts():
    receipt = json.loads(Path("logs/release.json").read_bytes())
    assert receipt["seconds"] < 60
    for filename, digest in receipt["figures"].items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == digest
        clone = Path(".cache/release-test") / filename
        if clone.exists():
            assert hashlib.sha256(clone.read_bytes()).hexdigest() == digest
    assert len(receipt["figures"]) == 6
    wheel = Path(receipt["wheel"])
    if wheel.exists():
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == receipt["wheel_sha256"]
        with zipfile.ZipFile(wheel) as z:
            assert z.testzip() is None
            for module in Path("src/anytime_nx").glob("*.py"):
                assert z.read("anytime_nx/" + module.name) == module.read_bytes()
    print("PASS release artifacts and offline reproduction receipt")


def check():
    check_sources()
    check_artifacts()
    check_stress()


if __name__ == "__main__":
    check()
