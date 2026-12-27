"""Compare saved or regenerated artifacts to the published results using Python 3.10+."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_files(folder: Path, expected: dict[str, str], label: str) -> bool:
    missing = []
    different = []
    for name, digest in expected.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder):
            raise ValueError(f"Unexpected path outside the selected checkout: {name}")
        if not path.is_file():
            missing.append(name)
        elif sha256(path) != digest:
            different.append(name)
    count = len(expected) - len(different) - len(missing)
    print(f"{label}: {count:,} of {len(expected):,} files match exactly.")
    for title, files in (("Missing", missing), ("Different bytes", different)):
        if files:
            print(f"{title} ({len(files)}): {', '.join(files[:6])}", file=sys.stderr)
    return not missing and not different


def compare(folder: Path, full: bool) -> bool:
    record = json.loads((ROOT / "docs/reproduction.json").read_bytes())
    audit = record["comparison"]
    print("Comparing with public revision", record["tested_revision"])
    report = json.loads((folder / "results/headline.json").read_bytes())
    stats = {
        k: v
        for k, v in report["numbers"].items()
        if k not in {"FirstRuntime", "Runtime"}
    }
    rows = report["rows"]
    payload = json.dumps([stats, rows], sort_keys=True, separators=(",", ":")).encode(
        "ascii"
    )
    ok = (
        hashlib.sha256(payload).hexdigest() == audit["stable_headlines_and_rows_sha256"]
    )
    if ok:
        print(f"{len(stats)} non-timing estimates and {len(rows)} panel rows match.")
    else:
        print("Reported estimates or panel rows differ.", file=sys.stderr)
    png = json.loads((ROOT / "logs/release.json").read_bytes())["figures"]
    if len(png) != audit["png_equal_bytes"]:
        raise ValueError("Inconsistent figure inventory")
    images_ok = check_files(folder, png, "PNG figures")
    if not full:
        return ok and images_ok
    listing = ROOT / "docs/result_files.sha256"
    if sha256(listing) != audit["file_list_sha256"]:
        raise ValueError("The result-file manifest differs from the release record")
    expected = {}
    for row in listing.read_text(encoding="ascii").splitlines():
        digest, name = row.split("  ", 1)
        if name in expected or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Invalid or duplicate manifest entry")
        expected[name] = digest
    if len(expected) != audit["parquet_equal_bytes"] + audit["npz_equal_bytes"]:
        raise ValueError("The file count differs from the release record")
    full_ok = check_files(folder, expected, "Matrices and simulations")
    return ok and images_ok and full_ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Output checkout, defaulting to the project root",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also compare the matrices and simulation archives produced by reproduce_all.py --full",
    )
    args = parser.parse_args()
    try:
        matched = compare(args.root.resolve(), args.full)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Comparison could not run: {exc}\n")
    if not matched:
        parser.exit(
            1,
            "Inspect the differences. Package versions and output formats can affect byte comparisons.\n",
        )


if __name__ == "__main__":
    main()
