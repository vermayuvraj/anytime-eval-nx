"""Common panel readers. No ordering uses a held-out score."""

from pathlib import Path
import pandas as pd
import numpy as np

OUT = Path("data/processed")
NAMES = {
    "swe_verified": "SWE Verified",
    "swe_lite": "SWE Lite",
    "bcb": "BigCode Full",
    "bch": "BigCode Hard",
    "bcb_instruct": "Full Instruct",
    "bch_instruct": "Hard Instruct",
    "mmlu": "MMLU",
    "reward": "RewardBench",
}

ALL = {**NAMES, "wild": "WILD"}


def load(key, all_rows=False):
    items = pd.read_parquet(OUT / (key + "_items.parquet"))
    scores = pd.read_parquet(OUT / (key + "_scores.parquet"))
    if not all_rows and "eligible" in scores:
        scores = scores[scores.eligible].reset_index(drop=True)
    return items, scores, np.stack(scores.score).astype(np.int8)


def orders(items):
    def arg(*cols):
        return items.sort_values(list(cols), kind="stable").index.to_numpy(
            dtype=np.int64
        )

    out = {
        "source": np.arange(len(items)),
        "alphabetic": arg("alphabetic", "item_id"),
        "group": arg("cluster_id", "item_id"),
        "length": arg("difficulty_proxy", "item_id"),
        "id": arg("item_id"),
    }
    if "timestamp" in items:
        out["chronological"] = arg("timestamp", "item_id")
    if "library_set" in items:
        freq = items.library_set.explode().value_counts()
        # Lexicographic sweep on libraries ordered from most to least frequent.
        idx = sorted(freq.index, key=lambda x: (-freq[x], x))
        masks = [
            tuple(0 if lib in set(libs) else 1 for lib in idx)
            for libs in items.library_set
        ]
        out["overlap"] = np.array(
            sorted(range(len(items)), key=lambda i: (masks[i], items.item_id.iloc[i]))
        )
    return out


def groups(items):
    out = {"primary": items.cluster_id.to_numpy()}
    for name in ["year", "domain", "version", "chosen_model"]:
        if (
            name in items
            and not items[name].equals(items.cluster_id)
            and 1 < items[name].nunique() < len(items)
        ):
            out[name] = items[name].fillna("unknown").to_numpy()
    if "library_set" in items:
        out["library_set"] = items.library_set.map(lambda r: "|".join(r)).to_numpy()
    if "solution_length" in items:
        out["solution_decile"] = pd.qcut(
            items.solution_length, 10, labels=False, duplicates="drop"
        ).to_numpy()
    return out
