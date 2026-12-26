"""Independent reduction of all saved intervention audit outcomes."""

from pathlib import Path
import pandas as pd
import numpy as np


def check():
    frame = pd.read_csv("results/audit_paths.csv").set_index(["panel", "band", "law"])
    assert len(frame) == 36 and frame.index.is_unique
    seen = 0
    for file in sorted(Path("results/state").glob("*.npz")):
        panel, k, law = file.stem.split("-")
        entry = frame.loc[panel, int(k), int(law)]
        n = len(
            pd.read_parquet(
                f"data/processed/{panel}_items.parquet", columns=["item_id"]
            )
        )
        with (
            np.load(file) as src,
            np.load(Path("results/audit_paths") / file.name) as audited,
        ):
            assert audited["seed"] == src["seed"]
            result = audited["result"]
            assert result.shape == (10000, 4)
            assert np.array_equal(result[:, 3], src["info"][:, :, 1].sum(1))
        assert np.isfinite(result).all() and (result >= 0).all()
        assert not result[:, :2].any() and result[:, 2].max() < 1.0e-7
        assert entry.state_errors == entry.hit_errors == 0
        assert entry.paths == len(result) * 3 and entry["items"] == n
        assert entry.writes == result[:, 3].sum()
        assert np.isclose(entry.peak_delta, result[:, 2].max(), rtol=1.0e-10, atol=0.0)
        seen += entry.paths
    assert seen == 1080000
    print("PASS 1080000 independently regenerated intervention paths")


if __name__ == "__main__":
    check()
