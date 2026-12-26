"""Compare the small offline plot inputs against every saved first-hit record."""

import numpy as np
import pandas as pd


def check():
    data = pd.read_csv("results/figure2_counts.csv")
    assert list(data) == ["1", "2", "5", "6"]
    for k in data:
        with np.load(f"results/replay/reward-0-{k}.npz") as f:
            n = int(f["n"])
            signs = f["stats"][:, int(k == "6")]
            a, b = f["hit"][:, 0, 1, :].T
            left = np.where((signs <= 0) & (a != 0), a, n + 1)
            right = np.where((signs >= 0) & (b != 0), b, n + 1)
            count = np.zeros(n + 2, np.int64)
            np.add.at(count, np.minimum(left, right), 1)
            assert np.array_equal(count, data[k]) and count.sum() == 10000
    print("PASS 40000 first-hit records for offline Figure 2")


if __name__ == "__main__":
    check()
