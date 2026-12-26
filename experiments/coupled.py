"""Replay the exact FIFO schedules with a coupled uniform cache order."""

from pathlib import Path
import pandas as pd
import numpy as np
from experiments.retirement import ROOT, METHODS, MS, ALPHAS, LAWS, inputs, many
from scripts.monitor import Monitor

DEST = Path("results/coupled")


def run():
    DEST.mkdir(exist_ok=True)
    x, p = inputs("swe_lite")
    many(x, p, 1, 3, 2, True)
    rows = []
    for panel in (
        "reward",
        "swe_verified",
        "swe_lite",
        "bcb",
        "bch",
        "bcb_instruct",
        "bch_instruct",
        "swe_cost",
        "wild",
        "mmlu",
    ):
        x, p = inputs(panel)
        blocks = []
        for block in range(4):
            file = f"{panel}-{block}.npz"
            dest = DEST / file
            with np.load(ROOT / file) as ref:
                seed = int(ref["seed"])
                if not dest.exists():
                    with Monitor("coupled-" + panel + "-" + str(block)):
                        a, ids, cost, order, hits = many(x, p, seed, 2500, 3, True)
                    assert np.array_equal(ids, ref["labels"])
                    assert np.array_equal(order[:, 3:5], ref["example_orders"][:, 3:5])
                    assert np.array_equal(a[:, 3:5, 0], ref["data"][:, 3:5, 0])
                    assert np.array_equal(a[:, 3:5, 5:], ref["data"][:, 3:5, 5:])
                    np.savez_compressed(
                        dest,
                        seed=seed,
                        data=a[:, 3:5, 2:5],
                        spent=cost[:, 3:5, 2:5],
                        order=order[:, :2],
                        hits=hits[:, 3:5, 2:5],
                    )
                with np.load(dest) as out:
                    assert out["seed"] == seed
                    blocks.append((out["data"], out["spent"], ref["data"][:, 3:5, 0]))
        result, spent, nx = [np.concatenate(part) for part in zip(*blocks, strict=True)]
        n = x.shape[1]
        for k in range(2):
            for u in range(3):
                for i, m in enumerate(MS):
                    for j, level in enumerate(ALPHAS):
                        a = result[:, k, u, i, j]
                        b = nx[:, k, i, j]
                        risk = (a[:, 0] <= n).mean()
                        assert risk <= level + 3 * np.sqrt(level * (1 - level) / len(a))
                        saved = (1 - a[:, 9] / (m * n)) * (a[:, 5] == 0)
                        base = (1 - b[:, 9] / (m * n)) * (b[:, 5] == 0)
                        diff = base - saved
                        row = dict(
                            panel=panel,
                            law=LAWS[k + 3],
                            m=m,
                            alpha=level,
                            method=METHODS[u + 2],
                            trials=len(a),
                            fwer=risk,
                            retire_error=a[:, 5].mean(),
                            clean_saved=saved.mean(),
                            median_saved=np.median(1 - a[:, 9] / (m * n)),
                            nx_gain=diff.mean(),
                            gain_se=diff.std(ddof=1) / np.sqrt(len(a)),
                        )
                        for q, name in enumerate(
                            ("cost", "api_calls")
                            if panel == "swe_cost"
                            else ("input_tokens", "output_tokens")
                        ):
                            if q < spent.shape[-1]:
                                row[name] = (
                                    (1 - spent[:, k, u, i, j, q]) * (a[:, 5] == 0)
                                ).mean()
                        rows.append(row)
        frame = pd.DataFrame(rows)
        frame.to_csv(DEST.with_suffix(".csv"), index=False, float_format="%.12g")
        print(
            panel,
            frame.query("m==20 and alpha==.05 and panel==@panel")[
                ["law", "method", "clean_saved", "nx_gain"]
            ].to_string(index=False),
        )
        del blocks, result, spent, nx


if __name__ == "__main__":
    run()
