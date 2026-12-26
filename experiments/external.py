"""Execute the WILD comparison without choosing a subset by performance."""

from pathlib import Path
import numpy as np, pandas as pd
from scripts.monitor import Monitor
from scripts.panels import load
from experiments import family, replay
from experiments.streams import setup, sets, available, NREP

DEST = Path("results/external")


def run():
    x, g, mo, tags = setup("wild")
    t, _, _ = load("wild")
    (DEST / "family").mkdir(parents=True, exist_ok=True)
    (DEST / "replay").mkdir(parents=True, exist_ok=True)
    family.families(x, g, mo, tags, 1, 4, 3)
    rows = []
    for k in [9, 1, 2, 3, 0, 5, 6, 10]:
        for restricted in [False, True] if k in (1, 9) else [False]:
            keep = (
                (t.task != "bigcodebench").to_numpy()
                if restricted
                else np.ones(len(g), bool)
            )
            key = "wild25" if restricted else "wild"
            seed = 26000000 + 1000000 * restricted + 30000 * k
            path = DEST / "family" / f"{key}-{k}.npz"
            n = int(keep.sum())
            if not path.exists():
                with Monitor(f"wild-families-{key}-{k}"):
                    records, labels = family.families(
                        np.ascontiguousarray(x[:, keep]),
                        g[keep],
                        mo[keep],
                        tags[keep],
                        k,
                        NREP,
                        seed,
                    )
                np.savez_compressed(
                    path,
                    records=records,
                    labels=labels,
                    seed=seed,
                    n=n,
                    fields=family.FIELDS,
                )
            else:
                with np.load(path) as d:
                    records = d["records"]
                    assert d["seed"] == seed and d["n"] == n
            out = family.table(key, family.LAWS[k], n, records)
            print(key, k, out[-2], flush=True)
            rows.extend(out)
            pd.DataFrame(rows).to_csv(
                DEST / "family.csv", index=False, float_format="%.12g"
            )
    records = []
    n = len(g)
    cut = replay.fixed_cut(n)
    replay.simulate(x, g, mo, tags, sets(x, 0), 0, 1, cut, 10, 3)
    with Monitor("wild-pairs"):
        for mode in range(3):
            pairs = sets(x, mode)
            for regime in available("wild"):
                seed = 28000000 + mode * 200000 + regime * 20000
                path = DEST / "replay" / f"wild-{mode}-{regime}.npz"
                if not path.exists():
                    h, s = replay.simulate(
                        x, g, mo, tags, pairs, mode, regime, cut, NREP, seed
                    )
                    np.savez_compressed(
                        path,
                        hit=h.astype(np.uint16),
                        stats=s,
                        seed=seed,
                        n=n,
                        pairs=pairs,
                    )
                else:
                    with np.load(path) as d:
                        h = d["hit"]
                        s = d["stats"]
                        assert d["seed"] == seed and len(s) == NREP
                records.extend(replay.summarize("wild", mode, regime, h, s, n))
        pd.DataFrame(records).to_csv(
            DEST / "replay.csv", index=False, float_format="%.12g"
        )


if __name__ == "__main__":
    run()
