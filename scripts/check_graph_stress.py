"""Blind comparison of all graph endpoints and cross-method logical implications."""

from pathlib import Path

import numpy as np
import pandas as pd


def check():
    base = Path("results/fuzz")
    cases = pd.read_csv(base / "obstruction.csv").case.unique()
    names = (
        "envelope direct shortcut cut path holm static_envelope "
        "fdp_first fdp_last fdp_peak bh_any bh_share"
    ).split()
    frame = pd.read_csv(base / "graph.csv").set_index(["case", "width", "alpha"])
    assert frame.index.is_unique and len(frame) == 243 and len(cases) == 27
    for k, name in enumerate(cases):
        for width in (0, -5, 4000):
            fn = f"{k}-{width}.npz"
            with (
                np.load(base / "graph" / fn) as a,
                np.load(base / "graph_all" / fn) as b,
            ):
                assert a["seed"] == b["seed"] == 80000000 + 100000 * k
                assert list(a["fields"]) == names == list(b["fields"])
                values = a["metrics"]
                assert values.shape == (20000, 3, 12) and np.array_equal(
                    values, b["metrics"]
                )
            assert (values >= 0).all() and (values <= 1).all()
            discrete = values[:, :, [0, 1, 2, 3, 4, 5, 6, 10]]
            assert np.array_equal(discrete, np.rint(discrete))
            assert (np.diff(discrete, axis=1) >= 0).all()
            for lower, upper in (
                (1, 2),
                (2, 3),
                (2, 4),
                (3, 0),
                (4, 0),
                (5, 6),
                (7, 9),
                (8, 9),
                (9, 10),
                (10, 9),
            ):
                if lower == 10:
                    assert np.array_equal(values[:, :, 9] > 0, values[:, :, 10] > 0)
                else:
                    assert (values[:, :, lower] <= values[:, :, upper]).all()
            assert np.allclose(
                6 * values[:, :, 11],
                np.rint(6 * values[:, :, 11]),
                rtol=0,
                atol=1.0e-12,
            )
            assert np.allclose(
                6 * values[:, :, 11] * values[:, :, 8],
                np.rint(6 * values[:, :, 11] * values[:, :, 8]),
                rtol=0,
                atol=1.0e-12,
            )
            for j, level in enumerate((0.01, 0.05, 0.10)):
                saved = frame.loc[name, width, level]
                fixed = k not in (15, 16, 17, 19, 25)
                assert (
                    saved.trials == len(values)
                    and saved.fixed == fixed
                    and not saved.failed
                )
                totals = values[:, j].sum(axis=0, dtype=np.longdouble) / len(values)
                assert np.allclose(
                    totals, saved[names].to_numpy(float), rtol=1.0e-10, atol=1.0e-12
                )
                guard = level + 3 * np.sqrt(level * (1 - level) / len(values))
                assert max(totals[[0, 1, 2, 3, 4, 7, 8]]) <= guard
                if fixed:
                    assert max(totals[[5, 6]]) <= guard
    print("PASS 243 simultaneous graph cells, both passes and stopped FDP")


if __name__ == "__main__":
    check()
