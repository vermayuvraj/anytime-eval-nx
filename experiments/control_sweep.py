"""Fuzz the static grid and cached-prefix adaptations against fixed adversarial tables."""

from pathlib import Path
import numpy as np, pandas as pd, numba as nb
from scripts.monitor import Monitor
from experiments.adversary import trace, CASES, REPS, N, Q
from experiments.probes import path, schedule, NAMES_METHOD, LAWS, ALPHA


@nb.njit(cache=True, parallel=True)
def simulate(k, law, seed, runs):
    out = np.zeros((runs, 5, 2, 3), np.int32)
    totals = np.empty(runs, np.int64)
    for z in nb.prange(runs):
        _, d, _, _, _, _ = trace(k, N, 1, seed + z)
        # Freeze even a realized feedback stream before sampling its entries.
        # This suite checks adaptations for a fixed roster, not changing state.
        np.random.seed(seed + z + 100000000)
        ids, a, p = schedule(N, law)
        hits = path(d / Q, ids, a, p)
        out[z] = hits[6:11]
        totals[z] = d.sum()
    return out, totals


def suite():
    base = Path("results/fuzz/controls")
    base.mkdir(exist_ok=True, parents=True)
    simulate(0, 0, 0, 8)
    rows = []
    for k, case in enumerate(CASES):
        with Monitor("grid-test-" + case):
            for law in [0, 1, 4]:
                seed = 65000000 + k * 100000
                dst = base / f"{k}-{law}.npz"
                if not dst.exists():
                    hit, g = simulate(k, law, seed, REPS)
                    np.savez_compressed(
                        dst, hit=hit.astype(np.uint16), truth=g, seed=seed
                    )
                else:
                    with np.load(dst) as d:
                        hit = d["hit"]
                        g = d["truth"]
                        assert d["seed"] == seed
                for m, method in enumerate(NAMES_METHOD[6:11]):
                    for j, a in enumerate(ALPHA):
                        scope = m != 2 or law == 0
                        bad = (
                            (hit[:, m, :, j] <= N) & np.stack([g <= 0, g >= 0], axis=1)
                        ).any(1)
                        above = bad.mean() > a + 3 * np.sqrt(a * (1 - a) / REPS)
                        row = dict(
                            case=case,
                            law=LAWS[law],
                            method=method,
                            alpha=a,
                            trials=len(g),
                            inside=scope,
                            any_wrong=bad.mean(),
                            above=above,
                        )
                        if scope and above:
                            print("INVESTIGATE", row, flush=True)
                        rows.append(row)
        pd.DataFrame(rows).to_csv(
            base.parent / "controls.csv", index=False, float_format="%.12g"
        )
    print("inside violations", sum(int(q["above"] and q["inside"]) for q in rows))
