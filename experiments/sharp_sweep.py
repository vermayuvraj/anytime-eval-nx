"""Fixed levels, fixed seeds, endpoint and first-hit tests including the extremizing nulls."""

from pathlib import Path
import pandas as pd, numpy as np
from scripts.monitor import Monitor
from experiments.adversary import N, REPS, CASES
from experiments.sharp import (
    WIDTHS,
    Ks,
    CONST,
    LEVELS,
    params,
    times,
    population_run,
    worst_run,
    demo,
)

ROOT = Path("results/fuzz/sharp")


def suite():
    ROOT.mkdir(exist_ok=True, parents=True)
    population_run(1, 64, 0, 0, 3, 1)
    worst_run(512, CONST[0], 250, 4, 4, 2)
    rows = []
    for k, case in enumerate(CASES):
        D, K = params(k)
        with Monitor("sharp-pop-" + case):
            for w in WIDTHS:
                dst = ROOT / f"pop-{k}-{w}.npz"
                seed = 50000000 + k * 100000
                if not dst.exists():
                    stop, fail, peak, truth = population_run(k, w, D, K, REPS, seed)
                    np.savez_compressed(
                        dst,
                        stop=stop.astype(np.uint16),
                        fail=fail.astype(np.uint16),
                        peak=peak,
                        truth=truth,
                        seed=seed,
                    )
                else:
                    with np.load(dst) as d:
                        stop, fail, peak, truth = [
                            d[key] for key in ["stop", "fail", "peak", "truth"]
                        ]
                        assert d["seed"] == seed
                null = truth[:, None] * np.array([1, -1]) <= 0
                ts = np.array([times(w, z, D, K) for z in CONST])
                for j, a in enumerate(LEVELS):
                    # Run-only rules here are one-sided at level a, gated is two-sided.
                    run = (
                        (fail[:, 0, :] > ts[:, j]) & (ts[:, j] <= N) & null[:, 0, None]
                    ).mean(0)
                    bad = ((stop[:, :, j] <= N) & null).any(1)
                    miss = peak.max(1) >= np.log(2 / a)
                    s = np.minimum(N, stop[:, :, j].min(1))
                    violated = max(*run, miss.mean(), bad.mean()) > a + 3 * np.sqrt(
                        a * (1 - a) / REPS
                    )
                    row = dict(
                        case=case,
                        width=w,
                        D=D,
                        K=K,
                        alpha=a,
                        trials=REPS,
                        gated=bad.mean(),
                        miss=miss.mean(),
                        quarter=run[0],
                        one=run[1],
                        median=np.median(s),
                        saved=np.mean(1 - s / N),
                        failed=violated,
                    )
                    if violated:
                        print("INVESTIGATE", row, flush=True)
                    rows.append(row)
        pd.DataFrame(rows).to_csv(
            ROOT.parent / "sharp_pop.csv", index=False, float_format="%.12g"
        )
    nulls = []
    for ix, z in enumerate(CONST):
        for D in (0, 250):
            with Monitor("sharp-null-" + str(z) + "-" + str(D)):
                for w in WIDTHS:
                    for K in Ks:
                        seed = 55000000 + 1000000 * ix + 1000 * D
                        dst = ROOT / f"witness-{w}-{z}-{D}-{K}.npz"
                        if not dst.exists():
                            stop, fail, peak = worst_run(w, z, D, K, REPS, seed)
                            np.savez_compressed(
                                dst,
                                stop=stop.astype(np.uint16),
                                fail=fail.astype(np.uint16),
                                peak=peak,
                                seed=seed,
                            )
                        else:
                            with np.load(dst) as d:
                                stop, fail, peak = [
                                    d[f] for f in ["stop", "fail", "peak"]
                                ]
                                assert d["seed"] == seed
                        for j, row in enumerate(demo(w, z, D, K)):
                            a = row["alpha"]
                            risk = (fail > row["threshold"]).mean()
                            bad = (stop[:, :, j].min(1) <= N).mean()
                            assert np.array_equal(
                                stop[:, :, j].min(1) <= N, peak.max(1) >= np.log(2 / a)
                            )
                            violated = max(risk, bad) > a + 3 * np.sqrt(
                                a * (1 - a) / REPS
                            )
                            out = dict(
                                **row,
                                empirical=risk,
                                gated_error=bad,
                                trials=REPS,
                                failed=violated,
                            )
                            if violated:
                                print("INVESTIGATE", out, flush=True)
                            nulls.append(out)
            pd.DataFrame(nulls).to_csv(
                ROOT.parent / "sharp_null.csv", index=False, float_format="%.15g"
            )
    print(
        "tested",
        len(rows),
        len(nulls),
        "screen failures",
        sum(int(r["failed"]) for r in rows + nulls),
    )
