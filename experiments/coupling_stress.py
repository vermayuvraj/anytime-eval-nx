"""Check every prefix deadline and all cached directional decisions."""

from pathlib import Path
import math
import numpy as np
import numba as nb
import pandas as pd

from experiments.adversary import CASES, N, Q, REPS, trace, order_fifo
from experiments.probes import ALPHA
from experiments.retirement import prefix, WHERE
from src.anytime_nx.coupling import _global_order, _release
from scripts.monitor import Monitor


@nb.njit(cache=True, parallel=True)
def simulate(k, b, seed, runs):
    endpoints = np.empty((runs, 5), np.int32)
    truth = np.empty(runs, np.int64)
    hits = np.empty((runs, 3, 2, 3), np.uint16)
    for run in nb.prange(runs):
        _, d, _, _, _, _ = trace(k, N, 1, seed + run)
        truth[run] = d.sum()
        np.random.seed(seed + run + 100000000)
        local = order_fifo(N, b)
        coins = np.empty(N, np.int64)
        for i in range(N):
            coins[i] = np.random.randint(i + 1)
        perm = _global_order(local, b, coins)
        times = _release(local, perm)
        offset = N - b
        peak = -N * N
        low = -N * N
        delay = 0
        for i in range(N):
            delay = max(delay, times[i] - i - 1)
            residual = (times[i] - offset) * N - b * (i + 1)
            peak = max(peak, residual)
            low = max(low, b * (i + 1) - max(0, times[i] - offset) * N)
        endpoints[run] = np.array(
            [delay, peak, low, times[N // 2 - 1], perm[0]], np.int32
        )
        gaps = d / Q
        uniform = prefix(gaps[perm], np.zeros(N), 1)
        completion = np.full(2, N + 1)
        s = 0.0
        for t in range(N):
            s += gaps[local[t]]
            if abs(s) > N - t - 1:
                completion[int(s < 0)] = t + 1
                break
        # For cached Kelly use the uniform permutation path and map its first hits
        # to the actual calendar, intersecting with actual completion.
        for method in range(3):
            for side in range(2):
                for j in range(3):
                    t = uniform[method, side, WHERE[0, j]]
                    release = times[t - 1] if t <= N else N + 1
                    hits[run, method, side, j] = min(release, completion[side])
    return endpoints, truth, hits


def suite():
    folder = Path("results/fuzz/coupling")
    folder.mkdir(exist_ok=True, parents=True)
    simulate(0, 1250, 100, 4)
    rows = []
    for k, case in enumerate(CASES):
        with Monitor("lag-" + case):
            for b in (1250, 4000, 5000):
                seed = 120000000 + k * 100000
                file = folder / f"{k}-{b}.npz"
                if not file.exists():
                    clocks, g, h = simulate(k, b, seed, REPS)
                    np.savez_compressed(file, clocks=clocks, truth=g, hits=h, seed=seed)
                else:
                    with np.load(file) as f:
                        clocks, g, h = f["clocks"], f["truth"], f["hits"]
                        assert f["seed"] == seed
                assert clocks[:, 0].max() <= N - b
                for j, level in enumerate(ALPHA):
                    z = math.log((2 * N + 1) / level)
                    w = min(b, math.ceil((b * b * z) ** (1 / 3)))
                    e = math.sqrt(2 * z / w) + math.expm1(1) * (w - 1) / (2 * b) + z / w
                    upper = (
                        clocks[:, 1] > N * (1 + math.sqrt(b * math.log(N / level) / 2))
                    ).mean()
                    lower = (clocks[:, 2] > N * b * e).mean()
                    for m, name in enumerate(("Rank-F", "CELEUS", "Kelly")):
                        risk = (
                            ((h[:, m, :, j] <= N) & np.stack([g <= 0, g >= 0], 1))
                            .any(1)
                            .mean()
                        )
                        fail = max(risk, upper, lower) > level + 3 * np.sqrt(
                            level * (1 - level) / REPS
                        )
                        rows.append(
                            dict(
                                case=case,
                                width=b,
                                method=name,
                                alpha=level,
                                trials=REPS,
                                risk=risk,
                                upper=upper,
                                lower=lower,
                                lag=clocks[:, 0].max(),
                                median_half=np.median(clocks[:, 3]),
                                failed=fail,
                            )
                        )
                        if fail:
                            print("INVESTIGATE", rows[-1])
        pd.DataFrame(rows).to_csv(
            folder.parent / "coupling.csv", index=False, float_format="%.12g"
        )
    print(pd.DataFrame(rows).groupby("alpha")[["risk", "upper", "lower"]].max())
