"""Check the distributed update kernel on the same adversarial paths as stake selection."""

from pathlib import Path
import math
import numpy as np
import numba as nb
import pandas as pd

from experiments.adversary import CASES, REPS, N, Q, trace
from scripts.monitor import Monitor
from src.anytime_nx.audit import _update


@nb.njit(cache=True, parallel=True)
def replay(case, width, seed, count):
    out = np.zeros((count, 2, 2))
    truth = np.empty(count, np.int64)
    first = np.zeros((count, 2), np.int32)
    for run in nb.prange(count):
        y, d, a, c, b, j = trace(case, N, width, seed + run)
        total = d.sum()
        truth[run] = total
        sums = np.zeros((2, 2))
        mass = np.zeros((2, 2))
        logs = np.zeros((2, 2))
        slopes = np.zeros((2, 2))
        loss = np.zeros((2, 2))
        calls = np.zeros((2, 2), np.int64)
        score = np.empty(2)
        for t in range(N):
            score[0] = (1 + y[t] / Q) * 0.5
            score[1] = (1 - y[t] / Q) * 0.5
            refund = (c[t] + b[t] - c[t + 1] - b[t + 1]) / Q
            error = j[t + 1] / Q
            _update(
                t,
                N,
                a[t],
                score,
                b[t] / Q,
                refund,
                error,
                math.log(40) + 1.0e-11,
                sums,
                mass,
                logs,
                slopes,
                loss,
                calls,
            )
            for v in range(2):
                u = 1 - v
                value = logs[v, u] - error * (slopes[v, u] + loss[v, u])
                out[run, v, 0] = max(out[run, v, 0], value)
                out[run, v, 1] = max(
                    out[run, v, 1], value - slopes[v, u] * (1 - 2 * v) * total / Q
                )
        first[run, 0] = calls[0, 1]
        first[run, 1] = calls[1, 0]
    return out, truth, first


def suite():
    base = Path("results/fuzz")
    dest = base / "package"
    dest.mkdir(exist_ok=True)
    replay(0, 0, 1000, 4)
    summary = []
    for k, name in enumerate(CASES):
        with Monitor("production-" + name):
            for w in (0, -5, 4000, 1250):
                seed = 60000000 + 100000 * k
                path = dest / f"{k}-{w}.npz"
                if path.exists():
                    with np.load(path) as f:
                        x, truth, first = f["peak"], f["truth"], f["first"]
                        assert f["seed"] == seed
                else:
                    x, truth, first = replay(k, w, seed, REPS)
                    np.savez_compressed(
                        path, peak=x, truth=truth, first=first, seed=seed
                    )
                with np.load(base / f"stakes/{k}-{w}.npz") as f:
                    reference = f["peak"][:, 3]
                    assert np.array_equal(truth, f["truth"])
                err = np.max(np.abs(x - reference))
                assert np.all(x <= reference + 1.0e-8)
                invalid = np.stack([truth <= 0, truth >= 0], axis=1)
                wrong = ((first > 0) & invalid).any(1)
                for a in (0.01, 0.05, 0.10):
                    miss = (x[:, :, 1] >= math.log(2 / a)).any(1)
                    test = ((x[:, :, 0] >= math.log(2 / a)) & invalid).any(1)
                    if a == 0.05:
                        assert not np.any(wrong & ~miss)
                    row = dict(
                        case=name,
                        width=w,
                        alpha=a,
                        trials=len(truth),
                        miss=miss.mean(),
                        wrong=test.mean(),
                        max_diff=err,
                        failed=miss.mean() > a + 3 * np.sqrt(a * (1 - a) / REPS),
                    )
                    summary.append(row)
                    if row["failed"]:
                        print("INVESTIGATE", row)
        pd.DataFrame(summary).to_csv(
            base / "package.csv", index=False, float_format="%.12g"
        )
    print(pd.DataFrame(summary).groupby("alpha")[["miss", "wrong", "max_diff"]].max())


if __name__ == "__main__":
    suite()
