"""Timed end-to-end CPU replay with compilation reported separately."""

import json
from pathlib import Path
import time
import numpy as np
from src.anytime_nx import replay
from scripts.monitor import Monitor


def main():
    x = np.random.default_rng(9345).random((100000, 20))
    outputs = []
    times = []
    for i in range(4):
        with Monitor("api-replay-" + str(i)):
            start = time.perf_counter()
            a = replay(x, seed=2026, probe_every=5)
            times.append(time.perf_counter() - start)
            outputs.append(a.direct_time)
        assert np.array_equal(outputs[0], outputs[-1])
        assert np.all(a.rank_low <= a.rank_high)
    np.savez_compressed(
        "results/package_bench.npz", times=times, first=outputs, truth=x.sum(0)
    )
    result = dict(
        items=len(x),
        systems=x.shape[1],
        first_seconds=times[0],
        warm_seconds=float(np.median(times[1:])),
        warm_runs=times[1:],
    )
    Path("results/package_bench.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
