"""Three counterbalanced measurements per thread count after compilation."""

import os

for key in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[key] = "1"
import psutil

os.environ["NUMBA_NUM_THREADS"] = str(psutil.cpu_count())
import numba as nb, numpy as np, time, json, ctypes, struct, platform
from pathlib import Path
from threadpoolctl import threadpool_info
from monitor import Monitor


def topology():
    if os.name != "nt":
        return []
    f = ctypes.windll.kernel32.GetLogicalProcessorInformationEx
    n = ctypes.c_ulong()
    f(0, None, ctypes.byref(n))
    data = ctypes.create_string_buffer(n.value)
    if not f(0, data, ctypes.byref(n)):
        raise ctypes.WinError()
    out = []
    start = 0
    while start < n.value:
        kind, size, flags, eff = struct.unpack_from("<IIBB", data, start)
        (mask,) = struct.unpack_from("<Q", data, start + 32)
        out.append(
            dict(
                group0_logical=[k for k in range(64) if mask >> k & 1],
                efficiency_class=eff,
                smt=bool(flags & 1),
            )
        )
        start += size
    return out


@nb.njit(parallel=True, cache=True)
def bench(n, T):
    z = np.empty(n)
    for i in nb.prange(n):
        np.random.seed(71000 + i)
        S = 0.0
        V = 1.0
        e = 1.0
        mx = 1.0
        for t in range(T):
            x = int(np.random.random() < 0.384) - int(np.random.random() < 0.384)
            e *= 1.0 + min(0.8, max(0.025, (S + 0.5) / V)) * x
            S += x
            V += x * x
            mx = max(mx, e)
        z[i] = mx
    return z


def main():
    mem = psutil.virtual_memory()
    info = dict(
        physical=psutil.cpu_count(False),
        logical=psutil.cpu_count(),
        topology=topology(),
        ram_gb=mem.total / 1e9,
        free_gb=mem.available / 1e9,
        python=platform.python_version(),
        numpy=np.__version__,
        numba=nb.__version__,
        blas=threadpool_info(),
    )
    print(json.dumps(info))
    counts = sorted(set(min(k, psutil.cpu_count()) for k in [16, 20, 24, 26, 28]))
    bench(100, 256)
    traces = []
    n, T = 120000, 5000
    for rep, order in enumerate([counts, counts[::-1], counts[2:] + counts[:2]]):
        for k in order:
            nb.set_num_threads(k)
            bench(512, 128)
            with Monitor(f"hardware-{k}-{rep}") as m:
                tic = time.perf_counter()
                b = bench(n, T)
                elapsed = time.perf_counter() - tic
            traces.append(
                dict(
                    m.metrics,
                    workers=k,
                    rep=rep,
                    rate=n * T / elapsed,
                    sum=float(b.sum()),
                    crossings=int((b >= 20).sum()),
                )
            )
            print(k, "million pairs/s", round(n * T / elapsed / 1e6, 2), flush=True)
    assert len({r["sum"] for r in traces}) == 1
    rates = {
        k: np.median(
            [x["rate"] for x in traces if x["workers"] == k and x["peak_ram_gb"] <= 22]
        )
        for k in counts
    }
    # Reserve OS capacity on the research workstation for sustained production runs.
    allowed = [k for k in counts if k in (24, 26)] or counts
    worker = max(allowed, key=rates.get)
    info.update(
        workers=worker,
        throughput_winner=max(counts, key=rates.get),
        rates=rates,
        traces=traces,
        n=n,
        T=T,
    )
    print(rates, worker)
    Path("logs/hardware.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
