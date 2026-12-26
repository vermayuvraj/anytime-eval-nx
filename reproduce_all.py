"""Offline figures by default. Explicitly request raw downloads and full sweeps."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "scripts"))
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ.setdefault("NUMBA_NUM_THREADS", "24")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".cache/numba"))


def invoke(*args: str) -> None:
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True)


def full() -> None:
    from live import publish
    from leaderboard_figures import export_timelines
    from failure_figure import make_counts
    from functools import partial
    import json

    steps = []
    for script, args in [
        ("fetch_data", ["--restore"]),
        ("swe_metadata", []),
        ("wild_fetch", []),
        ("prepare", []),
        ("audit_datasets", []),
        ("wild", []),
    ]:
        steps.append((script, partial(invoke, f"scripts/{script}.py", *args)))
    for name in (
        "home",
        "census",
        "subsets",
        "witness",
        "replay",
        "family",
        "external",
        "external_exact",
        "probes",
    ):
        steps.append((name, partial(invoke, "-m", "experiments." + name)))
    steps.append(
        ("external probes", partial(invoke, "-m", "experiments.probes", "--external"))
    )
    for name in ("paired", "retirement", "retirement_contrasts", "coupled"):
        steps.append((name, partial(invoke, "-m", "experiments." + name)))
    for name in ("state_replay", "graph_scale"):
        steps.append((name, partial(invoke, "-m", "experiments." + name)))
    steps.extend(
        [
            (
                "adversarial stress tests",
                partial(invoke, "tests/fuzz_bounds.py", "--suite", "all"),
            ),
            ("leaderboard timelines", export_timelines),
        ]
    )
    if not Path("results/package_bench.npz").exists():
        steps.append(
            ("package benchmark", partial(invoke, "-m", "scripts.bench_package"))
        )
    steps.append(("first-hit counts", make_counts))
    for name in ("claims", "make_report"):
        steps.append((name, partial(invoke, f"scripts/{name}.py")))
    if len(list(Path("results/audit_paths").glob("*.npz"))) != 36:
        steps.append(
            ("intervention reconstruction", partial(invoke, "scripts/audit_paths.py"))
        )
    steps.extend(
        [
            ("independent verification", partial(invoke, "scripts/live_verify.py")),
            ("pytest", partial(invoke, "-m", "pytest", "-q")),
            ("six figures and demo", demo),
        ]
    )
    stage = "Full reproduction"
    started = time.time()
    events = []
    names = [name for name, _ in steps]
    timing = Path("logs/reproduction_timing.json")
    previous = json.loads(timing.read_bytes()) if timing.exists() else {}
    profile = previous.get("durations") if previous.get("steps") == names else None
    durations = []
    for i, (name, fn) in enumerate(steps):
        label = name.replace("_", " ").capitalize()
        eta = sum(profile[i:]) if profile else None
        publish(stage, i, len(steps), label, started, eta, events=events)
        begin = time.perf_counter()
        try:
            fn()
        except BaseException:
            publish(
                stage,
                i,
                len(steps),
                label + " failed",
                started,
                state="failed",
                events=events,
            )
            raise
        seconds = round(time.perf_counter() - begin, 3)
        durations.append(seconds)
        events.append(f"{label} · {seconds:.1f} s")
    timing.write_text(
        json.dumps(dict(steps=names, durations=durations), indent=2) + "\n"
    )
    publish(
        stage,
        len(steps),
        len(steps),
        "All stages, checks and figures completed.",
        started,
        0,
        state="complete",
        events=events,
    )


def demo() -> None:
    import numpy as np

    try:
        from anytime_nx import replay
    except ModuleNotFoundError as err:
        if err.name != "anytime_nx":
            raise
        from src.anytime_nx import replay
    from failure_figure import make
    from atlas import atlas
    from leaderboard_figures import diagram, frontier, timelines
    import json
    from phase_figure import make as phase

    rng = np.random.default_rng(91)
    panel = rng.random((500, 3)) < np.array([0.9, 0.6, 0.25])
    result = replay(panel, seed=42, probe_every=5)
    print("Demo rank limits", result.rank_low.tolist(), result.rank_high.tolist())
    atlas()
    make()
    diagram()
    frontier()
    phase()
    timelines()
    record = json.loads(Path("results/reward_certificate.json").read_bytes())
    entry = next(r for r in record["sizes"] if r["m"] == 20)
    print(
        "Released RewardBench order, 20-model subsets with a wrong edge",
        f"{entry['wrong']:,}/{entry['all']:,} ({entry['wrong'] / entry['all']:.7%})",
    )
    print("Wrote figures 1–6 to", ROOT / "figures")


if __name__ == "__main__":
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Download pinned public files and run all experiments",
    )
    if parser.parse_args().full:
        full()
    else:
        demo()
    print(f"Elapsed {time.perf_counter() - start:.3f} s")
