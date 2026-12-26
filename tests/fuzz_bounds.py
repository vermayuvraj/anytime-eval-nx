"""Adversarial simulation entry point. All thresholds and peaks use continuous monitoring."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, json
import numpy as np, pandas as pd
from experiments.adversary import CASES, REPS, N
from scripts.monitor import Monitor

LEVELS = np.array([0.01, 0.05, 0.1])
ROOT = Path("results/fuzz")


def obstruction_suite():
    from experiments.obstruction import integer_crossing, obstruction

    folder = ROOT / "obstruction"
    folder.mkdir(exist_ok=True, parents=True)
    crossing = integer_crossing(N)
    print(
        "exact first at", len(crossing), crossing[-1][0] / crossing[-1][1], flush=True
    )
    (ROOT / "step_crossing.json").write_text(json.dumps(crossing) + "\n")
    schemes = [32, 500, 2500, 5000]
    obstruction(0, N, 32, 46, 4)
    records = []
    for j, k in enumerate(range(len(CASES))):
        with Monitor("obstruction-" + CASES[k]):
            for w in (
                schemes
                if k
                else [
                    1,
                    32,
                    500,
                    2488,
                    2500,
                    3000,
                    3500,
                    4000,
                    4250,
                    4500,
                    4750,
                    4875,
                    4950,
                    5000,
                ]
            ):
                f = folder / f"{k}-{w}.npz"
                seed = 31000000 + j * 100000
                if not f.exists():
                    hit, pk, data = obstruction(k, N, w, seed, REPS)
                    np.savez_compressed(
                        f,
                        hit=hit.astype(np.uint16),
                        peaks=pk,
                        info=data,
                        seed=seed,
                        n=N,
                    )
                else:
                    with np.load(f) as d:
                        hit = d["hit"]
                        pk = d["peaks"]
                        data = d["info"]
                        assert d["seed"] == seed
                gap = data[:, 0]
                assert ((data[:, 2] <= gap) & (gap <= data[:, 3])).all()
                null = np.stack([gap <= 0, gap >= 0], axis=1)
                for m, name in enumerate(["local-as-global", "thin50", "completion"]):
                    for h, alpha in enumerate(LEVELS):
                        t = hit[:, m, :, h]
                        bad = ((t > 0) & null).any(axis=1)
                        correct = ((t > 0) & ~null).any(axis=1)
                        stop = np.where(t > 0, t, N).min(1)
                        risk = bad.mean()
                        records.append(
                            dict(
                                case=CASES[k],
                                width=w,
                                method=name,
                                alpha=alpha,
                                trials=len(data),
                                any_wrong=risk,
                                correct=correct.mean(),
                                median=np.median(stop),
                                saved=(1 - stop / N).mean(),
                                clean_saved=((1 - stop / N) * (~bad) * correct).mean(),
                                failed=risk
                                > alpha + 3 * np.sqrt(alpha * (1 - alpha) / REPS),
                            )
                        )
                        if m == 2:
                            assert risk == 0
                if k == 0:
                    print(k, w, records[-8], flush=True)
        pd.DataFrame(records).to_csv(
            ROOT / "obstruction.csv", index=False, float_format="%.12g"
        )


def terminal_suite():
    from experiments.terminal import run, METHODS

    folder = ROOT / "terminal"
    folder.mkdir(exist_ok=True, parents=True)
    run(0, N, 32, 18, 6)
    records = []
    for k, case in enumerate(CASES):
        with Monitor("terminal-" + case):
            for w in [0, 64, 4096, -5]:
                f = folder / f"{k}-{w}.npz"
                seed = 41000000 + k * 100000
                if not f.exists():
                    hit, pk, when, data = run(k, N, w, seed, REPS)
                    np.savez_compressed(
                        f,
                        hit=hit.astype(np.uint16),
                        peak=pk,
                        when=when.astype(np.uint16),
                        info=data,
                        seed=seed,
                        n=N,
                    )
                else:
                    with np.load(f) as d:
                        hit = d["hit"]
                        pk = d["peak"]
                        data = d["info"]
                        assert d["seed"] == seed and len(data) == REPS
                gap = data[:, 0]
                null = np.stack([gap <= 0, gap >= 0], axis=1)
                for m, name in enumerate(METHODS):
                    for j, alpha in enumerate(LEVELS):
                        t = hit[:, m, :, j].astype(np.int32)
                        miss = pk[:, m, :, 1].max(1) >= np.log(2 / alpha)
                        completed = np.where(data[:, 2:4] > 0, data[:, 2:4], N + 1)
                        first = np.minimum(np.where(t > 0, t, N + 1), completed)
                        bad = ((first <= N) & null).any(1)
                        true = ((first <= N) & ~null).any(1)
                        cash = 1 - np.minimum(N, first.min(1)) / N
                        violation = miss.mean() > alpha + 3 * np.sqrt(
                            alpha * (1 - alpha) / REPS
                        )
                        row = dict(
                            case=case,
                            width=w,
                            method=name,
                            alpha=alpha,
                            trials=REPS,
                            interval_miss=miss.mean(),
                            any_wrong=bad.mean(),
                            correct=true.mean(),
                            before_completion=(
                                np.where(t > 0, t, N + 1).min(1) < completed.min(1)
                            ).mean(),
                            median=np.median(np.minimum(N, first.min(1))),
                            saved=cash.mean(),
                            clean_saved=(cash * true * (~bad)).mean(),
                            failed=violation,
                        )
                        if violation:
                            print("INVESTIGATE", row, flush=True)
                        records.append(row)
        pd.DataFrame(records).to_csv(
            ROOT / "terminal.csv", index=False, float_format="%.12g"
        )
    print("maximum by level")
    print(
        pd.DataFrame(records)
        .groupby(["method", "alpha"])[["interval_miss", "any_wrong"]]
        .max()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="all")
    args = parser.parse_args()
    if args.suite in ("all", "obstruction"):
        obstruction_suite()
    if args.suite in ("all", "terminal"):
        terminal_suite()
    if args.suite in ("all", "sharp"):
        from experiments.sharp_sweep import suite

        suite()
    if args.suite in ("all", "stakes"):
        from experiments.strategies import suite as stakes_suite

        stakes_suite()
    if args.suite in ("all", "controls"):
        from experiments.control_sweep import suite as controls_suite

        controls_suite()
    if args.suite in ("all", "graph"):
        from experiments.graph_stress import two_pass as graph_suite

        graph_suite()
    if args.suite in ("all", "coupling"):
        from experiments.coupling_stress import suite as coupling_suite

        coupling_suite()
    if args.suite in ("all", "phase"):
        from experiments.phase import run as phase_suite

        phase_suite()
    if args.suite in ("all", "package"):
        from experiments.package_stress import suite as package_suite

        package_suite()
    if args.suite not in (
        "package",
        "phase",
        "coupling",
        "graph",
        "all",
        "obstruction",
        "terminal",
        "sharp",
        "stakes",
        "controls",
    ):
        raise ValueError(args.suite)
