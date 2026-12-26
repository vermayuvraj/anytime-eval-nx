"""Publish completed verification checks and time estimates from prior runs."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

from live import publish

ROOT = Path(__file__).resolve().parents[1]
STAGE = "Independent verification"
PROFILE = ROOT / "logs/verify_timing.json"
CHECKS = 35


def estimate(history, observed):
    """Use task-specific durations. Fall back to a measured mean for a first run."""
    done = len(observed)
    if not history:
        return sum(observed) * (CHECKS - done) / done if done >= 4 else None
    prior = [sum(row[done:]) for row in history]
    return round(sorted(prior)[len(prior) // 2], 2)


def run():
    started = time.time()
    history = json.loads(PROFILE.read_bytes())["runs"] if PROFILE.exists() else []
    durations = []
    events = []
    publish(
        STAGE,
        0,
        CHECKS,
        "Checking data integrity and simulation results.",
        started,
        estimate(history, []),
    )
    previous = time.perf_counter()
    with subprocess.Popen(
        [sys.executable, "-u", "scripts/verify_claims.py"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf8",
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if line.startswith("PASS "):
                now = time.perf_counter()
                durations.append(round(now - previous, 4))
                previous = now
                events.append(line.strip()[5:])
                publish(
                    STAGE,
                    len(events),
                    max(CHECKS, len(events)),
                    events[-1],
                    started,
                    estimate(history, durations),
                    events=events,
                )
        code = process.wait()
    if code or len(events) != CHECKS:
        publish(
            STAGE,
            len(events),
            max(CHECKS, len(events)),
            "Verification failed or the check count changed.",
            started,
            state="failed",
            events=events,
        )
        raise SystemExit(code or 1)
    if history:
        expected = json.loads(PROFILE.read_bytes())["checks"]
        if events != expected:
            history = []
    runs = (history + [durations])[-5:]
    snapshot = dict(checks=events, runs=runs, elapsed=round(time.time() - started, 3))
    PROFILE.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf8")
    publish(
        STAGE,
        CHECKS,
        CHECKS,
        "All independent checks passed.",
        started,
        0,
        state="complete",
        events=events,
    )


if __name__ == "__main__":
    run()
