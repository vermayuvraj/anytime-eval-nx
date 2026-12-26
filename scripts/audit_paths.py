"""Independently regenerate the intervention paths and check predictive accounting.

Uses the aligned public records and saved seeds. No experiment or package
kernel is imported. Time, terminal sign and receipt checks use independent
representations of the paid queue, tag memberships and ternary forecast.
"""

from pathlib import Path
import math
import time
import numpy as np
import pandas as pd
import numba as nb
from live import publish
from monitor import Monitor

PANELS = (
    "swe_verified",
    "swe_lite",
    "bcb",
    "bch",
    "bcb_instruct",
    "bch_instruct",
    "mmlu",
    "reward",
    "wild",
)
ROOT = Path("results/state")
STAGE = "Independent state replay"


def inputs(name):
    base = Path("data/processed")
    s = pd.read_parquet(base / f"{name}_scores.parquet")
    items = pd.read_parquet(base / f"{name}_items.parquet")
    if name != "wild":
        items = items.sort_values(["cluster_id", "item_id"])
    x = np.stack(s.loc[s.eligible, "score"]).astype(np.int64)[:, items.index].copy()
    if "library_set" in items:
        memberships = [list(libs) for libs in items.library_set]
    else:
        size = pd.qcut(items.difficulty_proxy, 10, labels=False, duplicates="drop")
        memberships = [
            [(0, c), (1, q)] for c, q in zip(items.cluster_id, size, strict=True)
        ]
    # Each group is a linked list. A cursor can advance past paid items only.
    codes = {}
    n = len(items)
    links = np.full((n, max(map(len, memberships))), -1, np.int32)
    heads = []
    tails = []
    successor = []
    task = []
    for i, row in enumerate(memberships):
        for j, tag in enumerate(row):
            if tag not in codes:
                codes[tag] = len(heads)
                heads.append(len(task))
                tails.append(-1)
            k = codes[tag]
            if tails[k] >= 0:
                successor[tails[k]] = len(task)
            tails[k] = len(task)
            task.append(i)
            successor.append(-1)
            links[i, j] = k
    return x, links, np.array(heads), np.array(successor), np.array(task)


@nb.njit(cache=True)
def calendar(n, law):
    order = np.random.permutation(n)
    if not law:
        return order
    # Pay forced labels in increasing order. Read the random sequence only
    # at probes and skip labels already paid.
    paid = np.zeros(n, np.bool_)
    slots = np.empty(n, np.int64)
    cursor = position = 0
    for t in range(n):
        if t % 5 == 0:
            while paid[order[position]]:
                position += 1
            item = order[position]
        else:
            while paid[cursor]:
                cursor += 1
            item = cursor
        slots[t] = item
        paid[item] = True
    return slots


@nb.njit(cache=True)
def intervention(x, order, links, heads, next_link, task, mode):
    n = len(order)
    gaps = x.copy()
    paid = np.zeros(n, np.bool_)
    pointer = heads.copy()
    observed = np.empty(n)
    ceiling = np.zeros(n + 1)
    released = np.zeros(n)
    cap = np.zeros(n + 1)
    total = x.sum()
    writes = 0
    paid_sum = 0
    error = 0.0
    if mode < 2:
        ceiling[0] = (n - 1) // 20
    for t in range(n):
        item = order[t]
        assert not paid[item]
        paid[item] = True
        v = gaps[item]
        paid_sum += v
        observed[t] = v
        if mode == 2:
            if t < n // 2:
                observed[t] = v + (1 - v) / 20.0
            error += abs(observed[t] - v)
            cap[t + 1] = min(t + 1, n // 2) / 10.0
            assert error <= cap[t + 1] + 1.0e-8
        else:
            ceiling[t + 1] = (n - 1) // 20 - min((t + 1) // 20, (n - 1) // 20)
            if t + 1 < n and (t + 1) % 20 == 0:
                released[t] = 1
                if v != 0 and np.random.random() < 0.85:
                    target = n
                    for group in links[item]:
                        if group < 0:
                            break
                        idx = pointer[group]
                        while idx >= 0 and paid[task[idx]]:
                            idx = next_link[idx]
                        pointer[group] = idx
                        if idx >= 0:
                            target = min(target, task[idx])
                    if target < n:
                        assert not paid[target]
                        aim = v if mode == 0 else -v
                        shift = max(-1, min(1, aim - gaps[target]))
                        gaps[target] += shift
                        total += shift
                        writes += 1
                        released[t] = 0
            assert writes <= (t + 1) // 20
        assert abs(observed[t]) <= 1
    assert paid_sum == total
    return observed, ceiling, released, cap, total, writes


@nb.njit(cache=True, inline="always")
def forecast(t, past, absolute, anchor):
    if past <= (t + 2) * anchor:
        return 0.0
    # Independent root by monotone derivative in the original stake variable.
    wins = (absolute + 1 + past) / 2
    losses = (absolute + 1 - past) / 2
    low = 0.0
    high = 0.94
    for _ in range(44):
        k = (low + high) * 0.5
        if wins / (1 + k) - losses / (1 - k) > (t + 2) * anchor / (1 + k * anchor):
            low = k
        else:
            high = k
    return low


@nb.njit(cache=True)
def check_direction(y, ceiling, released, cap, total, law, sign, expected, peak):
    n = len(y)
    past = absolute = 0.0
    wealth = price = adjustment = 0.0
    penalty = 0.0
    grid = np.ones(5)
    fractions = (0.03, 0.06, 0.12, 0.25, 0.5)
    thresholds = (200.0, 40.0, 20.0)
    first = np.full((3, 3), n + 1, np.int32)
    maximum = np.zeros(2)
    for t in range(n):
        remaining = n - t
        a = 1 if law == 1 and t % 5 else remaining
        raw = (remaining - a + ceiling[t] - past) / a
        anchor = max(-0.99, raw)
        k = forecast(t, past, absolute, anchor) if a > 1 and raw < 1 else 0.0
        # The current observation enters only after the stake is fixed.
        report = sign * y[t]
        b = max(-0.99, min(1.0, -past / remaining))
        for h in range(5):
            grid[h] = min(
                1.0e140, grid[h] * (1 + fractions[h] * (report - b) / (1 + b))
            )
        bet = k / (1 + k * anchor)
        wealth += math.log1p(k * report) - math.log1p(k * anchor) + bet * (anchor - raw)
        price += bet / a
        adjustment += price * released[t]
        if cap[t + 1] > 0 and report > -1:
            penalty = max(
                penalty,
                (math.log1p(k * report) - math.log1p(-k)) / (1 + report) - price,
            )
        current = wealth - cap[t + 1] * (price + penalty)
        past += report
        absolute += abs(report)
        deterministic = past - cap[t + 1] > remaining - 1 + 1.0e-9
        for method in range(2):
            z = current + adjustment * (1 - method)
            maximum[method] = max(maximum[method], z - price * sign * total)
            for h in range(3):
                if first[method, h] > n and (
                    deterministic or z >= math.log(thresholds[h])
                ):
                    first[method, h] = t + 1
        for h in range(3):
            if first[2, h] > n and (deterministic or grid.sum() >= 5 * thresholds[h]):
                first[2, h] = t + 1
    error = 0.0
    for i in range(2):
        error = max(error, abs(maximum[i] - peak[i]))
    return (first != expected).sum(), error


@nb.njit(cache=True, parallel=True)
def replay(
    x, links, heads, successor, task, law, seed, pairs, indices, info, hits, peaks
):
    n = x.shape[1]
    result = np.zeros((len(indices), 4))
    for r in nb.prange(len(indices)):
        np.random.seed(seed + r)
        pick = np.random.randint(len(pairs))
        if pick != indices[r]:
            result[r, 0] += 1
        a, b = pairs[pick]
        values = x[a] - x[b]
        order = calendar(n, law)
        for mode in range(3):
            np.random.seed(seed + r + 100000000)
            y, ceiling, released, cap, total, writes = intervention(
                values, order, links, heads, successor, task, mode
            )
            ref = info[r, mode]
            if total != ref[0] or writes != ref[1] or abs(y.sum() - ref[2]) > 1.0e-8:
                result[r, 0] += 1
            for d in range(2):
                wrong, dev = check_direction(
                    y,
                    ceiling,
                    released,
                    cap,
                    total,
                    law,
                    1 - 2 * d,
                    hits[r, mode, :, d],
                    peaks[r, mode, :, d],
                )
                result[r, 1] += wrong
                result[r, 2] = max(result[r, 2], dev)
            result[r, 3] += writes
    return result


def main():
    started = time.time()
    done = 0
    events = []
    publish(
        STAGE,
        0,
        36,
        "Preparing independent replay of saved state transitions.",
        started,
    )
    rows = []
    target = Path("results/audit_paths")
    target.mkdir(exist_ok=True)
    workloads = {
        name: len(
            pd.read_parquet(f"data/processed/{name}_items.parquet", columns=["item_id"])
        )
        for name in PANELS
    }
    remaining = 4 * sum(workloads.values())
    used = 0
    try:
        # Compile before estimating durations for the main batches.
        warm = inputs(PANELS[0])
        with np.load(ROOT / "swe_verified-0-0.npz") as f:
            check = replay(
                *warm,
                0,
                int(f["seed"]),
                f["pairs"],
                f["ids"][:4],
                f["info"][:4],
                f["hits"][:4],
                f["peaks"][:4],
            )
        assert not check[:, :2].any()
        measured = time.time()
        for panel in PANELS:
            args = inputs(panel)
            for band in range(2):
                for law in range(2):
                    label = f"{panel}-{band}-{law}"
                    detail = f"{panel.replace('_', ' ').title()} · {'near' if not band else 'separated'} pairs · {'one probe in five' if law else 'uniform shuffle'}"
                    eta = (time.time() - measured) * remaining / used if used else None
                    publish(STAGE, done, 36, detail, started, eta, events=events)
                    with np.load(ROOT / f"{label}.npz") as f:
                        fields = [
                            f[name]
                            for name in ("pairs", "ids", "info", "hits", "peaks")
                        ]
                        seed = int(f["seed"])
                    with Monitor("path-audit-" + label):
                        result = replay(*args, law, seed, *fields)
                    np.savez_compressed(
                        target / f"{label}.npz", result=result, seed=seed
                    )
                    row = dict(
                        panel=panel,
                        band=band,
                        law=law,
                        paths=len(result) * 3,
                        items=workloads[panel],
                        state_errors=int(result[:, 0].sum()),
                        hit_errors=int(result[:, 1].sum()),
                        peak_delta=result[:, 2].max(),
                        writes=int(result[:, 3].sum()),
                    )
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(
                        "results/audit_paths.csv", index=False, float_format="%.12g"
                    )
                    assert (
                        not row["state_errors"]
                        and not row["hit_errors"]
                        and row["peak_delta"] < 1.0e-7
                    ), row
                    events.append(f"{detail} · 30,000 paths matched")
                    used += workloads[panel]
                    remaining -= workloads[panel]
                    done += 1
                    publish(
                        STAGE,
                        done,
                        36,
                        detail,
                        started,
                        (time.time() - measured) * remaining / used,
                        events=events,
                    )
        publish(
            STAGE,
            done,
            36,
            "All transitions, threshold decisions and peaks checked.",
            started,
            0,
            state="complete",
            events=events,
        )
    except Exception as exc:
        publish(STAGE, done, 36, str(exc), started, state="failed", events=events)
        raise


if __name__ == "__main__":
    main()
