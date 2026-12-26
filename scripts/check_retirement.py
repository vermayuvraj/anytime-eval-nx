"""Independent audit of saved roster endpoints, example paths and accounting.
No statistical kernels, schedulers or paid-clock reducers are imported from the experiment.
"""

from pathlib import Path
import math
import numpy as np
import numba as nb
import pandas as pd

from check_probe import PANELS, LAWS

ROOT = Path("results/retirement")
SIZES = (2, 5, 10, 20)
ALPHA = (0.01, 0.05, 0.1)
METHODS = [
    "NX",
    "Rank-F unadjusted",
    "Rank-F cached",
    "CELEUS cached",
    "Kelly cached",
    "completion",
    "offset-grid",
]
KEYS = ["panel", "law", "m", "alpha", "method"]
CUT = np.unique([m * (m - 1) / a for a in ALPHA for m in SIZES])
LOOKUP = np.array([[list(CUT).index(m * (m - 1) / a) for a in ALPHA] for m in SIZES])
F = [
    "false_time",
    "n_wrong",
    "n_called",
    "rank_miss",
    "top3_wrong",
    "retire_error",
    "top_retired",
    "champion",
    "champion_time",
    "calls",
    "rank_width",
    "n_null",
    "n_top3",
    "half_true",
    "true_clock",
    "unique_best",
    "early_correct",
    "retire_winner",
]


def load_input(panel):
    tag = "swe_verified" if panel == "swe_cost" else panel
    t = pd.read_parquet(f"data/processed/{tag}_items.parquet")
    s = pd.read_parquet(f"data/processed/{tag}_scores.parquet")
    s = s[s.eligible]
    if panel == "swe_cost":
        s = s[s.api_calls.notna() & s.cost.notna()]
    order = (
        np.arange(len(t))
        if tag == "wild"
        else t.sort_values(["cluster_id", "item_id"]).index.to_numpy()
    )
    matrix = np.stack(s.score).astype(np.int32)[:, order].copy()
    names = {
        "wild": ["input_tokens", "output_tokens"],
        "swe_cost": ["cost", "api_calls"],
    }.get(panel, [])
    bill = np.array([np.stack(s[col])[:, order] for col in names], dtype=float)
    if len(names) == 0:
        bill = np.empty((0, *matrix.shape))
    return matrix, bill, names


@nb.njit(cache=True)
def growth(t, s, z, b, d):
    # Optimize the ternary log-utility by derivative bisection.
    if s <= (t + 2) * b:
        return 0.0
    p = (z + 1 + s) / 2
    q = (z + 1 - s) / 2
    lo, hi = 0.0, 0.94
    for _ in range(53):
        k = (lo + hi) / 2
        if p / (1 + k) - q / (1 - k) > (t + 2) * b / (1 + k * b):
            lo = k
        else:
            hi = k
    return math.log1p(lo * d) - math.log1p(lo * b)


@nb.njit(cache=True)
def rederive(d, order, perm, law):
    """One margin, all thresholds. Includes all looks after sign identification."""
    n = len(order)
    first = np.full((7, len(CUT)), n + 1, np.int32)
    paid = np.empty(n, np.int32)
    for i in range(n):
        paid[order[i]] = i + 1
    rank = np.ones((3, 5))
    stakes = (0.03, 0.06, 0.12, 0.25, 0.5)
    ce = np.ones(len(CUT))
    cu = cv = var0 = zsum = 0.0
    s = ab = f = g = 0.0
    time = 0
    for t in range(n):
        time = max(time, paid[perm[t]])
        r = n - t
        a = r
        if law == 1 and t % 5 != 0 or law == 2 and t % 20 != 0 or law == 5:
            a = 1
        if law == 3:
            a = min(r, n // 4)
        if law == 4:
            a = min(r, 4 * n // 5)
        x = d[order[t]]
        p = d[perm[t]]
        if s + x > r - 1 and first[5, 0] > n:
            first[5, :] = t + 1
        for k in range(3):
            off = -s / r if k == 0 else (-cu / r if k == 1 else (r - a - s) / a)
            if k == 2 and (a == 1 or off >= 1):
                continue
            y = p if k == 1 else x
            b = max(-0.99, min(1.0, off))
            for h in range(5):
                rank[k, h] *= 1.0 + stakes[h] / (1.0 + b) * (y - b)
                rank[k, h] = min(rank[k, h], 1.0e140)
            target = (1, 2, 6)[k]
            for u in range(len(CUT)):
                if first[target, u] > n and rank[k].sum() >= 5 * CUT[u]:
                    first[target, u] = time if k == 1 else t + 1
        if a > 1 and (r - a - s) < a:
            b = max(-0.99, (r - a - s) / a)
            f += growth(t, s, ab, b, x) + (b - (r - a - s) / a) * _slope(t, s, ab, b)
        if r > 1 and -cu < r:
            b = max(-0.99, -cu / r)
            g += growth(t, cu, cv, b, p) + (b + cu / r) * _slope(t, cu, cv, b)
        signal = (p * r + cu) / n
        for u in range(len(CUT)):
            if first[0, u] > n and f >= math.log(CUT[u]):
                first[0, u] = t + 1
            if first[4, u] > n and g >= math.log(CUT[u]):
                first[4, u] = time
            rate = min(
                0.5,
                math.sqrt(0.5 * math.log(CUT[u]) / ((0.25 + var0) * math.log(t + 2))),
            )
            ce[u] = min(1.0e140, ce[u] * (1 + rate * signal))
            if first[3, u] > n and ce[u] >= CUT[u]:
                first[3, u] = time
        zsum += signal
        var0 += 0.25 * (signal - zsum / (t + 2)) ** 2
        s += x
        ab += abs(x)
        cu += p
        cv += abs(p)
    for k in range(7):
        first[k] = np.minimum(first[k], first[5])
    return first


@nb.njit(cache=True)
def _slope(t, s, z, b):
    if s <= (t + 2) * b:
        return 0.0
    lo, hi = 0.0, 0.94
    for _ in range(50):
        k = (lo + hi) / 2.0
        if (s - (t + 2) * b) - (z + 1 - s * b) * k + b * (t + 1 - z) * k * k > 0:
            lo = k
        else:
            hi = k
    return lo / (1 + lo * b)


@nb.njit(cache=True)
def verify_roster(h, actual, truth, bill, spent, n):
    m = len(truth)
    f = n + 1
    nt = nc = nr = bad = width = top = right = half = when = 0
    topval = truth.max()
    uniq = (truth == topval).sum() == 1
    for a in range(m):
        r = 1 + (truth > truth[a]).sum()
        hi = m - (h[a] <= n).sum()
        lo = 1 + (h[:, a] <= n).sum()
        nr += int(hi <= 3)
        top += int(hi <= 3 and r > 3)
        width += max(0, hi - lo)
        for b in range(m):
            if a != b:
                assert h[a, b] > 0
                if truth[a] > truth[b]:
                    when += min(n, h[a, b])
                    right += 1
                    half += int(2 * h[a, b] <= n)
                elif h[a, b] <= n:
                    bad += 1
                    f = min(f, h[a, b])
                nc += int(h[a, b] <= n)
        assert h[a, a] == n + 1
    # Reconstruct live decisions in chronological order, batching same-time hits.
    stop = np.full(m, n, np.int32)
    alive = np.ones(m, np.bool_)
    err = lost = 0
    clock = n
    for v in np.unique(h):
        if v > n or alive.sum() <= 1:
            break
        kill = np.zeros(m, np.bool_)
        for a in range(m):
            for b in range(m):
                if alive[a] and alive[b] and h[a, b] == v:
                    kill[b] = True
                    if truth[a] <= truth[b]:
                        err = 1
                    if truth[b] == topval:
                        lost = 1
        alive[kill] = False
        stop[kill] = v
        if alive.sum() <= 1:
            clock = v
            stop[alive] = v
    win = 0
    if alive.sum() == 1:
        win = 1 if truth[alive][0] == topval else -1
    expected = np.array(
        [
            f,
            bad,
            nc,
            int(bad > 0),
            int(top > 0),
            err,
            lost,
            int(win == 1),
            clock,
            stop.sum(),
            width,
            m * (m - 1) - right,
            nr,
            half,
            when,
            int(uniq),
            int(win == 1 and uniq and not err and clock < n),
            win,
        ]
    )
    assert (expected == actual).all()
    for q in range(len(spent)):
        subtotal = full = 0.0
        for a in range(m):
            subtotal += bill[q, a, stop[a] - 1]
            full += bill[q, a, -1]
        assert abs(subtotal / full - spent[q]) < 1.0e-10


@nb.njit(cache=True)
def check_examples(matrix, prices, ids, raw, labels, arr, bills):
    n = matrix.shape[1]
    for r in range(len(ids)):
        roster = labels[r]
        totals = np.empty(20, np.int64)
        for j in range(20):
            totals[j] = matrix[roster[j]].sum()
        for law in range(6):
            order = ids[r, law]
            for j in range(3):
                u = (0, 1, 19)[j]
                v = (1, 0, 4)[j]
                d = matrix[roster[u]] - matrix[roster[v]]
                reference = rederive(d, order, ids[r, 0], law)
                for i in range(4):
                    if max(u, v) < SIZES[i]:
                        for alpha in range(3):
                            z = LOOKUP[i, alpha]
                            assert (reference[:, z] == raw[r, law, :, u, v, z]).all()
            price = np.empty((len(prices), 20, n))
            for q in range(len(prices)):
                for a in range(20):
                    price[q, a] = np.cumsum(prices[q, roster[a], order])
            for vs in range(7):
                for i in range(4):
                    m = SIZES[i]
                    for la in range(3):
                        h = raw[r, law, vs, :m, :m, LOOKUP[i, la]].astype(np.int32)
                        verify_roster(
                            h,
                            arr[r, law, vs, i, la],
                            totals[:m],
                            price,
                            bills[r, law, vs, i, la],
                            n,
                        )


def validate_schedules(ids, seed, models, rowcount):
    n = ids.shape[-1]
    assert np.all(np.sort(ids, axis=-1) == np.arange(n))
    assert np.all(ids[:, 5] == np.arange(n))
    assert np.all(ids[:, 3] < np.arange(n) + n // 4)
    assert np.all(ids[:, 4] < np.arange(n) + 4 * n // 5)
    for i, row in enumerate(ids):
        assert np.array_equal(
            np.random.RandomState(seed + i).permutation(rowcount)[:20], models[i]
        )
        assert np.array_equal(
            np.random.RandomState(500000 + seed + i).permutation(n), row[0]
        )
        for l, stride in ((1, 5), (2, 20)):
            payment = np.argsort(row[l])
            first = np.maximum.accumulate(payment)
            released = np.maximum.accumulate(payment[row[0]])
            dates = np.arange(0, n, stride)
            routine = np.flatnonzero(np.arange(n) % stride != 0)
            assert np.array_equal(
                row[l, dates], row[0, np.searchsorted(released, dates)]
            )
            assert np.array_equal(row[l, routine], np.searchsorted(first, routine))


def subset(reference, key, values):
    a = reference[key]
    for col, expected in values.items():
        assert math.isclose(a[col], expected, rel_tol=2.0e-10, abs_tol=1.0e-12), (
            key,
            col,
            a[col],
            expected,
        )


def check(panels=PANELS, complete=True):
    from scipy.stats import binom

    data = pd.read_csv(ROOT.with_suffix(".csv")).set_index(KEYS).to_dict("index")
    if complete:
        effect = (
            pd.read_csv("results/retirement_contrasts.csv")
            .set_index(KEYS)
            .to_dict("index")
        )
        ci = pd.read_csv("results/retirement_risk.csv").set_index(KEYS)
        assert (
            len(data) == len(ci) == 5040 and len(effect) == 4320 and ci.index.is_unique
        )
        w = ci.errors.values
        n = ci.trials.values
        ok = w > 0
        assert (ci.lower[~ok] == 0).all()
        assert np.allclose(
            binom.sf(w[ok] - 1, n[ok], ci.lower[ok]), 0.025, atol=1.0e-8, rtol=0
        )
        ok = w < n
        assert (ci.upper[~ok] == 1).all()
        assert np.allclose(
            binom.cdf(w[ok], n[ok], ci.upper[ok]), 0.025, atol=1.0e-8, rtol=0
        )
        ci = ci.to_dict("index")
    tested = 0
    for panel in panels:
        matrix, prices, price_fields = load_input(panel)
        n = matrix.shape[1]
        blocks = []
        for b in range(4):
            with np.load(ROOT / f"{panel}-{b}.npz") as f:
                assert (
                    f["n"] == n
                    and f["law"].tolist() == LAWS
                    and f["names"].tolist() == METHODS
                )
                assert f["fields"].tolist() == F and np.array_equal(f["cuts"], CUT)
                assert f["seed"] == 90000000 + PANELS.index(panel) * 1000000 + b * 2500
                labels = f["labels"]
                assert labels.shape == (2500, 20) and np.all(
                    np.diff(np.sort(labels, axis=1), axis=1) > 0
                )
                assert labels.min() >= 0 and labels.max() < len(matrix)
                a = f["data"]
                p = f["spent"]
                assert a.shape == (2500, 6, 7, 4, 3, 18) and p.shape == (
                    *a.shape[:-1],
                    len(prices),
                )
                assert np.all((p >= 0) & (p <= 1.000000001))
                ids = f["example_orders"]
                raw = f["example_hits"]
                assert raw.shape == (3, 6, 7, 20, 20, len(CUT))
                validate_schedules(ids, int(f["seed"]), labels, len(matrix))
                check_examples(matrix, prices, ids, raw, labels, a, p)
                blocks.append((a, p, labels))
        arr, spent, models = [np.concatenate(x) for x in zip(*blocks, strict=True)]
        del blocks, a, p
        truth = matrix.sum(axis=1)[models]
        assert np.array_equal(arr[:, 0, 0], arr[:, 0, 4])
        assert np.array_equal(arr[:, 0, 1], arr[:, 0, 2])
        assert np.array_equal(arr[:, 0, 1], arr[:, 0, 6])
        assert np.array_equal(arr[:, 5, 0], arr[:, 5, 5])
        assert np.array_equal(arr[:, 5, 6], arr[:, 5, 5])
        for i, m in enumerate(SIZES):
            main = truth[:, :m]
            unique = (main == main.max(axis=1, keepdims=True)).sum(axis=1) == 1
            positives = (main[:, :, None] > main[:, None, :]).sum(axis=(1, 2))
            mass = positives.sum()
            directed = m * (m - 1)
            assert mass > 0
            for k, law in enumerate(LAWS):
                for la, level in enumerate(ALPHA):
                    v = arr[:, k, :, i, la, :]
                    u = spent[:, k, :, i, la, :]
                    assert np.all(v[:, :, 2] - v[:, :, 1] == positives[:, None])
                    assert np.all(v[:, :, 11] == (directed - positives)[:, None])
                    assert np.all(v[:, :, 15] == unique[:, None])
                    assert np.array_equal(v[:, :, 0] <= n, v[:, :, 1] > 0)
                    assert np.array_equal(v[:, :, 3] > 0, v[:, :, 1] > 0)
                    assert np.all(v[:, :, 4] <= v[:, :, 3])
                    assert np.all(v[:, :, 6] <= v[:, :, 5]) and np.all(
                        v[:, :, 5] <= v[:, :, 3]
                    )
                    assert np.array_equal(v[:, :, 17] == 1, v[:, :, 7] > 0)
                    assert np.all((v[:, :, 5] == 1) | (v[:, :, 7] == unique[:, None]))
                    assert np.all((v[:, :, 5] == 1) | (v[:, :, 17] >= 0))
                    assert np.all((v[:, :, 8] > 0) & (v[:, :, 8] <= n))
                    assert np.all(
                        (v[:, :, 9] >= v[:, :, 8]) & (v[:, :, 9] <= m * v[:, :, 8])
                    )
                    assert np.all(v[:, :, 13] <= positives[:, None])
                    assert np.all(v[:, :, 14] <= n * positives[:, None])
                    assert np.all(
                        v[:, :, 16]
                        == ((v[:, :, 8] < n) & unique[:, None] & (v[:, :, 5] == 0))
                    )
                    base = None
                    for h, name in enumerate(METHODS):
                        key = panel, law, m, level, name
                        (
                            f,
                            bad,
                            edges,
                            miss,
                            top,
                            err,
                            lost,
                            champ,
                            end,
                            draws,
                            width,
                            den,
                            nt,
                            half,
                            clock,
                            _,
                            early,
                            win,
                        ) = v[:, h].T
                        wrong = (f <= n).sum()
                        rate = wrong / len(f)
                        if law == "shuffle" or name != "Rank-F unadjusted":
                            assert rate <= level + 3 * np.sqrt(
                                level * (1 - level) / len(f)
                            )
                        savings = (m * n - draws) / (m * n)
                        net = savings * (err == 0)
                        good = [net, ((n - end[unique]) / n) * early[unique]]
                        out = dict(
                            n=n,
                            reps=len(f),
                            fwer=rate,
                            false_by_half=(f <= n // 2).mean(),
                            false_edge=bad.sum() / den.sum(),
                            true_edges=(edges - bad).sum() / mass,
                            rank_miss=miss.mean(),
                            top3_miss=top.mean(),
                            top3_count=nt.mean(),
                            mean_width=width.mean() / m,
                            retirement_fwer=err.mean(),
                            lost_best=lost.mean(),
                            correct_champion=champ.mean(),
                            median_time=np.median(end),
                            mean_savings=savings.mean(),
                            true_by_half=half.sum() / mass,
                            true_edge_time=clock.sum() / n / mass,
                            median_saved=np.median(savings),
                            clean_saved=net.mean(),
                            best_is_unique=unique.mean(),
                            champion_pre_end=early.sum() / unique.sum(),
                            champion_saved=good[1].mean(),
                            wrong_sole=(win == -1).mean(),
                            trials_unique=unique.sum(),
                            clean_se=np.std(net, ddof=1) / len(net) ** 0.5,
                        )
                        for q, pf in enumerate(price_fields):
                            metric = (1 - u[:, h, q]) * (err == 0)
                            out[pf] = metric.mean()
                            good.append(metric)
                        subset(data, key, out)
                        if complete:
                            subset(ci, key, dict(trials=len(f), errors=wrong))
                            if base is None:
                                base = good
                            else:
                                report = dict(trials=len(f), unique=unique.sum())
                                for z, title in enumerate(
                                    ["retirement", "champion"] + price_fields
                                ):
                                    diff = base[z] - good[z]
                                    avg = diff.sum() / len(diff)
                                    dev = (
                                        np.square(diff - avg).sum()
                                        / (len(diff) * (len(diff) - 1))
                                    ) ** 0.5
                                    report[title] = avg
                                    report[title + "_lo"] = (
                                        avg - 1.959963984540054 * dev
                                    )
                                    report[title + "_hi"] = (
                                        avg + 1.959963984540054 * dev
                                    )
                                subset(effect, key, report)
                        tested += 1
        del arr, spent, models
    print(
        "PASS",
        tested,
        "all-look retirement cells, costs, matched contrasts and saved witness panels",
    )


if __name__ == "__main__":
    check()
