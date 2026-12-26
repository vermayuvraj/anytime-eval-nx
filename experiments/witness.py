"""Generate small public witnesses for the frozen RewardBench failure audit."""

import numpy as np, networkx as nx, json, math
from pathlib import Path
from scripts.panels import load
from experiments.subsets import independent_polynomial
from scripts.monitor import Monitor


def main():
    t, s, x = load("reward")
    n = len(x)
    q = np.load("results/census/reward-source.npz")
    w = q["peak"][:, 0, :]
    g = q["gap"]
    i = q["i"]
    j = q["j"]
    assert not (g == 0).any()
    bad = np.where(g < 0, w[:, 0], w[:, 1])
    weaker = np.where(g < 0, i, j)
    stronger = np.where(g < 0, j, i)
    # Separate implementation for first hits at every integer size, using log arithmetic.
    step = np.arange(x.shape[1])
    r = len(step) - step
    peaks = []
    when = []
    lo = []
    hi = []
    for a, b in zip(weaker, stronger):
        d = (x[a] - x[b]).astype(float)
        past = d.cumsum() - d
        bias = np.maximum(-0.99, np.minimum(1.0, -past / r))
        l = np.stack(
            [
                np.cumsum(np.log1p(k * ((d - bias) / (1 + bias))))
                for k in (0.03, 0.06, 0.12, 0.25, 0.5)
            ]
        )
        peak = np.logaddexp.reduce(l, axis=0) - np.log(5.0)
        peaks.append(peak.max())
        when.append(peak.argmax() + 1)
        lo.append(peak[: len(r) // 2].max())
        hi.append(peak[: 3 * len(r) // 4].max())
    assert np.max(np.abs(np.log(bad) - peaks)) < 1e-8
    output = {
        "models": s.model.to_list(),
        "n_items": len(t),
        "alpha": 0.05,
        "covers": {},
        "sizes": [],
    }
    for m in range(2, n + 1):
        threshold = m * (m - 1) * 20
        den = math.comb(n, m)

        def count(arr):
            sel = np.asarray(arr) >= np.log(threshold)
            edges = list(zip(weaker[sel], stronger[sel]))
            p = independent_polynomial(n, edges, m)
            return p[m]

        good = count(peaks)
        output["sizes"].append(
            dict(
                m=m,
                threshold=threshold,
                all=den,
                safe=good,
                wrong=den - good,
                by_half=den - count(lo),
                by_three_quarters=den - count(hi),
            )
        )
        if m not in [36, 57]:
            continue
        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_edges_from(
            (int(a), int(b)) for a, b, v in zip(weaker, stronger, bad) if v >= threshold
        )
        color = nx.coloring.greedy_color(nx.complement(G), strategy="DSATUR")
        blocks = [
            [k for k in range(n) if color[k] == c] for c in sorted(set(color.values()))
        ]
        witness = []
        for inds in blocks:
            for a in inds:
                for b in inds:
                    if a >= b:
                        continue
                    h = np.flatnonzero((i == a) & (j == b)).item()
                    pr = int(when[h])
                    witness.append(
                        dict(
                            winner=int(weaker[h]),
                            loser=int(stronger[h]),
                            prefix=pr,
                            sum_prefix=int(
                                (x[weaker[h], :pr] - x[stronger[h], :pr]).sum()
                            ),
                            terminal=int(-abs(g[h])),
                            log_capital=float(peaks[h]),
                        )
                    )
        output["covers"][str(m)] = dict(groups=blocks, witnesses=witness)
    Path("results/reward_certificate.json").write_text(json.dumps(output, indent=2))
    print({k: len(v["groups"]) for k, v in output["covers"].items()})
    print([z for z in output["sizes"] if z["m"] in [5, 10, 20, 35, 36, 57]])


if __name__ == "__main__":
    with Monitor("witness"):
        main()
