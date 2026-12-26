"""Exact size-m subleaderboard failure incidence by counting independent vertex sets."""

from functools import lru_cache
from pathlib import Path
import math
import numpy as np, pandas as pd
from experiments.census import METHODS
from scripts.monitor import Monitor
from scripts.panels import NAMES, load


def independent_polynomial(n, edges, degree):
    """Coefficient j counts j-sets containing no edge. Exact integer arithmetic."""
    masks = [0] * n
    for i, j in edges:
        a, b = int(i), int(j)
        masks[a] |= 1 << b
        masks[b] |= 1 << a

    @lru_cache(None)
    def solve(active):
        if not active:
            return (1,)
        v = active
        live = 0
        best = -1
        while v:
            z = v & -v
            i = z.bit_length() - 1
            v -= z
            d = (masks[i] & active).bit_count()
            if d > 0:
                live |= z
            if d > best:
                best = d
                root = i
        if active != live:
            k = (active ^ live).bit_count()
            b = solve(live)
            return tuple(
                sum(
                    b[j] * math.comb(k, r - j)
                    for j in range(max(0, r - k), min(r + 1, len(b)))
                )
                for r in range(min(degree + 1, k + len(b)))
            )
        rest = active ^ (1 << root)
        a = solve(rest)
        b = solve(rest & ~masks[root])
        return (a[0],) + tuple(
            (a[r] if r < len(a) else 0) + (b[r - 1] if r <= len(b) else 0)
            for r in range(1, min(degree + 1, max(len(a), len(b) + 1)))
        )

    p = solve((1 << n) - 1)
    solve.cache_clear()
    return p + (0,) * (degree + 1 - len(p))


def scenarios(key, s):
    yes = s.eligible.to_numpy()
    scopes = {"eligible": yes}
    if not yes.all():
        scopes["unfiltered"] = np.ones(len(s), bool)
    if key == "reward":
        org = s.model.str.split("__").str[0]
        scopes.update(
            {
                "one_per_org": (~org.duplicated()).to_numpy(),
                "no_cost": (~s.model.str.contains("cost", case=False)).to_numpy(),
                "top_half": (
                    s.accuracy.rank(ascending=False, method="first") <= len(s) // 2
                ).to_numpy(),
            }
        )
        for k in org.unique():
            scopes["without_" + k] = (org != k).to_numpy()
    return scopes


def main():
    rows = []
    for key in NAMES:
        _, s, _ = load(key, True)
        for src in Path("results/census").glob(key + "-*.npz"):
            order = src.stem.split("-")[1]
            with np.load(src) as d:
                g = d["gap"]
                mx = d["peak"]
                i = d["i"]
                j = d["j"]
            v = np.maximum(
                mx[:, :, 0] * (g <= 0)[:, None], mx[:, :, 1] * (g >= 0)[:, None]
            )
            for scope, keep in scenarios(key, s).items():
                if scope != "eligible" and order != "source":
                    continue
                n = int(sum(keep))
                idx = np.cumsum(keep) - 1
                for level in [0.01, 0.05, 0.10] if scope == "eligible" else [0.05]:
                    for m in [2, 5, 10, 20, 30, n] if scope == "eligible" else [20]:
                        if n < m:
                            continue
                        tot = math.comb(n, m)
                        thresh = m * (m - 1) / level
                        for k, method in enumerate(METHODS):
                            if scope != "eligible" and k > 0:
                                continue
                            # For non-Rank tests the tuning parameter is held at 0.05.
                            sel = (v[:, k] >= thresh) & keep[i] & keep[j]
                            if sel.any():
                                edges = list(zip(idx[i[sel]], idx[j[sel]]))
                                if m == n:
                                    good = 0
                                elif m == 2:
                                    good = tot - len(edges)
                                else:
                                    good = independent_polynomial(n, edges, m)[m]
                            else:
                                good = tot
                            rows.append(
                                dict(
                                    panel=key,
                                    order=order,
                                    scope=scope,
                                    method=method,
                                    alpha=level,
                                    m=m,
                                    n=n,
                                    edges=int(sel.sum()),
                                    good=good,
                                    total=tot,
                                    fail=tot - good,
                                    incidence=(tot - good) / tot,
                                )
                            )
    df = pd.DataFrame(rows).sort_values(
        ["panel", "scope", "order", "alpha", "m", "method"]
    )
    df.to_csv("results/subsets.csv", index=False, float_format="%.16g")
    print(
        df.query(
            "panel=='reward' and order=='source' and scope=='eligible' and method=='Rank-F' and alpha==.05"
        ).to_string(index=False)
    )
    print(
        df.query("panel=='reward' and order=='source' and scope!='eligible'")
        .sort_values("incidence")
        .head(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with Monitor("subsets"):
        main()
