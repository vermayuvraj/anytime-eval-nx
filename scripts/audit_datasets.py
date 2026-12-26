"""Descriptive dependence diagnostics. ICC and Kish numbers are not coverage proofs."""

import numpy as np, pandas as pd
from monitor import Monitor
from panels import load, groups, orders, OUT, NAMES


def paired(g):
    a, b = np.triu_indices(len(g), 1)
    return g.diagonal()[a] + g.diagonal()[b] - 2 * g[a, b]


def anova(x, labels):
    idx, levels = pd.factorize(labels, sort=True)
    n = x.shape[1]
    k = len(levels)
    w = np.bincount(idx)
    y = x - x.mean(axis=1, keepdims=True)
    total = y @ y.T
    v = np.stack([np.bincount(idx, weights=row) for row in y]) / np.sqrt(w)
    between = v @ v.T
    b = between / (k - 1)
    e = (total - between) / (n - k)
    n0 = (n - w @ w / n) / (k - 1)

    def rho(B, E):
        d = B + (n0 - 1) * E
        return np.divide(B - E, d, out=np.full_like(B, np.nan), where=d > 1e-11)

    single = rho(np.diag(b), np.diag(e))
    diff = rho(paired(b), paired(e))
    # Paired group variance divided by sum of two marginal group variances.
    a, c = np.triu_indices(len(x), 1)
    denom = between.diagonal()[a] + between.diagonal()[c]
    ratio = np.divide(
        paired(between), denom, out=np.full_like(denom, np.nan), where=denom > 1e-11
    )
    return w, single, diff, ratio, between


def ac(x, k):
    a = x[:, :-k]
    b = x[:, k:]
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    v = (a * a).sum(axis=1) * (b * b).sum(axis=1)
    return np.divide(
        (a * b).sum(axis=1), np.sqrt(v), out=np.full(len(v), np.nan), where=v > 1e-12
    )


def main(keys=NAMES, prefix=""):
    diag = []
    lag = []
    pairs = []
    scores = []
    gaps = []
    for key in keys:
        items, t, X = load(key)
        m, n = X.shape
        x = X.astype(float)
        models = t.model.to_numpy()
        a, b = np.triu_indices(m, 1)
        y = x - x.mean(axis=1, keepdims=True)
        z = np.linalg.norm(y, axis=1)
        cor = y @ y.T / np.maximum(1e-15, np.outer(z, z))
        cor[z == 0, :] = np.nan
        cor[:, z == 0] = np.nan
        order = np.argsort(-x.mean(axis=1), kind="stable")
        gap = (x[order[:-1]] - x[order[1:]]).mean(axis=1)
        gaps.append(
            pd.DataFrame(
                dict(
                    panel=key,
                    rank=np.arange(1, m),
                    above=models[order[:-1]],
                    below=models[order[1:]],
                    gap=gap,
                )
            )
        )
        fields = {"accuracy": x}
        for col in ["margin", "cost", "api_calls", "input_tokens", "output_tokens"]:
            if col in t:
                v = t[col].dropna()
                if len(v) > 1:
                    fields[col] = np.stack(v).astype(float)
        oo = orders(items)
        for outcome, u in fields.items():
            for name, labels in groups(items).items():
                w, r, p, ratio, B = anova(u, labels)
                k = len(w)
                gini = (2 * np.dot(np.arange(1, k + 1), np.sort(w)) / (k * n)) - (
                    k + 1
                ) / k
                wbar = w @ w / n
                rho = np.nanmedian(r)
                deff = 1 + max(0, rho) * (wbar - 1)
                d = dict(
                    panel=key,
                    outcome=outcome,
                    grouping=name,
                    models=len(u),
                    n=n,
                    clusters=k,
                    largest=w.max(),
                    smallest=w.min(),
                    largest_share=w.max() / n,
                    ratio=w.max() / w.min(),
                    singletons=(w == 1).sum(),
                    giants_10pct=(w >= 0.1 * n).sum(),
                    gini=gini,
                    icc=rho,
                    icc_p10=np.nanquantile(r, 0.1),
                    icc_p90=np.nanquantile(r, 0.9),
                    pair_icc=np.nanmedian(p),
                    pair_icc_p90=np.nanquantile(p, 0.9),
                    pair_icc_max=np.nanmax(p),
                    interaction_ratio=np.nanmedian(ratio),
                    interaction_p90=np.nanquantile(ratio, 0.9),
                    design_effect=deff,
                    n_eff=n / deff,
                    kish_clusters=n / wbar,
                    mean_error_correlation=np.nanmean(cor[a, b])
                    if outcome == "accuracy"
                    else np.nan,
                    median_gap=np.median(gap) if outcome == "accuracy" else np.nan,
                )
                diag.append(d)
                if outcome == "accuracy" and name == "primary":
                    pairs.append(
                        pd.DataFrame(
                            dict(
                                panel=key,
                                i=a,
                                j=b,
                                model_a=models[a],
                                model_b=models[b],
                                gap=x.mean(1)[a] - x.mean(1)[b],
                                error_correlation=cor[a, b],
                                pair_icc=p,
                                interaction_ratio=ratio,
                                between_ss=paired(B),
                            )
                        )
                    )
                    scores.append(
                        pd.DataFrame(
                            dict(
                                panel=key,
                                model=models,
                                icc=r,
                                mean=x.mean(axis=1),
                                between_ss=np.diag(B),
                            )
                        )
                    )
            for name, idx in oo.items():
                xn = u[:, idx]
                for k in [1, 2, 5, 10, 20]:
                    rr = ac(xn, k)
                    lag.append(
                        dict(
                            panel=key,
                            outcome=outcome,
                            ordering=name,
                            lag=k,
                            median=np.nanmedian(rr),
                            p10=np.nanquantile(rr, 0.1),
                            p90=np.nanquantile(rr, 0.9),
                            mean=np.nanmean(rr),
                        )
                    )
    diag = pd.DataFrame(diag)
    lag = pd.DataFrame(lag)
    for name, df in [
        ("dataset_diagnostics", diag),
        ("lag", lag),
        ("pair_diagnostics", pd.concat(pairs)),
        ("model_diagnostics", pd.concat(scores)),
        ("gaps", pd.concat(gaps)),
    ]:
        df.to_parquet(
            OUT / (prefix + name + ".parquet"), index=False, compression="zstd"
        )
    table = diag.query("outcome=='accuracy' and grouping=='primary'")
    q = (
        lag.query("outcome=='accuracy' and lag==1")
        .pivot(index="panel", columns="ordering", values="median")
        .add_prefix("lag1_")
    )
    table = table.join(q, on="panel")
    table.to_csv("results/" + prefix + "atlas.csv", index=False, float_format="%.12g")
    print(
        table[
            [
                "panel",
                "n",
                "models",
                "icc",
                "pair_icc",
                "pair_icc_p90",
                "interaction_ratio",
                "lag1_group",
                "median_gap",
                "largest_share",
                "n_eff",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with Monitor("diagnostics"):
        main()
