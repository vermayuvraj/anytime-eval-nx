"""Generate manuscript numbers and the shared summary table from verified outputs."""

from pathlib import Path
import json
import pandas as pd


def percent(x, d=2):
    return f"{100 * x:.{d}f}"


def collect():
    r = json.loads(Path("results/reward_certificate.json").read_bytes())
    s = {row["m"]: row for row in r["sizes"]}
    w = json.loads(Path("results/external/exact.json").read_bytes())
    sample = pd.read_csv("results/retirement.csv")
    m = sample.query("m==20 and alpha==.05 and law=='probe5' and panel!='swe_cost'")
    saving = m.groupby("method").clean_saved.mean()
    paired = (
        pd.read_csv("results/retirement_contrasts.csv")
        .query(
            "m==20 and alpha==.05 and law=='probe5' and panel=='swe_cost' and method=='Kelly cached'"
        )
        .iloc[0]
    )
    cache = (
        pd.read_csv("results/coupled.csv")
        .query("m==20 and alpha==.05 and method=='Kelly cached' and panel!='swe_cost'")
        .groupby("law")
        .nx_gain.mean()
    )
    stress = pd.read_csv("results/fuzz/phase.csv").query("alpha==.05")
    state = pd.read_csv("results/state.csv").query("alpha==.05")
    graph = pd.read_csv("results/fuzz/graph.csv").query("alpha==.05")
    runtime = json.loads(Path("results/package_bench.json").read_bytes())
    values = dict(
        RewardRisk=percent(s[20]["wrong"] / s[20]["all"], 4),
        RewardHalf=percent(s[20]["by_half"] / s[20]["all"], 4),
        RewardWrong=f"{s[20]['wrong']:,}",
        RewardAll=f"{s[20]['all']:,}",
        RewardSafe=str(s[35]["safe"]),
        WildRisk=percent(w["wild"][3]["incidence"], 4),
        WildReduced=percent(w["wild25"][3]["incidence"], 4),
        SaveNX=percent(saving["NX"]),
        SaveKelly=percent(saving["Kelly cached"]),
        SaveRank=percent(saving["Rank-F cached"]),
        SaveCE=percent(saving["CELEUS cached"]),
        SaveCompletion=percent(saving["completion"]),
        SaveGrid=percent(saving["offset-grid"]),
        GainSmall=percent(cache["fifo25"]),
        GainLarge=percent(cache["fifo80"]),
        CallsGain=percent(paired.api_calls),
        CallsLow=percent(paired.api_calls_lo),
        CallsHigh=percent(paired.api_calls_hi),
        RiskMarkov=percent(
            stress.query("kind=='markov' and method=='unadjusted'").risk.max(), 3
        ),
        RiskProtected=percent(
            stress.query("kind=='markov' and method=='NX'").risk.max()
        ),
        StateWorst=percent(state.query("method=='NX'").risk.max()),
        JudgeRisk=percent(
            state.query(
                "panel=='mmlu' and mode=='biased' and method=='unadjusted' and band=='near' and law==0"
            ).risk.iloc[0]
        ),
        MomentumSave=percent(
            state.query(
                "mode=='momentum' and method=='NX' and band=='separated'"
            ).saved.mean()
        ),
        GraphEnvelope=percent(graph.envelope.max(), 3),
        Runtime=f"{runtime['warm_seconds']:.3f}",
        FirstRuntime=f"{runtime['first_seconds']:.3f}",
        GraphPath=percent(graph.path.max(), 3),
        GraphCut=percent(graph.cut.max(), 3),
        GraphDirect=percent(graph.direct.max(), 3),
    )
    scale = pd.read_csv("results/graph_scale.csv")
    comparisons = scale.query(
        "panel=='reward' and law==1 and m==30 and alpha==.05"
    ).set_index("method")
    for key, method in zip(
        ("Direct", "Short", "Path", "Cut", "Holm", "BH"),
        ("direct", "shortcut", "path", "cut", "e-Holm", "e-BH"),
        strict=True,
    ):
        values["Half" + key] = percent(comparisons.loc[method, "half_recall"], 3)
    values["BHError"] = percent(comparisons.loc["e-BH", "fwer"])
    values["BHFDR"] = percent(comparisons.loc["e-BH", "fdr"], 4)
    rows = []
    atlas = pd.concat(
        [pd.read_csv("results/atlas.csv"), pd.read_csv("results/wild_atlas.csv")]
    )
    atlas = atlas.query("grouping=='primary' and outcome=='accuracy'").set_index(
        "panel"
    )
    names = {
        "swe_verified": "SWE Verified",
        "swe_lite": "SWE Lite",
        "bcb": "BigCode Full",
        "bch": "BigCode Hard",
        "bcb_instruct": "Full Instruct",
        "bch_instruct": "Hard Instruct",
        "mmlu": "MMLU",
        "reward": "RewardBench",
        "wild": "WILD",
    }
    for k, label in names.items():
        part = m[m.panel == k].set_index("method")
        row = atlas.loc[k]
        rows.append(
            [
                label,
                str(int(row.models)),
                f"{int(row.n):,}",
                f"{row.pair_icc:.3f}",
                percent(part.loc["Rank-F unadjusted", "fwer"]),
                percent(part.loc["NX", "fwer"]),
                percent(part.loc["Kelly cached", "clean_saved"]),
                percent(part.loc["NX", "clean_saved"]),
            ]
        )
    return values, rows


def write():
    values, rows = collect()
    path = Path("paper")
    path.joinpath("claims.tex").write_text(
        "".join("\\newcommand{\\" + k + "}{" + v + "}\n" for k, v in values.items()),
        encoding="utf8",
    )
    path.joinpath("panel_rows.tex").write_text(
        "\\newcommand{\\PanelRows}{%\n"
        + "".join(" & ".join(r) + r" \\" + "%\n" for r in rows)
        + "}\n",
        encoding="utf8",
    )
    Path("results/headline.json").write_text(
        json.dumps(dict(numbers=values, rows=rows), indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    write()
