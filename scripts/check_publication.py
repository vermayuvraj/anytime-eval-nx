"""Audit publication values against stored results independently of the writers."""

from pathlib import Path
import json
import re
import hashlib
import math
import numpy as np
import pandas as pd
import pymupdf as pdf
from PIL import Image


def read(p):
    return json.loads(Path(p).read_bytes())


def fmt(x, d=2):
    return format(100 * x, f".{d}f")


def numbers():
    result = read("results/headline.json")
    seen = result["numbers"]
    expected = {}
    census = read("results/reward_certificate.json")["sizes"]
    n = math.comb(57, 20)
    row = census[18]
    expected.update(
        RewardWrong=format(n - row["safe"], ","),
        RewardAll=format(n, ","),
        RewardSafe=str(census[33]["safe"]),
        RewardRisk=fmt(1 - row["safe"] / n, 4),
        RewardHalf=fmt(row["by_half"] / n, 4),
    )
    assert all(z["safe"] == 0 for z in census[34:])
    wild = read("results/external/exact.json")
    for key, label in [("wild", "WildRisk"), ("wild25", "WildReduced")]:
        v = wild[key][3]
        expected[label] = fmt(v["fail"] / v["total"], 4)
    paneldata = pd.read_csv("results/retirement.csv")
    sub = paneldata[
        (paneldata.law == "probe5") & (paneldata.m == 20) & (paneldata.alpha == 0.05)
    ]
    sub = sub.set_index(["panel", "method"])
    names = [
        "swe_verified",
        "swe_lite",
        "bcb",
        "bch",
        "bcb_instruct",
        "bch_instruct",
        "mmlu",
        "reward",
        "wild",
    ]
    methods = {
        "NX": "SaveNX",
        "Kelly cached": "SaveKelly",
        "Rank-F cached": "SaveRank",
        "CELEUS cached": "SaveCE",
        "completion": "SaveCompletion",
        "offset-grid": "SaveGrid",
    }
    for label, key in methods.items():
        expected[key] = fmt(
            sum(sub.loc[p, label].clean_saved for p in names) / len(names)
        )
    for panel, row in zip(names, result["rows"], strict=True):
        s = pd.read_parquet(f"data/processed/{panel}_scores.parquet")
        x = np.stack(s.loc[s.eligible, "score"])
        d = pd.read_csv("results/" + ("wild_" if panel == "wild" else "") + "atlas.csv")
        a = d[
            (d.panel == panel) & (d.grouping == "primary") & (d.outcome == "accuracy")
        ].iloc[0]
        assert row[1:] == [
            str(len(x)),
            format(x.shape[1], ","),
            format(a.pair_icc, ".3f"),
            fmt(sub.loc[panel, "Rank-F unadjusted"].fwer),
            fmt(sub.loc[panel, "NX"].fwer),
            fmt(sub.loc[panel, "Kelly cached"].clean_saved),
            fmt(sub.loc[panel, "NX"].clean_saved),
        ]
    assert fmt(sub.loc["swe_cost", "NX"].api_calls) == "33.00"
    assert fmt(sub.loc["swe_cost", "Kelly cached"].api_calls) == "28.48"
    assert fmt(sub.loc["wild", "Rank-F unadjusted"].retirement_fwer) == "2.47"
    cost = pd.read_csv("results/retirement_contrasts.csv").set_index(
        ["panel", "law", "m", "alpha", "method"]
    )
    row = cost.loc["swe_cost", "probe5", 20, 0.05, "Kelly cached"]
    expected.update(
        CallsGain=fmt(row.api_calls),
        CallsLow=fmt(row.api_calls_lo),
        CallsHigh=fmt(row.api_calls_hi),
    )
    paired = pd.read_csv("results/coupled.csv").set_index(
        ["panel", "law", "m", "alpha", "method"]
    )
    for law, key in [("fifo25", "GainSmall"), ("fifo80", "GainLarge")]:
        diff = 0
        for p in names:
            nx = paneldata.set_index(["panel", "law", "m", "alpha", "method"]).loc[
                p, law, 20, 0.05, "NX"
            ]
            diff += (
                nx.clean_saved
                - paired.loc[p, law, 20, 0.05, "Kelly cached"].clean_saved
            )
        expected[key] = fmt(diff / len(names))
    phase = pd.read_csv("results/fuzz/phase.csv").set_index(
        ["kind", "x", "y", "alpha", "method"]
    )
    expected["RiskMarkov"] = fmt(
        phase.loc["markov", 250, 0.95, 0.05, "unadjusted"].risk, 3
    )
    expected["RiskProtected"] = fmt(
        phase.xs(("markov", 0.05, "NX"), level=[0, 3, 4]).risk.max()
    )
    state = pd.read_csv("results/state.csv").set_index(
        ["panel", "band", "law", "mode", "method", "alpha"]
    )
    expected["StateWorst"] = fmt(state.xs(("NX", 0.05), level=[4, 5]).risk.max())
    expected["MomentumSave"] = fmt(
        state.xs(("separated", "momentum", "NX", 0.05), level=[1, 3, 4, 5]).saved.mean()
    )
    expected["JudgeRisk"] = fmt(
        state.loc["mmlu", "near", 0, "biased", "unadjusted", 0.05].risk
    )
    graph = pd.read_csv("results/fuzz/graph.csv")
    for k in ("envelope", "cut", "path", "direct"):
        expected["Graph" + k.title()] = fmt(graph.loc[graph.alpha == 0.05, k].max(), 3)
    scale = pd.read_csv("results/graph_scale.csv").set_index(
        ["panel", "law", "m", "alpha", "method"]
    )
    for k, v in {
        "Direct": "direct",
        "Short": "shortcut",
        "Path": "path",
        "Cut": "cut",
        "Holm": "e-Holm",
        "BH": "e-BH",
    }.items():
        expected["Half" + k] = fmt(scale.loc["reward", 1, 30, 0.05, v].half_recall, 3)
    bh = scale.loc["reward", 1, 30, 0.05, "e-BH"]
    expected.update(BHError=fmt(bh.fwer), BHFDR=fmt(bh.fdr, 4))
    timing = read("results/package_bench.json")
    expected.update(
        Runtime=f"{sorted(timing['warm_runs'])[1]:.3f}",
        FirstRuntime=f"{timing['first_seconds']:.3f}",
    )
    assert set(seen) == set(expected)
    assert seen == expected, [
        (k, seen[k], v) for k, v in expected.items() if seen[k] != v
    ]
    return result


def references():
    refs = read("docs/references.json")
    bib = Path("paper/references.bib").read_text(encoding="utf8")
    ids = re.findall(r"@misc\{([a-z]+),", bib)
    assert len(ids) == len(set(ids)) == len(refs)
    for version, meta in refs.items():
        assert meta["url"] == "https://arxiv.org/abs/" + version
        assert meta["url"] in bib and meta["title"][0].replace("$e$", "e") in bib
        assert all(author in bib for author in meta["author"])
        file = Path(".cache/refs") / (version + ".pdf")
        if file.exists():
            assert hashlib.sha256(file.read_bytes()).hexdigest() == meta["sha256"]
            with pdf.open(file) as doc:
                assert len(doc) == meta["pages"]
    aux = Path("paper/main.aux")
    if aux.exists():
        citations = set(
            re.findall(r"\\bibcite\{([^}]+)\}", aux.read_text(encoding="utf8"))
        )
        assert citations == set(ids)
    print("PASS", len(ids), "reference records and all locally cached PDFs")


def check():
    data = numbers()
    references()
    report = Path("FINAL_REPORT.md").read_text(encoding="utf8")
    macros = Path("paper/claims.tex").read_text(encoding="utf8")
    appendix = Path("paper/proofs.tex").read_text(encoding="utf8")
    table = Path("paper/panel_rows.tex").read_text(encoding="utf8")
    assert appendix.count(r"\tag{") == 14
    assert appendix.count(r"\section{") == 7
    for row in data["rows"]:
        assert " & ".join(row) in table
        assert "| " + " | ".join(row) + " |" in report
    for k, value in data["numbers"].items():
        assert "\\newcommand{\\" + k + "}{" + value + "}" in macros
        if k not in {"GraphPath", "GraphCut", "GraphDirect"}:
            assert value in report
    for k in range(1, 7):
        (image,) = Path("figures").glob(f"fig{k}_*.png")
        with Image.open(image) as im:
            assert min(im.info["dpi"]) >= 299
            im.verify()
        with pdf.open(image.with_suffix(".pdf")) as vector:
            assert len(vector) == 1 and vector[0].get_text().strip()
    print(
        "PASS",
        len(data["numbers"]),
        "derived claims, nine table rows, six figures, proofs and report",
    )


if __name__ == "__main__":
    check()
