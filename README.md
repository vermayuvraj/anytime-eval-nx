# Anytime leaderboards under restricted access and stateful evaluation

**anytime-eval-nx** is a CPU-only Python package for comparing systems before every benchmark task has finished. It supports private draws from an accessible set, deterministic queue steps, and explicit error budgets for changing scores and judge mistakes.

[Yuvraj Verma](https://www.yuvrajverma.tech/) · [ORCID](https://orcid.org/0009-0004-2138-3159) · [Citation](CITATION.cff) · [Mathematical proofs](docs/proofs/) · [Research report](FINAL_REPORT.md)

## What changes when task order changes?

On 2,985 frozen RewardBench items, the same 10,000 sampled rosters of 20 judges give very different results at a nominal 5% family error level. Each count is the number of rosters with **at least one false pairwise claim at any look**.

| Schedule | Rank-F assuming a uniform shuffle | NX using actual access |
|:--|--:|--:|
| Uniform shuffle | 1 | 2 |
| One global draw every five tasks | 9,972 | 0 |
| Released file order | 9,999 | 0 |

The uniform-permutation assumption holds in the first row. On a fixed queue NX relies on deterministic completion. A zero is an observed count. The exact census over **all** 20-judge subsets gives 99.9935% with a false direction for the direct Rank-F rule in file order. This is a replay on equally weighted items and does not establish how any deployed leaderboard was run.

Across nine partly overlapping panels with one global draw in five, NX saved **46.25%** of model–item evaluations on average, versus **43.12%** for cached Kelly. A wrong live retirement earns zero savings. The state and judge interventions are simulations on archived scores.

[Reproduction record](docs/reproduction.md) · [Matched replays and uncertainty](results/retirement_risk.csv) · [Exact census](results/reward_certificate.json) · [Savings](results/retirement.csv) · [Study limitations](FINAL_REPORT.md)

![Effect of task order on errors across benchmark panels](figures/fig2_failure_audit.png)

## Install

Python 3.10 or newer and NumPy are sufficient for the core package. Install from this repository. The optional `fast` extra enables Numba.

```sh
python -m pip install "anytime-eval-nx @ git+https://github.com/vermayuvraj/anytime-eval-nx.git"
```

## Try a fixed panel

Rows are tasks and columns are systems. The seed is for replicating this example. Keep future draws private in a live evaluation.

```python
import numpy as np
from anytime_nx import replay
scores = np.random.default_rng(14).random((500, 3)) < [0.9, 0.6, 0.25]
result = replay(scores, probe_every=5, seed=42)
print(result.rank_low, result.rank_high)
```

## Evaluate systems as tasks arrive

Supply `evaluate(item)` to return one score in [0, 1] per system in a stable order. The following example assumes fixed clean scores and a known horizon.

```python
from anytime_nx import Audit
audit = Audit(n=500, m=20, probe_every=5)
for _ in range(audit.n):
    audit.observe(evaluate(audit.ask()))
    result = audit.snapshot()
```

- `result.edges[i, j]` certifies that i beats j. Rank endpoints are inclusive and start at one. `result.top_k(3)` returns guaranteed membership and exclusion masks.
- `result.gap_low` and `result.gap_high` bound mean gaps. `result.direct_time` records the first direct or deterministic decisions, with zero for unresolved comparisons.
- `replay` monitors direct comparisons throughout and evaluates additional graph implications at the end. Use `Audit.snapshot()` for these implications at intermediate looks.

## What the guarantee requires

Fix the roster, horizon and full continuation. The target is the clean terminal mean under that continuation. Arbitrary clustering is allowed. An unrestricted adaptive score stream can force the audit to wait for completion.

1. Draw uniformly from the declared set using fresh, private randomness. `width=B` opens the first B unpaid items. `probe_every=5` opens the whole unpaid set at steps 1, 6, 11 and so on, and takes the first unpaid item otherwise.
2. If state can change unpaid gaps, set `movement` to cover all adverse changes in their sum. Pass `spent` for each new charge and optionally `remaining` to tighten the future allowance. A write changing at most two unpaid gaps by 0.2 each costs 0.4.
3. Set `judge` to bound cumulative positive error in each direction. An absolute error cap suffices for both directions. Defaults of zero require static scores and exact measurements.
4. Retirement is a separate policy. Withdrawing a competitor must preserve the other systems' scores and schedule under the declared continuation. The streaming interface takes complete score vectors.

The mathematical argument uses real arithmetic. The package uses double precision with margins and rejects contradictory graphs. Exercise care with nearly tied continuous scores and large budgets.

[Terminal target](docs/proofs/terminal.md) · [Simultaneous ranks](docs/proofs/leaderboard.md) · [FIFO lower bounds](docs/proofs/access.md) · [Cached comparison](docs/proofs/coupling.md)

## Reproduce the study

```sh
git clone https://github.com/vermayuvraj/anytime-eval-nx.git
cd anytime-eval-nx
python -m pip install -e ".[figures]"
python reproduce_all.py
python scripts/compare_release.py
```

This quick path regenerates the six figures from aggregate data and runs a small demo. It requires no benchmark downloads after installation. For the research tests, install `requirements.txt` and run `python -m pytest -q`. Two integration cases require regenerated archives and are marked as skipped until those files exist. Two offline fixtures exercise both data layouts without a download. The original experiments used Python 3.12, 24 CPU workers and a 22 GB process memory limit.

Run `python reproduce_all.py --full` for the data and simulation pipeline. It downloads the pinned public files from their original sources, checks digests, runs large simulations and verifies the resulting arrays. It can take many hours and requires several gigabytes of disk space. The [data guide](docs/data.md) and [baseline specifications](docs/baseline_specs.md) give the selection rules and controls. The [proofs](docs/proofs/) and [reference records](docs/references.json) accompany the implementation.

A fresh checkout rebuilt the study from 2,631 verified input files in about 68 minutes on the original workstation, excluding downloads. All 109 tests passed. The 28 Parquet files, 1,686 simulation archives and six PNG figures matched byte for byte. Run `python scripts/compare_release.py --full` after the full pipeline to compare your files. See the [reproduction guide](docs/reproduction.md), [machine-readable results](docs/reproduction.json) and [SHA-256 manifest](docs/result_files.sha256).

## Scope and citation

The software is distributed under the [MIT license](LICENSE). The repository contains aggregate results, synthetic checks, public source indexes and retrieval instructions. It excludes raw third-party responses, task content and private development history. Each external source retains its own terms. Review the [source records](docs/source_terms.json) before retrieval or redistribution.

Use [CITATION.cff](CITATION.cff) for the software citation. This is a research implementation. The reported gains depend on the evaluation schedule, panel and stated budgets.
