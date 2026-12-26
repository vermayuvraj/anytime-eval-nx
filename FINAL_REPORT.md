# Anytime evaluation on clustered, stateful benchmarks

## Executive findings

**The public order can decide the wrong winner.** On 2,985 RewardBench items, the finite-population Rank-F grid with a 5% family threshold gave at least one wrong direction for **1,210,190,904,289,731 of 1,210,269,541,711,230** size-20 judge subsets (99.9935%). By halfway the incidence was 99.9503%. Only 84 size-35 subsets avoided an error. Every subset of size 36 through 57 had one. The calculation used all released binary judgments with matching keys and the common released file order. The target was the unweighted full-panel mean.

This is a deterministic census of what happens if an evaluator treats the file order as a uniform random permutation. It establishes an assumption failure for that replay. The archive supplies no evidence that any operator deployed that procedure. The Rank-F published design has a valid uniform-permutation setting. The direct comparison here is a sufficient condition for the published shortcut, so the count is a lower bound for that shortcut under the same misuse. [Exact counting proof](docs/proofs/census.md) · [Subset certificate](results/reward_certificate.json)

**The effect travels to a mixed battery.** The WILD study selected 6,454 items from 26 tasks for 65 systems, using a rule committed before reading the response payload. Grouping by task and subtask gives 96.4790% exact error incidence at size 20. Dropping BigCodeBench gives 98.1463%. A uniform shuffle yielded one wrong family in 10,000 sampled rosters. These are constructed orders. The result concerns the retained battery, which overlaps other panels. [External comparison](docs/external.md)

**A small change in scheduling makes inference possible.** At payments 1, 6, 11 and so on, choose uniformly from the unpaid items. On intervening payments, take the first remaining item in the queue. Under this schedule the proposed rule, NX, saved **46.25%** of model–item evaluations on average across nine panels. Cached Kelly saved 43.12%, cached Rank-F 39.77%, cached CELEUS 39.77%, the adjusted grid 41.81% and deterministic completion 14.53%. Credit was zero on any run with a false live retirement. The full-monitor failure rate was measured separately.

## What the method guarantees

The target is the eventual clean mean under a specified continuation. It may depend on history. The evaluator needs a fresh uniform draw from a declared accessible set, bounds on future changes to unpaid scores and a cumulative bound on judge error. For a fixed clean score table these two allowances are zero. A forced payment can update the observed sum even when the method places no bet.

1. **A random terminal target.** A martingale defined using the unobserved potential scores dominates the practical evidence at the actual terminal gap. This comparison holds path by path. It permits refunds for unused state allowances and bounds the impact of corrupted observations on later bets. [Proof](docs/proofs/terminal.md)
2. **A sharp limit on early stopping.** With arbitrary carryover, a time-dependent system can imitate a winner of gap δ for the first floor(N/(1+δ)) observations. No level-α procedure can have power above α during that prefix. Under FIFO access, a count of possible hits gives an exact minimax risk curve for unit power with both state movement and judge replacements. A collision argument gives a matching delay scale for partial power. [Obstruction](docs/proofs/obstruction.md) · [FIFO proof](docs/proofs/access.md)
3. **One budget for the leaderboard.** The sum of the oracle martingales covers every directed comparison on a common event. A path certificate uses the two slopes to eliminate an unknown intermediate score. A cut certificate exploits mandatory nulls, and a convex dual gives a sufficient test even before numerical optimization converges. The same event protects ranks and Top-K membership. Frozen e-BH instead controls expected false discovery proportion at a common stopping time. [Graph proofs](docs/proofs/leaderboard.md)
4. **An optimal worst-case cache delay.** A uniformly random order can be coupled to a FIFO queue of width B so every prefix is ready with at most N−B extra payments. No coupling can improve this worst-case guarantee. The comparison requires scores that can be reused across orders. [Proof](docs/proofs/coupling.md)

## Measured performance

The following table uses 10,000 matched rosters per panel, 20 models, nominal 5% and one global probe in five. Risk is any false comparison over the full path. Savings count avoided work under retirement, assigning zero to runs with a wrong live retirement. Every method receives the same deterministic completion rule. The last four columns are percentages. A reported zero means no observed event at this precision.

| Panel | Models | Items | Paired ICC | Unadjusted risk | NX risk | Cached Kelly saved | NX saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| SWE Verified | 172 | 500 | 0.015 | 0.75 | 0.00 | 38.47 | 42.92 |
| SWE Lite | 84 | 300 | 0.010 | 0.00 | 0.00 | 29.06 | 34.98 |
| BigCode Full | 151 | 1,140 | 0.010 | 0.14 | 0.00 | 39.10 | 44.49 |
| BigCode Hard | 192 | 148 | 0.005 | 0.00 | 0.00 | 14.68 | 15.80 |
| Full Instruct | 126 | 1,140 | 0.001 | 0.02 | 0.01 | 31.35 | 37.69 |
| Hard Instruct | 170 | 148 | 0.029 | 0.00 | 0.00 | 11.25 | 12.14 |
| MMLU | 33 | 14,042 | 0.016 | 0.62 | 0.00 | 87.63 | 89.38 |
| RewardBench | 57 | 2,985 | 0.108 | 99.72 | 0.00 | 62.33 | 62.93 |
| WILD | 65 | 6,454 | 0.055 | 72.64 | 0.00 | 74.24 | 75.90 |

The 37 SWE Verified protocols with call records provide a cost sensitivity. NX saved 33.00% of API calls versus 28.48% for cached Kelly. The paired gain was 4.52 percentage points, with a pointwise 95% Monte Carlo interval of 4.47–4.57 points. This uses the archived per-item bill under each simulated stopping rule. No new API calls were made.

The coupled FIFO comparison narrowed the gain. Against coupled Kelly, the nine-panel gain was 8.36 points at 25% access and 4.27 points at 80% access. Independent caching gave a much weaker comparison because one unpaid early label could delay a long prefix. [Roster results](results/retirement.csv) · [Paired intervals](results/retirement_contrasts.csv) · [Coupled results](results/coupled.csv)

### What the additional graph rules earned

At 30 models on RewardBench, with 16 equally spaced looks, the halfway recall of strict edges was 57.743% for direct, 57.747% for shortcut, 57.758% for path, 57.774% for cut and 58.608% for static e-Holm. These tests omit deterministic completion to isolate evidence. The path and cut improvements were small. Frozen e-BH reached 69.657% with final mean false discovery proportion 0.0056%. At least one false discovery occurred in 2.27% of rosters. The e-BH list is suitable for a discovery objective. The family-wide rules are needed for the stated simultaneous rank coverage. [All 432 cells](results/graph_scale.csv)

### State and judge effects

The sensitivity sweep uses 20,000 trajectories of 5,000 items in each of 95 settings. At lag-one correlation .95 and 5% buffer access, the unadjusted rule made false calls in 42.765% of paths. The largest protected error across the persistence grid was 1.20%. A larger dominant cluster can reduce measured failure when its sign also determines the realized full mean. Paired differences remove an additive common effect, while opposing group advantages survive.

On real starting tables, simulated momentum writes to overlapping tags still allowed 64.70% average savings for separated pairs. With a simulated judge that favors one direction during the first half, full-shuffle unadjusted betting gave 70.25% wrong calls on near MMLU pairs. The protected method had zero in 10,000 runs. The allowance also eliminated early savings on near pairs across all nine panels. The highest protected error across the real-table intervention cells was 0.22%. [Interventions](docs/phase.md) · [Sensitivity results](results/fuzz/phase.csv) · [State results](results/state.csv)

## What failed and why

- **A global offset on a restricted queue.** With 2,500 wins followed by 2,500 losses, a buffer no larger than 2,488 forces a wrong call by payment 13 at level .05. A fixed thinning stride can inherit the same bias.
- **A random order alone under carryover.** A clock that changes every remaining outcome after a long favorable prefix can defeat a fixed-table argument even at full access. The terminal contract accounts for that change. The unrestricted case forces completion-scale delay.
- **Treating a single panel as repeated complete panels.** The BB-EDGE clock needs independent replicates and prescribed blocks. Its home simulation uses those units. Group collapse can change the estimand when group sizes are unequal.
- **The original cache control.** An independent uniform order may stay blocked almost until exhaustion. Coupling the order to the queue is a more informative control and substantially reduces the observed advantage.
- **The first release diagnostic.** A signed residual treated an early cached label as a violation of a bound on time beyond the initial delay. The corrected positive part removed the spurious failures. The original partial results and offending trajectory are documented.
- **Savings near ties.** Large judge caps, dense writes and short panels often leave little room before completion. The Hard Instruct improvement over coupled Kelly at 80% access was only about 0.23 points.
- **A best-model metric alone.** A false comparison between two laggards may leave the best model untouched. On WILD with one probe in five, unadjusted full-monitor risk was 72.64% while false live withdrawals occurred in 2.47% of trials.
- **Selecting the best-looking bound after observing data.** The joint graph proof permits implications from the same evidence process. Arbitrary post-hoc betting strategies, entrywise peak combinations and a random truth set in the static e-Holm proof require other arguments.

[Complete rejection and correction log](DEAD_ENDS.md)

## Verification and submission status

The independent verifier checks 2,631 pinned files, row alignment, the census, calibration experiments, saved first-hit records, score and cost accounting, adversarial peaks, paired intervals and the report inputs. The baseline suite has 54 calibration cells at 40,000 simulations per cell. The largest observed three-system true-vector envelope failure at 5% was 3.525%. The simulation screen is an implementation check. The mathematical guarantee rests on the proofs.

The package uses NumPy and optional Numba. The 100,000-item, 20-system CPU replay took 0.785 seconds at the median of three warm runs, with a first call of 1.183 seconds. A clean editable install reproduced the six figures offline. The full study uses a 24-worker Intel i7-14700 workstation. The standard demonstration uses saved aggregate counts.

## Interpretation and reuse

The formal guarantees require the specific sampling and budget contracts in the proofs. The state and judge interventions are simulations. Claims about live systems need independent evidence. The original hardware measurements are specific to the workstation used. The code release excludes third-party response files and the unpublished manuscript.

[Research supplement](paper/SUPPLEMENT.md) · [Package guide](README.md) · [Data provenance](docs/data.md) · [Baseline equations](docs/baseline_specs.md) · [Reproduction script](reproduce_all.py)
