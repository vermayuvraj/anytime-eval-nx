# Source-to-code audit

The pinned versions, authors, page counts, resolved URLs and PDF hashes are in [references.json](references.json). The arithmetic references live in [baselines.py](../experiments/baselines.py). The Monte Carlo kernels are separate. [Path tests](../tests/test_baselines.py) compare both implementations. All variables are on the risk or accuracy scale stated below. Each directional pair is ordered. Nothing here treats a shuffled row as an independent full benchmark replication.

## Fixed looks

- For a binary mean with success fraction $p$, sample size $n$, and two-sided normal quantile $z$, Wald uses $p\pm z\sqrt{p(1-p)/n}$. Wilson centers at $(p+z^2/(2n))/(1+z^2/n)$ with half-width $z\sqrt{p(1-p)/n+z^2/(4n^2)}/(1+z^2/n)$. Clip to $[0,1]$. See [NIST 7.2.4.1](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm). Both are approximations.
- For paired binary data use exact McNemar conditional on the number $k$ of discordances. At equality the count of positive signs is binomial $(k,1/2)$. See [statsmodels, exact option](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html). The equivalent one-sided binomial test is conservative under nonpositive gap for i.i.d. pairs. No discordance gives $p=1$. Under the null boundary, conditional Wilson and Wald on discordances use the same sign transformation. The conditional test targets a sign of the difference, not its magnitude.
- Bonferroni uses $\alpha/H$. Holm compares ordered p-values to $\alpha/(H-j+1)$ in increasing order starting at $j=1$ and stops at the first failure. See [Holm (1979), section 2](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf). This step-down index is across hypotheses at a single look.
- [MacKinnon, Nielsen and Webb](https://arxiv.org/abs/2205.03285), Eq. (8) and discussion of the pairs cluster bootstrap on pp. 31–32. For an intercept and $G$ independent clusters the CR1 variance is $G/(G-1)\sum_g(\sum_{i\in g}(d_i-\bar d))^2/n^2$. Use $t_{G-1}$ critical values. Resample $G$ whole groups uniformly with replacement, recomputing the item-weighted mean by dividing resampled totals by resampled sizes. Use the percentile endpoints. Both are fixed-look approximations. Skewed and few groups can be especially difficult.

## Predictable empirical Bernstein and hedging

[Waudby-Smith and Ramdas, v7](https://arxiv.org/abs/2010.09686v7), sections 3.2 and 4.4, Eqs. (13)–(15), (24)–(26). Let $x=(1+d)/2$ for a paired gap $d$. At time $t$ first compute
$\hat\mu_{t-1}=(1/2+\sum_{s<t}x_s)/t$ and
$v_{t-1}=(1/4+\sum_{s<t}(x_s-\hat\mu_s)^2)/t$.
Set $l_t=\sqrt{2\log(2/\alpha)/(t\log(t+1)v_{t-1})}$. The log EB factors are
$\pm \lambda_t(x_t-m)-[-\log(1-\lambda_t)-\lambda_t](x_t-\hat\mu_{t-1})^2$
with $\lambda_t=\min(l_t,0.5)$. The past variance uses each updated mean while the new penalty uses the previous mean. Hedge factors are $1\pm\min(l_t,0.5/q)(x_t-m)$, with $q=m$ for plus and $1-m$ for minus. The max hedge compares half the larger capital to $1/\alpha$. A mixture is also returned. Require a bounded observation with the specified conditional mean under the equality null. For sign tests use its directional mean inequality.

## CELEUS

[Zhou et al., v3](https://arxiv.org/abs/2606.20820v3), section 3 Eqs. (2)–(5), Algorithm 1, Appendix A.3 Remarks 3–5, Assumptions 1–4 and Appendix E.4. Given finite pool losses $y_i$, fixed surrogates $h_i$ and the selected item's known conditional probability $q_i$, the signal is
$(\sum_{\rm seen}y+\sum_{\rm unseen} h+(y_i-h_i)/q_i)/N$ before moving item $i$ to seen. Acquisition scores are normalized and mixed with uniform mass $\beta=0.4$, falling back to uniform if their sum is at most $10^{-12}$. The expectation conditional on the entire fixed pool is its finite mean.

For $[0,1]$ losses the global range is $[-r,1+r]$, $r=(1-\beta/N)/\beta$. Scale signal and candidate by the same bounds. The **uniform, zero surrogate** version uses the tighter $[0,1]$ range since its signal is a convex combination. Write $m'$ for the scaled candidate. Apply the running formula above to scaled signals and cap $\sqrt{2\log(2/\alpha_1)/v_{t-1}}$ inside $[10^{-6},10^6]$ before dividing by $\sqrt{t\log(t+1)}$. These are our nonbinding envelope constants. Cap plus at $1/(m'+0.5)$, minus at $1/(1-m'+0.5)$. Average both capitals with weights 1/2 for equality. For a safe directional certificate require a single side to cross $2/\alpha_1$. This is a derived directional use of the component, not a claim that the published mixture sign-tests directly.

For conservative numerical inversion retain every grid cell whose mixture lower bound stays below $1/\alpha_1$ using plus at its right endpoint and minus at its left endpoint. For plus the two possible factors are a decreasing affine function and $(z+c)/(m'+c)$ with a continuous switch. Minus is symmetric. This brackets the continuum. The reference fixed-look estimator uses $u_{j,t}=1+(N-t)((N-j+1)^{-1}/q_j-1)/(N-j)$ on residuals, then adds the full surrogate mean. Use the exact census at exhaustion. The population extension needs an i.i.d. source pool. It splits $\alpha$ equally and expands each side by $\sqrt{\log(2/\alpha_2)/(2N)}$. The home test conservatively counts exclusion of the actual pool target or violation of the Hoeffding correction. For frozen-log replay no population correction is attempted.

## Rank confidence sequences

[Khosravi and Huo, v1](https://arxiv.org/abs/2609.32211v1), sections 2–3 Eqs. (1)–(5), Appendix A Algorithms 1–2. For each ordered pair, let $S$ be the cumulative gap before the new item, $r$ the count remaining and $b=\operatorname{clip}(-S/r,-0.99,1)$ for a common uniform permutation (F). Use $b=0$ on i.i.d. draws (S). Average five capitals with factors $1+\lambda(d-b)/(1+b)$ for $\lambda$ in $\{0.03,0.06,0.12,0.25,0.50\}$. The averaging in Eq. (4) is over true edges under a proposed weak order. It does not average task permutations. Eliminate the order when that average reaches $1/\alpha$ at a common time. Exact enumeration is implemented for up to six models. The published scalable shortcut uses $E_{ij}+\sum_{k\ne i,j}\min(E_{ik},E_{kj})\ge M(M-1)/\alpha$. Accumulate decisions after taking that sum. The three-model home check conservatively counts elimination of the true all-tied order as the exact-set event. For two models the exact weak-order and the shortcut have different thresholds. We label the rule used.

## BB-EDGE

[Gao et al., v2](https://arxiv.org/abs/2609.32248v2), sections 3–5 Eqs. (3)–(8), Assumption 1 and Appendix G.4. Data are independent complete panel replicates, with independent prespecified blocks within a replicate. Entries may be arbitrarily dependent within a block. Compute $y_{g,r}=(1+\bar d_{g,r})/2$, $m_0=(1+\tau)/2$. For 41 equally weighted grid points from zero through 0.95, set $u_g=\lambda w_g/\max w$. At each replicate add over blocks
$u_g(y_{g,r}-m_0)-[-\log(1-u_g)-u_g](y_{g,r}-\hat y_{g,r})^2$
to the component log capital. Use the previous-block running average across earlier replicates with initial prediction $m_0$. Average component *capitals*. At a common time reject each $E_i\ge 1/\alpha+\sum_j(1/\alpha-E_j)_+$. For two directions the event that at least one passes is equivalent to $(E_1+E_2)/2\ge1/\alpha$. The full causal replication clock is essential. One released panel gives one possible update, not a sequence of independent runs.

## Cluster aGRAPA

[Bielakova, v1](https://arxiv.org/abs/2612.17256v1), section 3.2 Eqs. (2)–(3), Table 2, Appendix C.1. Each independent task has conditionally i.i.d. repeated differences. Before observing its $J$ replicates use completed task means, their mean $\bar Y$ and variance components. The within estimate pools within-task residual squares divided by total within degrees of freedom. Estimate the between variance by sample variance of task means minus the within estimate times average inverse depth. Floor variances at $10^{-10}$. At zero margin stake
$\min(0.999,\bar Y_+/(\hat\tau^2+\hat\sigma^2/J+\bar Y_+^2+0.05/\sqrt{n+1}))$
on the new task mean in a linear factor, where $n$ counts completed tasks. Start with two no-bet tasks. When all depths are one, use the variance floor for the unavailable within component. The home stream uses depth ten through task 25 and a rounded predictable cost rule thereafter. The oracle-repo collapse is an adaptation with known depths. Equal group weights can change the target and can make an unequal-size comparison inappropriate.

## Scope of the remaining comparators

[Who Drifted](https://arxiv.org/abs/2606.15474v1), sections 3–4, uses frozen human anchors for attribution. [Transport-Safe](https://arxiv.org/abs/2611.30742v1), section 5, audits trajectories with randomized labels and a stable target. [BranchCert](https://arxiv.org/abs/2611.41181v2), sections 2–4, reuses scores in a shared random order across program branches. The historical logs supply neither human audits through time nor a branch-selection tree. These are conceptual controls. The simulations with known judge bias are sensitivity tests.

## Home checks

Run `python -m experiments.home` from the repository root. The null suite stores per-path reciprocal test statistics for three levels and 40,000 repetitions. I.i.d. paired items share latent difficulty. The finite rank control permutes balanced rows. The adaptive pool has two balanced strata of different means and known positive propensity. The BB-EDGE control draws 96 complete replicates of four independent blocks, internally identical, with weights $(4,2,1,1)/8$ and expected gaps $(0.2,-0.4,0,0)$. Depth control uses independent latent task probabilities 0.2 or 0.8. Fixed looks use 10,000 binary observations or 4,096 homogeneous-size independent sign clusters. For the latter the infinite-resample bootstrap percentile tail is available as a binomial probability. The statistical checks allow three null Monte Carlo standard errors. Approximate intervals have no exact finite-sample level claim. Simulation passing is a diagnostic only.
