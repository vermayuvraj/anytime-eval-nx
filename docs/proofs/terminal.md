# Betting on the realized terminal gap with restricted access

## Setting and assumptions

Fix a horizon N and an ordered pair of systems. The desired quantity is the arithmetic mean gap on the **actual potential continuation** of an evaluation run if it continued through N labels. The continuation specifies the scheduler, how to update each system and judge, and all randomization used in the absence of an early stop. It need not give a fixed response to an item. The path and its terminal truth can depend on the private draws. If removing a system would change the schedule or another system, the result concerns that predeclared continuation only. A claim about an unobserved different policy requires a coupling to it.

For $s=1,\ldots,N$, write $R_s$ for the $N-s+1$ unpaid labels and let $A_s\subseteq R_s$ be a nonempty accessible subset of size $a_s$. It may be chosen by an adaptive scheduler. Put $H_s=|R_s|-a_s$. The observed history after payment is $\mathcal F_s$. It contains labels, reported gaps, receipts for budgets, and all other metadata revealed through s. The observable history immediately before the draw includes $\mathcal F_{s-1}$ and current scheduling decisions. Use a nested, enlarged proof filtration
$$\mathcal G_{s-1}\subseteq \mathcal P_s\subseteq\mathcal G_s\subseteq \mathcal P_{s+1}.$$
Here $\mathcal P_s$ contains the observable pre-draw history, earlier latent variables and bounded potential gaps $d_s(i)\in[-1,1]$ for all $i\in R_s$. These potentials may depend on all earlier draws, responses, common randomness and agent feedback. They describe what the clean gap would be if queried now. They exist even for temporarily inaccessible labels. The draw $I_s$ is uniform on $A_s$ conditionally on $\mathcal P_s$. In particular a new independent coin is sufficient. The enlarged $\mathcal G_s$ contains $\mathcal F_s$, the draw, its clean gap $d_s=d_s(I_s)$ and the post-draw variables introduced at that step. The observed gap $y_s\in[-1,1]$ may be a corrupted version chosen after seeing the draw. No independence between models, items, tag sets or visits to a state is required.

Define
$$D_t=\sum_{s\le t}d_s,\quad S_t=\sum_{s\le t}y_s,\quad
V_s=D_{s-1}+\sum_{i\in R_s}d_s(i),\quad G=V_{N+1}=D_N.$$
Take the empty sum to be zero. These clean totals need never be observed. We require two simultaneous, pathwise contracts, up to a probability-zero exceptional set.

1. **Movement.** The finite quantities $C_t,W_t$ are observable with the t-th receipt, including initial values at 0. For every $1\le s\le t\le N$ require
   $$V_s-G\le W_t-C_{s-1}.\tag{1}$$
   For the forward-only comparator require also $V_s-G\le W_{s-1}-C_{s-1}$. Static clean tables use zero throughout. The direction matters. For both signs one may use the same absolute movement allowance.
2. **Measurement.** For $e_s=(y_s-d_s)_+$ require $\sum_{s\le t}e_s\le J_t$, where $J_t$ is a finite nonnegative observable receipt. Total absolute error dominates this quantity in both directions. A cap on the *net* signed error need not control it. If needed, $J_t$ may be a decreasing bound on all past positive errors supplied by an improving audit. The bound must hold simultaneously, including after data-dependent changes.

One sufficient implementation of (1) uses $C_t=\sum_{r\le t}c_r$, $c_r\ge V_r-V_{r+1}$ after each payment, and $W_t=C_t+B_t$ with $B_t\ge V_{t+1}-G$. Indeed,
$$V_s-G=\sum_{r=s}^t(V_r-V_{r+1})+V_{t+1}-G
\le C_t-C_{s-1}+B_t.$$
The telescoping identity follows by cancellation of intermediate $V$ terms. The inequality adds their individual upper bounds. The separate forward requirement follows by using $B_{s-1}$. The paid label cancels exactly in $V_r-V_{r+1}$, leaving only changes on still-unpaid labels. If a cache write affects at most k such labels by at most $\eta$ each, $c_r=k\eta$ covers a write and $c_r=0$ covers a skipped write. Reserving $k\eta$ per remaining opportunity suffices. This is an externally enforced restriction or a sensitivity parameter. Overlap and skew of the affected groups can be arbitrary. No estimate of a mixing coefficient or ICC alone ensures (1).

## Computation

Let $r_s=(H_s-S_{s-1}+W_{s-1}-C_{s-1})/a_s$. Choose arbitrary finite observable pre-draw anchors $b_s>-1$ and nonnegative stakes $\lambda_s$ with $\lambda_s(1+b_s)<1$. Define
$$F_s(x)=1+\lambda_s(x-b_s),\quad P_t=\sum_{s\le t}\lambda_s/a_s,\quad P_0=L_0=0.$$
Update after receiving the result and the new contracts,
$$L_t=L_{t-1}+\log F_t(y_t)+\lambda_t(b_t-r_t)+P_t(W_{t-1}-W_t).\tag{2}$$
For the judge term take either
$$h_s=\frac{\lambda_s}{1-\lambda_s(1+b_s)}
\quad\text{or}\quad
h_s=\frac{\log(1+(1+y_s)\lambda_s/[1-\lambda_s(1+b_s)])}{1+y_s}\quad(y_s>-1).$$
For the second choice set $h_s=0$ at $y_s=-1$. Put
$$Q_t=J_t\left(P_t+\max_{s\le t}(h_s-P_s)\right),\qquad Q_0=0.\tag{3}$$
Define the observable evidence at hypothesized mean u as
$$E_t(u)=\exp(L_t-Q_t-NP_tu),\qquad E_0(u)=1.$$
The forward-only comparator omits the last term of (2) and uses the additional requirement in (1). The remaining calculations are identical.

## Theorem 1. Pathwise domination and anytime inference

There is a single nonnegative unit-start martingale $M_t$ in the enlarged filtration, independent of the queried u as a function of u, such that
$$E_t(u)\le M_t\qquad\text{simultaneously for every }t\text{ and every }u\ge G/N.\tag{4}$$
This is a joint event statement for a possibly random G. The observable process need not itself be a martingale. In particular, for $0<\gamma<1$, with probability at least $1-\gamma$ the strict lower limit
$$(L_t-Q_t-\log(1/\gamma))/(NP_t) \tag{5}$$
is less than $G/N$ at every time with $P_t>0$. A level-$\gamma$ claim $G/N>u$ is available at $E_t(u)\ge1/\gamma$. A zero stake history gives no such claim. For a pair allocate $\gamma=\alpha/2$ per direction to cover both limits.

### Proof

1. Given $\mathcal P_s$, the clean mean is $\mu_s=\mathbb E[d_s\mid\mathcal P_s]=\sum_{i\in A_s}d_s(i)/a_s$ by the conditional probabilities $1/a_s$. Each factor is at least $F_s(-1)=1-\lambda_s(1+b_s)>0$ by monotonicity. Since $F_s$ is affine with coefficients measurable in $\mathcal P_s$, its conditional expectation at $d_s$ equals $F_s(\mu_s)$. Define $M_0=1$ and
   $$M_t=\prod_{s\le t} F_s(d_s)/F_s(\mu_s).$$
   The expectation of each ratio given $\mathcal P_s$ is 1 because the denominator is positive and measurable there. Multiplying by the known previous nonnegative product and conditioning again on $\mathcal G_{s-1}$ gives $\mathbb E[M_s\mid\mathcal G_{s-1}]=M_{s-1}$. Induction gives expectation 1 and integrability, even if the ratios lack a common deterministic upper bound.
2. Fix any t and any realized trajectory satisfying the contracts. The inaccessible sum is at least $-H_s$ because there are $H_s$ terms and each is at least -1. Subtract it from the full unpaid sum. For each $s\le t$,
   $$a_s\mu_s\le V_s-D_{s-1}+H_s\le G+W_t-C_{s-1}-D_{s-1}+H_s.$$
   The second inequality uses (1) at the *current* t for this earlier s. From $S_{s-1}-D_{s-1}=\sum_{j<s}(y_j-d_j)\le\sum_{j<s}e_j$, replacing $-D_{s-1}$ and dividing by positive $a_s$ gives
   $$\mu_s-b_s\le r_s-b_s+\frac{G+W_t-W_{s-1}+\sum_{j<s}e_j}{a_s}.\tag{6}$$
   No conditioning on $G$ or on $W_t$ has been made.
3. For $z>-1$, $\log(1+z)\le z$ because $z-\log(1+z)$ decreases to zero on $(-1,0]$ and increases from zero on $[0,\infty)$, as seen from its derivative $z/(1+z)$. Apply this with $z=\lambda_s(\mu_s-b_s)>-1$. Multiplying (6) by the nonnegative stake bounds each denominator log from above.
4. For the numerator, $\log F_s$ is nondecreasing and concave on $[-1,1]$ since the first derivative is $\lambda_s/F_s(x)$ and the second is $-\lambda_s^2/F_s(x)^2$. If $y_s\le d_s$, its log increment from $d_s$ to $y_s$ is nonpositive and $e_s=0$. Otherwise the increment is at most the maximum derivative at -1 times $e_s$. This proves the first choice of $h_s$. For the second choice, write $d_s$ as the convex combination of -1 and $y_s$ with weight $(1+d_s)/(1+y_s)$ on $y_s$. Concavity bounds $\log F_s(d_s)$ below by the corresponding weighted log values. Subtraction from $\log F_s(y_s)$ gives
   $$\log F_s(y_s)-\log F_s(d_s)\le (y_s-d_s)\frac{\log F_s(y_s)-\log F_s(-1)}{1+y_s}=e_s h_s.$$
   The displayed ratio equals the second formula by dividing the two affine factors. At $y_s=-1$ positive error is impossible. Step 3 also shows the second coefficient is at most the first, including that endpoint.
5. Summing the error terms from steps 2–4 gives
   $$\sum_{s\le t}e_sh_s+\sum_{s\le t}\frac{\lambda_s}{a_s}\sum_{j<s}e_j
    =\sum_{j\le t} e_j(h_j+P_t-P_j)\le Q_t.$$
   The equality changes the order of a finite sum. All weights are nonnegative since $P_t$ is nondecreasing and each $h_j\ge0$. Bounding every weight by its maximum, then applying the positive error receipt, proves the inequality. This explains why correcting only the current observed score can miss future effects of a biased prefix.
6. The contribution of the changing budget, with the denominator log subtracted, is
   $$\sum_{s\le t}\frac{\lambda_s}{a_s}(W_{s-1}-W_t)
   =\sum_{s\le t}\frac{\lambda_s}{a_s}\sum_{j=s}^t(W_{j-1}-W_j)
   =\sum_{j\le t}P_j(W_{j-1}-W_j).$$
   The first equality telescopes, the second exchanges finite summations. Combining steps 3–5 and this identity yields $\log M_t\ge L_t-Q_t-P_t G$. Since $P_t\ge0$, $u\ge G/N$ implies $-NP_tu\le-P_tG$. Exponentiation preserves the order. This proves (4) without restricting u to a countable grid. For the forward version replace $W_t$ by $W_{s-1}$ in (6) using the additional assumption, removing precisely this budget contribution.
7. For the finite horizon let $\tau$ be the first time $M_t\ge1/\gamma$ or N if this never occurs. Expand $M_\tau=1+\sum_{s=1}^N\mathbf1\{\tau\ge s\}(M_s-M_{s-1})$. The indicator is $\mathcal G_{s-1}$-measurable and each increment has conditional expectation zero by step 1. Consequently $\mathbb E M_\tau=1$. Nonnegativity outside a crossing and the threshold on a crossing imply $\Pr(\exists t:M_t\ge1/\gamma)\le\gamma$. Off this event, take $u=G/N$ in (4), take logs and divide by positive $NP_t$ to obtain (5). If $P_t=0$, every stake through t is zero so all factors are 1 and (2)–(3) vanish. A false sign claim at any u implies a crossing by (4). The union bound adds the two directional risks.
8. The deterministic interval of [Claim 1](obstruction.md) can always be intersected using the corresponding one-sided positive error cap. Its lower endpoint follows from $D_t\ge S_t-J_t$. For an upper endpoint use the reverse orientation. It introduces no additional failure event.

## Consequences and implementations

- With identical stakes and anchors and nonincreasing $W$, every refund $P_t(W_{t-1}-W_t)$ is nonnegative. The gain is strictly positive from the first strict downward change with $P_t>0$. This is uniform dominance of the forward capital. It need not yield an earlier crossing on every path. The chord choice also weakly improves the derivative penalty because taking a maximum is monotone in every coefficient.
- A fixed convex mixture of observable components is dominated at the truth by the same mixture of unit-start martingales by linearity. All mixture components must be computed using pre-draw anchors and stakes. Inverting a mixture is a one-dimensional monotone search since every $P_t$ is nonnegative. Component or method selection using future observations is not justified.
- In the special case of a static table, exact measurements, full remaining access and $b_s=r_s\in(-1,1)$, (2) reduces to ordinary finite-population linear betting at margin zero. The extensions concern zero access probabilities, a changing continuation and retrospective evidence accounting. Arbitrary observation order without access randomization gives no comparable general gain.
- If $A_s$ is a singleton, one can skip its bet and still add the observed score to $S_s$. An observable schedule can alternate deterministic jobs and occasional uniform probes over the entire remainder. The probe must be drawn *at that time* from all unpaid labels. A predesignated random subsample revealed to the scheduler does not in general meet the same condition.
- The proof allows predictable $H_s$ replaced by $-\sum_{i\in R_s\setminus A_s}\ell_s(i)$ whenever known bounds $d_s(i)\ge\ell_s(i)$ hold. Step 2 is the only use of the unseen range. All experiments use $\ell_s(i)=-1$.
- If a pathwise contract is guaranteed only outside an event of probability $\eta$, apply steps 2–8 on the good event and add $\eta$ to the crossing bound using a union bound. This argument needs a well-defined oracle martingale on the whole probability space. Neither empirical autocorrelation nor a point estimate of judge reliability supplies such a guarantee by itself.
