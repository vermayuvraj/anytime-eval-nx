# The exact price of first-in, first-out access

## Model and criterion

Use the pre-draw and observation filtrations, clean and observed gaps, and the full continuation of [Theorem 1](terminal.md). Now the queue is fixed before the run. At draw s choose uniformly among the first $a_s=\min(B,N-s+1)$ remaining labels, where $1\le B\le N$. Retain unchosen labels in queue order. Assume $V_s-G\le D$ for every s for a public, nonnegative movement allowance D in sum units. The judge changes at most K reports on the whole run, $K\in\{0,\ldots,N\}$, with arbitrary post-draw replacements in $[-1,1]$. This holds without a per-change magnitude model. A sufficient approach uses an absolute allowance on the aggregate remaining change. Both directions of the betting procedure use the absolute version.

In the lower-bound experiment the runner sees labels and reported gaps, public constants and its own randomization. It gets no auxiliary signal about hidden changes. An upper bound remains available if the runner ignores extra signals. The converse concerns only this specified experiment. The event of a false claim is a strict positive claim made at any look through N while $G\le0$. Size means its worst-case probability over all admissible data-generating systems. A decision made by t can be randomized and can use the identities of all exposed labels. Fix $0<\delta\le1$. The comparison alternative always produces $\delta$ on every label with no movement and no replacement.

## Theorem 2. Exact minimax risk at unit power

Define integers
$$m=\lfloor N/(1+\delta)\rfloor,\qquad M=\min\{N,\lfloor(N+D)/(1+\delta)\rfloor\}.$$
Define a pure birth chain $H_0=0$. Given $H_{s-1}=h$, add one with probability
$$q_s(h)=\mathbf1\{h<m\}\min\{1,(M-h)_+/a_s\},$$
and otherwise keep h. Put $p_t=\Pr\{H_t\ge t-K\}$.

For each deterministic $t\in\{1,\ldots,N\}$, the smallest size among procedures that claim by t with probability one on the comparison alternative is **exactly $p_t$**. The matching procedure claims at t only if each of the first t reports is at least $\delta$. In particular, for a fixed predeclared $\delta$, the first t with $p_t\le\alpha$ calibrates an anytime level-$\alpha$ run test. If none exists, unit power by N is impossible. The result does not give a uniformly most powerful test at every alternative.

### Upper bound

1. Count a clean hit when $d_s\ge\delta$, with $h_s$ paid hits through s. Consider a realized path with $G\le0$. Its sum is at least $\delta h_N-(N-h_N)$ by using -1 for every other gap. Rearranging gives $h_N\le m$ by integrality.
2. Just before a draw let $g_s$ count labels in $R_s$ with $d_s(i)\ge\delta$. The paid and potential table together have $h_{s-1}+g_s$ hits among N entries. The same calculation gives
   $$(1+\delta)(h_{s-1}+g_s)-N\le V_s\le G+D\le D.$$
   Thus $h_{s-1}+g_s\le M$ on this path. This is a pathwise statement. We have not conditioned the draws on the terminal event.
3. Couple each draw to an independent uniform variable $U_s$ in $[0,1)$. Within the current accessible set put all clean hits first, then select position $1+\lfloor a_sU_s\rfloor$. This is conditionally uniform. Equivalently, in an existing realization, introduce fresh independent jitter inside the subinterval for the chosen label in this ordering. The mixture of its $a_s$ equal subintervals has a uniform conditional law, independent of the past, so it gives the same coupling without changing the distribution of the observations or algorithm coins. Use the same $U_s$ for the transition $U_s<q_s(H_{s-1})$.
4. On each path with $G\le0$, prove $h_s\le H_s$ by induction. Initially both are zero. If strictly behind, the paid count can increase by at most one and the chain never decreases. At equality below m, the number of accessible hits is at most $\min(a_s,g_s)\le\min(a_s,M-h_{s-1})$. Hence a paid hit implies a chain increment by the quantile coupling. At equality at m a further paid hit would contradict step 1. These cases establish the induction.
5. If every observed value is at least $\delta$, every clean miss must have been replaced. Thus $h_t\ge t-K$. The false-claim event implies $H_t\ge t-K$, so its unconditional probability is at most $p_t$. This holds for arbitrary adaptive choices of the K changes.
6. Since the chain has increments 0 or 1, the number of misses $t-H_t$ never decreases. The events defining $p_t$ are nested. The first crossing of a fixed risk level is deterministic, and checking for a qualifying run at that time gives the claimed anytime test. Observing a later qualifying run from the same origin also implies the earlier one. Restarting after a failure would require its own multiplicity accounting.

### Matching lower bound

1. Put $\delta$ on the first M labels and -1 on all others. Its initial total is $v=M(1+\delta)-N\le D$. If $M=m$, the table is already nonpositive. If $M>m$, then $v>0$ by the floor defining m.
2. Use this table unchanged until m paid hits have been observed. If $m=0$ perform the adjustment immediately before the first draw. The adjustment, needed only for $M>m$, decreases the remaining $M-m$ hit values equally by $v/(M-m)$. This amount is positive and at most $1+\delta$, because $m(1+\delta)\le N$ implies $v\le(M-m)(1+\delta)$. Thus all adjusted values are in $[-1,\delta)$ and no further hit is possible. The initial M hits ensure the trigger occurs by the end if it is needed. The adjusted total G is 0, or $v\le0$ when no adjustment is needed. At all steps $V_s-G$ is either zero or $v\le D$. Only one nonanticipating state transition is used.
3. Before the trigger every remaining hit precedes every initial miss. At count h there are $M-h$ remaining hits. Exactly $\min(a_s,M-h)$ are available. At or after the trigger the number is zero. Consequently the clean count under this null has exactly the law of H. The adversarial judge reports $\delta$ on the first K clean misses and leaves all other scores unchanged. Thus every report through t equals $\delta$ with probability $p_t$.
4. Couple this null and the comparison alternative on the same sequence of label draws and the same rule randomization. Sampling depends only on remaining labels, so the label sequence has the same marginal law in both. On the agreeing event the observed histories, including the labels, coincide up to t. A rule that claims with probability one by t under the constant alternative fails to do so only on a probability-zero set of label and rule coins. Intersecting with the agreement event cannot enlarge that set. It therefore claims falsely with probability at least $p_t$ under the null. This establishes equality, including for label-aware randomized procedures.

The recursion in [access.py](../../src/anytime_nx/access.py) counts agreeing paths using integers. At step s each previous count has exactly $a_s q_s(h)$ hit extensions and $a_s(1-q_s(h))$ miss extensions. The common denominator multiplies by $a_s$. States above K misses can be dropped since misses cannot decrease. Up to $\min(m,(M-B+1)_+)$ the chain is deterministic. For $t>m+K$, risk is zero. If $K\ge N-m$ then $H_N=m$ almost surely by the constructed null and so every $p_t=1$. Outside deterministic portions the recursion uses at most $O(N(K+1))$ arithmetic operations and $O(K+1)$ integers. Bit costs depend on their lengths.

## Corollary. A collision calculation

With no replacements $p_t$ vanishes for $t>m$. For $t\le m$ it is
$$\prod_{s=1}^t\min\{1,(M-s+1)/a_s\},$$
because survival requires a hit at every draw and the previous count is then $s-1$. If $D\ge N\delta$ then $M=N$ and every draw succeeds until m. Here $p_t$ is one through $m+K$ and zero afterward, subject to the horizon.

For $B\le M$ set $t_0=M-B+1$. Consider $t=t_0+k\le m+K$ with $0\le k\le N-M$. Run the chain with its cap at m removed and let $H^*_s$ denote the result. Coupling the increments before m gives $H_s=\min(m,H^*_s)$. The survival event is the same because $t-K\le m$. The uncapped chain has no misses through $t_0$ since $M-(s-1)\ge B$ there. It then has $B-1$ available hits at the next draw. As long as $k\le N-M$, the access size stays B. At extra draw j the miss probability given l previous misses is $(j-l)/B$ since there are $B-j+l$ remaining hits. Interpreted as repeated uniform draws from B categories with one category initially marked, each new category becomes marked and a repeat is a miss. After j-1 extra draws there are exactly $1+(j-1)-l$ marked categories. This yields the same transition. In particular the risk equals the probability of at most K repeated draws among $k+1$ independent uniform categories. The interpretation holds for $k>B$ as well since the count of marked categories then saturates.

## Theorem 3. Delay at partial power and a matching general rule

Assume $0<\alpha\le1/4$, $B\le M$ and $t_0=M-B+1$. If $t_0\le m+K$, no level-$\alpha$ rule can have power above $\alpha$ through $t_0$ on the comparison alternative, by the coupling with $p_{t_0}=1$. For an integer $1\le k\le B/24$ with $M+k\le N$ and $t=t_0+k\le m+K$, power at least $1/2$ by t requires both
$$\frac{k(k+1)}{2B}\ \ge\ \frac{K+1}{4},
\qquad
\alpha\ \ge\ \tfrac14\,4^{-12 k^2/B}.\tag{7}$$
These inequalities give a delay lower bound of order $\sqrt{B(K+\log(1/\alpha))}$ in this range. The range matters. Near a boundary one must cap the analysis at exhaustion or deterministic identification. The exact recursion remains applicable across all parameter values.

There is also a single terminal betting rule that does **not** use $\delta$ and handles arbitrary sequences satisfying the contracts. On the constant alternative it certifies a positive mean by $t_0+k$ whenever $M<N$, $1\le k\le\min(B/2,N-M)$ and
$$k(k-1)/(8B)\ \ge\ \log(1/\alpha)+(11/6)K.\tag{8}$$
If $m+K+1\le N$, it certifies no later than that time regardless of (8). In overlapping interior regimes these bounds match up to numerical constants. The comparison is directional. Use $\alpha/2$ in (8) for a two-sided procedure.

### Proof of the lower bound

1. In the lower-bound coupling of Theorem 2, if an alternative decision has probability at least $1/2$ by t, its intersection with agreement has probability at least $1/2-(1-p_t)$ by subtracting the probability of disagreement. All such decisions are false under the null. Hence $1-p_t\ge1/2-\alpha\ge1/4$.
2. Write $L_j$ for the number of repeated draws through j extra draws in the collision calculation. The conditional probability of a new miss at j is $(j-L_{j-1})/B\le j/B$ since $L_{j-1}\ge0$. Taking expectations and summing gives $\mathbb E L_k\le k(k+1)/(2B)$. Since $L_k\ge(K+1)\mathbf1\{L_k>K\}$ and $\Pr(L_k>K)=1-p_t$, this implies the first bound in (7).
3. For the second, put hits on the first $M-k$ positions, then choose exactly k hits uniformly in positions $M-k+1,\ldots,M+k$. All other entries are -1. Each hit equals $\delta$. Apply the same adaptive adjustment and K replacements as in the proof of Theorem 2. It uses only the number of matches remaining, so every realization of this table is an admissible nonpositive path. A mixture of these nulls has false-claim probability at most $\alpha$ by averaging their bounds.
4. Under the constant alternative let J count draws from the $2k$-position window by t. Up to that time all accessible windows have size B since $t\le N-B+1$. The last possible accessible index at s is $B+s-1$. Thus no window label is available before the final $2k$ draws, and at the j-th of those at most j are available. If $t<2k$, count missing early terms as zero. Adding conditional probabilities gives $\mathbb E J\le (2k)(2k+1)/(2B)\le 3k^2/B$ since $k\ge1$.
5. Nonnegativity implies $\Pr(J>12k^2/B)\le1/4$ by comparing the expectation to the threshold times its exceedance probability. Therefore with probability at least $1/4$ the alternative rule claims by t and $J\le12k^2/B$. Here $J\le k/2$ since $k\le B/24$.
6. Conditional on this alternative label path and all its rule coins, the independent placement puts hits on all J exposed window labels with probability
   $$\binom{2k-J}{k-J}/\binom{2k}k=\prod_{u=0}^{J-1}\frac{k-u}{2k-u}\ \ge\ 4^{-J}.$$
   Counting the unobserved remaining hits gives the numerator. Each factor is at least $(k/2)/(2k)=1/4$. For $J=0$ the product is 1. No position beyond $M+k$ is exposed because $B+t-1=M+k$. All exposed positions are then hits in the initial table. If the state adjustment occurs before t, the remaining $t-m$ reports are at most K, so all can be replaced by $\delta$. Consequently the null and alternative histories agree on this placement event. This conclusion still holds for a label-aware rule.
7. Multiplying the probability in step 5 by the lower bound in step 6 gives the second inequality in (7). More explicitly, $k(k+1)\le2k^2$ implies $k^2\ge B(K+1)/4$ from the first bound. The second gives $k^2\ge B\log(1/(4\alpha))/(12\log4)$. Taking the maximum, which is at least half the sum, and using $\log(1/\alpha)=\log4+\log(1/(4\alpha))$ proves the order claim.

### Proof of the upper bound

1. Use Theorem 1 with $C=0$, $W=D$, $J=2K$ and the derivative penalty. The positive error is at most two at each of at most K altered reports. At step s skip unless $s>1$, the previous reported mean strictly exceeds $r_s$, and $r_s<1$. When betting, set $b_s=\max(-0.99,r_s)$ and $\lambda_s=1/[4(1+b_s)]$. On skips take the same anchor with zero stake. All choices are predictable and satisfy the positivity constraint.
2. Intersect with a deterministic lower completion bound. From $S_t$ subtract the largest $\min(t,K)$ entries among $1+y_1,\ldots,1+y_t$, then subtract $N-t$. Indeed the loss relative to a report can be at most $1+y_s$ since $d_s\ge-1$, at most K such losses occur, all these capacities are nonnegative, and the unpaid sum is at least $-(N-t)$. At the constant alternative for $t\ge K$ the result is $(t-K)(1+\delta)-N$. This is strictly positive at $m+K+1$ if that look exists.
3. Now suppose (8) holds in its stated range. Because $M<N$, put $\phi=(N+D)/(1+\delta)-M\in[0,1)$. Through step $t_0+k$ we have $a_s=B$. On the constant alternative at $s=t_0+j$,
   $$r_s=\frac{N+D-B-(s-1)(1+\delta)}{B}
        =\delta-(1+\delta)(j-\phi)/B.$$
   For $j\le0$ no bet occurs because $r_s\ge\delta$. For $1\le j\le k$ one has $s>1$ and $0<(j-\phi)/B\le1/2$, so $r_s<\delta\le1$ and $r_s\ge(\delta-1)/2\ge-1/2$. Thus each such look bets at $b_s=r_s$.
4. With $x=(j-\phi)/B$, the observed log gain equals $\log(1+x/[4(1-x)])$. For $z\ge0$, $\log(1+z)\ge z/(1+z)$ because their difference starts at zero and has derivative $z/(1+z)^2\ge0$. Substituting gives a gain at least $x/(4-3x)\ge x/4\ge(j-1)/(4B)$. No other terms decrease the unpenalized log evidence. Summing yields $L_t\ge k(k-1)/(8B)$.
5. Each nonzero stake is at most $1/2$ since $1+b_s\ge1/2$. Hence $P_t\le k/(2B)\le1/4$, and $h_s\le(1/2)/(1-1/4)=2/3$. Zero stakes have zero derivative. Since each $P_s\ge0$, the penalty in (3) is at most $2K(1/4+2/3)=11K/6$. Subtracting gives at least $\log(1/\alpha)$ by (8), sufficient for the directional claim. For example $k=\lceil1+\sqrt{8B(\log(1/\alpha)+11K/6)}\rceil$ suffices whenever in range.
6. Both the terminal test and deterministic intersection are simultaneous for any continuation in the class. Constant observations were used only in analyzing delay. The converse does not require the procedure to use a particular statistic or to ignore exposed identities. No optimality on heterogeneous alternatives or for unrestricted access is implied.
