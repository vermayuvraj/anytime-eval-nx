# Completion and two obstructions

Take a finite horizon $N$. At each step the runner sees a label, the observed score gap $Y_s$ in $[-1,1]$, and any authorized metadata. Let $\mathcal F_t$ contain the first t results, associated labels and metadata, and the runner's private randomness up to t. The stopping rule can use this entire history. A score claim about $G=\sum_{s=1}^N d_s$ refers to the realized clean gaps of a specified run continued without early termination. Each gap lies in $[-1,1]$. No conditional mean or independence assumption on these gaps enters this section. Suppose the observed $S_t=\sum_{s=1}^tY_s$ satisfies $|S_t-\sum_{s=1}^t d_s|\le J_t$ simultaneously, with reported nonnegative $J_t$. A cap on total absolute error suffices.

**Claim 1.** Every prefix supplies the simultaneous interval
$$S_t-J_t-(N-t)\le G\le S_t+J_t+(N-t).$$
Take a maximum over all previous lower endpoints and a minimum over all previous upper endpoints. The resulting interval contains G even at an arbitrary data-dependent look.

1. The error hypothesis places the paid clean sum between $S_t-J_t$ and $S_t+J_t$.
2. There are $N-t$ future terms. Each is at least -1. Their sum is at least $-(N-t)$. Each is at most 1, giving an upper sum of $N-t$.
3. Adding lower endpoints and then upper endpoints gives the claim. Since the inequalities hold for each t on the same trajectory, intersections preserve containment, including when the evaluation time is selected using future data.
4. For $J=0$ and arbitrary continuation both endpoints can be achieved for any realized prefix by taking every remaining gap -1 or every remaining gap 1. We make no analogous sharpness statement with nonzero judge error.

**Claim 2.** With unrestricted nonanticipating state and no extra predictive information, no uniformly level-$\alpha$ procedure can certify a positive terminal gap with probability above $\alpha$ by $m=\lfloor N/(1+\delta)\rfloor$ on the constant alternative $d_s=Y_s=\delta$ for any $0<\delta\le1$. This holds under arbitrary label sampling. With $m\ge1$, stopping time $\tau$ of first certification, using $N+1$ for no certification, the minimum possible expected $\tau$ at this alternative is $\alpha+(1-\alpha)(m+1)$.

1. Construct a state clock producing $\delta$ regardless of label through $m$, then -1 at every remaining step. Its terminal sum is $m\delta-(N-m)=m(1+\delta)-N\le0$ by the floor definition.
2. Couple the two environments with the same metadata, private coins and adaptive scheduler. At the initial empty history their choices agree. Equality of histories at $t<m$ forces the next sampling choice and next observed value to agree by construction. Induction yields equal histories through $m$.
3. A certification by $m$ has the same probability under both. It is false on the clock environment, so that probability is at most $\alpha$. For $m=0$ there is no look yet.
4. Put $p=\Pr_\delta(\tau\le m)$. On the event counted by p, $\tau\ge1$. On its complement $\tau\ge m+1$. Thus $\mathbb E_\delta\tau\ge p+(1-p)(m+1)\ge\alpha+(1-\alpha)(m+1)$ since the expression decreases in p.
5. For $m\ge1$, with independent probability $\alpha$ certify immediately at time 1. Otherwise use Claim 1, certifying upon a strictly positive lower endpoint. This deliberately randomized rule has at most $\alpha$ error since the latter branch cannot be wrong. The second branch stops at $m+1$ under the alternative because its lower endpoint is $t(1+\delta)-N$. This proves attainability. The randomized branch is a lower-bound witness only.

**Claim 3.** With $N=5000$ and fixed gaps +1 on labels 1–2500 and -1 on labels 2501–5000, applying the global uniform finite-population grid to draws from the first $B\le2488$ remaining labels gives an incorrect directional comparison with probability one at two-sided level 0.05. This is a misuse of the global sampling premise.

1. At step s at most $s-1$ labels are gone, so the largest available label is at most $B+s-1$. Through step 13 this is at most 2500.
2. All thirteen gaps equal one. At look s the grid's predictable offset is $-(s-1)/(5001-s)$, strictly between -0.99 and 1. Its gain before multiplying by a grid fraction is $5000/(5002-2s)$, by dividing one minus the offset by one plus the offset.
3. Each component grows since these gains and all grid fractions are positive. The opposite components decrease since their denominators are positive and their gap-minus-offset is negative. Using the five fractions $3,6,12,25,50$ divided by 100, the mean product through 12 is less than 31, and through 13 exceeds 44. [The exact rational record](../../results/fuzz/step_crossing.json) is checked using a second integer recurrence. The level requires $2/0.05=40$, so the first crossing is at 13.
4. The terminal total is exactly zero. This forced crossing is false. Thinning to every 50th observation starting from the first does not address this obstruction. When $B\le1900$ all 13 retained observations through step 601 are positive. Their i.i.d. grid capital is $\sum_{f}(1+f)^{13}/5>40$ by direct substitution.
5. Even the global permutation fails for a clock producing positive gaps through 2500 and negative ones later, because all labels yield the same gap at each step. This violates the fixed-outcome premise. It is not evidence against correct use of the global grid.

See [the fuzzer design](../fuzz.md) for the attempted repairs. Claims 1–2 are deterministic and minimax statements. Simulation checks the implementation and searches for counterexamples. It does not prove a universal statement.
