# Exact audit of a fixed released order

## Statement

Fix a matrix of scores and a task order. All models in a selected set are evaluated to the end, retaining any edge ever reported. A pair's wealth path must depend only on that pair and the fixed sequence. Let $M$ be the number selected. Include an undirected edge $\{i,j\}$ in a conflict graph if at least one direction $(a,b)$ on that pair satisfies both $\theta_a\le\theta_b$ on the complete roster and $\max_t E_{ab,t}\ge M(M-1)/\alpha$. Test both directions with e-Bonferroni. The count of size-$M$ subsets with an erroneous claim is $\binom{K}{M}-[z^M]P_G(z)$, where $K$ is the original number of models and $P_G$ is the independence polynomial of this size-specific graph. It lower-bounds the error count for the RankCS shortcut, which adds nonnegative terms at the same time. This assertion concerns a deterministic population of subsets and does not assume a law on outcomes.

## Proof

1. Under the stated rule, a wrong direction reported by a selected set has both endpoints in that set. The path is unchanged by the other models. The two defining conditions therefore put the pair in the graph.
2. Conversely, a selected graph edge has a witnessing direction and time. Both endpoints are continuously evaluated, so the same false certificate appears in the selected run. Thus a set avoids all wrong claims exactly when it contains no graph edge.
3. Let $P_G(z)=\sum_{I\ {\rm independent}} z^{|I|}$. Split sets at any vertex $v$. Sets excluding it are counted once by $P_{G-v}$. Those containing it must omit the entire open neighborhood, and each independent set on $G-N[v]$ extends uniquely by $v$. Therefore $P_G=P_{G-v}+zP_{G-N[v]}$. Removing $k$ isolated vertices supplies the factor $(1+z)^k$ by independent binary choices. The graph with no vertices contributes one. Taking the coefficient and subtracting it from the number of all sets proves the formula.
4. A separate checker splits on an edge $\{v,w\}$. An independent set includes neither, only $v$, or only $w$. This gives $P_{G-\{v,w\}}+zP_{G-N[v]}+zP_{G-N[w]}$. The two recursion trees and implementations are independent. Each uses integer arithmetic for all coefficients.
5. If the vertices can be partitioned into $c$ cliques, any independent set has at most one vertex per clique, hence size at most $c$. A clique cover at the most stringent threshold for $M_0$ still consists of cliques for $M\le M_0$, since $M(M-1)$ is increasing for $M\ge 1$. The published witness partitions 57 models into 36 cliques at the size-57 threshold and 35 at the size-36 threshold. Hence every subset of size 37 through 57, and every size-36 subset, has a false direction. The exact count leaves 84 independent sets at size 35 under the corresponding Bonferroni rule. The cutoff statement does not require approximating a probability.
6. For RankCS Algorithm 2 the pooled statistic is the directional wealth plus a sum of minima of nonnegative wealths. It is at least the first summand, so every witnessed false e-Bonferroni edge is a false shortcut edge. No converse is claimed.

## Auditable witness

[Machine-readable certificate](../../results/reward_certificate.json) indexes the frozen outcomes in the models list. Each witness gives the falsely winning index, true superior index, prefix length and cumulative gap. The comparison null concerns the full **unweighted** item mean. These are judgment files, not the category-weighted public leaderboard.

[Independent checker](../../scripts/check_census.py) reconstructs all 57 vectors from the JSON files, asserting the same 2,985 (ID, subset) keys in the same order. For each directional path, let $d$ be the new difference, $r$ the remaining count before it and $s$ the past sum. Write $b=\max(-99r,\min(100r,-100s))$. The offset is exactly $b/(100r)$. With integer $a$ equal to 3, 6, 12, 25 or 50, the factor is
\[
\frac{100(100r+b)+a(100rd-b)}{100(100r+b)}.
\]
The denominator is positive since $100r+b\ge r\ge1$. The factor is at least $1-a/100\ge1/2$, because $d\ge-1$. Starting from $2^{256}$, multiply by the numerator and take integer floor division by the denominator at each step. Nonnegativity preserves lower bounds inductively. If the sum of the five resulting integers reaches $5\cdot 2^{256} M(M-1)/\alpha$, the exact mixture reached threshold. All listed witnesses pass this check.

For the complete subset census, the checker also propagates lower and upper floating-point endpoints. Each ratio uses exactly representable small integer inputs with one division, rounded outward by a neighboring float. Nonnegative products, sums and the final division are rounded outward separately. Every tested threshold decision agrees at both endpoints. Once a lower bound already exceeds every threshold, later values cannot change the indicator for that or longer horizons. The intensity of this replay is not evidence that the random-order theorem fails under its assumptions.
