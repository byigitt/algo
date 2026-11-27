# Kolmogorov identity testing with $O(\log^3(1/\varepsilon))$ words

Open problem: Lebeda–Tětek, *Testing Identity of Distributions under Kolmogorov Distance in
Polylogarithmic Space*, SOSA 2025, arXiv:2410.22123, §5, "Improve the space complexity":

> The exponent in our algorithm is higher than one would perhaps hope. Is this inherent to the
> problem or can this be improved? Lower bounds would be especially interesting.

**Verdict: NEW RESULT (upper bound), plus an obstruction in a restricted model.**

* **Theorem A.** One pass, $O(\varepsilon^{-2}\log(1/\delta))$ samples, error $\delta$, and
  $O(\log^3(1/\varepsilon))$ words. The paper's bound is $O(\log^4(1/\varepsilon))$ words.
  The algorithm uses the paper's counters and schedule, with batches of $L^2$ instead of $L^3$
  buckets. Only the decision rule changes. The proof was checked by the author and by three
  independent AI reviews (two Claude instances and one Codex GPT-6.2 Astra), which found no
  fatal or major issues. No human expert has checked it.
* **Lemma 5 (rigorous).** There is a distribution at Kolmogorov distance $\varepsilon$ in which
  every dyadic bucket deviates by at most $3.2\varepsilon/(L-5)$. So any rule that tests buckets
  one at a time, including the paper's, must resolve $\Theta(\varepsilon/L)$ per bucket. That
  is the source of the paper's extra logarithm. Assuming a Gaussian heuristic that is measured
  but not proved, it is tight for that rule (§5a, Part 3).
* **Proposition B (obstruction, only within the idealized model $\mathcal G$).** $\mathcal G$
  is a Gaussian path-detection model: one independent observation per dyadic node, with the
  variance a memory–time budget allows. Inside $\mathcal G$, memory $o(L^3)$ cannot detect a
  "trail" alternative. $\mathcal G$ does **not** describe real distributions. There the signal
  sits on the left-sibling chain rather than on the path, siblings are coupled, and levels
  share samples. So the optimality claim holds within $\mathcal G$ only. **This is not a lower
  bound for streaming algorithms, not even for counter-based ones**; whether $o(\log^3)$ words
  is possible remains open.
* Problem #13 (two-sample version) is **not** addressed; see §7.

Notation: $L=\lceil\lg(1/\varepsilon)\rceil+2$, so $2^{-L}\le\varepsilon/4$ and $2^L\le 8/\varepsilon$.

## 1. Openness check (2026-11-27)

* arXiv 2410.22123 has only v1 (29 Oct 2024). The SOSA version is the same work.
* OpenAlex `cites:W4406143046` returns 0 citing works. The Semantic Scholar citations endpoint
  for `arXiv:2410.22123` returns an empty list.
* A web search for streaming / small-memory Kolmogorov–Smirnov identity testing finds only the
  paper itself and the older $\Theta(1/\varepsilon)$-space work it cites (Lall 2015;
  Cardoso–Galeno 2023). It also finds the discrete-distribution streaming testers (Roy–Vasudev
  2023; Diakonikolas et al. 2019), which concern total variation distance.
* Conclusion: no improvement of the $\log^4$ bound is known to me, and an independent novelty
  check found no prior or later $O(\log^3)$-word result with $O(\varepsilon^{-2})$ samples.
  "Not found" is not proof of openness.

**Contrast with nearby results.** None of these gives Theorem A.

* **Lebeda–Tětek's own remark:** $O(1)$ space is possible at
  $O(\mathrm{polylog}(1/\varepsilon)/\varepsilon^2)$ samples. Theorem A keeps the optimal
  $O(\varepsilon^{-2})$.
* **Diakonikolas–Gouleakis–Kane–Rao (COLT'19) and Berg–Ordentlich–Shayevitz (COLT'22):**
  memory–sample tradeoffs for discrete distributions under total variation distance. These are
  a different distance and a different resource regime. Under TV, polylog space is impossible
  at optimal samples.
* **Quantile sketches** (e.g. Lall 2015, built on $\varepsilon$-approximate quantile
  summaries): they estimate the KS statistic but need $\mathrm{poly}(1/\varepsilon)$, in fact
  $\Omega(1/\varepsilon)$, space.

## 2. Model and statement

The stream model is the paper's (§2): $X_1,X_2,\dots$ i.i.d. from $D$, read once. $D^*$ is
known, and its quantiles $q_x$ are free oracle calls that are not charged to space, exactly as
in the paper. The machine is a word RAM, and words follow the paper's convention exactly: a
word holds a sample or a counter of size $O(\varepsilon^{-2}+\log(1/\delta))$. Space is the
peak number of words of working memory.

Task: with probability at least $1-\delta$, accept if $D=D^*$ and reject if
$d_K(D,D^*)=\sup_x|F_D(x)-F_{D^*}(x)|\ge\varepsilon$.

As in the paper, assume $D$ and $D^*$ are continuous. The lexicographic tie-breaking
$D\otimes U[0,1]$ removes this assumption. Assume also $\varepsilon\le 1/16$; larger
$\varepsilon$ is a constant-size problem.

**Buckets.** These are as in the paper: $B_{i,j}=(q_{(i-1)2^{-j}},q_{i2^{-j}}]$ for
$j\in[L]$ and $i\in[2^j]$, with $D^*(B_{i,j})=2^{-j}$. View the buckets as the nodes of a
complete binary tree: $B_{i,j}$ has children $B_{2i-1,j+1}$ (left) and $B_{2i,j+1}$ (right).

**Grid points.** These are $y_k=q_{k2^{-L}}$ for $k=0,\dots,2^L$, with the paper's sentinels
$q_0=-\infty$ and $q_1=+\infty$. Since $D^*$ is continuous, $F^*(y_k)=k2^{-L}$. For
$0\le k<2^L$, write $k=\sum_{j=1}^{L}\beta_j 2^{L-j}$ in binary and let
$k_{:j}=\lfloor k/2^{L-j}\rfloor$. Then $(-\infty,y_k]$ is the disjoint union of the *chain*
buckets
$$\mathcal C(k)=\{B_{k_{:j},\,j}\;:\;\beta_j=1\},$$
which is empty for $k=0$. Each chain bucket is the left sibling of the node
$B_{k_{:j}+1,j}$ on the path to leaf $k+1$. This is the paper's Lemma 3.1 decomposition.

The full prefix $k=2^L$ ($y=+\infty$) is handled separately: $F_D(+\infty)=F^*(+\infty)=1$, so
its discrepancy is zero, and neither the statistic nor the analysis uses it.

## 3. Algorithm: path-sum tester (PST)

**Parameters.**

* $B=2^{\lceil 2\lg L\rceil}$, so $L^2\le B<2L^2$.
* $n=2^{\lceil\lg(c/\varepsilon^2)\rceil}$ for an absolute constant $c$ (§4).
* $J_0=\lg B$.
* $\tau_j=n$ for $j\le J_0$ and $\tau_j=nB/2^j$ for $j>J_0$. These are integers, since
  $nB\ge 2^L$.

**Counting.** This is the paper's schedule with batch size $B$. Every level $j\in[L]$ runs in
parallel on the same stream.

* If $j\le J_0$ (a *coarse* level), keep all $2^j\le B$ counters for the whole stream:
  $\tau_j=n$ samples.
* If $j>J_0$ (a *fine* level), process the $2^j$ buckets in batches of $B$ consecutive
  buckets. Batch $m$ counts buckets $mB+1,\dots,(m+1)B$ during samples
  $(m\tau_j,(m+1)\tau_j]$. There are $2^j/B$ batches of $\tau_j$ samples each, so every level
  uses exactly $n$ samples.

When a bucket $v$ at level $j$ is finished with count $X_v$, set
$e_v=X_v/\tau_j-2^{-j}$.

**Decision rule (new).**
$$T=\max_{0\le k<2^L}\Big|\sum_{v\in\mathcal C(k)}e_v\Big|.$$
Reject iff $T\ge\varepsilon/2$. Note $\hat F(y_k)=\sum_{v\in\mathcal C(k)}X_v/\tau_{j(v)}$ is
an unbiased estimate of $F_D(y_k)$. $T$ is the KS statistic of this multiscale CDF estimate,
restricted to the grid.

For comparison, the paper rejects if *some single* $|e_v|$ exceeds
$\Theta(\max(\varepsilon/j^2,\varepsilon/L))$.

**Online evaluation of $T$.** For a node $v$, let $R_v$ be the set of partial chain sums that
start at the left end of $v$ and stay inside $v$. Define $\mathrm{Mx}(v)=\max R_v$ and
$\mathrm{Mn}(v)=\min R_v$, with $\mathrm{Mx}=\mathrm{Mn}=0$ at the leaves (level $L$). For a
node $p$ with children $\ell,r$:
$$\mathrm{Mx}(p)=\max\big(\mathrm{Mx}(\ell),\,e_\ell+\mathrm{Mx}(r)\big),\qquad
\mathrm{Mn}(p)=\min\big(\mathrm{Mn}(\ell),\,e_\ell+\mathrm{Mn}(r)\big),$$
and $T=\max(\mathrm{Mx}(\text{root}),-\mathrm{Mn}(\text{root}))$. The root is the whole line
(level 0). Its children are the two level-1 buckets.

Batch $k$ of level $j-1$ runs over samples $(2k\tau_j,(2k+2)\tau_j]$. Batches $2k$ and $2k+1$
of level $j$ run over the same samples, and they cover exactly the children of batch $k$.
Batch $2k+1$ of level $j$ ends on the same sample as batch $k$ of level $j-1$. At each
sample, finalize batches from the finest level to the coarsest. Then:

1. When a level-$j$ batch ends, its $B$ nodes already have their $(\mathrm{Mx},\mathrm{Mn})$
   values, pending from level $j+1$.
2. Compute their $e$ values.
3. Combine each sibling pair into $(\mathrm{Mx},\mathrm{Mn})$ of the parent.
4. Push those $B/2$ pairs to the level-$(j-1)$ pending list, and free the level-$j$ pending
   entries.

At most two level-$j$ batches' worth of parents (at most $B$ pairs) are pending at any time.
The coarse levels finalize at the end of the stream, bottom-up, from at most $2^{J_0}\le B$
pending pairs.

**Space.**

* Counters: $\sum_{j\le J_0}2^j+(L-J_0)B\le(L+2)B$.
* Pending values: at most $2B$ words per level.
* Total: at most $(3L+2)B<2L^2(3L+2)=O(L^3)$ words.

All quantities are integers after scaling by $nB$:
$e_v\cdot nB=X_v2^j-nB2^{-j}$ on fine levels and $X_vB-nB2^{-j}$ on coarse levels.

* $X_v\le\tau_j$, so $|e_v\cdot nB|\le nB=O(\varepsilon^{-2}\log^2(1/\varepsilon))$.
* A partial chain sum (an $\mathrm{Mx}$ or $\mathrm{Mn}$ value) is at most $L\cdot nB$ in
  magnitude.

Both take $O(1)$ words of the paper's size: an integer of magnitude
$\varepsilon^{-2}\,\mathrm{polylog}(1/\varepsilon)$ needs only $O(\log\log(1/\varepsilon))$
more bits than an $O(\varepsilon^{-2})$ counter. The majority-vote counter is at most
$O(\log(1/\delta))$, so it fits in one word.

**Amplification.** Run $\Theta(\log 1/\delta)$ independent copies sequentially and take the
majority vote. This needs one extra counter, as in the paper.

## 4. Analysis

Write $N:=n\ge c/\varepsilon^2$, so $1/N\le\varepsilon^2/c$. Work in quantile coordinates:
$F^*(y_k)=k2^{-L}$.

**Lemma 1 (grid reduction).** If $d_K(D,D^*)\ge\varepsilon$, then
$\Delta^*:=\max_{0\le k\le 2^L}|F_D(y_k)-k2^{-L}|\ge 3\varepsilon/4$. The maximum is attained
at some $k^*$ with $0<k^*<2^L$, because the sentinel terms $k=0$ and $k=2^L$ are $0$.

*Proof.* Let $x\in\mathbb R$ be arbitrary. The sentinels give $y_0=-\infty$ and
$y_{2^L}=+\infty$, so the intervals $(y_k,y_{k+1}]$ for $0\le k<2^L$ cover $\mathbb R$. Take
the $k$ with $x\in(y_k,y_{k+1}]$. When $x$ is itself a grid point $y_{k+1}$, the bounds below
hold trivially. By monotonicity and $F^*(y_{k+1})-F^*(y_k)=2^{-L}$:
$$F_D(x)-F^*(x)\le F_D(y_{k+1})-F^*(y_k)=\big(F_D(y_{k+1})-F^*(y_{k+1})\big)+2^{-L}\le\Delta^*+2^{-L},$$
$$F^*(x)-F_D(x)\le F^*(y_{k+1})-F_D(y_k)=\big(F^*(y_k)-F_D(y_k)\big)+2^{-L}\le\Delta^*+2^{-L}.$$
Taking the supremum over $x$ gives $\varepsilon\le d_K(D,D^*)\le\Delta^*+2^{-L}\le\Delta^*+\varepsilon/4$.
No $x$ needs to attain the supremum. $\square$

**Lemma 2 (unbiased, negatively correlated).** Fix $k$. The noise
$S(k)=\sum_{v\in\mathcal C(k)}(X_v/\tau_{j(v)}-D(v))$ has mean 0, and
$\operatorname{Var}S(k)\le\sum_{v\in\mathcal C(k)}D(v)/\tau_{j(v)}$.

*Proof.* $X_v$ counts the samples in a fixed time window $W_v$ that land in $v$. The chain
buckets are disjoint. For $u\ne v$:
$$\operatorname{Cov}(X_u,X_v)=\sum_{i\in W_u\cap W_v}\operatorname{Cov}(\mathbf 1[X_i\in u],\mathbf 1[X_i\in v])=-|W_u\cap W_v|D(u)D(v)\le 0.\quad\square$$

**Lemma 3 (completeness).** If $D=D^*$, then $\Pr[T\ge\varepsilon/4]\le 0.1$ for $c$ large
enough. The constants below give $c=1.1\cdot10^5$ without optimization; the DKW–Massart remark
after the proof brings this down to $c=1280$.

*Proof.* Split $\sum_{v\in\mathcal C(k)}e_v=S_{\rm co}(k)+S_{\rm fi}(k)$ into the coarse levels
($j\le J_0$) and the fine levels ($j>J_0$).

*Coarse part.* Set $u_j=\varepsilon/(14j^2)$, so $\sum_ju_j<\varepsilon/8$. For a coarse
bucket, $X_v\sim\mathrm{Bin}(N,2^{-j})$. By Bernstein's inequality,
$$\Pr\big[|e_v|>u_j\big]\le2\exp\Big(-\frac{Nu_j^2}{2\cdot2^{-j}+2u_j/3}\Big)\le2\exp\Big(-\frac{c\,2^j}{588j^4}\Big).$$
The second step uses $2u_j/3=\varepsilon/(21j^2)\le 2^{-j}$, so the denominator is at most
$3\cdot2^{-j}$. That holds because $2^j\varepsilon\le B\varepsilon<2L^2\varepsilon\le 21$ for
$\varepsilon\le1/16$. A union bound over all
$\sum_j2^j$ coarse buckets gives $\sum_j2^{j+1}e^{-c2^j/(588j^4)}\le0.05$ for
$c\ge1.06\cdot10^5$ (computed numerically). On this event, $|S_{\rm co}(k)|<\varepsilon/8$
for every $k$.

*Fine part.* Fix $k$. Write $S_{\rm fi}(k)=\sum_iZ_i$ over samples $i$, where
$$Z_i=\sum_{j>J_0,\ \beta_j=1,\ i\in W_{v_j}}\big(\mathbf 1[X_i\in v_j]-2^{-j}\big)/\tau_j,$$
and $v_j$ is the level-$j$ chain bucket. The $Z_i$ are independent with mean 0.

* Since the $v_j$ are disjoint, $|Z_i|\le 1/\tau_L+\sum_{j}2^{-j}/\tau_j\le 2/\tau_L$. This
  uses $\sum_j2^{-j}/\tau_j\le L/(NB)\le2^L/(NB)=1/\tau_L$. Also
  $1/\tau_L=2^L/(NB)\le 8\varepsilon/(cB)$, so $M:=2/\tau_L\le16\varepsilon/(cB)$.
* $\sum_i\operatorname{Var}Z_i\le\sum_{j>J_0}|W_{v_j}|2^{-j}/\tau_j^2=\sum_{j>J_0}1/(NB)\le L\varepsilon^2/(cB)=:V$.

Bernstein with $t=\varepsilon/8$:
$$\Pr\big[|S_{\rm fi}(k)|\ge\tfrac\varepsilon8\big]\le2\exp\Big(-\frac{t^2}{2V+2Mt/3}\Big)\le2\exp\Big(-\frac{cB}{256L}\Big)\le2e^{-cL/256}.$$
The middle step uses $2V+2Mt/3\le(2L+\tfrac43)\varepsilon^2/(cB)\le4L\varepsilon^2/(cB)$; the
last uses $B\ge L^2$. A union bound over the $2^L$ grid points gives
$2^{L+1}e^{-cL/256}\le0.05$ once $c\ge414$ (and $L\ge4$).

So with probability at least 0.9, $T<\varepsilon/8+\varepsilon/8=\varepsilon/4<\varepsilon/2$,
and the tester accepts. $\square$

*Remark (DKW–Massart for the coarse part; due to an independent review by Codex).* All coarse
buckets are counted on the same $N$ samples. So $\sum_{v\in\mathcal C(k),\,j(v)\le J_0}X_v/N$
is exactly the empirical CDF $\hat F_N$ at the truncated grid point $y'=q_{k_{:J_0}2^{-J_0}}$,
and $S_{\rm co}(k)=\hat F_N(y')-F_D(y')$. DKW–Massart gives
$\Pr[\sup_k|S_{\rm co}(k)|\ge\varepsilon/8]\le2e^{-2N\varepsilon^2/64}\le2e^{-c/32}\le0.05$ for
$c\ge118$. This replaces the per-bucket coarse union bound, which needed $c\ge1.06\cdot10^5$.
With the fine-part requirement $c\ge414$ and soundness's $c\ge1280$, $c=1280$ suffices
overall.

**Lemma 4 (soundness).** If $d_K(D,D^*)\ge\varepsilon$, then
$\Pr[T<\varepsilon/2]\le0.1$ for $c\ge1280$.

*Proof.* Let $k^*$ attain $\Delta^*$ (Lemma 1), so $\Delta^*\ge 3\varepsilon/4$. The tester
can only miss if $|S(k^*)|\ge\Delta^*/3$, because otherwise
$T\ge|\sum_{\mathcal C(k^*)}e_v|\ge\Delta^*-\Delta^*/3\ge\varepsilon/2$.

*Chain-bucket deviations.* Each chain bucket $v$ of $k^*$ is an interval whose two endpoints
are grid points. So $|D(v)-2^{-j}|\le2\Delta^*$, that is, $D(v)\le2^{-j}+2\Delta^*$. This step
replaces the paper's per-bucket argument. Without it, a single heavy fine bucket could inflate
the variance.

*Variance.* By Lemma 2,
$$\operatorname{Var}S(k^*)\le\sum_j\frac{2^{-j}}{\tau_j}+2\Delta^*\sum_j\frac1{\tau_j}.$$

* $\sum_j2^{-j}/\tau_j\le(1+L/B)/N\le2\varepsilon^2/c$.
* $\sum_j1/\tau_j\le J_0/N+2^{L+1}/(NB)\le(J_0\varepsilon+16/B)\varepsilon/c\le4\varepsilon/c$.

*Chebyshev.*
$$\Pr\big[|S(k^*)|\ge\Delta^*/3\big]\le\frac{9}{\Delta^{*2}}\Big(\frac{2\varepsilon^2}c+\frac{8\Delta^*\varepsilon}c\Big)\le\frac{32}{c}+\frac{96}{c}\le0.1.\quad\square$$

**Theorem A.** PST with $c=1280$ (using the remark above; $c=1.1\cdot10^5$ without it) and
majority amplification has:

* sample complexity $O(\varepsilon^{-2}\log(1/\delta))$;
* error at most $\delta$ on both sides;
* working space $O(\log^3(1/\varepsilon))$ words, specifically at most $(3L+2)\cdot2L^2+O(1)$.

*Proof.* Lemmas 3 and 4 give error at most 0.1 per copy, and the space count is in §3.
Majority voting over $\Theta(\log1/\delta)$ sequential copies brings the error to $\delta$ and
adds one counter. $\square$

### Where the paper loses the fourth logarithm

The paper's batch size $L^3$ has two sources:

* **$L^2$ from the triangle inequality.** Every bucket must be estimated to $\varepsilon/L$.
* **$L$ from the union bound** over $1/\varepsilon$ buckets.

PST never estimates single buckets to $\varepsilon/L$. It estimates whole prefix sums.

* The variance of a sum of the $L$ non-positively correlated errors of the disjoint chain
  buckets adds up (Lemma 2): $L\cdot\varepsilon^2/B$.
  The paper's analysis effectively adds standard deviations instead: $(L\varepsilon/\sqrt
  B)^2$.
* The union bound is taken over the $2^L$ prefixes, with the same $\log(1/\varepsilon)$ cost.

So $B\approx L\cdot L$ suffices instead of $L^2\cdot L$. Counting cost is unchanged, because
the counters are identical. The only extra state is the $O(B)$ pending $(\mathrm{Mx},\mathrm{Mn})$
pairs per level. This works because all levels sweep the quantile axis at the same speed,
$1/n$ per sample. A node is finished no earlier than all of its descendants, so the tree DP runs
online.

**Prior art and what is new.** Reconstructing prefix and range estimates from dyadic counts,
with the variances of the pieces adding, is classical:

* hierarchical histograms in differential privacy: Hay–Rastogi–Miklau–Suciu 2010
  (arXiv:0904.0942, §4.2), Qardaji–Yang–Li (VLDB 2013), Cormode–Kulkarni–Srivastava (VLDB 2019);
* streaming summaries: dyadic range reduction in Count-Min (Cormode–Muthukrishnan 2005, with
  one-sided errors) and q-digest (Shrivastava et al. 2004).

None of these addresses identity testing at optimal sample complexity in polylogarithmic space.
The new parts are:

1. prefix-sum testing with $L^2$-bucket batches inside the batched, time-multiplexed streaming
   schedule, where different levels see different sample windows;
2. the soundness argument under heavy alternative buckets: endpoints are grid points, so
   $D(v)\le2^{-j}+2\Delta^*$;
3. the online maximum over all $2^L$ prefixes in $O(L^3)$ total words at $O(\varepsilon^{-2})$
   samples, exploiting the fact that all levels sweep the quantile axis at the same rate.

## 5. Lower-bound side

### 5a. Single-bucket rules must resolve $\Theta(\varepsilon/L)$ (rigorous)

**Lemma 5 (trail alternative).** Choose $y\in[\tfrac14,\tfrac34]$ whose binary expansion has no
three equal consecutive digits. An explicit choice is $y=2/5=0.\overline{0110}_2$. Another is
random bit pairs $01$/$10$. The simulation builds $y=\sum_i p_i4^{-i}$ with $p_i\in\{1,2\}$:
each pair occupies its own two binary digits, so no carry can arise, and runs have length at
most 2 through bit 52, which covers every $L\le18$ used. Let $R=\tfrac14$
and let $d_0$ solve $d_0\ln(R/d_0)=\varepsilon$. Set
$$g(u)=\min\big(\varepsilon,\;d_0\ln(R/|u-y|)\big)_+ .$$
Then $G=\mathrm{id}+g$ is a CDF on $[0,1]$ with $d_K(G,\mathrm{id})=\varepsilon$, but every
dyadic interval $I=[a,b]$, at every level, has
$$|g(b)-g(a)|\le d_0\ln 9\le\frac{3.2\,\varepsilon}{L-5}.$$

*Proof.*

* $|g'|=d_0/|u-y|\le1$ wherever $g$ is not constant, so $G$ is nondecreasing. Also
  $g(0)=g(1)=0$.
* $y$ has no run of three equal bits, so every level-$j$ dyadic point lies at distance at least
  $2^{-j}/8$ from $y$.
* $g$ depends on $d=|u-y|$ through $\varphi(d)=\min(\varepsilon,d_0\ln(R/d))_+$, and
  $|\varphi(d_1)-\varphi(d_2)|\le d_0|\ln(d_1/d_2)|$.
* If $y\notin(a,b)$, the distances of $a$ and $b$ from $y$ are $d$ and $d+2^{-j}$ with
  $d\ge2^{-j}/8$, so the ratio is at most 9.
* If $y\in(a,b)$, both distances lie in $[2^{-j}/8,\,7\cdot2^{-j}/8]$, so the ratio is at most 7.
* Finally, $d_0\le\varepsilon/\ln(R/\varepsilon)$ and $\ln(1/(4\varepsilon))\ge(L-5)\ln2$. $\square$

So a rule that rejects only when **some single bucket** deviates must detect deviations of
$O(\varepsilon/L)$. The paper's $\varepsilon/(20L)$ threshold is therefore necessary in order,
not an artifact of its analysis. Part 0 below measures $\max_I|\Delta g|\cdot L/\varepsilon$:
about 2.9–3.7 for `trail`, compared with about $L$ for every other alternative.

With counters, a fine-level bucket has noise $\sigma\approx\varepsilon/\sqrt{CB}$. The maximum
over the $\asymp1/\varepsilon$ null buckets is about $\sigma\sqrt{2\ln(1/\varepsilon)}$. Detecting
$\Theta(\varepsilon/L)$ above that maximum needs $B=\Omega(L^3/C)$. The Gaussian-approximation
step is heuristic: **[NOT PROVED]**, but Part 3 measures it ($B^{\rm bucket}_{\min}/L^3$ is
about constant on `trail`). Assuming this Gaussian heuristic, the paper's $L^4$ is tight for
its own decision rule. PST
avoids the problem because the $\Theta(L)$ chain deviations of size $\varepsilon/L$ add up
inside one prefix sum.

### 5b. $L^3$ is optimal for dyadic-counter testers (idealized model)

**Memory–time accounting.** Suppose a level-$j$ bucket is counted for $t$ samples, and level
$j$ has average concurrency $m_j$ live counters during the $n$ samples. Then
$2^jt\le nm_j$, and the count error has variance $\sigma_j^2=2^{-j}/t\ge 1/(nm_j)$. With
$n=C/\varepsilon^2$, this is $\sigma_j^2\ge\varepsilon^2/(Cm_j)$. Total memory is at least
$M\ge\sum_jm_j$. This holds for any scheduling, including levels run sequentially.

**Idealized model $\mathcal G(L,\sigma)$.**

* One observation per node $v$ at depth $j\in[L]$: $Y_v=\theta_v+\sigma_jZ_v$, with
  $Z_v$ i.i.d. $N(0,1)$.
* $H_0$: $\theta\equiv0$.
* $H_1$: pick a uniformly random leaf $\lambda$. Set $\theta_v=\mu_j\sigma_j$ for $v$ on the
  root-to-$\lambda$ path and $\theta_v=0$ elsewhere.
* The "Kolmogorov signal" of $H_1$ is the path sum $\sum_j\mu_j\sigma_j$.

Lemma 5's trail is the distributional counterpart: $O(\varepsilon/L)$ per scale along one
path, decaying away from it.

**Proposition B.** In $\mathcal G$, if $\mu_j^2\le\eta:=0.1$ for all $j$, then every test has
$\Pr_{H_0}[\text{rej}]+\Pr_{H_1}[\text{acc}]\ge0.82$.

*Proof.* This is the second-moment method, as in Arias-Castro–Candès–Helgason–Zeitouni,
*Searching for a trail of evidence in a maze* (Ann. Stat. 2008).

* The likelihood ratio is
  $\Lambda=\mathbb E_\lambda\exp(\sum_{v\in\lambda}\mu_jZ_v-\tfrac12\sum_j\mu_j^2)$.
* Hence $\mathbb E_0\Lambda^2=\mathbb E_{\lambda,\lambda'}\exp(\sum_{j\le K}\mu_j^2)$, where
  $K$ is the depth of the last common node.
* $\Pr[K\ge k]=2^{-k}$. Truncating at depth $L$ only lowers the sum, so
  $\mathbb E_0\Lambda^2\le\sum_{k\ge0}2^{-k-1}e^{\eta k}=1/(2-e^\eta)=1.11753\ldots$
* Therefore $\mathrm{TV}\le\tfrac12\sqrt{\chi^2}\le\tfrac12\sqrt{0.11754}<0.1715$, and the error
  sum is at least $1-\mathrm{TV}>0.82$. $\square$

**Corollary (model-restricted).** Let the fine levels be $\mathcal F$, with
$|\mathcal F|\ge L-2\lg L$. Choose $\mu_j=\sqrt\eta$ on the fine levels and $\mu_j=0$ on the
others. The signal is
$$\sqrt{\eta}\sum_{j\in\mathcal F}\sigma_j\ \ge\ \sqrt{\eta/C}\;\varepsilon\sum_{j\in\mathcal F}m_j^{-1/2}\ \ge\ \sqrt{\eta/C}\;\varepsilon\,\frac{|\mathcal F|^{3/2}}{\sqrt M},$$
by convexity of $x\mapsto x^{-1/2}$. So if $M<(\eta/C)|\mathcal F|^3=\Theta(L^3)$, an
undetectable alternative has signal at least $\varepsilon$.

In words: **within $\mathcal G$**, a tester needs $\Omega(L^3)$ words at $O(\varepsilon^{-2})$
samples, and PST's $L^3$ meets this. $\mathcal G$ is not a faithful model of real
distributions. Its signal is on root-to-leaf path nodes, whereas a real deviation shows up on
the left-sibling chain with coupled siblings. $\mathcal G$ also treats levels as independent,
while real levels share samples. So this is evidence, not a lower bound for counter
algorithms.

**What this does not prove.**

1. Real counts are not independent Gaussians. Siblings are coupled by
   $\theta_{\rm parent}=\theta_\ell+\theta_r$, and the Lemma 5 trail also perturbs off-path
   nodes, though only by small amounts. Transferring Proposition B to actual counter algorithms
   needs a coupling argument. **[UNPROVEN]**
2. General algorithms need not use dyadic counters at all. They could use sketches of signed
   bucket sums, adaptively chosen buckets, or stored samples. Nothing here rules out $o(L^3)$
   words, or even $O(L)$ words, in general.

The authors' remark still applies to any general lower bound: it must use the optimal sample
complexity, because $O(1)$ space is possible with $\mathrm{polylog}$ extra samples. The open
question narrows to whether **non-counter state** can beat $\log^3$.

## 6. Experiments (`examples/ks_memory_sim.rs`)

Run with `cargo run --release --example ks_memory_sim`, which takes about 7 minutes on 10
cores. Use `--part3` to skip the stream parts.

Setup:

* $D^*=U[0,1)$; the unknown $D$ has CDF $u+g(u)$ with $\sup|g|=\varepsilon$.
* Alternatives:
  * `global`: $g=2\varepsilon(\min(2u,1)-u)$.
  * `tent`: $g=(\varepsilon-|u-y|)_+$ at a random $y$. This is concentrated at one scale.
  * `bound`: the tent at $y=1/2$, the boundary at every level.
  * `cusp`: the Lemma 5 profile at a uniformly random $y$.
  * `trail`: Lemma 5 exactly, with a run-free $y$.
* Both statistics are computed on the **same counters and samples**. Thresholds are calibrated
  to 5% under $H_0$, and the tables report power.

**Part 0 (profiles).** $\max_I|\Delta g|\cdot L/\varepsilon$ over all dyadic $I$:

| L | global | tent | bound | cusp | trail |
|---|---|---|---|---|---|
| 8 | 8.0 | 7.95 | 8.0 | 8.0 | 3.70 |
| 12 | 12.0 | 11.7 | 12.0 | 9.6 | 3.08 |
| 18 | 18.0 | 17.4 | 18.0 | 12.3 | 2.87 |

On the grid, $\sup|g|/\varepsilon\ge0.875$ for all alternatives.

**Part 1.** The streaming bottom-up $T$ equals the brute-force maximum over all $2^L$ prefix
sums: maximum difference $0$, over 25 runs with $L\le8$ and several values of $B$.

**Part 2: real streams, $n=4/\varepsilon^2$.** `words` is the measured peak of counters plus
pending values. Trials are 400 null and 200 per alternative; for $L=12$, 100 and 50.

| lg(1/ε) | L | B | words | path: global/tent/bound/cusp/trail | bucket: global/tent/bound/cusp/trail |
|---|---|---|---|---|---|
| 6 | 8 | 16 | 174 | .90/.47/.62/.67/.62 | .25/.95/1.0/.59/.34 |
| 6 | 8 | 256 | 766 | .99/.89/.95/.92/.97 | .47/1.0/1.0/.71/.53 |
| 8 | 10 | 64 | 702 | .97/.77/.87/.86/.86 | .67/1.0/1.0/.75/.39 |
| 8 | 10 | 256 | 1790 | .97/.83/.91/.92/.91 | .58/1.0/1.0/.69/.30 |
| 10 | 12 | 64 | 958 | .92/.50/.68/.54/.52 | .64/1.0/1.0/.70/.38 |
| 10 | 12 | 256 | 2814 | .98/.88/.90/.88/.90 | .44/1.0/1.0/.66/.10 |

Note: the row $L=8$, $B=256=2^L$ is all-coarse. Every level keeps all its counters for the
whole stream, with no batching, so that row is the unbatched reference configuration.

On `trail`, the per-bucket rule stays at power 0.1–0.5 for every $B\le256$. At these $n$, its
power does not grow with $B$: the coarse-level noise caps it. The path rule reaches about 0.9
on every alternative at $B=256\approx2L^2$. At $L=12$ that takes 2814 measured words, within
the §3 bound $(3L+2)B$.

The per-bucket rule wins on the one-scale `tent` and `bound`. That gap is a constant at finite
size: Part 3 shows both rules scale as $L^2$ there.

**Part 3: Gaussian surrogate, $n=64/\varepsilon^2$.** Independent
$N(\theta_v,D(v)/\tau_j)$ bucket errors, 400 null and 200 alternative trials, and the smallest
$B$ on a $2^{1/4}$ grid with power ≥ 0.9:

| L | path $B_{\min}/L^2$: global/tent/bound/cusp/trail | bucket $B_{\min}/L^2$: same | bucket `trail` $B_{\min}/L^3$ |
|---|---|---|---|
| 8 | .016/.031/.022/.022/.022 | .037/.016/.016/.022/.022 | .0027 |
| 10 | .010/.028/.020/.024/.024 | .040/.010/.010/.024/.034 | .0034 |
| 12 | .007/.033/.020/.023/.023 | .056/.007/.007/.028/.039 | .0033 |
| 14 | .005/.029/.020/.024/.024 | .058/.005/.005/.029/.049 | .0035 |
| 16 | .004/.031/.019/.022/.022 | .053/.004/.004/.031/.053 | .0033 |
| 18 | .003/.035/.017/.025/.025 | .070/.004/.003/.035/.059 | .0033 |

The last column is $\texttt{bucket trail }B_{\min}/L^2$ divided by $L$, computed from the
printed $B_{\min}/L^2$.

* For the path rule, $B_{\min}/L^2$ is flat in $L$ on every alternative, at most 0.035. This is
  the $B=\Theta(L^2)$ of Theorem A.
* For the bucket rule on `trail`, $B_{\min}/L^2$ grows linearly (0.022 → 0.059) and
  $B_{\min}/L^3$ is flat. This matches §5a: the paper's rule really needs $L^3$ per level.
* The bucket rule on `global` also grows, more slowly.
* With $n=16/\varepsilon^2$ (an earlier run), the path rule's $B_{\min}/L^2$ drifted upward
  (0.15 → 0.42 on `cusp` for $L=8\to16$). The cause is the coarse-level noise
  $\approx\varepsilon\sum_j\sqrt{1.4\,j2^{-j}/C}$, which at small $C$ eats much of the
  $\varepsilon/2$ margin. At $C=64$ the drift disappears. This is a constant-factor effect, not
  a change in the exponent.

## 7. Problem #13 (two-sample) — not resolved here

PST needs the reference quantiles $q_{i2^{-j}}$ for the current batch window. With two unknown
distributions, these must be learned, and storing $1/\varepsilon$ quantiles is exactly the
$\Theta(1/\varepsilon)$ barrier. One candidate is a sweep that estimates only the $O(B)$ window
boundaries just ahead of each level's batch, from the second stream. Its error would enter
every chain bucket, and I have no analysis of that. No claim is made.

## 8. Status of every step

* **Proved:** Lemmas 1–4, Theorem A (constants not optimized; $c=1280$ via the DKW–Massart
  remark), Lemma 5, and Proposition B (inside $\mathcal G$).
* **Checked:** by the author and by three independent AI reviews (two Claude instances and one
  Codex GPT-6.2 Astra). They found no fatal or major issues; the fixable items were the word
  convention, the sentinels, the form of Lemma 1, and the constants, all applied. No human
  expert has checked the proof.
* **Unproven:** the transfer of Proposition B to actual counter algorithms (§5 item 1), and
  any general lower bound.
* **Measured only:** the finite-size power numbers in §6, and the Gaussian heuristic behind
  "$L^4$ is tight for the paper's rule" (§5a).

**Final verdict: NEW RESULT.** Kolmogorov identity testing in one pass with
$O(\varepsilon^{-2}\log(1/\delta))$ samples and $O(\log^3(1/\varepsilon))$ words, in the
paper's word model. This improves Lebeda–Tětek's $O(\log^4)$ (Theorem A, proved and checked
by three independent AI reviews, with no fatal or major issues). The dyadic prefix-sum
estimator itself is classical; what is new is its use as a batched streaming tester with
optimal samples. Lemma 5 explains the paper's extra logarithm. The matching $\Omega(L^3)$ holds
only inside the idealized model $\mathcal G$. The general memory lower bound and problem #13
remain open.
