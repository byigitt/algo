# Learned sorting beyond bounded densities: exponent bucketing, heavy tails, atoms

Status 2026-11-27. Author: TheoryLearnedSort (agent). Revised after two checks: a referee
report on Theorem A (agent ReviewTheoremA, confidence 0.85 that the upper bound is correct;
it supplied the depth-cap proof in §4) and a novelty search on atoms (agent NoveltyAtoms).
Simulation: `cargo run --release --example learned_sort_sim` (`examples/learned_sort_sim.rs`).

## Verdict

**KNOWN core.** One narrow refinement is possibly new and modest. A side result is
**NEGATIVE**: sample-based heavy-key isolation is not what makes the method linear.

1. **Continuous distributions (heavy tails, $f=0$, $f=\infty$): classical.**
   - Devroye–Klincsek (*Computing* 26, 1981) prove that bucket sorting with average in-cell
     cost $G(k)$ is expected $O(n)$ **iff** $\int G(f)<\infty$ on compact support. The
     condition on $G$ is convex, $G(k)/k\uparrow\infty$, $G(k)/k^2$ non-increasing. With
     $G(k)=k\log(1+k)$ this is the $\int f\log^+f$ criterion. (I read the publisher
     abstract, via NoveltyAtoms, not the paper.)
   - Devroye's 1986 *Lecture Notes* restate it (Thm 3.1, §3.2). §3.2 also recommends first
     applying a fixed monotone map into a bounded interval.
   - Composing $\log_2|x|$ with $z\mapsto z/(1+|z|)$ gives expected $O(n)$ iff
     $Z=\log_2|X|$ has a density $g$ with
     $$\textstyle\int g\log(1+g)<\infty\quad\text{and}\quad \mathbb E\log(1+|Z|)<\infty \qquad(\star)$$
     (Corollary 0, §3). That covers Pareto with any index, Cauchy, log-normal, log-Cauchy,
     densities with zeros and gaps, and singularities $x^{-a}$ or $1/(x\log^2(1/x))$ at 0.
   - PCF Learned Sort (arXiv 2405.07122) proves only $O(n\log\log n)$, for
     $0<\sigma_1\le f\le\sigma_2$.
   - Zeighami–Shahabi (ICML'24) prove $O(n\log\log n)$ for distribution-learnable classes
     (Thm 4.5). Their Thm 4.6 gives **expected $O(n)$** when a model with constant
     additive rank error and $O(1)$ evaluation is available: prior knowledge of the
     distribution, not learned from a sample. Its proof uses binomial occupancy of CDF
     buckets, which fails for atoms.
   - Neither learned-sort paper cites Devroye.
2. **Atoms: broadly classical.** Sedgewick 1977 gives a fixed-multiset bound for 3-way
   quicksort, $\mathbb EQ\le C+2\sum_v c_v\ln(C/c_v)$. Combined with bucketing, that gives
   expected $O(n)$ for a density plus finitely many atoms, or plus countably many atoms of
   finite Shannon entropy. (This combination is NoveltyAtoms' inference; no published
   theorem was located, but each step is standard.)
3. **Possibly new, modest: Theorem A (§4).** It is a position-sensitive bound for the
   fixed exponent grid (cells = exponent plus the top $\lceil\log_2n\rceil$ mantissa
   bits, radix-formed, no sample, no range estimate):
   $$\mathbb E\,T_n\le C\,n\Big(1+\int g\log(2+g)+\Phi_1(n)+\Phi_2(n)+\tau\Big),\qquad \tau=\sup_n P(|Y|>n)\ln n .$$
   - The atom-crowding functionals $\Phi_1,\Phi_2$ are bounded for finitely many atoms,
     for integer laws with non-increasing $p_k$, and under a maximal-density condition.
     They also cover some atom sets of **infinite** entropy that the grid separates.
   - The tail condition $\tau<\infty$ is strictly weaker than $\mathbb E\log(1+|Y|)<\infty$
     (referee's example $Y=e^{|C|}$). So on that law XB is linear, while Corollary 0's
     algorithm is superlinear, but only by about $(2/\pi)\,n\ln\ln n$.
   - Worst case $O(n\log n)$. I did not find this formulation published, and I do not
     claim priority.
4. **Heavy-key isolation from a sample is neither necessary nor sufficient** (§5). It is
   not necessary because 3-way partitioning costs $O(1)$ per atom key. It is not
   sufficient because with a non-adaptive in-cell sort and fixed sample size $s$, light
   atoms cost $\Theta(n\log n\cdot\mu_A\{p_a\lesssim 1/s\})$. It only improves constants.
5. **Obstructions** (§6):
   - $\int g\log^+g=\infty$, i.e. a singularity that the log map does not remove (an
     interior one).
   - $P(|Y|>n)\ln n\to\infty$.
   - Atoms in log space that crowd below every polynomial resolution, with infinite
     entropy.

## 1. Problem and model

Keys $X_1,\dots,X_n$ are i.i.d. from a law $\mu$ on $\mathbb R$. The model is a real RAM
with comparisons, $+,-,\times,\div$, floor, and exponent extraction
$e(x)=\lfloor\log_2|x|\rfloor$ with unbounded exponents. IEEE `f64` is the bounded-exponent
special case; there the cell index is literally the top $12+k$ bits of the
order-preserving key bits. Negative keys are handled by a sign split, and zero counts as
an atom, so take $X>0$. Define the float-bits map

$$\ell(x)=e+(x/2^{e}-1),\qquad x\in[2^e,2^{e+1}).$$

It is increasing, with $|\ell(x)-\log_2x|<0.09$ and $d\ell/d\log_2x=m\ln2\in[\ln2,2\ln2)$,
where $m=x/2^e$ is the mantissa. So every condition below can be stated for $Z=\log_2X$ or
for $Y=\ell(X)$, at the cost of an additive constant.

Let $\nu$ be the law of $Y$, with $\nu=\nu_c+\nu_A$: $\nu_c$ has a (sub-probability)
density $g$, and $\nu_A=\sum_a p_a\delta_a$. **Scope:** $\nu$ has no singular-continuous
part. All positions of atoms below ($J_n(a)$, $D_A$, gaps) are in **$Y$-space**.

**Algorithm XB** (exponent bucketing):

1. Set the cell index $j=\lfloor nY\rfloor$, i.e. exponent plus top $\lceil\log_2n\rceil$
   mantissa bits. Keys with $|Y|>n$ go to an overflow set $O$.
2. Order the other keys by $j\in[-n^2,n^2]$ with two LSD counting passes of base $2n$:
   $O(n)$ time and space.
3. Sort each cell with 3-way (Dijkstra) quicksort with uniformly random pivots. Switch to
   merge sort below depth $D=3\log_2|{\rm cell}|+8$.
4. Merge-sort $O$. Its keys are the extremes, so they go at the ends.

## 2. Known bounds

| Source | Class | Bound |
|---|---|---|
| Devroye–Klincsek 1981 (*Computing* 26) | density, compact support, in-cell cost $G$ | $O(n)$ iff $\int G(f)<\infty$; $G=k^2$ gives $\int f^2$, $G=k\log k$ gives $\int f\log^+f$; unbounded support (their setup): $\mathbb EC_n/n\to\infty$ |
| Devroye 1986 Thm 1.1, Thm 3.1 + §3.2 | same, restated; data-range grid | as above |
| Devroye 1986 §3.2, p. 66 | unbounded support, data range, $c\log c$ | $\mathbb E T\le a+bn+n\log(1+\mathbb ER_n)$; $O(n\log\log n)$ for normal/exponential |
| Devroye 1986 Thm 2.4 | data range, insertion sort | Cauchy: $\mathbb ET\ge cn^2$ |
| Devroye 1986 §3.2, p. 65 | fixed transform $x/(1+|x|)$, $f\le ae^{-b|x|^c}$ | transformed density bounded, so $O(n)$. Data-dependent transforms are left open |
| Devroye 1986 Thm 1.5; Tamminen 1985 | double bucketing, $\int f^2<\infty$ on $[0,1]$ | $\mathbb ET/n\to1+\int e^{-f}<2$ |
| Devroye 1986 §2.3 | superlinear number of buckets | reduces the $R_n$ factor, at superlinear **space** |
| Janus–Lamagna, IEEE TC 1985 | distributive partitioning, sample-learned CDF | adaptive method for unknown distributions (old precedent for sample-based models) |
| Sato–Matsui, PCF Learned Sort (arXiv 2405.07122, TMLR'25) | $0<\sigma_1\le f\le\sigma_2$, compact | $O(n\log\log n)$; §5 calls $f\in\{0,\infty\}$ and heavy tails open |
| Zeighami–Shahabi ICML'24 (arXiv 2411.06241) | Thm 4.5: distribution-learnable; Thm 4.6: model with $O(1)$ rank error and $O(1)$ evaluation | $O(n\log\log n)$; expected $O(n)$ (density only; the binomial-occupancy proof fails for atoms) |
| Croquevielle et al. ICDT'25 (arXiv 2405.03851) | learned *index*, $\int f^2<\infty$ | $O(1)$ query; unbounded support only with finite variance and superlinear space (Thm 8) |
| Sedgewick 1977 (SIAM J. Comput. 6); Munro–Spira 1976; Wild 2018 (arXiv 1608.04906) | multisets | 3-way quicksort $\le C+2\sum c_v\ln(C/c_v)$ for every multiset; lower bound $CH-O(C)$ |

## 3. Novelty check (done first)

I read Devroye's book (full text from luc.devroye.org) and the learned-sort and learned-index
papers above. NoveltyAtoms later added Devroye–Klincsek 1981, Sedgewick 1977, Mahmoud 2000
(ch. 11: uniform keys only), Dobosiewicz 1978, Van Dam et al. 1983, and Janus–Lamagna 1985.
The question as posed is answered by a one-line corollary of the 1981/1986 theorem:

**Corollary 0 (known).** Let $u=h(Z)$ with $h(z)=z/(1+|z|)$. The density of $u$ is
$\tilde g(u)=g(z)(1+|z|)^2$, so
$$\textstyle\int\tilde g\log^+\tilde g\le\int g\log^+g+2\,\mathbb E\log(1+|Z|).$$
So the $G=k\log(1+k)$ criterion gives expected $O(n)$ under $(\star)$. The converse also
holds; the proof is the referee's. Split by whether $g\ge(1+|z|)^{-3/2}$. On that set
$\log^+\tilde g\ge\frac12\log(1+|z|)$. Off it, $\int(1+|z|)^{-3/2}\log(1+|z|)<\infty$.
Together with $g\le\tilde g$, this gives $\int\tilde g\log^+\tilde g<\infty\iff(\star)$.

I checked the simulated laws. In every case $Z$ has finite $\int g\log g$ and finite
$\mathbb E\log(1+|Z|)$:

- Pareto$(\alpha)$: $Z$ is exponential.
- Log-normal: $Z$ is normal.
- Cauchy: $Z$ has exponential tails.
- log-Cauchy: $Z$ is Cauchy.
- $x^{-3/4}$ on $(0,1)$ and $1/(x\log^2(1/x))$: $g(z)\sim z^{-2}$ as $z\to-\infty$.

Exponent bucketing adds two things over Corollary 0:

- An engineering one: a fixed grid of width $1/n$ in log space whose superlinear virtual
  cell count costs $O(n)$ through radix passes. That avoids both the superlinear space of
  Devroye §2.3 and the location/scale estimate Corollary 0 needs.
- A slightly larger tail class (§4, overflow).

## 4. Theorem A

**Lemma 1 (3-way quicksort on a multiset; proved).** Take a cell holding $C$ keys and an
arbitrary split of its distinct values into two classes $S$ and $A$. Let $K_v$ and $A_v$ be
the numbers of keys of class $S$ and class $A$ whose value differs from $v$. A key of value
$v$ (multiplicity $c_v$) takes part in at most
$$1+2\ln(1+K_v/c_v)+2\ln(1+A_v/c_v)$$
partition rounds in expectation, and each round costs it at most 2 comparisons. (With one
class this is Sedgewick's entropy bound; the two-class split is what Theorem A needs.)

*Proof.* Subproblems are contiguous value ranges, and the pivot is a uniform key of the
subproblem. So a value $w$ is a pivot while $v$ is present iff $w$ is the first value
chosen among those in $[v,w]$. That has probability
$c_w/W[v,w]\le c_w/(c_v+\sum_{u\in X\cap(v,w]}c_u)$, where $X$ is $w$'s class. Order class
$X$ on one side by distance, with partial sums $S_0=c_v$ and $S_k=S_{k-1}+c_{x_k}$. Then
$\sum_k c_{x_k}/S_k\le\sum_k\ln(S_k/S_{k-1})=\ln(S_{\rm end}/c_v)$, because
$\ln(1+t)\ge t/(1+t)$. Do this for both sides and both classes, plus $v$'s own round. ∎

**Lemma 1′ (depth cap; proof by the referee, ReviewTheoremA).** The cap $D=3\log_2C+8$
adds at most $0.006\,C$ expected comparisons per cell, for every multiset.

*Proof.*
1. Choosing a uniform pivot in each subproblem has the same law as giving every key an
   i.i.d. Uniform(0,1) priority and pivoting on the lowest priority. Value $w$ then has
   priority $P_w=\min$ of $c_w$ uniforms, and the $P_w$ are independent. Run capped and
   uncapped sorts on the same priorities.
2. A key that reaches a fallback has been through $D$ rounds with a pivot of another value.
   So $R_v+L_v\ge D$, where $R_v$ and $L_v$ count those rounds on the right and on the
   left.
3. $R_v$ is the number of new minima in $P_v,P_{x_1},P_{x_2},\dots$. These are independent
   with survival functions $(1-t)^{c}$. By Nevzorov's record theorem for the $F^\alpha$
   scheme, the record indicators are independent Bernoulli($c_{x_k}/S_k$), with mean sum
   $\le\ln C$.
4. Chernoff, $P(R\ge t)\le e^{-\mu}(e\mu/t)^t$ with $t=D/2\ge2.164\ln C+4$, gives
   $P(R_v+L_v\ge D)\le2C^{-0.507}$.
5. Merge sort costs $\le\log_2C+O(1)$ per key. So the fallback adds
   $\le2C^{0.493}\log_2C\le0.006\,C$ (checked numerically for $2^4\le C\le2^{63}$). ∎

The referee's simulation never saw the cap fire, for $C=2^{10}$ to $2^{22}$ across five
multiset families. (NoveltyAtoms gives a simpler charging argument with a constant factor.)
The insertion-sort base case adds $O(1)$ per key.

Apply Lemma 1 with $S$ the keys drawn from $\nu_c$ (a.s. distinct) and $A$ the atom keys.
For cell $J$, let $K$ be its continuous keys and $A$ its atom keys, with $a_J=n\nu_c(J)$
and $b_J=n\nu_A(J)$. Summing Lemma 1 over the cell:

$$Q_J\le 2C_J+4\Big[K\ln(1+K)+K\ln(1+A)+\sum_a c_a\ln(1+\tfrac{K}{c_a})+\sum_a c_a\ln(1+\tfrac{A-c_a}{c_a})\Big].$$

Cell counts are multinomial, hence negatively associated (Joag-Dev–Proschan 1983).
Increasing functions of disjoint counts therefore have expected product at most the
product of expectations. With size biasing,
$\mathbb E[K\varphi(K)]=nq\,\mathbb E\varphi(1+K')$, and with Jensen:

- (i) $\mathbb E\,K\ln(1+K)\le a_J\ln(2+a_J)$. Since $t\ln(2+t)$ is convex and $a_J$ is the
  mean of $g$ over a cell of width $1/n$, $\sum_J\le n\int g\ln(2+g)$.
- (ii) $\mathbb E\,K\ln(1+A)\le a_J\ln(1+b_J)\le a_J\ln(1+a_J)+b_J$, which sums to at most
  $n(\int g\ln(1+g)+1)$.
- (iii) $c\ln(1+K/c)\le\min(K,\;c\ln(1+K))$ gives at most $n\Phi_1(n)$, where
  $$\Phi_1(n)=\sum_a\min\big\{\nu_c(J_n(a))\min(1,np_a),\;p_a\ln(1+n\nu_c(J_n(a)))\big\}.$$
- (iv) Likewise at most $n\Phi_2(n)$, where
  $\Phi_2(n)=\sum_a\min\{\nu_A(J_n(a)\setminus a)\min(1,np_a),\;p_a\ln(1+n\nu_A(J_n(a)\setminus a))\}$.
- Overflow (referee's sharpening): $|O|\sim{\rm Bin}(n,q_n)$ with $q_n=P(|Y|>n)$. So
  $\mathbb E|O|\log|O|\le nq_n\ln(3n)\le 2n\,q_n\ln n\le2n\tau$ for $n\ge3$.

**Theorem A.** For an absolute constant $C$,
$$\mathbb ET_n\le Cn\big(1+\int g\ln(2+g)+\Phi_1(n)+\Phi_2(n)+\tau\big),\qquad\tau=\sup_{n\ge3}P(|Y|>n)\ln n,$$
and $T_n=O(n\log n)$ always. Hence $\mathbb ET_n=O(n)$ if $\int g\log(1+g)<\infty$,
$\tau<\infty$, and $\sup_n(\Phi_1+\Phi_2)<\infty$.

Markov gives $\tau\le\mathbb E\ln(1+|Y|)$, so $(\star)$ implies the tail condition. The
converse fails. The referee's example is $Y=e^{|C|}$ with $C$ standard Cauchy:

- $q_n\ln n\to2/\pi$, while $\mathbb E\log(1+|Y|)=\infty$.
- Measured from $n=2^{14}$ to $2^{24}$: in-cell cost 0.094 cmp/key (flat), overflow
  0.63–0.72 cmp/key (bounded).
- Corollary 0's algorithm is superlinear on this law by the converse in §3, but only by
  about $(2/\pi)\,n\ln\ln n$.

**When $\sup_n(\Phi_1+\Phi_2)<\infty$ holds** (each case from the definitions):

- *Finitely many atoms ($m$ of them).* $\Phi_1\le\sum_a\nu_c(J_n(a))\le m$, which tends to
  0. $\Phi_2=0$ once $1/n$ is below the smallest gap between atoms in $Y$-space. No
  condition on $g$ near the atoms is needed.
- *Maximal-density condition.*
  $\sum_ap_a\ln(1+g^*(a))+\sum_ap_a\ln(1+D_A(a))<\infty$, where $g^*$ is the
  Hardy–Littlewood maximal function and $D_A(a)=\sup_r\nu_A((a-r,a+r)\setminus a)/r$.
  This uses $n\nu_c(J_n(a))\le2g^*(a)$ and $n\nu_A(J_n(a)\setminus a)\le D_A(a)$.
- *Integer-valued $X$ with non-increasing $p_k$.* Consider radius $r$ around $\ell(k)$.
  - For $r\le\frac14$: atoms within $\ell$-distance $r$ lie in $|k'-k|\le2rk\le k/2$, so
    $\nu_A/r\le4k\,p_{\lceil k/2\rceil}\le8$, using $(k/2)p_{k/2}\le\sum_{j\le k/2}p_j\le1$.
  - For $r>\frac14$: $\nu_A/r\le4$ trivially.

  So $D_A\le8$.
- *The maximal condition is sufficient, not necessary.* Take atoms at $Y$-positions
  $y_j=2^{-j}$ (i.e. $X=2^{2^{-j}}$) with $p_j\propto j^{-2}$. Then $D_A(y_j)\sim2^j/j$
  and the maximal sum diverges. Direct evaluation still gives $\Phi_2(n)=O(1)$: the cell
  $[0,1/n)$ holds the atoms $j\ge\log_2n$, and the min in $\Phi_2$ caps their total at
  $O(1)$. (Atoms at $X=2^{-j}$ would sit at $Y=-j$, a unit apart, with $\Phi_2=0$ for
  $n\ge2$.)
- *Infinite entropy is allowed.* For example $p_k\propto1/(k\ln^2k)$ on the integers has
  $H=\infty$ but $D_A\le8$. Here Theorem A goes beyond the finite-entropy corollary in
  Verdict item 2, and this is the part that is possibly new.

**Refinement never hurts (observation; proved, and the referee confirmed it).** Every
term of the pathwise bound on $Q_J$ is monotone in $K$ and $A$, and each atom lies in
one sub-cell. So any sample-learned refinement of the fixed cells keeps Theorem A, provided
it has $O(n)$ total cells and $O(1)$ evaluation (a sample histogram inside exponent cells,
or our LogRadix tables). The learned part can only change constants.

## 5. Heavy-key isolation from a sample

Take a non-duplicate-aware $c\log c$ sort in the cells (`xbm`). An atom of mass $p$ then
costs $\Theta(np\log(np))$, so a single atom with $p>0$ costs $\Theta(n\log n)$.

Our rule (`src/sort/adapt.rs`, mirrored in the sim) takes $s=256$ spread keys and calls a
value heavy if it fills at least 4 of them. An atom of mass $p$ is missed with probability
$P({\rm Bin}(s,p)\le3)\approx(1+sp+(sp)^2/2+(sp)^3/6)e^{-sp}$. With fixed $s$ there is no
w.h.p. guarantee. A missed atom costs at most
$\sup_p np\log(np)\cdot P(\text{miss})=O((n/s)\log n)$, for any fixed threshold.

- For finitely many atoms, $s=\omega(\log n)$ suffices.
- For countably many atoms the cost is $\Theta(n\log n\cdot\mu_A\{p\lesssim1/s\})$. For
  Zipf $p_k\approx k^{-2}$ that is $\Theta(n\log n/\sqrt s)$. **[HEURISTIC: lower-order
  terms not tracked.]** With fixed $s=256$ this cost is linear in $\log n$.

Measured: `xbm+h` on `zipf2` rises from 0.26 to 0.83 cmp/key. The predicted slope is
$\tfrac12\sum_{k>8}k^{-2}\cdot\log_2 4\approx0.12$ per 4× in $n$; the measured average is
0.14. With 3-way cells (`xb3`) the cost is flat at 2.0, i.e. two comparisons per atom key
for one partition round.

## 6. Obstructions (sketches)

- **Interior singularities.** The log map removes singularities only at $0$ and $\infty$.
  A density like $f(x)\sim1/(|x-1|\log^2|x-1|)$ also has $\int g\log^+g=\infty$ in log
  space. The 1981/1986 lower bound then gives $\mathbb ET_n/n\to\infty$ for single-level
  cells. **[INFERENCE: Devroye's part-A proof is written for the data-range grid; it uses
  only the Lebesgue density theorem and binomial lower bounds, so it should transfer to
  any grid of width $1/n$.]**
  - Example: $\log_2X=e^{C}$ with $C$ Cauchy. This is the referee's correction: its
    overflow is linear ($q_n\ln n\to1/\pi$). The superlinearity comes from
    $g(y)\approx1/(\pi y\ln^2y)$ at $Y=0$, i.e. $X=1$.
  - Recursive bucketing (double bucketing, N-trees) is the known remedy. Its
    general-density theory is incomplete: Devroye Thm 1.5 still assumes $\int f^2<\infty$.
- **Tails with $q_n\ln n\to\infty$.** Example: $P(|Y|>t)=1/\ln\ln t$. The overflow then
  holds $\gg n/\ln n$ keys and costs $\omega(n)$. A data-dependent number of iterated
  logs, chosen from the sample, would move the threshold. **[Not proved.]**
- **Atoms crowding below every polynomial scale in $Y$-space.** Example: atoms at
  $Y=2^{-2^j}$ with $p_j\propto1/(j\log^2j)$, whose entropy is infinite. The cell at 0
  holds a multiset whose empirical entropy grows without bound. A comparison-based in-cell
  sort pays that entropy, so $\mathbb ET_n/n\to\infty$ for every grid of resolution
  $n^{O(1)}$. **[Sketch.]**
  - The same masses placed at $X=2^{-2^j}$ sit at $Y=-2^j$, far apart. For XB that case
    is a tail obstruction instead: $q_n\approx1/\ln\log_2n$, so $q_n\ln n\to\infty$.

## 7. Simulation

`cargo run --release --example learned_sort_sim` (3 seeds, this arm64 laptop, release). The table
shows in-cell key comparisons per key; every variant also does $O(n)$ mapping and
distribution work. Each output is checked against `sort_unstable`.

Columns:

- `range`: Devroye data-range bucketing.
- `hcomp`: Corollary 0, with sample median and IQR of the signed log.
- `xb3`: Algorithm XB.
- `xbm`: XB with plain merge sort in the cells.
- `xbm+h`: `xbm` after our 256-key heavy-key isolation.

| dist | $2^{14}$ range / hcomp / xb3 / xbm / xbm+h | $2^{22}$ range / hcomp / xb3 / xbm / xbm+h |
|---|---|---|
| uniform | 0.45 / 0.89 / 0.16 / 0.16 / 0.16 | 0.45 / 0.87 / 0.16 / 0.16 / 0.16 |
| pareto α=1 | 19.2 / 0.90 / 0.18 / 0.18 / 0.18 | 36.0 / 0.88 / 0.18 / 0.18 / 0.18 |
| pareto α=½ | 24.1 / 0.90 / 0.09 / 0.09 / 0.09 | 40.6 / 0.88 / 0.09 / 0.09 / 0.09 |
| lognormal σ=3 | 20.2 / 0.69 / 0.03 / 0.03 / 0.03 | 33.3 / 0.69 / 0.03 / 0.03 / 0.03 |
| cauchy | 16.5 / 14.0 / 0.04 / 0.04 / 0.04 | 33.5 / 14.0 / 0.04 / 0.04 / 0.04 |
| log-cauchy | 24.7 / 0.53 / 0.05 / 0.05 / 0.05 | 40.4 / 0.53 / 0.06 / 0.06 / 0.06 |
| $x^{-3/4}$ on (0,1) | 3.58 / 0.89 / 0.04 / 0.04 / 0.04 | 3.79 / 0.87 / 0.04 / 0.04 / 0.04 |
| $1/(x\log^2(1/x))$ | 2.32 / 1.10 / 0.12 / 0.12 / 0.12 | 3.19 / 1.05 / 0.12 / 0.13 / 0.13 |
| ½ lognormal + 0.3 δ₁ + 16 atoms | 2.18 / 1.17 / 1.03 / 2.32 / 0.33 | 3.39 / 1.17 / 1.02 / 4.38 / 0.87 |
| zipf $p_k\approx k^{-2}$ | 2.84 / 1.96 / 1.96 / 4.85 / 0.26 | 2.44 / 2.00 / 2.00 / 8.83 / 0.83 |
| ½ cauchy + ½ zipf | 9.77 / 6.33 / 0.98 / 2.19 / 0.19 | 18.3 / 8.46 / 1.01 / 4.22 / 0.49 |
| lognormal σ=2, rounded to cents | 5.71 / 1.58 / 1.53 / 1.75 / 1.55 | 1.98 / 1.98 / 1.98 / 5.45 / 4.93 |

The run prints $2^{16}$, $2^{18}$ and $2^{20}$ too. In those rows the growing entries
(`range` on the heavy-tailed rows, `xbm` and `xbm+h` on the atom rows) increase
monotonically. The flat entries move by at most 0.2. `range` on the atom rows is noisy.
`xb3` runs at 11–25 ns/key in total, with 2–3 radix passes (4 for Cauchy and
cauchy+zipf at $2^{22}$).

How the table matches the claims:

- **`xb3` is flat on every row.** This matches Theorem A. The atom rows sit at about 2
  cmp/key, the one 3-way round per atom key. The cents row climbs to 2.0 as each cent value
  gets a cell of its own.
- **`range` grows on heavy tails,** about $\log(\mathbb ER_n)$, as in Devroye §3.2. It also
  grows slowly on $1/(x\log^2)$, which has $\int f\log f=\infty$ in $x$ but not in log
  space.
- **`hcomp` is flat on the continuous rows,** as Corollary 0 predicts. The Cauchy constant of
  14 is a scale artifact: the signed log puts the two signs about 2150 units apart, so the
  IQR is about 1000 times the width of each mode. That costs $\ln(1000)$-ish per key, a
  constant. Splitting by sign, as in Algorithm XB, removes it. `hcomp` on cauchy+zipf
  rises slowly (6.3 to 8.5) toward the same scale-inflated constant. **[INFERENCE: not
  separately measured.]**
- **`xbm` grows by +1.0 per 4× in $n$ on Zipf,** i.e. $\Theta(n\log n)$ from the atoms.
  `xbm+h` removes most of that but still grows (§5).

## 8. Consequences for our code

- `LogRadixSip`-style cells with $k=\lceil\log_2n\rceil$ mantissa bits, plus a
  duplicate-aware in-cell sort, already have the linear-time guarantee. The sample is
  optional.
- Smaller tables, like our $n/16$-entry ones, widen cells by a constant factor. That adds
  $O(1)$ per key, not a log factor.
- Keep heavy-key isolation for constants, and keep the 3-way (or equal-key-aware) in-cell
  sort for the bound.

## References

- L. Devroye. *Lecture Notes on Bucket Algorithms.* Birkhäuser 1986.
  [pdf](https://luc.devroye.org/LucDevroye-LectureNotesOnBucketAlgorithms-10.1007_978-1-4899-3531-1-1986.pdf).
  Relevant parts: Thm 1.1, 1.5, 2.1, 2.4, §2.3, Thm 3.1, §3.2 pp. 64–67.
- L. Devroye, T. Klincsek. Average time behavior of distributive sorting algorithms.
  *Computing* 26, 1–7, 1981. [doi](https://link.springer.com/article/10.1007/BF02243418).
  The general $\int G(f)<\infty$ criterion; seen through its abstract only.
- R. Sedgewick. Quicksort with equal keys. *SIAM J. Comput.* 6(2), 1977.
- D. Janus, E. Lamagna. An adaptive method for unknown distributions in distributive
  partitioned sorting. *IEEE Trans. Computers* 34(4), 1985.
- V. B. Nevzorov. *Records: Mathematical Theory.* AMS 2001 ($F^\alpha$ record scheme, used
  in Lemma 1′).
- M. Tamminen. Two levels are as good as any. *J. Algorithms* 6, 1985.
- S. Akl, H. Meijer. On the average-case complexity of "bucketing" algorithms.
  *J. Algorithms* 3, 1982.
- A. Sato, Y. Matsui. PCF Learned Sort. [arXiv 2405.07122](https://arxiv.org/abs/2405.07122).
- S. Zeighami, C. Shahabi. Theoretical analysis of learned database operations under
  distribution shift through distribution learnability. ICML 2024.
  [arXiv 2411.06241](https://arxiv.org/abs/2411.06241).
- L. Croquevielle et al. Beyond logarithmic bounds: querying in constant expected time with
  learned indexes. ICDT 2025. [arXiv 2405.03851](https://arxiv.org/abs/2405.03851).
- S. Wild. Quicksort is optimal for many equal keys. ANALCO 2018.
  [arXiv 1608.04906](https://arxiv.org/abs/1608.04906).
- J. I. Munro, P. Spira. Sorting and searching in multisets. *SIAM J. Comput.* 5, 1976.
- K. Joag-Dev, F. Proschan. Negative association of random variables. *Ann. Statist.* 11,
  1983.
