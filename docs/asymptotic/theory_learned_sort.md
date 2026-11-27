# Learned sorting beyond bounded densities: exponent bucketing, heavy tails, atoms

Status 2026-11-27. Author: TheoryLearnedSort (agent). Nobody has reviewed the proofs.
Simulation: `cargo run --release --example learned_sort_sim` (`examples/learned_sort_sim.rs`).

## Verdict

**KNOWN for the continuous part.** I also give a **small new extension for atoms**; it is
routine. And I found a **NEGATIVE** result: sample-based heavy-key isolation is not what
makes the method linear.

1. **Continuous distributions (heavy tails, $f=0$, $f=\infty$): known since 1986.** Devroye's
   *Lecture Notes on Bucket Algorithms*, Theorem 3.1 with $g(u)=u\log(u+1)$ and §3.2,
   p. 64, gives an equivalence. Single bucketing with an $O(c\log c)$ sort inside each cell
   runs in expected $O(n)$ **iff** $\int f\log^+f<\infty$ on compact support. The same §3.2
   recommends first applying a fixed monotone map into a bounded interval. Composing
   $\log_2|x|$ with $z\mapsto z/(1+|z|)$ gives expected $O(n)$ whenever $Z=\log_2|X|$ has a
   density $g$ with
   $$\textstyle\int g\log(1+g)<\infty\quad\text{and}\quad \mathbb E\log(1+|Z|)<\infty \qquad(\star)$$
   (Corollary 0, §3). That covers Pareto with any index, Cauchy, log-normal, log-Cauchy,
   densities with zeros and gaps, and singularities $x^{-a}$ or $1/(x\log^2(1/x))$ at 0.
   Exponent bucketing (cells = exponent plus the top $\lceil\log_2 n\rceil$ mantissa bits)
   reaches exactly the same class $(\star)$. It needs no sample and no range estimate
   (Theorem A with $\mu_A=0$). So it is a *simpler implementation* of a known bound, not a
   new bound.
   PCF Learned Sort (arXiv 2405.07122) and Zeighami–Shahabi (ICML'24, Thm 4.5) prove only
   $O(n\log\log n)$, under stronger assumptions. Neither paper cites Devroye; I checked the
   full texts.
2. **Atoms (new as far as I can find; routine).** Devroye's book treats densities only.
   Theorem A (§4) shows that the same cells with a random-pivot 3-way quicksort inside each
   cell give
   $$\mathbb E\,T_n\le C\,n\Big(1+\int g\log(2+g)+\Phi_1(n)+\Phi_2(n)+\mathbb E\log(1+|Z|)\Big)$$
   for $\mu=\mu_c+\sum_a p_a\delta_a$, with explicit atom-crowding functionals
   $\Phi_1,\Phi_2$. They are bounded for finitely many atoms, for every distribution on the
   integers with non-increasing $p_k$, and under a maximal-density condition. Worst case:
   $O(n\log n)$. Confidence that the proof is correct: high, apart from one marked step
   (the depth cap). Confidence that it is new: moderate. My web search was rate-limited, and
   I could not check Mahmoud's *Sorting: A Distribution Theory*.
3. **Heavy-key isolation from a sample is neither necessary nor sufficient** (§5). It is
   not necessary because 3-way partitioning already costs $O(1)$ per atom key. It is not
   sufficient because with a non-adaptive in-cell sort and a fixed sample size $s$, light
   atoms cost $\Theta(n\log n\cdot\mu_A\{p_a\lesssim 1/s\})$; on Zipf that is measured as
   growing. It only improves constants.
4. **Obstructions** (§6): $\int g\log^+g=\infty$, meaning a singularity that the log map
   does not remove (an interior one). Also $\mathbb E\log(1+|\log X|)=\infty$, and atoms
   that crowd below every polynomial resolution with infinite entropy.

## 1. Problem and model

Keys $X_1,\dots,X_n$ are i.i.d. from a law $\mu$ on $\mathbb R$. The model is a real RAM
with comparisons, $+,-,\times,\div$, floor, and exponent extraction
$e(x)=\lfloor\log_2|x|\rfloor$ with unbounded exponents. IEEE `f64` is the bounded-exponent
special case: there the cell index is literally the top $12+k$ bits of the
order-preserving key bits. Negative keys are handled by a sign split and zero counts as an
atom, so take $X>0$. Define the float-bits map

$$\ell(x)=e+(x/2^{e}-1),\qquad x\in[2^e,2^{e+1}).$$

It is increasing, $|\ell(x)-\log_2x|<0.09$, and $d\ell/d\log_2x=m\ln2\in[\ln2,2\ln2)$, where
$m=x/2^e$ is the mantissa. So every condition below can be stated for $Z=\log_2X$ or for
$Y=\ell(X)$, at the cost of an additive constant. Let $\nu$ be the law of $Y$,
$\nu=\nu_c+\nu_A$, where $\nu_c$ has (sub-probability) density $g$ and
$\nu_A=\sum_a p_a\delta_a$.

**Algorithm XB** (exponent bucketing):

1. Set the cell index $j=\lfloor nY\rfloor$, i.e. exponent plus top $\lceil\log_2n\rceil$
   mantissa bits. Keys with $|Y|>n$ go to an overflow set $O$.
2. Order the other keys by $j\in[-n^2,n^2]$ with two LSD counting passes of base $2n$:
   $O(n)$ time and space.
3. Sort each cell with 3-way (Dijkstra) quicksort with uniformly random pivots. Switch to
   merge sort below depth $3\log_2|{\rm cell}|+8$.
4. Merge-sort $O$. Its keys are the extremes, so they are appended at the ends.

## 2. Known bounds

| Source | Class | Bound |
|---|---|---|
| Devroye–Klincsek 1981; Devroye 1986 Thm 1.1 | density on $[0,1]$, insertion sort in cells | $O(n)$ iff $\int f^2<\infty$ |
| Devroye 1986 Thm 3.1 + §3.2 | any density, data-range grid, $c\log c$ in cells | $O(n)$ iff compact support and $\int f\log^+f<\infty$ |
| Devroye 1986 §3.2, p. 66 | unbounded support, data range | $\mathbb E T\le a+bn+n\log(1+\mathbb ER_n)$; $O(n\log\log n)$ for normal/exponential |
| Devroye 1986 Thm 2.4 | data range, insertion sort | Cauchy: $\mathbb ET\ge cn^2$ |
| Devroye 1986 §3.2, p. 65 | fixed transform $x/(1+|x|)$, $f\le ae^{-b|x|^c}$ | transformed density bounded, $O(n)$. Data-dependent transforms are explicitly left open: "one should of course investigate…" |
| Devroye 1986 Thm 1.5; Tamminen 1985 | double bucketing, $\int f^2<\infty$ on $[0,1]$ | $\mathbb ET/n\to1+\int e^{-f}<2$ |
| Devroye 1986 §2.3 | superlinear number of buckets | reduces the $R_n$ factor, at superlinear **space** |
| Sato–Matsui, PCF Learned Sort (arXiv 2405.07122, TMLR'25) | $0<\sigma_1\le f\le\sigma_2$, compact | $O(n\log\log n)$; §5 calls $f\in\{0,\infty\}$ and heavy tails open |
| Zeighami–Shahabi ICML'24 (arXiv 2411.06241), Thm 4.5 | "distribution-learnable" classes | $O(n\log\log n)$ model calls |
| Croquevielle et al. ICDT'25 (arXiv 2405.03851) | learned *index*, $\int f^2<\infty$ | $O(1)$ query; unbounded support only with finite variance and superlinear space (Thm 8) |
| Munro–Spira 1976; Sedgewick–Bentley; Wild 2018 (arXiv 1608.04906) | multisets | $\Theta(n+\sum c_v\log(n/c_v))$ comparisons |

## 3. Novelty check (done first)

I read Devroye's book (full text from luc.devroye.org) and the three learned-sort/index
papers above. The question as posed is answered by a one-line corollary:

**Corollary 0 (known).** Let $u=h(Z)$ with $h(z)=z/(1+|z|)$. The density of $u$ is
$\tilde g(u)=g(z)(1+|z|)^2$, so
$$\textstyle\int\tilde g\log^+\tilde g\le\int g\log^+g+2\,\mathbb E\log(1+|Z|).$$
Devroye's Thm 3.1 with $g(u)=u\log(u+1)$ then gives expected $O(n)$ under $(\star)$. On
compact support, $(\star)$ is also necessary for this algorithm.

I applied the corollary to the simulated laws. In every case $Z$ has finite
$\int g\log g$ and finite $\mathbb E\log(1+|Z|)$:

- Pareto$(\alpha)$: $Z$ is exponential.
- Log-normal: $Z$ is normal.
- Cauchy: $Z$ has exponential tails.
- log-Cauchy: $Z$ is Cauchy.
- $x^{-3/4}$ on $(0,1)$ and $1/(x\log^2(1/x))$: $g(z)\sim z^{-2}$ as $z\to-\infty$.

What is left is the atoms (§4) and the role of the sample (§5). Exponent bucketing adds one
thing over Corollary 0, an engineering one: a fixed grid of width $1/n$ in log space whose
superlinear virtual cell count costs $O(n)$ through radix passes. That avoids both the
superlinear space of Devroye §2.3 and the location/scale estimate needed by Corollary 0.

## 4. Atoms: Theorem A

**Lemma 1 (3-way quicksort on a multiset; proved).** Take a cell holding $C$ keys and an
arbitrary split of its distinct values into two classes $S$ and $A$. Let $K_v$ and $A_v$ be
the numbers of keys of class $S$ and class $A$ whose value differs from $v$. Then the
expected number of partition rounds a key of value $v$ takes part in (multiplicity $c_v$)
is at most
$$1+2\ln(1+K_v/c_v)+2\ln(1+A_v/c_v),$$
and each round costs it at most 2 comparisons.

*Proof.* Subproblems are contiguous value ranges, and the pivot is a uniform key of the
subproblem. So a value $w$ is a pivot while $v$ is present iff $w$ is the first value
chosen among those in $[v,w]$. That happens with probability
$c_w/W[v,w]\le c_w/(c_v+\sum_{u\in X\cap(v,w]}c_u)$ for $w$'s class $X$. Order class $X$ on
one side by distance, with partial sums $S_0=c_v$, $S_k=S_{k-1}+c_{x_k}$. Then
$\sum_k c_{x_k}/S_k\le\sum_k\ln(S_k/S_{k-1})$ (because $\ln(1+t)\ge t/(1+t)$), which is
$\ln(S_{\rm end}/c_v)$. Do this for two sides and two classes, plus $v$'s own round. ∎

The insertion-sort base case adds $O(1)$ per key. The depth cap keeps the worst case at
$O(C\log C)$. **[UNPROVEN here]**: that the cap changes the expectation by only a constant
factor. This is the standard introsort argument; not written out.

Next, apply Lemma 1 with $S$ the keys drawn from $\nu_c$ (a.s. distinct) and $A$ the atom
keys. For cell $J$, let $K$ be its continuous keys and $A$ its atom keys,
$a_J=n\nu_c(J)$ and $b_J=n\nu_A(J)$. Summing Lemma 1 over the cell:

$$Q_J\le 2C_J+4\Big[K\ln(1+K)+K\ln(1+A)+\sum_a c_a\ln(1+\tfrac{K}{c_a})+\sum_a c_a\ln(1+\tfrac{A-c_a}{c_a})\Big].$$

Cell counts are multinomial, hence negatively associated (Joag-Dev–Proschan 1983), so
products of increasing functions of disjoint counts have expectation at most the product of
the expectations. With size biasing, $\mathbb E[K\varphi(K)]=nq\,\mathbb E\varphi(1+K')$,
and Jensen:

- (i) $\mathbb E\,K\ln(1+K)\le a_J\ln(2+a_J)$. Since $t\ln(2+t)$ is convex and $a_J$ is the
  mean of $g$ over a cell of width $1/n$, $\sum_J\le n\int g\ln(2+g)$.
- (ii) $\mathbb E\,K\ln(1+A)\le a_J\ln(1+b_J)\le a_J\ln(1+a_J)+b_J$, which sums to at most
  $n(\int g\ln(1+g)+1)$. (Use $a\ln(1+b)\le a\ln(1+a)+b$.) Continuous keys sharing a cell
  with a huge atom are charged to the atom.
- (iii) $c\ln(1+K/c)\le\min(K,\;c\ln(1+K))$. This gives $\le n\Phi_1(n)$, where
  $$\Phi_1(n)=\sum_a\min\big\{\nu_c(J_n(a))\min(1,np_a),\;p_a\ln(1+n\nu_c(J_n(a)))\big\}.$$
- (iv) Likewise $\le n\Phi_2(n)$, where
  $\Phi_2(n)=\sum_a\min\{\nu_A(J_n(a)\setminus a)\min(1,np_a),\;p_a\ln(1+n\nu_A(J_n(a)\setminus a))\}$.
- Overflow: $|O|\sim{\rm Bin}(n,q)$ with $q=P(|Y|>n)\le\mathbb E\ln(1+|Y|)/\ln(1+n)$
  (Markov). So $\mathbb E|O|\log|O|\le nq\ln(3n)\le 2n\,\mathbb E\ln(1+|Y|)$.

**Theorem A.** For an absolute constant $C$,
$$\mathbb ET_n\le Cn\big(1+\int g\ln(2+g)+\Phi_1(n)+\Phi_2(n)+\mathbb E\ln(1+|Y|)\big),$$
and $T_n=O(n\log n)$ always. Hence $\mathbb ET_n=O(n)$ if $(\star)$ holds and
$\sup_n(\Phi_1+\Phi_2)<\infty$.

**When $\sup_n(\Phi_1+\Phi_2)<\infty$ holds** (each case proved from the definitions):

- *Finitely many atoms ($m$ of them).* $\Phi_1\le\sum_a\nu_c(J_n(a))\le m$, which tends to
  0. $\Phi_2=0$ once $1/n$ is below the smallest gap between atoms. No condition on $g$ near
  the atoms is needed, so even an atom sitting on a singularity of $g$ is fine.
- *Maximal-density condition.*
  $\sum_ap_a\ln(1+g^*(a))+\sum_ap_a\ln(1+D_A(a))<\infty$, where $g^*$ is the
  Hardy–Littlewood maximal function and
  $D_A(a)=\sup_r\nu_A((a-r,a+r)\setminus a)/r$.
- *Integer-valued $X$ with non-increasing $p_k$, in log space.* Atoms within $\ell$-distance
  $r$ of $\ell(k)$ lie in $|k'-k|\le 2rk$. So $D_A(\ell(k))\le 4k\,p_{\lceil k/2\rceil}\le 8$,
  using $(k/2)p_{k/2}\le\sum_{j\le k/2}p_j\le1$.
- *Example where the maximal condition fails but Theorem A holds.* Atoms at $2^{-j}$ with
  $p_j\propto j^{-2}$: $D_A\sim 2^j/j$, so the maximal sum diverges, but direct evaluation
  gives $\Phi_2(n)=O(1)$.

**Refinement never hurts (observation; proved).** The pathwise bound on $Q_J$ is
superadditive under splitting a cell; each atom lies in one sub-cell. So any
sample-learned refinement of the fixed cells keeps Theorem A, provided it has $O(n)$ total
cells and $O(1)$ evaluation. Examples are a sample histogram inside exponent cells, or our
LogRadix tables. The learned part can only change constants.

## 5. Heavy-key isolation from a sample

Take a non-duplicate-aware $c\log c$ sort in the cells (`xbm`). An atom of mass $p$ then
costs $\Theta(np\log(np))$, so a single atom with $p>0$ costs $\Theta(n\log n)$. Isolation
with a sample of size $s$ and threshold $\theta/s$ removes atoms with
$p\gtrsim\theta\log n/s$ w.h.p.

For finitely many atoms, $s=\omega(\log n)$ suffices. A missed atom costs at most
$\sup_p np\log(np)(1+sp)e^{-sp}=O((n/s)\log n)$.

For countably many atoms the cost is $\Theta(n\log n\cdot\mu_A\{p\lesssim1/s\})$. For Zipf
$p_k\approx k^{-2}$ that is $\Theta(n\log n/\sqrt s)$. **[HEURISTIC: lower-order terms not
tracked.]** With our fixed $s=256$ (`src/sort/adapt.rs`) this cost is linear in $\log n$.
Measured: `xbm+h` on `zipf2` rises from 0.26 to 0.83 cmp/key. The predicted slope is
$\tfrac12\sum_{k>8}k^{-2}\cdot\log_2 4\approx0.12$ per 4× in $n$; the measured average is
0.14.

With 3-way cells (`xb3`) the cost is flat at 2.0, which is the two comparisons per atom key
of one partition round.

## 6. Obstructions (sketches)

- **Interior singularities.** The log map removes singularities only at $0$ and $\infty$.
  A density like $f(x)\sim1/(|x-1|\log^2|x-1|)$ has $\int g\log^+g=\infty$ in log space too,
  and Devroye's Thm 3.1(A) lower bound gives $\mathbb ET_n/n\to\infty$ for single-level
  cells. **[INFERENCE: his part-A proof is written for the data-range grid. It uses only the
  Lebesgue density theorem and binomial lower bounds, so it should transfer to any grid of
  width $1/n$.]** Recursive bucketing (double bucketing, N-trees) is the known remedy; its
  general-density theory is incomplete (Devroye Thm 1.5 still assumes $\int f^2<\infty$).
- **Doubly logarithmic tails.** If $\mathbb E\log(1+|\log X|)=\infty$ (e.g. $\log_2X=e^{C}$
  with $C$ Cauchy), the overflow share is $\gg1/\log n$. A data-dependent number of iterated
  logs, chosen from the sample, would fix any fixed depth of this. **[Not proved.]**
- **Atoms crowding below every polynomial scale.** Example: atoms at $2^{-2^j}$ with
  $p_j\propto1/(j\log^2j)$, whose entropy is infinite. The cell at 0 holds a multiset whose
  empirical entropy grows without bound. Any comparison-based in-cell sort pays that
  entropy, so $\mathbb ET_n/n\to\infty$ for every grid of resolution $n^{O(1)}$.
  **[Sketch.]**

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
  *Computing* 26, 1981.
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
