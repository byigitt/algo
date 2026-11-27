# Theory track: time-optimal sorting with one-sided positional-prediction error

Status 2026-11-27. Author: TheoryGap (agent). Nobody has reviewed these proofs. Treat this
as a careful draft, not a refereed result.

## Verdict

**NEW BOUND (randomized), medium–high confidence.** Bai and Coester (NeurIPS'23, §5) ask
whether the one-sided bound $O(\sum_i \log(\min\{\eta^l_i,\eta^r_i\}+2))$, which their
Double-Hoover sort attains only in **comparisons**, can also be attained in **running time**.
This document gives a randomized algorithm, *Tower-Hoover*, that sorts in **expected time**
(and expected comparisons)

$$O\Big(\sum_{i=1}^{n} \log\big(\min\{\eta^l_i,\eta^r_i\}+2\big)\Big),$$

with an $O(n\log n)$ worst case. The bound matches their $\Omega$ lower bound (Theorem 1.5),
which is stated for comparisons and so also holds for time. Every step below has a written proof. Two
kinds of check support the proofs: simulation assertions of the key structural lemma
against brute force, and flat cost/bound ratios from $n=10^4$ to $10^6$ on ten workloads.
The question remains open in one respect: a **deterministic** algorithm with the same time
bound.

Main idea: Double-Hoover's boundary is "the $\delta$-th largest earlier item already in
$L$." Computing that needs order statistics restricted by index, which is what makes the
time hard. Tower-Hoover uses "the largest earlier item in $L$ whose random height is
$\ge k$" instead. A union bound keeps the round count logarithmic. The boundary then has
three structural properties: it is monotone in index, non-increasing over rounds, and the
region below it is clean. Together with a monotone sweep, these properties let the
algorithm compute each boundary in $O(1)$ amortized time with plain pointer walks.

## 1. Choosing the gap

The survey listed four candidate gaps. I skimmed the primary source for each.

| Gap | Primary source | Assessment |
|---|---|---|
| Interlinear probing: $O(x\log x)$ vs $\Omega(x\sqrt{\log x})$ | Krapivin–Kuszmaul–Wang, [arXiv 2607.17494](https://arxiv.org/abs/2607.17494) (July 2026) | The experts who set the gap posted it four months ago. Closing a polylog gap in a lower-bound/upper-bound pair is unlikely in one session. Skipped. |
| Graveyard tombstones in quotient filters | [arXiv 2502.20725](https://arxiv.org/abs/2502.20725) | Needs a new model of succinct metadata plus a Robin-Hood analysis. This is a design problem with no theorem statement to aim at. Skipped. |
| PCF learned sort beyond bounded densities | Sato–Matsui, [arXiv 2405.07122](https://arxiv.org/abs/2405.07122) (TMLR 10/2025) | The paper's §5 states the gap: densities with $f=0$ or $f=\infty$. Classical work already covers much of it; see §8. Kept only as a side finding. |
| **Time-optimal Double-Hoover** | Bai–Coester, [NeurIPS'23](https://papers.neurips.cc/paper_files/paper/2023/file/544696ef4847c903376ed6ec58f3a703-Paper-Conference.pdf), §5 | The paper states the open question explicitly. It is combinatorial, has a precise target, and a matching lower bound is known. **Chosen.** |

Novelty check: I listed every paper that cites Bai–Coester on Semantic Scholar (29 papers,
through 2026). The two sorting follow-ups do not address this question. Goodrich–Gu et al.
(IPDPS'26, parallel sorting) bound the work by $n\log(\mathrm{PAE}/n)$, where
$\mathrm{PAE}=\sum_i\eta^l_i$ is a one-sided global measure. Van der Hoog–Rotenberg–Rutschmann
([arXiv 2610.15828](https://arxiv.org/abs/2610.15828)) treat the displacement measure. I
found no resolution of the one-sided question. [INFERENCE: a search can miss a recent
preprint.]

## 2. Model and known bounds

The input has $n$ distinct keys and a predicted position $\hat p(i)\in[n]$ for each item.
Bucket-sort by $\hat p$ in $O(n)$ time, breaking ties arbitrarily. From then on, item $i$ sits
at index $i$ and has key $a_i$. Define

$$\eta^l_i=\#\{j<i: a_j>a_i\},\qquad \eta^r_i=\#\{j>i: a_j<a_i\},\qquad m_i=\min(\eta^l_i,\eta^r_i).$$

These index-based counts are at most the paper's counts, which also include ties in
$\hat p$. Bounds stated with them are therefore at least as strong.

The computation model is comparisons between keys plus pointer and RAM operations, with
random bits available. Integer predictions make the bucket sort run in $O(n)$.

Useful identity: $\eta^l_i-\eta^r_i = i-\mathrm{rank}(a_i)$. An item is "left-cheap" exactly
when its true rank is at least its predicted position.

| Result | Comparisons | Time |
|---|---|---|
| Displacement Sort (BC'23 Thm 1.3) | $O(\sum\log(\lvert\hat p(i)-p(i)\rvert+2))$ | same |
| One-sided insertion (finger at the end of a finger tree) | $O(\sum\log(\eta^l_i+2))$ | same |
| Double-Hoover (BC'23 Thm 1.4) | $O(\sum\log(m_i+2))$, deterministic | not analysed. A direct implementation needs order statistics restricted by index, $\ge\log n$ per query, and $\lceil\log n\rceil$ full scans. |
| Lower bound (BC'23 Thm 1.5) | $\Omega(\sum\log(m_i+2))$ | $\Omega(\cdot)$ |
| **This note** | $O(\sum\log(m_i+2))$ expected | **$O(\sum\log(m_i+2))$ expected**, $O(n\log n)$ worst case |

The displacement and one-sided measures are incomparable (BC'23 footnote). The `blockswap`
and `interleave` workloads in §7 have $\sum\log(m_i+2)=n$. On them, both one-sided sums are
about $\tfrac n2\log n$ and the displacement sum is about $n\log n$.

## 3. The algorithm (Tower-Hoover)

Give each item an independent height $h(i)$ with $\Pr[h\ge k]=2^{-k}$ for $k\ge0$. A height
is drawn only when its item is inserted into $L$ or $R$. Call this rule **deferred
decisions**: the algorithm never reads the height of an item that has not been inserted.

```
L, R ← ∅ (sorted);  U ← [n] (unassigned)
for k = 0, 1, 2, … while U ≠ ∅:
    forward:  for i ∈ U in increasing order:
        B_i^k ← max{ a_x : x ∈ L, x < i, h(x) ≥ k }   (−∞ if empty)
        if a_i > B_i^k: insert a_i into L, remove i from U
    backward: for i ∈ U in decreasing order:
        C_i^k ← min{ a_x : x ∈ R, x > i, h(x) ≥ k }   (+∞ if empty)
        if a_i < C_i^k: insert a_i into R, remove i from U
return merge(L, R)
```

Round 0 accepts the running prefix maxima (forward) and suffix minima (backward). These are
the same as Double-Hoover's round $\delta=1$.

Comparison with Double-Hoover. DH uses $\ell^\delta_i$ = "the $\delta$-th largest item of
$L_{<i}$." TH replaces it with a $2^{-k}$-sample of $L_{<i}$, namely the items of height
$\ge k$, and takes the sample's maximum. The backward pass mirrors every statement below.

## 4. Analysis: rounds and comparisons

Notation: $S_i^k=\{x\in L: x<i\}$, measured at $i$'s forward visit in round $k$. Define
$U^l_i=\{j<i: a_j>a_i\}$ and $U^r_i=\{j>i:a_j<a_i\}$, so that $|U^l_i|=\eta^l_i$ and
$|U^r_i|=\eta^r_i$.

**Theorem A (rounds).** $\Pr[i\in U \text{ after round } k]\le \min(1, m_i2^{-k})$. Hence
$\mathbb E[\#\text{rounds of } i]\le \log_2(m_i+1)+4$.

*Proof.* If $i$ is rejected in the forward pass of round $k$, some $x\in S_i^k$ has
$h(x)\ge k$ and $a_x>a_i$. Such an $x$ lies in $U^l_i$. Each fixed item reaches height $k$
with probability $2^{-k}$, so a union bound over the fixed set $U^l_i$ gives
$\Pr\le\eta^l_i2^{-k}$, whatever the dependence between items. The backward pass gives
$\eta^r_i2^{-k}$ in the same way. Surviving the round needs both rejections, so its
probability is at most the minimum of the two bounds. Summing over $k$ gives the
expectation. ∎

Each rejected visit costs one key comparison ($a_i$ against the boundary). Finding the
boundary uses no key comparisons (§5).

**Lemma B (insertion depth).** Let $t$ be the number of items of $S_i^k$ greater than $a_i$. Then
$\Pr[i\text{ is accepted into } L \text{ in round } k \text{ and } t\ge s]\le(1-2^{-k})^s$.

*Proof.* Acceptance means that all $t$ such items have height $<k$. These items belong to
$U^l_i$. List the members of $U^l_i$ in the order the algorithm inserts them into $L$. By
deferred decisions, each member's height is independent of everything that happened before
its insertion. That history includes the decision to insert it at all. Sequential
conditioning therefore gives probability $\le(1-2^{-k})^s$ that the first $s$ inserted
members all have height $<k$. ∎

**Corollary.** Suppose the insertion search costs $O(\log(t+2))$ (§5). Then the expected
insertion cost of item $i$ is $O(\log(m_i+2))$.

*Proof sketch.* Write
$\log(t+2)\le k+2+\log(1+t/2^k)$. The $k+2$ term is dominated by Theorem A. For the second
term, let $p_k=\Pr[i\text{ alive at round }k]$. Then

$$\mathbb E[\log(1+t/2^k);\ \text{acc at }k]\le\sum_s \frac{\min(p_k,e^{-s/2^k})}{2^k+s}\le p_k\ln(1+\ln(1/p_k))+p_k.$$

This is $O(1)$ for each $k\le\log m_i+1$ and decays geometrically beyond. The sum is
$O(\log(m_i+2))$. ∎

## 5. Structure lemmas and the $O(1)$-amortized boundary computation

For $k\ge1$, write $\lambda_i=B_i^{k-1}$. This is $i$'s **anchor**: the item at which it was
rejected in the previous round. The anchor has height $\ge k-1$.

**Lemma 1 (monotone in index).** If $i<j$ are both visited in round $k$'s forward pass, then
$B_i^k\le B_j^k$.
*Proof.* $L$ only grows, so $S_i^k\subseteq S_j^k$, and $\max$ over a superset is larger. ∎

**Lemma 2 (arrivals lie below anchors; monotone over rounds).** Let $k\ge1$ and let $i$ be
visited in round $k$.
(a) Every $x<i$ inserted into $L$ during round $k$ before $i$'s visit has $a_x<\lambda_i$.
(b) $B_i^k\le\lambda_i$.

*Proof.* (a) Item $x$ is still unassigned, so it was rejected in round $k-1$. Hence
$a_x<B_x^{k-1}\le B_i^{k-1}$ by Lemma 1.
(b) After $i$'s round-$(k-1)$ forward visit, $L_{<i}$ gains elements only during round $k$
before $i$'s visit. The rest of that forward pass inserts only indices $>i$, and the
backward pass inserts into $R$. So $S_i^k=S_i^{k-1}\cup A$ with $A$ as in (a). Elements of
$S_i^{k-1}$ with height $\ge k$ also have height $\ge k-1$, so they are $\le\lambda_i$.
Elements of $A$ are $<\lambda_i$ by (a). ∎

**Lemma 3 (clean region).** At $i$'s round-$k$ visit, every $y\in L$ with
$a_y\le\lambda_i$ satisfies $y<i$.

*Proof.* Suppose $y>i$. Then $y$ was inserted in some round $k'\le k-1$. At that visit,
$a_y>B_y^{k'}\ge B_i^{k'}$ by Lemma 1, since $i$ was visited earlier in that pass. Lemma 2(b),
applied to rounds $k'+1,\dots,k-1$, gives $B_i^{k'}\ge\lambda_i$. ∎

**Lemma 4 (boundary from the anchor).** $B_i^k=\lambda_i$ if $h(\lambda_i)\ge k$.
Otherwise $B_i^k$ is the first item below $\lambda_i$ in $L$ that has height $\ge k$.

*Proof.* The elements of $S_i^k$ that are $\ge\lambda_i$ all come from $S_i^{k-1}$ (Lemma
2a). There $\lambda_i$ was the largest element of height $\ge k-1$, so every element above
it has height $<k$. Below $\lambda_i$, all of $L$ lies in $S_i^k$ (Lemma 3). ∎

**Lemma 5 (monotone sweep).** In round $k$'s forward pass, the anchors of visited items are
non-decreasing (Lemma 1 for round $k-1$). Every node inserted before $j$'s visit lies below
$\lambda_{j^-}$, the anchor of the previously visited item $j^-$. A node inserted by $j'$
lies below $\lambda_{j'}\le\lambda_{j^-}$. ∎

**Data structures (per side).**

- A level-linked $(2,4)$-tree holds $L$ (Huddleston–Mehlhorn 1982). It supports finger
  search from any node in $O(\log d)$ and insertion at a found position in $O(1)$
  amortized time.
- A linked list $M_\ell$ holds the nodes of height $\ge\ell$, in key order, for
  $\ell\in\{k-1,k\}$.
- Each unassigned item keeps a pointer to its anchor node.
- A one-entry cache $(\lambda_{j^-},B_{j^-})$ remembers the previous visit.

**Visit of $j$ in round $k\ge1$.** If $\lambda_j=\lambda_{j^-}$, set $B_j=B_{j^-}$.
Otherwise walk down $M_{k-1}$ from $\lambda_j$. Stop at the first node of height $\ge k$,
which is $B_j$. If the walk reaches $\lambda_{j^-}$ first, set $B_j=B_{j^-}$ (or
$\lambda_{j^-}$ itself if its height is $\ge k$).

Lemma 5 implies that $(\lambda_{j^-},\lambda_j]$ contains only nodes that existed at the
start of the round. So over the whole round, the walks cover each old node of $M_{k-1}$ at
most once. The walking cost of a round is therefore at most $|M_{k-1}|+2\cdot\#\text{visits}$.
This is a **deterministic** amortized bound. It needs no analysis of how adaptive
insertions interact with the random heights.

The previous visit can invalidate the cache in only one way: if $j^-$ inserted a node of
height $\ge k$, that node becomes the new cached boundary.

**Rejection** sets the anchor $\lambda_j\leftarrow B_j$, in $O(1)$. **Acceptance** runs a
finger search from $\lambda_j$ down to $a_j$. Lemma 3 says every node in between lies in
$S_j^k$, so the search costs $O(\log(t+2))$ and Lemma B applies. If the new node has height
$\ge k$, splice it into $M_k$ right after $B_j$. That position is correct: any $M_k$ node in
$(B_j,a_j)$ would lie in $S_j^k$, which contradicts the maximality of $B_j$.

**Levels.** At the start of round $k$, build $M_k$ by filtering $M_{k-1}$. This takes
$O(|M_{k-1}|)$ time, and $\mathbb E|M_{k-1}|\le n2^{-(k-1)}$, so the total over all rounds is
$O(n)$. Nodes inserted in round $k$ with height exactly $k-1$ never enter $M_{k-1}$. The
round-$k$ sweep only needs old nodes, and later rounds only read lists $M_{\ge k}$. In
round 0 the boundary is the current maximum of $L$ (or minimum of $R$), maintained by a
pointer.

**Theorem C.** Tower-Hoover sorts in expected time and expected comparisons
$O(n+\sum_i\log(m_i+2))=O(\sum_i\log(m_i+2))$.

*Proof.* Each term is bounded separately:
- bucket sort and the final merge: $O(n)$;
- visits: Theorem A;
- walks and level building: $O(\#\text{visits}+n)$;
- insertions: Lemma B and its corollary.

Correctness holds because insertions place each key at its true position and $L$, $R$
stay sorted. ∎

**Worst case.** Capping heights at $\lceil\log_2n\rceil$ changes none of the estimates above,
because they only use $k\le\log n$. With the cap, round $\lceil\log_2 n\rceil+1$ accepts
everything, so the worst-case time is $O(n\log n)$.

## 6. What is and is not established

- Proved here: Theorem A, Lemma B with its corollary, Lemmas 1–5, and Theorem C, in
  expectation over the algorithm's coins. The input is fixed in advance (an oblivious
  adversary), and there are no distributional assumptions on it.
- Not proved: a deterministic version. Derandomizing the sample (for example with
  index-based heights) breaks the union bound, because an adversary can choose which items
  have large heights. Deterministic skip lists break Lemma 2, because promotions change
  heights over time.
- An earlier draft walked downward from each anchor without the sweep cache. Its cost
  needed an "adaptive skip-list walk" lemma that I could not prove, even though walks were
  short in simulation. The sweep cache (Lemma 5) removes that dependence.
- Lemma B charges the insertion to a finger search tree, not to the skip-list search used
  in the simulation. The simulated skip-list search also stays at about $1\times S$, but that
  is measured, not proved.
- Risk: these are new, unreviewed proofs. The simulation checks the step most likely to
  hide an error, Lemmas 3–5, by brute force: every boundary computed from anchor plus sweep
  equals $\max\{a_x: x\in L, x<i, h(x)\ge k\}$. It ran 5 seeds × 10 workloads at
  $n=1500$ (`--check` re-runs it at $n=10^4$).

## 7. Simulation (`cargo run --release --example theory_sim`)

[examples/theory_sim.rs](../../examples/theory_sim.rs) implements the algorithm with a skip
list as the base structure. It counts the following unit costs:
- visits;
- sweep steps;
- search steps;
- level-build work;
- $2n$ for the bucket sort and the merge.

The table reports each count divided by $S=\sum\log_2(m_i+2)$. $S_l$, $S_r$ and $S_{dsp}$ are
the left, right and displacement sums. Output (Apple M-series, one seed):

```
workload           n rounds |  Smin/n    Sl/n    Sr/n  Sdsp/n   lg n |   cost/S    cmp/S  visit/S  sweep/S   srch/S  build/S
random       1000000     20 |   15.60   17.04   17.05   17.77   19.9 |     3.42     4.41     2.33    0.000     0.96    0.000
noise16      1000000     13 |    1.98    2.97    2.97    3.54   19.9 |     5.69     4.97     2.80    0.161     1.32    0.406
noise1024    1000000     15 |    6.83    8.30    8.30    9.10   19.9 |     3.92     4.75     2.49    0.003     1.13    0.006
class64      1000000     14 |    2.53    3.60    3.60    4.15   19.9 |     5.22     5.14     2.83    0.090     1.29    0.222
blockswap    1000000      1 |    1.00    9.97    9.97   18.93   19.9 |     4.50     2.50     1.50    0.000     1.00    0.000
interleave   1000000      1 |    1.00    9.24    9.24   17.49   19.9 |     4.50     2.50     1.50    0.000     1.00    0.000
outliers     1000000     13 |    8.05    8.06    8.06    1.03   19.9 |     3.52     4.28     2.26    0.000     1.00    0.002
zigzag       1000000     20 |    8.95   17.49    9.74   17.82   19.9 |     2.67     3.27     2.20    0.056     0.08    0.112
sawtooth     1000000     20 |   15.59   17.04   17.04   17.77   19.9 |     3.42     4.41     2.31    0.000     0.99    0.000
```

- For every workload, cost/S stays between 2.7 and 5.7 and is flat over $n=10^4,10^5,10^6$.
  The full table has all three sizes.
- Sweep cost per visit is at most 0.16 and build cost at most $0.41\,S$. Both agree with
  the $O(1)$ amortized bounds.
- On `blockswap` and `interleave`, the cost is $4.5n$. The best one-sided sum is about
  $\tfrac n2\log n$ and the displacement sum is about $n\log n$. This is the separation the
  new bound promises.
- `outliers` shows that the measures are incomparable: the displacement sum is much smaller
  there. This is expected; Displacement Sort remains the right tool for that input.

## 8. Side finding on PCF learned sort (gap 4): the stated open direction is largely classical

PCF learned sort proves expected $O(n\log\log n)$ only when $0<\sigma_1\le f\le\sigma_2<\infty$
on a bounded domain. Its §5 calls the extension to $f=0$ or $f=\infty$ open. Devroye's
*Lecture Notes on Bucket Algorithms* (1986), Theorem 1.5, states that **double bucketing** on
$[0,1]$ achieves $\mathbb E[T]/n\to1+\int_0^1e^{-f}<2$ for every density with
$\int f^2<\infty$. The method uses $n$ equal cells, then splits each cell into $N_i$
subcells. This is **linear** expected time, and it allows $f=0$ regions and unbounded
singularities such as $x^{-a}$ with $a<\tfrac12$. Earlier sources are Tamminen (1985) and
Ehrlich (1981).

Implications:
1. On compact support, PCF's $\log\log n$ factor comes from its parameter choice, since
   $\gamma=n^{3/4}$ forces $\Theta(\log\log n)$ recursion levels. It is not needed by the
   density class. A worst-case $O(n\log n)$ guard is trivial to add: sort any cell larger
   than a threshold with a comparison sort.
2. What genuinely remains open is heavy tails on unbounded support and atoms. Devroye's
   Ch. 2 shows that with data-range buckets the expected cost scales with
   $\mathbb E[\text{range}]\cdot\int f^2$. Equal-width buckets therefore cannot be linear
   there. Bit-pattern or radix front ends, which our sorts already use, are the natural fix.
   I did not attempt a theorem.

[INFERENCE: I read Theorem 1.5 and the Chapter 2 statements in the notes, not every
proof. The data-dependent-range version of double bucketing is not checked.]

## References

- X. Bai, C. Coester. *Sorting with Predictions.* NeurIPS 2023.
  [paper](https://papers.neurips.cc/paper_files/paper/2023/file/544696ef4847c903376ed6ec58f3a703-Paper-Conference.pdf),
  [arXiv 2311.00749](https://arxiv.org/abs/2311.00749). Defines $\eta^{l,r}$ (§1), gives
  Double-Hoover (§3.2, App. D) and the open question (§5).
- S. Huddleston, K. Mehlhorn. *A new data structure for representing sorted lists.* Acta
  Informatica 17 (1982). Level-linked $(a,b)$-trees with $O(\log d)$ finger search and
  $O(1)$ amortized updates.
- M. Goodrich, Y. Gu, et al. *Parallel Integer and Learning-Augmented Sorting Algorithms in
  the Binary-Forking Model.* IPDPS 2026.
- I. van der Hoog, E. Rotenberg, D. Rutschmann. *Adaptive Sorting, also in the BST Model.*
  [arXiv 2610.15828](https://arxiv.org/abs/2610.15828).
- A. Sato, Y. Matsui. *PCF Learned Sort.* [arXiv 2405.07122](https://arxiv.org/abs/2405.07122).
- L. Devroye. *Lecture Notes on Bucket Algorithms.* Birkhäuser 1986,
  [pdf](https://luc.devroye.org/LucDevroye-LectureNotesOnBucketAlgorithms-10.1007_978-1-4899-3531-1-1986.pdf). Theorem 1.5 covers double bucketing.
- A. Krapivin, W. Kuszmaul, Y. Wang. *Linear Probing with Non-Greedy Insertions.*
  [arXiv 2607.17494](https://arxiv.org/abs/2607.17494).
