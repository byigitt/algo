# Theory track: time-optimal sorting with one-sided positional-prediction error

Status 2026-11-27. Author: TheoryGap (agent). Revised after two independent checks: a
hostile proof review (agent ProofReview) and a novelty search (agent NoveltyCheck). Nobody
outside this project has reviewed the proofs.

## Verdict

**SIMPLER ALGORITHM, plus a short note settling the open question with known results. Not
a new bound.**

Bai and Coester (NeurIPS'23, §5) ask whether the one-sided bound

$$S:=\sum_{i=1}^{n}\log\big(\min\{\eta^l_i,\eta^r_i\}+2\big)$$

can be reached in **running time**. Their Double-Hoover sort reaches it only in comparisons.

1. **The bound already follows from known results, even deterministically** (§3). The chain
   uses three pieces:
   - Bădoiu–Cole–Demaine–Iacono (TCS 2007) give a pointer-machine dictionary with the
     unified bound.
   - Van der Hoog–Rotenberg–Rutschmann (arXiv 2610.15828, Oct 2026, Theorem 2) show that
     insertion sort with that dictionary runs in $O(n+\log\mathrm{Reg})$. Their Lemma 8 shows
     $n+\log\mathrm{reg}=O(n(1+H))$ for any partition into monotone subsequences, where
     $H$ is the partition's entropy.
   - A patience-style partition witness, which I construct, has $nH=O(S)$.

   Composing these gives deterministic $O(S)$ time. I checked each cited statement in the
   primary PDFs (§3). No paper I found states this consequence, but each link is short. I
   claim only the reduction as a note, not the bound as new.
2. **Tower-Hoover** (§4–§6) is a direct algorithm for this specific setting. It is
   randomized and reaches expected $O(S)$ time and comparisons. It needs only two rounds'
   worth of linked lists, a finger search tree, and a one-entry cache. Its analysis is a
   union bound plus three monotonicity lemmas. It does not need a unified-bound dictionary,
   whose construction is long (§3 of BCDI 2007), or the entropy/finger-function machinery.
   With heights capped at $\lceil\log_2 n\rceil$, the worst case is $O(n\log n)$. Random
   geometric heights for prediction-sensitive sorting are not new: Benomar–Coester
   (NeurIPS'24) use skip-list towers for learning-augmented priority queues and sorting. The
   novel part is the specific boundary-plus-sweep algorithm and its analysis, a SOSA-style
   contribution.
3. **Optimality** is worst-case for a given error budget, not instance-optimal. Bai–Coester's
   Theorem 1.5 is an information-theoretic bound over a family of instances. By Yao's
   principle with the uniform distribution on that family, it extends to the expected
   comparisons of randomized algorithms (§7).

## 1. Choosing the gap

| Gap | Primary source | Assessment |
|---|---|---|
| Interlinear probing $O(x\log x)$ vs $\Omega(x\sqrt{\log x})$ | Krapivin–Kuszmaul–Wang, arXiv 2607.17494 | Fresh gap posted by experts in July 2026; low odds of closing it in one session. |
| Graveyard tombstones in quotient filters | arXiv 2502.20725 | No theorem statement to aim at; a model-design problem. |
| PCF learned sort beyond bounded densities | Sato–Matsui, arXiv 2405.07122 | Mostly covered by classical double bucketing (§9). |
| **Time-optimal Double-Hoover** | Bai–Coester NeurIPS'23 §5 | Explicit open question with a precise target. **Chosen.** |

## 2. Model and known bounds

The input has $n$ distinct keys and integer predictions $\hat p(i)\in[n]$. Bucket-sort by
$\hat p$ in $O(n)$ time, breaking ties arbitrarily. From then on, item $i$ sits at array
index $i$ and has key $a_i$. Define

$$\eta^l_i=\#\{j<i:a_j>a_i\},\qquad\eta^r_i=\#\{j>i:a_j<a_i\},\qquad m_i=\min(\eta^l_i,\eta^r_i).$$

Bai–Coester count every $j$ with $\hat p(j)\le\hat p(i)$ (respectively $\ge$), so ties are
counted on both sides. The index-based counts are never larger, and every bound below
therefore implies the paper's version.

For the record, $\eta^l_i-\eta^r_i=i-\mathrm{rank}(a_i)$, where $i$ is the array index
after the tie-broken bucket sort, not $\hat p(i)$.

The model is comparisons between keys, plus a pointer machine or RAM with random bits.

| Result | Comparisons | Time |
|---|---|---|
| Displacement Sort (BC'23 Thm 1.3) | $O(\sum\log(\lvert\hat p(i)-p(i)\rvert+2))$ | same |
| One-sided insertion with a finger at the end | $O(\sum\log(\eta^l_i+2))$ | same |
| Double-Hoover (BC'23 Thm 1.4) | $O(S)$, deterministic | not analysed. A direct implementation needs order statistics over items with smaller index plus $\lceil\log n\rceil$ full scans, and no efficient implementation is given. |
| Lower bound (BC'23 Thm 1.5) | $\Omega(S)$, worst case per error budget | same |
| BCDI'07 dictionary + vdHRR'26 Thm 2, Lemma 8 (reduction, §3) | $O(S)$ deterministic | $O(S)$ deterministic |
| Tower-Hoover (this note) | $O(S)$ expected | $O(S)$ expected; $O(n\log n)$ worst case with capped heights |

## 3. The question is settled by known results (reduction)

All statements below were checked against the primary PDFs:
[BCDI 2007](https://erikdemaine.org/papers/Unified_TCS/paper.pdf) and
[vdHRR 2026](https://arxiv.org/abs/2610.15828).

**Known facts.**

- **(F1)** BCDI 2007, Theorem 3 and §3.4. There is a deterministic comparison-based
  pointer-machine dictionary. Its amortized cost to search for, insert, or delete $x$ is
  $O(\min_y\log(w(y)+d(x,y)+2))$. Here $w(y)$ is the number of distinct elements accessed
  since the last access to $y$, and $d$ is rank distance in the current set.
- **(F2)** vdHRR, Theorem 2. Insertion sort with such a dictionary sorts $X$ in
  $O(n+\log\mathrm{Reg}(X))$ time and comparisons, duplicates allowed, where
  $$\mathrm{Reg}(X)=\prod_{i\ge2}\min_{j<i}(i-j)\cdot\max\{1,\lvert\mathrm{rank}_{X[1..i]}X[i]-\mathrm{rank}_{X[1..i]}X[j]\rvert\}.$$
  The proof uses $\mathrm{age}(X[j])\le i-j$ and observes that the dictionary's ranks are
  ranks within the prefix.
- **(F3)** vdHRR, Lemma 8. For **any** partition $X=X_1\sqcup\dots\sqcup X_k$ into monotone
  subsequences, $n+\log\mathrm{reg}(X)=O(n(1+H(|X_1|,\dots,|X_k|)))$. Here $\mathrm{reg}$
  is $\mathrm{Reg}$ with ranks in the full input $X$. The proof uses the finger "previous
  element of the same part."
- **(F4)** vdHRR, Lemma 26(3). For positive part sizes $b_c$ indexed by distinct positive
  integers $c$, $nH\le n+2\sum_c b_c\log c$. The proof is the log-sum inequality with
  $z_c=c^{-2}$, which needs only $\sum_c c^{-2}\le\pi^2/6$. Any injective labelling works.

**Step 0: $\mathrm{Reg}\le\mathrm{reg}$.** For $j<i$, the prefix-rank difference counts the
distinct values of $X[1..i]$ that lie between $X[j]$ and $X[i]$. That is a subset of the
values of $X$ between them. So each factor in $\mathrm{Reg}$ is at most the matching factor
in $\mathrm{reg}$, and the per-$i$ minima keep this order.

**Step 1: partition witness.** This is for the analysis only; nothing is computed. Let
$A=\{i:\eta^l_i\le\eta^r_i\}$ and $B=[n]\setminus A$.

- Scan $A$ left to right. Put $i$ into the first class whose last element is smaller than
  $a_i$; open a new class if none is. Each class is increasing in index order. If $i$ lands
  in class $c$, the last elements of classes $1..c-1$ are distinct earlier items larger
  than $a_i$. Hence $c-1\le\eta^l_i=m_i$.
- Scan $B$ right to left. Put $i$ into the first class whose most recently added element is
  larger than $a_i$. Each class is again increasing in index order, and $c-1\le\eta^r_i=m_i$.
- Relabel class $c$ of $A$ as $2c-1$ and class $c$ of $B$ as $2c$. Every item then gets a
  label $c_i\le2(m_i+1)$, and all parts are increasing, hence monotone.

**Step 2.** By (F4), $nH\le n+2\sum_i\log_2 c_i\le n+2\sum_i\log_2(2m_i+2)=O(S)$, using
$S\ge n$. By (F3) and Step 0, $n+\log\mathrm{Reg}\le n+\log\mathrm{reg}=O(n+nH)=O(S)$.
Adding the $O(n)$ bucket sort to (F2) gives **deterministic $O(S)$ time.**

**Ties and indices.** The witness and $\mathrm{Reg}$ are defined on the bucket-sorted array,
where ties in $\hat p$ were broken arbitrarily. Index-based counts are at most the paper's,
so the bound holds for every tie-breaking. Duplicate keys are allowed in (F2) and (F3). With
duplicates, the paper's $\eta$ needs a tie convention for true ranks; under any convention,
treating equal keys as not larger or smaller gives index counts that are no larger.

[INFERENCE: I found no paper stating this consequence. The search covered the 29–30
Semantic Scholar citers of Bai–Coester, plus targeted searches. The individual statements
F1–F4 are verified.]

## 4. The algorithm (Tower-Hoover)

Give each item a height with $\Pr[h\ge k]=2^{-k}$ for $k\ge0$, capped at
$\lceil\log_2n\rceil$.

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

Round 0 accepts the running prefix maxima in the forward pass. In the backward pass it
accepts the running suffix minima of the items still unassigned. Double-Hoover's boundary is
"the $\delta$-th largest of $L_{<i}$." Tower-Hoover replaces it with the maximum of a
$2^{-k}$-sample of $L_{<i}$. The backward pass mirrors every statement below.

**Coupling (deferred decisions).** Analyse the algorithm with all heights drawn i.i.d. in
advance. The algorithm reads $h(x)$ only after $x$ has been inserted into $L$ or $R$. Let
$\mathcal F_t$ be the history up to step $t$: every comparison outcome and every height read
so far. Then, conditional on $\mathcal F_t$, the heights of items not yet inserted are still
i.i.d. with the same capped geometric law. An implementation that draws each height at
insertion time produces the same distribution over runs.

## 5. Rounds and insertion depth

Notation: $S_i^k=\{x\in L:x<i\}$ at $i$'s forward visit in round $k$; $U^l_i=\{j<i:a_j>a_i\}$;
$U^r_i=\{j>i:a_j<a_i\}$.

**Theorem A (rounds).** $\Pr[i\in U\text{ after round }k]\le\min(1,m_i2^{-k})$. Hence
$\mathbb E[\#\text{rounds of }i]\le\log_2(m_i+1)+4$.

*Proof.* Work in the coupling.
- A forward rejection in round $k$ needs some $x\in S_i^k$ with $h(x)\ge k$ and $a_x>a_i$.
  Such an $x$ lies in $U^l_i$.
- So the event is contained in $\bigcup_{x\in U^l_i}\{h(x)\ge k\}$. That union depends only
  on the input and the pre-drawn heights, not on which items happen to be in $L$.
- A union bound gives probability at most $\eta^l_i2^{-k}$. The backward pass gives
  $\eta^r_i2^{-k}$ in the same way.
- Surviving the round needs both rejections, so its probability is at most the smaller of
  the two bounds.
- For $k>\lceil\log_2n\rceil$ the probability is 0, because of the cap. Summing over $k$
  gives the expectation. ∎

**Lemma B (insertion depth).** Let $t$ be the number of items of $S_i^k$ greater than $a_i$,
and let $p_k=\Pr[i\in U\text{ at the start of round }k]$. Then
$\Pr[i\text{ is accepted into }L\text{ in round }k\text{ and }t\ge s]\le\min\big(p_k,(1-2^{-k})^s\big)$.

*Proof.*
- The $p_k$ part is immediate: the item must still be unassigned.
- Define $\tau_m$ as the step at which the $m$-th member of $U^l_i$ is inserted into $L$
  ($\infty$ if fewer are inserted), and let $u_m$ be that member. Each $\tau_m$ is a stopping
  time for $(\mathcal F_t)$.
- At step $\tau_m$ the identity of $u_m$ is determined by $\mathcal F_{\tau_m-1}$. Its height
  has not been read, so $\Pr[h(u_m)<k\mid\mathcal F_{\tau_m-1}]=1-2^{-k}$.
  (The cap at $\lceil\log_2 n\rceil$ does not change this for $k\le\lceil\log_2 n\rceil$.
  For larger $k$ the left side is 0 anyway.)
- Let $E_s$ be the event "$\tau_s$ comes before $i$'s round-$k$ visit and
  $h(u_1),\dots,h(u_s)<k$." Then
  $\Pr[E_s]=\mathbb E\big[\mathbf 1_{E_{s-1}}\mathbf 1_{\tau_s<\text{visit}}\Pr[h(u_s)<k\mid\mathcal F_{\tau_s-1}]\big]\le(1-2^{-k})\Pr[E_{s-1}]$.
- Acceptance in round $k$ means that all $t$ members of $S_i^k$ above $a_i$ have height
  $<k$. With $t\ge s$ this implies $E_s$. ∎

**Corollary (expected insertion cost).** Suppose the finger search used for insertion costs
$O(\log(t+2))$ (see §6). Then
$\mathbb E[\text{insertion cost of }i]=O(\log(m_i+2))$.

*Proof.* Let $K$ be the acceptance round. Write
$\log_2(t+2)\le K+2+\log_2(1+t/2^K)$. The term $\mathbb E[K+2]$ is bounded by Theorem A.
For fixed $k$, summation by parts gives

$$\mathbb E\big[\log_2(1+t/2^k);K=k\big]=\sum_{s\ge1}\Pr[K=k,t\ge s]\,\log_2\tfrac{2^k+s}{2^k+s-1}\le\sum_{s\ge1}\frac{\min(p_k,e^{-s/2^k})}{(2^k+s-1)\ln2}.$$

Split at $s^*=\lceil2^k\ln(1/p_k)\rceil$:
- For $s\le s^*$, the sum is at most $p_k\log_2\frac{2^k+s^*}{2^k}\le p_k\log_2(2+\ln(1/p_k))$.
- For $s>s^*$, we have $e^{-s/2^k}\le p_ke^{-(s-s^*)/2^k}$, and the tail is at most
  $\frac{p_k}{2^k\ln2}\cdot\frac1{1-e^{-2^{-k}}}\le\frac{2p_k}{\ln2}$.

So each term is at most $g(p_k)$, where $g(p)=p\log_2(2+\ln(1/p))+3p$. This satisfies
$g(p)\le4$ for $p\le1$ and $g(p)=O(\sqrt p)$. Theorem A gives $p_k\le\min(1,m_i2^{1-k})$.
Summing, terms with $k\le\log_2(m_i+1)+2$ contribute $O(\log(m_i+2))$, and the rest form a
geometric tail of total $O(1)$. ∎

## 6. Structure lemmas, data structures, running time

For $k\ge1$, $i$'s **anchor** is $\lambda_i:=B_i^{k-1}$. It is an item of $L$ with height
$\ge k-1$.

**Lemma 1 (monotone in index).** If $i<j$ are both visited in round $k$'s forward pass, then
$B_i^k\le B_j^k$.
*Proof.* $L$ only grows and heights never change, so $S_i^k\subseteq S_j^k$. ∎

**Lemma 2.** Let $k\ge1$ and let $i$ be visited in round $k$.
(a) Every $x<i$ inserted into $L$ during round $k$ before $i$'s visit has $a_x<\lambda_i$.
(b) $B_i^k\le\lambda_i$.

*Proof.* (a) Item $x$ was rejected in round $k-1$, so $a_x<B_x^{k-1}\le B_i^{k-1}$ by
Lemma 1.
(b) After $i$'s forward visit in round $k-1$, the set $L_{<i}$ changes only during round $k$
before $i$'s visit. The rest of that forward pass inserts only larger indices, and the
backward pass inserts into $R$. So $S_i^k=S_i^{k-1}\cup A$, where $A$ is the set in (a).
Elements of $S_i^{k-1}$ with height $\ge k$ also have height $\ge k-1$, so they are
$\le\lambda_i$. Elements of $A$ are below $\lambda_i$ by (a). ∎

**Lemma 3 (clean region).** At $i$'s round-$k$ visit, every $y\in L$ with $a_y\le\lambda_i$
satisfies $y<i$.

*Proof.* Suppose $y>i$. Then $y$ was inserted in some round $k'\le k-1$. At $y$'s visit,
$a_y>B_y^{k'}\ge B_i^{k'}$ by Lemma 1, since $i$ was visited earlier in that pass. Lemma
2(b), iterated over rounds $k'+1,\dots,k-1$, gives $B_i^{k'}\ge\lambda_i$. ∎

**Lemma 4 (boundary from the anchor).** $B_i^k=\lambda_i$ if $h(\lambda_i)\ge k$.
Otherwise $B_i^k$ is the first item of $L$ below $\lambda_i$ with height $\ge k$ (or $-\infty$).

*Proof.* Elements of $S_i^k$ at or above $\lambda_i$ come from $S_i^{k-1}$ by Lemma 2a. There,
$\lambda_i$ was the largest element of height $\ge k-1$. Below $\lambda_i$, all of $L$ lies
in $S_i^k$ by Lemma 3. ∎

**Lemma 5 (monotone sweep).** Within round $k$'s forward pass, the anchors of visited items
are non-decreasing, by Lemma 1 applied to round $k-1$. Every node inserted before $j$'s
visit lies below $\lambda_{j^-}$, the anchor of the previously visited item: the node from
inserter $j'$ lies below $\lambda_{j'}\le\lambda_{j^-}$. The mirrored statements hold for
the backward pass, whose visited items are a subset of the previous round's. ∎

**Data structures (per side).**

- **Base list.** A level-linked $(2,4)$-tree (Huddleston–Mehlhorn 1982) stores $L$. It
  supports finger search from any leaf in $O(\log d)$, where $d$ is the rank distance, and
  insertion at a found position in $O(1)$ amortized time. Each item lives in a **stable leaf
  record**. Tree nodes split and merge, but the record never moves, so anchors and list
  pointers stay valid.
- **Level lists.** Each record has **two pointer slots**. In round $k$, slot $(k-1)\bmod2$
  holds $M_{k-1}$: the records of height $\ge k-1$, in key order, doubly linked. Slot
  $k\bmod2$ is under construction as $M_k$. Both lists start at a head sentinel that stands
  for $-\infty$.
- **Per item:** a pointer to its anchor record.
- **Per pass:** a one-entry cache $(\lambda_{j^-},B_{j^-})$.

**Invariant M.** At the start of round $k\ge1$, $M_{k-1}$ is exactly
$\{x\in L:h(x)\ge k-1\}$, in key order.

*Proof.*
- For $k=1$: $M_0$ is all of $L$. In round 0 every insertion goes to the current maximum,
  so slot 0 is extended at its end in $O(1)$.
- For the step from $k$ to $k+1$: at the start of round $k$, filter $M_{k-1}$ into slot
  $k\bmod2$, keeping records with $h\ge k$. This yields the old part of $M_k$. It overwrites
  $M_{k-2}$, which is no longer read, and does not touch slot $(k-1)\bmod 2$.
- During round $k$, a new record $x$ with $h(x)\ge k$ is spliced into $M_k$ right after
  $B_x$, or after the head sentinel if $B_x=-\infty$. This is the correct place: a record
  $y\in M_k$ with $B_x<a_y<a_x$ would satisfy $a_y<\lambda_x$, so $y\in S_x^k$ by Lemma 3.
  With $h(y)\ge k$, that contradicts the maximality of $B_x$.
- Records with $h<k$ never belong to $M_k$.
- Round $k$ inserts nothing into $M_{k-1}$. Its sweep needs only nodes that existed at the
  start of the round (Lemma 5). ∎

**Visit of $j$ in round $k\ge1$.**

- If $\lambda_j=\lambda_{j^-}$, take $B_j=B_{j^-}$.
- Otherwise walk down $M_{k-1}$ from $\lambda_j$ and stop at the first record of height
  $\ge k$. If the walk reaches $\lambda_{j^-}$ first, take $\lambda_{j^-}$ when its height is
  $\ge k$, and $B_{j^-}$ otherwise. This is correct by Lemmas 4 and 5: the interval
  $(\lambda_{j^-},\lambda_j]$ holds only old records.
- The only event that can invalidate the cache is $j^-$ itself inserting a record of height
  $\ge k$, which then becomes the cached boundary.
- Walks cover disjoint intervals, so round $k$ costs at most $|M_{k-1}|+2\cdot\#\text{visits}$
  walk steps, deterministically.
- **Reject:** set $\lambda_j\leftarrow B_j$.
- **Accept:** finger search from the anchor record $\lambda_j$ down to $a_j$. By Lemma 3,
  every record between $a_j$ and $\lambda_j$ is in $S_j^k$ and above $a_j$. The rank distance
  is at most $t-1$ (the anchor itself counts toward $t$), so the search costs
  $O(\log(t+2))$. Lemma B and its corollary apply. Then splice into $M_k$ if $h\ge k$.

Round 0 keeps a pointer to $\max L$ for the forward pass and to $\min R$ for the backward
pass.

**Theorem C.** Tower-Hoover sorts in expected time and comparisons $O(S)$, and in worst-case
time $O(n\log n)$.

*Proof.* Each part of the cost:
- bucket sort and merge: $O(n)$;
- drawing heights: $O(1)$ expected each, from the trailing zeros of a random word;
- iterating over $U$: $O(\#\text{visits})$, which Theorem A bounds;
- level filtering plus walks: at most $\sum_x(h(x)+1)+O(\#\text{visits})$, and
  $\mathbb E\sum_x(h(x)+1)\le2n$;
- insertions: the corollary;
- comparisons: one per visit plus the finger searches.

$S\ge n$ absorbs the $O(n)$ terms. For the worst case: with the cap there are at most
$\lceil\log_2n\rceil+2$ rounds, since every boundary is $-\infty$ in round
$\lceil\log_2n\rceil+1$. Each round costs $O(n)$ time plus finger searches of
$O(\log n)$ each. ∎

## 7. Optimality wording

Theorem 1.5 of BC'23, Appendix E.2, constructs for each error budget a family $\mathcal I$ of
inputs whose error sum is at most that budget, with $\log|\mathcal I|=\Omega(\text{budget})$.
Run a randomized comparison algorithm on a uniformly random member of $\mathcal I$. It must
identify the member, so its expected number of comparisons is at least
$\log_2|\mathcal I|-O(1)$. By Yao's principle, some member forces that expectation. The
$O(S)$ bounds above are therefore optimal in the worst case **per error budget**. That
statement does not say every fixed instance needs $\Omega(S)$ comparisons, and they are not
instance-optimal.

## 8. What is and is not established

- **Proved here:**
  - the reduction in §3, from the verified statements F1–F4;
  - Theorem A, Lemma B and its corollary, Lemmas 1–5, Invariant M, and Theorem C;
  - all of it against an oblivious input, with expectation over the algorithm's coins.
- **Independent review:** ProofReview re-derived Lemmas 1–3 and checked the structural
  claims **exhaustively over every permutation of size $n\le6$ and every height assignment
  in $\{0,1,2\}^n$** (556,167 runs), plus 3,000 random cases with $n\le40$. The checks
  covered the boundary formula, Lemma 2(b), Lemma 3, monotone anchors, the finger distance
  $\le t$, and sorted output. Its verdict was correct with fixable gaps. Those gaps, G1–G6
  and P1–P7, are fixed in this revision.
- **Not claimed:**
  - novelty of the $O(S)$ bound (§3 settles it);
  - novelty of random heights in prediction-sensitive sorting (Benomar–Coester NeurIPS'24);
  - a time proof for skip-list insertion search. The simulation uses a skip list and
    measures about $1\times S$ search steps, but the proof uses a finger search tree. With a
    skip list, the heights between finger and target are correlated with membership.
- **Risk:** the comparison is lopsided. Tower-Hoover's simplicity advantage is real when set
  against implementing BCDI's dictionary. The reduction, however, is the stronger result
  (deterministic), and its only cost is relying on a complex structure.

## 9. Simulation (`cargo run --release --example theory_sim`)

[examples/theory_sim.rs](../../examples/theory_sim.rs) implements Tower-Hoover with a skip
list as the base structure. Its walk at level $k-1$ also sees records inserted during round
$k$, but Lemma 5 places them below the previous anchor, where the sweep never reaches.

**Brute-force checks.** On 10 workloads × 5 seeds at $n=1500$ (and at $10^4$ with
`--check`), it asserts at every visit:
- the anchor-plus-sweep boundary equals $\max\{a_x:x\in L,x<i,h(x)\ge k\}$ (Lemma 4);
- anchors are non-decreasing within a pass (Lemma 5);
- every $L$ record at or below the anchor has a smaller index (Lemma 3);
- the final output is sorted.

**Measured costs.** The counters are:
- visits;
- sweep steps;
- skip-list search steps;
- level-filter work;
- $2n$ for the bucket sort and the merge.

Each is divided by $S=\sum\log_2(m_i+2)$. $S_l$, $S_r$ and $S_{dsp}$ are the left, right and
displacement sums. All ten workloads at $n=10^6$:

```
workload           n rounds |  Smin/n    Sl/n    Sr/n  Sdsp/n   lg n |   cost/S    cmp/S  visit/S  sweep/S   srch/S  build/S
random       1000000     20 |   15.60   17.04   17.05   17.77   19.9 |     3.42     4.41     2.33    0.000     0.96    0.000
sorted       1000000      1 |    1.00    1.00    1.00    1.00   19.9 |     4.00     2.00     1.00    0.000     1.00    0.000
noise16      1000000     13 |    1.98    2.97    2.97    3.54   19.9 |     5.69     4.97     2.80    0.161     1.32    0.406
noise1024    1000000     15 |    6.83    8.30    8.30    9.10   19.9 |     3.92     4.75     2.49    0.003     1.13    0.006
class64      1000000     14 |    2.53    3.60    3.60    4.15   19.9 |     5.22     5.14     2.83    0.090     1.29    0.222
blockswap    1000000      1 |    1.00    9.97    9.97   18.93   19.9 |     4.50     2.50     1.50    0.000     1.00    0.000
interleave   1000000      1 |    1.00    9.24    9.24   17.49   19.9 |     4.50     2.50     1.50    0.000     1.00    0.000
outliers     1000000     13 |    8.05    8.06    8.06    1.03   19.9 |     3.52     4.28     2.26    0.000     1.00    0.002
zigzag       1000000     20 |    8.95   17.49    9.74   17.82   19.9 |     2.67     3.27     2.20    0.056     0.08    0.112
sawtooth     1000000     20 |   15.59   17.04   17.04   17.77   19.9 |     3.42     4.41     2.31    0.000     0.99    0.000
```

- cost/S stays between 2.7 and 5.7, flat over $n=10^4,10^5,10^6$. The program prints all
  three sizes.
- `blockswap` and `interleave` have $S=n$. On them, both one-sided sums are about
  $\tfrac n2\log n$ and the displacement sum is about $n\log n$.
- `outliers` shows the measures are incomparable: displacement is much smaller there.

## 10. Side finding: PCF learned sort's open direction is largely classical

PCF learned sort (arXiv 2405.07122) proves expected $O(n\log\log n)$ only for
$0<\sigma_1\le f\le\sigma_2<\infty$ on a bounded domain. Its §5 calls $f=0$ or $f=\infty$
open. Devroye's *Lecture Notes on Bucket Algorithms* (1986), Theorem 1.5, states that
double bucketing on $[0,1]$ has $\mathbb E[T]/n\to1+\int e^{-f}<2$ whenever
$\int f^2<\infty$. That is linear expected time, and it allows zeros and mild singularities.
So on compact support, PCF's $\log\log n$ factor comes from its choice of parameters. What
remains open is heavy tails and atoms; Devroye's Chapter 2 ties data-range bucketing to
$\mathbb E[\text{range}]\int f^2$.

[INFERENCE: I read the theorem statements, not every proof. Double bucketing with a
data-dependent range is not checked.]

## References

- X. Bai, C. Coester. *Sorting with Predictions.* NeurIPS 2023.
  [pdf](https://papers.neurips.cc/paper_files/paper/2023/file/544696ef4847c903376ed6ec58f3a703-Paper-Conference.pdf).
  Relevant parts: §1 (η), §3.2 and App. D (Double-Hoover), §5 (the question), App. E (lower
  bounds).
- M. Bădoiu, R. Cole, E. Demaine, J. Iacono. *A unified access bound on comparison-based
  dynamic dictionaries.* TCS 382(2), 2007.
  [pdf](https://erikdemaine.org/papers/Unified_TCS/paper.pdf). Relevant parts: Theorem 3,
  §3.4 (insert).
- I. van der Hoog, E. Rotenberg, D. Rutschmann. *Adaptive Sorting, also in the BST Model.*
  [arXiv 2610.15828](https://arxiv.org/abs/2610.15828). Relevant parts: Theorem 2, Lemma 8,
  Theorem 9, Theorem 25 (randomized SkeletonSort, distinct keys), Lemma 26.
- Z. Benomar, C. Coester. *Learning-Augmented Priority Queues.* NeurIPS 2024.
  [arXiv 2406.04793](https://arxiv.org/abs/2406.04793).
- S. Huddleston, K. Mehlhorn. *A new data structure for representing sorted lists.* Acta
  Informatica 17, 1982.
- M. Goodrich, Y. Gu. *Parallel Integer and Learning-Augmented Sorting Algorithms in the
  Binary-Forking Model.* IPDPS 2026. Its bound is in terms of PAE, i.e. $\sum\eta^l$; not
  this question.
- A. Sato, Y. Matsui. *PCF Learned Sort.* arXiv 2405.07122.
- L. Devroye. *Lecture Notes on Bucket Algorithms.* Birkhäuser, 1986.
- A. Krapivin, W. Kuszmaul, Y. Wang. *Linear Probing with Non-Greedy Insertions.* arXiv
  2607.17494.
