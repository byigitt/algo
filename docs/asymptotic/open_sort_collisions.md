# Online sorting with colliding predictions (Olson 2026, §4)

Status 2026-11-27. Author: OpenSortCollisions (agent).
Simulation: `cargo run --release --example sort_collisions_sim` (`examples/sort_collisions_sim.rs`, about 8 s).
Reviewed by ReviewCollisions (Theorems B, C and Lemma 1 correct, confidence 0.85) and by
NoveltyCollisions (prior-work check, §1).

## Verdict

**Under the order-based comparator extension (§2), the stated question has a negative
answer.** Olson does not define $\hat c$ for collisions, so this does not settle every
possible reading of his question (see Proposition E). The parameterized positive result,
Theorem C, is the candidate new contribution.

1. **NEGATIVE (Theorem B, with Theorem A as the case $D=n$). Not new in substance.**
   - **Claim:** under every *order-based* comparator (the predicted solution is any
     arrangement whose order is compatible with the predicted indices; $(\hat\imath_t,t)$
     tie-breaking is one of them), no algorithm has consistency $o(\sqrt n)$. That holds
     for deterministic and randomized algorithms, and even with no robustness requirement.
   - **Consequence:** the $O(n/r)$/$O(r)$ tradeoff fails for every $r=\omega(\sqrt n)$. The
     best possible consistency is $\Theta(\sqrt n)$, and ignoring the predictions achieves
     it.
   - **Parameterized form:** if the labels have prefix-count discrepancy $D$ (defined in
     §2), consistency $\Omega(\sqrt D)$ is forced.
   - **Credit:** no paper I checked states this, but it is an easy corollary of the
     randomized $\Omega(\sqrt n)$ online-sorting lower bound of Abrahamsen, Bercea,
     Beretta, Klausen and Kozma (ESA 2024, Thm 1 / Claim 8).
     - Give every value of their finite alphabet a distinct increasing label. The labels
       then carry no information, and $\hat c_\sigma=c_{\rm opt}$.
     - For the $\Omega(\sqrt D)$ form, pad with fillers and compress the $s$ empty cells
       into a virtual array. Deleting fillers cannot increase total variation.
     - §3 gives a self-contained proof instead. **Confidence the theorem is correct: 0.9.**
2. **NEW, PARTIAL-TIGHT (Theorem C).** Hierarchical overflow routing is deterministic and
   knows $D$. For $\sqrt n\le r\le n$ it achieves:
   - consistency $O\big(\min\{\sqrt n,\ n/r+\sqrt D\,(1+\log\tfrac{n}{D+1})\}\big)$
     against the cheapest order-based comparator;
   - robustness $O(r)$.

   $D=0$ recovers Olson's algorithm exactly. **Confidence: 0.85.** The open gap is the
   $\log(n/D)$ factor.
3. **Threshold (Corollary D).** The original bounds survive collisions:
   - **Sufficient:** $D\log^2(n/D)=O((n/r)^2)$.
   - **Necessary:** $D=O((n/r)^2)$.
   - In words: label-to-rank displacement must not exceed Olson's block size $(n/r)^2$
     (up to $\log^2$).

   **This $D$ is the collision parameter the question needs.**
4. **Dichotomy (Proposition E, trivial).** A comparator that is itself an online placement
   rule computed from labels (for example, linear probing from $\hat\imath_t$) reduces to
   the permutation case, and Olson's algorithm applies verbatim. So "same bounds" is either
   trivial or false, depending only on whether the comparator tells the algorithm how many
   items each region will receive.

## 1. Openness check

- **Source:** Olson, arXiv 2610.39105 (29 Oct 2026), §4. Quoted: "A seemingly significant
  question is whether we can achieve the same bounds when there are collisions in the
  predictions. Can we handle such collisions in an efficient way?" The paper never defines
  $\hat c$ for colliding predictions.
- **Base model:** Bercea, Brodal, Iacono, Kozma, Panigrahi (ESA 2026). Their model assumes
  the predictions are a permutation (§1). They give Theorem 1 (the lower bound), Theorem 2
  (the two-phase algorithm), and Claim 6.
- **Forward citations, checked 2026-11-27:**
  - OpenAlex lists **0** works citing Olson, and Semantic Scholar's citation list is empty.
  - OpenAlex lists 3 works citing Bercea et al.: Olson; *Optimal High Probability Bounds for
    Random Order Online Sorting*; and Azar et al., *Online and Fully-Dynamic Sorting* (arXiv,
    16 Nov 2026), which allows recourse.
  - An arXiv search for "online sorting" turned up *Online Sorting with Our Eyes Wide Shut*
    (random order), *Online Metric TSP: Beyond the $\sqrt n$ Barrier* (space $m>n$), and
    stochastic variants.
  - None of them treats non-permutation predictions in this model. **Open as of this date.**
- **Prior work with colliding predictions, in other models.**
  - **McCauley, Moseley, Niaparast, Singh (NeurIPS 2023), *Online List Labeling with
    Predictions*.**
    - **What they prove:** predicted ranks are arbitrary and may collide, and the error is
      $\eta=\max|\tilde r-r|$ against the *true* ranks. They get $O(\log^2\eta)$ amortized
      moves, and a matching $\Omega(n\log^2\eta)$ lower bound whose hard instances give
      whole blocks the same predicted rank.
    - **Contrast:** that model allows slack space ($cn$ cells), lets elements move, and
      counts movements.
    - **Relation to $D$:** $D$ depends only on the label multiset. $D\le\eta$, and
      $D=\eta$ when the labels are monotone in value. But $D=0$ allows $\eta=n-1$, for
      example reversed predictions.
    - **Consequence:** neither their upper nor their lower bound implies Theorems B or C.
  - **Bai and Coester (NeurIPS 2023), *Sorting with Predictions*.** They allow any
    $\hat p:[n]\to[n]$, not necessarily a permutation. That is comparison-count sorting,
    not irrevocable placement.
  - **Hierarchical overflow as a technique.** It appears in Abrahamsen et al.'s stochastic
    sorting (backyards), in Hermansen (ESA 2026, a binary universe tree for i.i.d.
    inputs) and in Fan–Kang. Those papers analyse overflow probabilistically. None gives a
    discrepancy-parameterized consistency/robustness bound, so Theorem C was not found
    anywhere.
  - **Caveat:** not finding it in the checked literature does not prove novelty.

## 2. Model

- **Items and array:** $n$ items $x_1,\dots,x_n\in\mathbb R$ arrive online. Each is placed
  irrevocably into an empty cell of $A[1..n]$. The cost is
  $c(A)=\sum_i|A[i+1]-A[i]|$, and $c_{\rm opt}=\max x-\min x$.
- **Labels:** with $x_t$ the algorithm receives a label $\hat\imath_t\in[n]$. Labels may
  repeat. Since there are $n$ items and $n$ labels, "not a permutation" and "has a
  collision" are the same thing.
- **Order-based comparators.** Let $\preceq$ be the label preorder ($t\preceq u$ iff
  $\hat\imath_t\le\hat\imath_u$). A *compatible order* is a linear extension $\sigma$ of
  $\preceq$, and $\hat c_\sigma$ is the cost of listing the items in order $\sigma$.
  - $\hat c_{\rm tb}$ is the case $\sigma=(\hat\imath_t,t)$, ties broken by arrival.
  - $\hat c_{\min}=\min_\sigma\hat c_\sigma\le\hat c_{\rm tb}$.
  - **Upper bounds** are stated against $\hat c_{\min}$, the strongest form. **Lower
    bounds** use instances in which items with equal labels have equal values, so every
    $\hat c_\sigma$ is the same there.
  - For permutations, all of these equal the original $\hat c$.
- **Guarantees:** *$\alpha$-consistent* means $\mathbb E[c]\le\alpha\hat c$ for all inputs;
  *$\beta$-robust* means $\mathbb E[c]\le\beta c_{\rm opt}$.
- **Collision parameter.** Let $F(x)=\#\{t:\hat\imath_t\le x\}$. Define
  $$D=\max_{0\le x\le n}|F(x)-x| .$$
  - $D=0$ iff the labels are a permutation.
  - $D$ equals the maximum displacement $\max_t|\hat\imath_t-p_t|$, where $p_t$ is the rank
    of $t$ in $(\hat\imath,t)$ order. Proof: if $F(\hat\imath-1)<p\le F(\hat\imath)$, both
    directions follow directly; E4 checks this exhaustively for $n\le7$.
  - $D\le E:=n-\#\{\text{distinct labels}\}$, the number of excess copies. So every bound
    below also holds with $E$ in place of $D$.
  - $D$ can be much smaller than $E$. For example, $1,1,3,3,5,5,\dots$ has $D=1$ and
    $E=n/2$.
- **Blocks.** For a set $I$ of labels forming an interval, let $S(I)=\{t:\hat\imath_t\in I\}$.
  - **Fact 1.** $S(I)$ is a contiguous segment of every compatible order. Hence, for
    disjoint consecutive label intervals $I_1<I_2<\dots$,
    $\sum_i{\rm range}(S(I_i))\le\hat c_\sigma$ and
    $\sum_i{\rm range}(S(I_i)\cup S(I_{i+1}))\le2\hat c_\sigma$ for every $\sigma$. This is
    Claim 6 of Bercea et al., and their proof applies unchanged.
  - **Fact 2.** For a label interval $I=(a,b]$, $|S(I)|=F(b)-F(a)\ge (b-a)-2D$. With
    $I=[1,n]$, it holds with equality: $|S(I)|=n$.

## 3. Lower bound

**Theorem B.**

- **Statement:** there is an absolute constant $c>0$ such that the following holds. For
  every $n$, every $1\le D\le n$, and every randomized online algorithm (which may know $n$
  and $D$), there is an input with values in $[0,1]$, labels of discrepancy at most $D$
  (and $E\le D$), $\hat c_\sigma\le 3/2$ for every compatible $\sigma$, and
  $$\mathbb E[c]\ \ge\ c\sqrt D .$$
  Hence no algorithm is $o(\sqrt D)$-consistent on this class, whatever its robustness.
- **Theorem A ($D=n$):** consistency $\Omega(\sqrt n)$ is unavoidable. The matching upper
  bound is an $O(\sqrt n)$-competitive prediction-oblivious algorithm, which is
  $O(\sqrt n)$-consistent because $\hat c\ge c_{\rm opt}$. So the consistency/robustness
  tradeoff collapses to the single point $r=\sqrt n$.

*Proof.*

- **Parameters.** If $D<9$, any input with $c_{\rm opt}=1$ and $\hat c\le3/2$ suffices,
  taking $c\le1/3$. Otherwise let $s\le D$ be maximal such that $\rho=\Theta(\sqrt s)\ge3$
  can be chosen with $\rho/3$ and $s/\rho$ integers. Then $s=\Theta(D)$.
- **Labels.** Let $g(i/(\rho-1))=1+i\lfloor s/\rho\rfloor\in[1,s]$ for $i=0..\rho-1$. This
  map is strictly increasing, so equal labels imply equal values.
- **Input.**
  - First $n-s$ *fillers* arrive, with value $1/2$ and labels $s+1,\dots,n$, one each.
  - Then $s$ *window items* arrive, given by one of Bercea et al.'s sequences on $s$
    items: $X$ (that is, $s/\rho$ rounds of $0,\tfrac1{\rho-1},\dots,1$), or $X^0_j$ / $X^1_j$
    ($X$ with everything after round $j$ replaced by $0$ / by $1$).
  - Every window item with value $v$ gets label $g(v)$.
- **Checks.**
  - Labels $\le s$ number exactly $s$, and every label in $(s,n]$ appears once. So $F(x)=x$
    for $x\ge s$ and $|F(x)-x|\le s$ below that, giving $D\le s$ and $E\le s$.
  - Every compatible order lists the window items sorted by value, then the fillers, so
    $\hat c_\sigma\le 1+\tfrac12$.
  - The labels are a fixed function of the values, so all inputs share the same
    distribution of algorithm states up to the end of their common prefix.
- **Transitions.** A *transition* is an adjacent (empty, non-empty) pair of cells. Let
  $T_j$ be the number of transitions after window round $j$, where $j=0$ means right after
  the fillers. Two cases follow.
- **Case 1:** $\Pr[T_j\ge\rho/3]\ge1/4$ for some $j$. Necessarily $j<s/\rho$, since the
  array is full at the end.
  - Let $Y=\sum v$ and $Z=\sum(1-v)$ over the non-empty sides $v$ of the transitions. Then
    $Y+Z=T_j$, so $\max(\mathbb E Y,\mathbb E Z)\ge\rho/24$.
  - If $\mathbb EY\ge\rho/24$, feed $X^0_j$. Every remaining item is $0$, each transition
    becomes a distinct final adjacency of cost $v$, and $\mathbb E[c]\ge\rho/24$. If
    instead $\mathbb EZ\ge\rho/24$, feed $X^1_j$ symmetrically.
- **Case 2:** $\Pr[T_j<\rho/3]\ge3/4$ for all $j$. Feed $X$.
  - Call round $j$ *bad* if $T_{j-1},T_j<\rho/3$. By the union bound, a round is bad with
    probability at least $1/2$.
  - In a bad round, fewer than $\rho/3$ of its $\rho$ items land in the empty side of a
    pre-round transition. Fewer than $\rho/3$ have an empty neighbour after the round.
  - The remaining more than $\rho/3$ items have every neighbour filled during this same
    round, so there are at least $\rho/6$ adjacencies within the round.
  - Items of one round differ pairwise by at least $1/(\rho-1)$, so a bad round costs at
    least $1/6$.
  - Summing gives $\mathbb E[c]\ge\frac{s}{\rho}\cdot\frac12\cdot\frac16$.
- **Conclusion.** With $\rho=\Theta(\sqrt s)$, both cases give $\Omega(\sqrt s)=\Omega(\sqrt D)$
  against $\hat c\le3/2$. $\square$

*Remark.*

- The argument is Bercea et al.'s Theorem 1 run inside a window. A black-box alternative
  runs the ESA 2024 randomized lower bound on the virtual array of the $s$ empty cells
  (credit above). The one change from Bercea et al.: their
  labels distinguish "predictions correct" from "predictions wrong", but here the labels
  are value-determined. So $X$, $X^0_j$ and $X^1_j$ all have *correct* predictions, and
  the robustness branch of their dichotomy becomes a consistency failure.
- Permutations cannot do this, because a correct permutation reveals how many items each
  region will receive. Collisions erase exactly that information.

**Proposition E (placement comparators).**

- **Statement:** let $\Phi$ be any deterministic online rule that places items using labels
  only, for example "first free cell $\ge\hat\imath_t$, cyclically". Take
  $\hat c_\Phi=c(\Phi\text{'s array})$. Olson's algorithm, run on the simulated cells
  $\sigma_t=\Phi(t)$ (a permutation revealed online), is $O(n/r)$-consistent w.r.t.
  $\hat c_\Phi$ and $O(r)$-robust.
- **Proof:** this is Olson's proof verbatim; it only needs $\sigma$ to be a permutation
  known at arrival time. $\square$
- **Caveat:** for every $\Phi$, some instance of Theorem B has $\hat c_\Phi=\Omega(\sqrt D)\cdot\hat c_\sigma$,
  since otherwise Olson-on-$\Phi$ would contradict Theorem B. So this guarantee is
  correspondingly weaker.

## 4. Upper bound: hierarchical overflow routing

- **Algorithm ${\rm Hier}(D)$.** Parameters: block size $m$ (a label interval, $m\ge 2D$),
  branching $b=2$.
  - **Leaves.** Cut the label space into $k=\lceil n/m\rceil$ consecutive blocks
    $B_1,\dots,B_k$ and build a balanced $b$-ary tree over them.
  - **Capacities.** For a node $v$ covering the label interval $I_v$, let
    ${\rm cap}(v)=(|I_v|-2D)^+$ for non-root $v$ and ${\rm cap}(\text{root})=n$.
  - **Pools.** ${\rm pool}(v)={\rm cap}(v)-\sum_{u\text{ child}}{\rm cap}(u)$; a leaf's
    pool is its *core*. An internal non-root node with $d$ children has pool at most
    $2D(d-1)$, and the root has pool at most $2Dd$. Equality fails when a block is short or a
    capacity is clipped at 0; the proofs use only the upper bounds.
  - **Layout.** $v$'s region is its children's regions left to right, followed by its
    pool. Each pool runs its own instance of ${\rm Alg}_0$, the deterministic
    $O(\sqrt N)$-competitive algorithm without range knowledge (Abrahamsen et al.).
  - **Routing.** An item whose label lies in $B_j$ goes to the first non-full pool on the
    path from leaf $j$ to the root. Routing depends only on labels and arrival order.
- **Lemma 1 (never stuck; every cell filled).**
  - **Statement:** every non-root subtree $v$ ends full and passes exactly
    $|S(I_v)|-{\rm cap}(v)$ items upward. No item finds its whole path full.
  - **Proof:** by induction on height. For a leaf, $|S(B_j)|\ge m-2D$ by Fact 2, so its
    core fills with the first ${\rm cap}$ arrivals.
  - For an internal node $v$, the children end full by induction, and their escapees, in
    total $|S(I_v)|-\sum{\rm cap}(u)\ge{\rm cap}(v)-\sum{\rm cap}(u)={\rm pool}(v)$ by
    Fact 2, all try ${\rm pool}(v)$ first. So it fills.
  - At the root the escapees total exactly $n-\sum{\rm cap}(u)={\rm pool}(\text{root})$.
    $\square$
  - E4 checks this for all $n^n$ label sequences with $n\le7$, every $m\ge 2D$, and
    $b\in\{2,3\}$: 7,761,100 routings in total, none failing.
- **Lemma 2 (locality).** Every item in $v$'s region lies in $S(I_v)$, because items only
  move to ancestors.
- **Theorem C.**
  - **Statement:** for $\sqrt n\le r\le n$, let $m=\max\{(n/r)^2,2D\}$, so that
    $h=\lceil\log_2k\rceil\le\log_2\frac{n}{D+1}+2$. ${\rm Hier}(D)$ is deterministic, and
    $$c\le O\!\Big(\tfrac nr+\sqrt D\,(1+\log\tfrac n{D+1})\Big)\hat c_{\min},\qquad c\le O(r)\,c_{\rm opt}.$$
  - If $\sqrt D\log(n/D)>\sqrt n$, run ${\rm Alg}_0$ alone instead. This gives the $\min$
    with $\sqrt n$.
  - An upper bound $D'\ge D$ suffices in place of $D$, since Fact 2 only gets weaker.
- *Proof of the consistency bound.* $C$ is ${\rm Alg}_0$'s constant, and $\hat c$ means
  any compatible $\hat c_\sigma$.
  - **Cores:** $\sum_j C\sqrt m\,{\rm range}(S(B_j))\le C\sqrt m\,\hat c$ by Fact 1. Here
    $\sqrt m=n/r$ or $\sqrt{2D}$.
  - **Pools at one depth:** these are disjoint label intervals, so they cost at most
    $\sum_v C\sqrt{4D}\,{\rm range}(S(I_v))\le 2C\sqrt D\,\hat c$ by Lemma 2 and Fact 1.
    There are $h$ depths.
  - **Region junctions:** each junction inside $v$ is either between consecutive sibling
    regions or between the last child region and ${\rm pool}(v)$. These cost at most
    ${\rm range}(S(I_{u_i})\cup S(I_{u_{i+1}}))$ and ${\rm range}(S(I_v))$ respectively,
    so $\le3\hat c$ per depth.
    - If $D=0$, all pools are empty, and the junctions are exactly the $k-1$
      core-to-core adjacencies, which cost at most $2\hat c$. That is Olson.
    - If $D\ge1$, the $3h\hat c$ term is dominated by the pool term.
  - **Total:**
    $O(\sqrt m+h\sqrt D)\hat c=O(n/r+\sqrt D(1+\log\frac n{D+1}))\hat c$. In the case
    $m=2D$, note that $\sqrt{2D}\le\sqrt D\cdot O(1)$.
- *Proof of the robustness bound.* Every instance costs at most $C\sqrt{N}\,c_{\rm opt}$,
  and every junction at most $c_{\rm opt}$.
  - **Cores:** $kC\sqrt m$. If $m=(n/r)^2$ this is $Cr$; otherwise it is
    $\frac{n}{2D}\sqrt{2D}<r$, because $2D>(n/r)^2$.
  - **Pools:** there are at most $k$ internal nodes, so pools cost at most
    $kC\sqrt{4D}\le 2Ck\sqrt m=O(r)$.
  - **Junctions:** at most $2k\le2r^2/n\le2r$. $\square$
- **Corollary D (the threshold).**
  - **Sufficient:** if $D(1+\log\frac nD)^2\le(n/r)^2$, then Theorem C gives exactly
    $O(n/r)$-consistency and $O(r)$-robustness.
  - **Necessary:** if an algorithm is $\alpha n/r$-consistent, Theorem B forces
    $\sqrt D=O(\alpha n/r)$, that is $D=O(\alpha^2(n/r)^2)$.
  - **Two-sided bounds:** permutations are a special case, so Bercea et al.'s lower bound
    still applies. With robustness $O(r)$, the optimal consistency $\alpha^*(n,r,D)$
    satisfies
    $$\Omega\big(\max\{n/r,\sqrt D\}\big)\le\alpha^*\le O\big(\min\{\sqrt n,\ n/r+\sqrt D\log\tfrac n{D+1}\}\big).$$
- **Why the hierarchy and not naive spilling.** "Olson + overflow to the nearest non-full
  block" stays bounded on benign collisions. *[INFERENCE from three data points]* It pays
  about $\Theta(D)$ on the `farpile` pattern:
  surplus in block 1 is placed last, and the deficits are spread out at the far end. E3
  shows Spill at $7681\approx1.9D$ versus Hier at $556$ ($D=4096$, $n=2^{16}$, $r=n$).

## 5. Experiments

Exact output is in the example.

- **E1a: exact minimax ratio of online sorting on a value grid.** Labels are
  value-determined, so $\hat c=c_{\rm opt}$. For these same games, permutation labels give
  exactly 1.
  - For $v=3$, $n=2..10$: 1, 1.5, 2, 2, 2, 2, 2.5, 2.5, 3.
  - For $v=4$, $n=2..8$: 1, 1.67, 2, 2.33, 2.33, 2.67, 3.
  - The ratio grows steadily. This shows that value-determined labels are useless, not the
    $\sqrt n$ growth of Theorem A. With a fixed number of values the ratio should grow at
    most like $\log n$ *[INFERENCE]*; Abrahamsen et al. show $\Theta(\log n)$ for two
    values. Theorem A needs about $\sqrt n$ distinct values.
- **E1b: exact minimax consistency when the adversary picks labels and values (values
  $0..2$) under discrepancy $\le D$.** $D=0$ gives 1.000 for every $n\le5$ (an engine sanity
  check). For $n\in\{3,4,5\}$, $D\ge1$ gives 1.5 to 2.0. So 1-consistency is already lost at
  $D=1$.
- **E2: the deterministic Theorem B adversary at $n=2^{16}$, $s=64..65536$.** The ratio
  $\text{cost}/(\hat c\sqrt s)$ stays in $[0.25,0.42]$ for Hier($D=s$, $r=n$) and in
  $[0.67,1.0]$ for Spill, which is $\Theta(\sqrt s)$ as Theorem B predicts. The adversary
  switched to all-0 or all-1 in almost every run.
- **E3: $n=2^{16}$, perfect predicted order (so $\hat c=c_{\rm opt}$), robustness checked on
  random values.**
  - **Hier tracks the bound.** Its consistency stays within $2.6\times$ the bound
    column $n/r+\sqrt D\lg(n/D)$ in every row. For example, at $r=n$: shift with $D=16$
    gives 112 against 53; with $D=4096$ it gives 656 against 321.
  - **Hier's robustness** stays between $0.02r$ and $3.1r$.
  - **Spill is often better on benign collision patterns** (noise, bucket). On
    adversarial ones it degrades roughly like $D$ *[INFERENCE]*: shift 4096 gives 4653, and farpile gives 511 at
    $D=256$ and 7681 at $D=4096$.
- **E4:** Lemma 1 and $D=$displacement hold exhaustively for $n\le7$.

**Simulation caveat.** In E3, ${\rm Alg}_0$ is a known-range bucket algorithm with leftover
recursion, and each instance's range is supplied by an oracle. In E2 every instance is
given $[0,1]$. This affects constants only. The theorems use the unknown-range algorithm.

## 6. Unproven or open

- **The $\log(n/D)$ gap** between Theorems B and C. Each tree level costs
  $\sqrt D\,\hat c$, and I found neither a level-free routing nor an
  $\Omega(\sqrt D\log(n/D))$ adversary.
- **Unknown $D$.** The layout is fixed in advance, and a doubling strategy over $D$ is not
  obvious.
- **Known non-identity count models.** Suppose the algorithm knows a nondecreasing $G$
  with $|F-G|\le D$ instead of $G(x)=x$. *[INFERENCE, not proved]* Theorem C then holds
  with blocks taken at $G$-quantiles, as long as $G$ has no jump larger than $m$. Example:
  labels $\lceil p/2\rceil$ have $D=n/2$ against $G(x)=x$, but $D=0$ against $G(x)=2x$.
- **Bounded multiplicity alone** (at most $\mu$ items per label, with $D$ large) is
  undecided. The adversary of Theorem B needs large multiplicities.
- **Metric TSP.** Replacing ${\rm Alg}_0$ with Bertram's algorithm and ranges with diameters
  should extend Theorem C. Theorem B transfers as stated, since the line is a special case.
  *[INFERENCE]*

## Final verdict

**PARTIAL / NEW (modest).**
- **The negative answer.** It holds under the order-based comparator extension: the
  tradeoff fails for $r=\omega(\sqrt n)$, and $\Omega(\sqrt D)$ consistency is forced. It is
  an easy corollary of the ESA 2024 randomized lower bound, so it is not a new
  phenomenon.
- **The candidate new result is Theorem C.** It is the $D$-parameterized upper bound
  $O(\min\{\sqrt n,\,n/r+\sqrt D\log\frac n{D+1}\})$-consistency with $O(r)$-robustness,
  and it is tight up to $\log(n/D)$. Confidence it is correct: 0.85.
