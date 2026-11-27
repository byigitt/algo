# Derandomizing BDP's $\tilde O(n+t\sqrt{p_{\max}})$ 0-1 knapsack: a profit-free reduction, a deterministic $\hat O(n+t\sqrt{p_{\max}}\,\kappa^{4/17})$ bound, and the obstruction

**Verdict: PARTIAL.** I did not derandomize $\tilde O(n+t\sqrt{p_{\max}})$. What this note proves (revised after a hostile review; changes listed in §8):

1. **Profit-free reduction (Theorem A).** Profit balancing is not the obstacle. Lemma 0, a re-proved version of BDP's balancing claim, produces a ratio-balanced medium instance. On that instance, weight windows already imply profit windows (Lemma 1, the Lipschitz lemma). The whole derandomization therefore reduces to one object: a deterministic *weight-only* splitter tree whose relative precision at level $\ell$ is $\kappa_\ell^{-1/3}$. That precision is weaker than the $\kappa_\ell^{-1/2}$ a random partition delivers.
2. **A new deterministic bound (Theorem B).** Chan-style canonical halvers with *polynomial* quality give
   $$\hat O\bigl(n+t\sqrt{p_{\max}}\cdot\kappa^{4/17}\bigr)\quad\text{deterministically},\qquad \kappa=t'/w^{*}\le t ,$$
   where $w^{*}$ is the largest weight in the medium instance and $t'$ is its target. The bound is never worse than the derandomized $\hat O(n+t\sqrt{OPT})$ of Jin–Park–Saha–Xu, and on the medium instance it is a factor $\kappa^{9/34}$ smaller. Worst case over $w$, it is $\hat O(n+t^{21/17}\sqrt{p_{\max}})$.
3. **Obstruction (§6).** Canonical-witness halvers reach precision $\varepsilon$ only with pieces of $b\approx\varepsilon^{-2}$ items. The canonical family then has $\Theta(b^2w)$ $(I,i,y)$-cells, so reaching precision $\kappa^{-1/3}$ at the root costs $\Omega(t^2/w)$. Full derandomization along this route needs either (a) canonical families of size $\kappa^{o(1)}$ per node or (b) a splitter whose errors cancel across pieces. A round-robin splitter in profit-to-weight-ratio order is explicitly broken. No construction I know avoids "poly($\kappa$) canonical sets or the unknown Pareto frontier". That is the stop condition, and it is met for full $\tilde O(n+t\sqrt{p_{\max}})$.

**Confidence in Theorem B: ≈60%.** The arithmetic and the exponent $4/17$ were independently re-derived in the review. Theorem B still depends on three steps that are argued here but not written out at full paper rigour:

- (i) Lemma D, the deterministic BDP Thm 12/32 (only sketched with cost accounting in §3);
- (ii) Lemma W, deterministic witness recovery for bounded monotone max-plus convolution (a standard Alon–Naor argument, sketched only);
- (iii) Lemma 0, the re-proved balancing window. Its proof is complete, but it is new and has been checked only by me and by E6.

Everything marked **[UNPROVEN]** or **[INFERENCE]** is exactly that.

---

## 1. Openness re-check (2026-11-27)

- **Source.** Chan, *Derandomizing Pseudopolynomial Algorithms for Subset Sum*, [arXiv 2601.01390](https://arxiv.org/abs/2601.01390), §4. Chan names "[CLMZ24b] and Bringmann, Dürr, and Polak's knapsack algorithm [BDP24]. We leave the question of their derandomization to future work (these algorithms have other components that may pose additional challenges to derandomize)."
- **Jin–Park–Saha–Xu,** *Deterministic Monotone Min-Plus Product and Convolution*, [arXiv 2605.07150](https://arxiv.org/abs/2605.07150) (ICALP 2026), §1, remark under Table 3: "For 0-1 Knapsack, the randomized $\tilde O(n+W\sqrt{OPT})$ bound follows from [BDP24, Theorem 12]. We state this bound, rather than their stronger $\tilde O(n+W\sqrt{p_{\max}})$ bound, because it is the one to which our derandomization applies." Their Theorem 1.3 gives deterministic $\hat O(n^{1+\mu/2})$ bounded monotone min-plus convolution; $\hat O$ hides $n^{o(1)}$.
- **Forward citations.** OpenAlex `cites:W4394673521` (BDP, 14 works) and `cites:` of JPSX (8 works) and Chan (2 works) were all screened. Nothing derandomizes the $t\sqrt{p_{\max}}$ bound. The works found are:
  - bounded knapsack in truly subquadratic time (2611.15792; randomized);
  - *Simpler Algorithms for Knapsack…* (2609.37449; **deterministic** $O(N+W^2\log^3 W)$);
  - deterministic truly-subquadratic 3SUM and truly-subcubic APSP (2610.06783);
  - FPTAS, Pareto-sum, and counting-knapsack papers.

  An arXiv full-text query for "knapsack AND deterministic" sorted by date (through 2026-11-24) found nothing further. **Still open.**

## 2. Model and what counts as an answer

**Instance.** $n$ items with integers $w_i\in[1,w_{\max}]$, $p_i\ge1$, and capacity $t$. The profile is $P_J[k]=\max\{p(S):S\subseteq J,\ w(S)\le k\}$. The goal is $OPT=P_I[t]$ (and a solution) using a **deterministic** algorithm. Time is in the word-RAM.

- $\tilde O$ hides $\mathrm{polylog}(n\,t\,p_{\max})$.
- $\hat O$ additionally hides $(t\,p_{\max})^{o(1)}$, which is the JPSX overhead. A strict $\tilde O$ match is a separate question.

**Full answer.** Deterministic $\hat O(n+t\sqrt{p_{\max}})$ (or $\tilde O$).

Following BDP, a **breakpoint** is a $k$ with $P_I[k-1]<P_I[k]$. A **Pareto witness** for $k$ is any $x$ with $w(x)=k$ and $p(x)=P_I[k]$. Two sets are **equivalent** if they have equal weight and equal profit.

> **Fact 0** (BDP Lemma 14 + breakpoint). Let $x$ be a Pareto witness and let $J$ be a set of items. Replace $x\cap J$ by any $y\subseteq J$ with $w(y)\le w(x\cap J)$ and $p(y)\ge p(x\cap J)$. The result is a Pareto witness of the same breakpoint, and $w(y)=w(x\cap J)$, $p(y)=p(x\cap J)$.
>
> The same holds for simultaneous replacements in disjoint item sets $J_1,J_2,\dots$. Total weight is $\le$ and total profit is $\ge$. The breakpoint property forces equality of both totals, hence of every piece.

## 3. Where the randomness is in BDP

BDP's Theorem 1 is the composition of:

- (R1) the reduction to a ratio-balanced instance (BDP §4, Lemma 9);
- (R2) Algorithm 1 on balanced instances: a random partition into $2^q\approx t/w_{\max}$ groups, leaf profiles via BDP Thm 12, then a binary tree of max-plus convolutions restricted to weight windows $W^\ell$ **and profit windows** $P^\ell$.

The oracles are bounded monotone max-plus convolution (BDP Thm 7) and BDP Thm 12/32. Thm 12/32 is Bringmann–Cassis with random splitting plus color coding.

| component | deterministic replacement |
|---|---|
| bounded monotone max-plus convolution, length $L$, value range $M$ | JPSX Thm 1.3 (plus BDP Thm 8 for one-monotone): $\hat O(L\sqrt M)$ |
| BDP Thm 12/32 ($P_I[0..t;0..v]$ in $\tilde O(n+t\sqrt v)$, and the swapped version) | **Lemma D** below (sketch). The JPSX remark asserts only the $W\cdot OPT^\alpha$ consequence, so it is not enough by itself. |
| (R1) Lemma 9 | **replaced by Lemma 0** below. BDP's window $\pm11w_{\max}$ is in terms of the *original* $w_{\max}$, and their dummy-item patch breaks ratio balance. |
| (R2) random partition into $2^q$ groups | **open: this note** |

**Lemma D (deterministic BDP Thm 12/32) [sketch; full rigour UNPROVEN].** $P_I[0..t;0..v]$ can be computed deterministically in $\hat O(n+t\sqrt v)$. Symmetrically, $W_I[0..v;0..t]$ (minimum weight for profit $\ge k$) in $\hat O(n+v\sqrt t)$.

*Sketch.* Follow BDP App. C. Fix one group $G_{a,\beta}$, with weights in $[2^{a-1},2^a)$ and profits in $[2^{\beta-1},2^\beta)$. Every relevant $x$ uses at most $z=\lceil\min(t/2^{a-1},v/2^{\beta-1})\rceil$ of its items. BDP split $G_{a,\beta}$ at random into $z$ subgroups and then colour-code into $u^2$ buckets. Replace both steps by Chan's recursion (his Lemma 2.6) with his 2D P-MAX halvers (his App. A): $(k,k/\log k)$-halvers applied until the cardinality bound is polylog, followed by the 2D Koiliaris–Xu base case. Multisets use the aligned rank blocks of §5.1.

Every convolution involved is a bounded monotone max-plus convolution of "exact $i$ items, weight $\le y$" profiles:

- one halver, or one base case, costs $\hat O(2^a2^{\beta/2})$, and there are $\tilde O(z)$ of them;
- a recursion node with cardinality bound $k$ merges two profiles of length $k2^a$ and range $k2^\beta$, at cost $\hat O(k2^a\sqrt{k2^\beta})$;
- the merges are geometric, dominated by $k=z$: $\hat O(z2^a\sqrt{z2^\beta})\le\hat O(t\sqrt v)$, using $z2^a\lesssim t$ and $z2^\beta\lesssim v$;
- all halvers together cost $\hat O(z2^a2^{\beta/2})\le\hat O(t\sqrt v)$;
- the $O(\log t\log v)$ groups are combined by monotone convolutions.

The swapped version is the same with min-plus. The step not written out in full is the multiset/rank-block bookkeeping inside Chan's recursion.

### Lemma 0 (balancing window, re-proved)

Drop items with $w_i>t$. Sort by $p_i/w_i$, non-increasing with fixed ties. Let $P$ be the maximal fitting prefix and $\beta$ the first item that does not fit; if every item fits, the instance is trivial. Set $\rho:=p_\beta/w_\beta$. Define the good items $G=\{p_i/w_i>2\rho\}$, the bad items $B=\{p_i/w_i<\rho/2\}$, and the medium items $M$ as the rest, so $\beta\in M$. Let $w'=\max_{i\in G\cup M}w_i$ and let $w^*=\max_{i\in M}w_i\le w'$.

Items of $P$ have ratio $\ge\rho$, and items outside $P$ have ratio $\le\rho$. Therefore $G\subseteq P\subseteq G\cup M$. Also, the item of $G\cup M$ of weight $w'$ has $\rho w'\le 2p_{\max}$: a medium item has profit $\ge\rho w'/2$, and a good item has profit $>2\rho w'$.

> **Lemma 0.** Every optimal $Z$ satisfies:
> - (a) $w(P),w(Z)\in(t-w',t]$;
> - (b) $Z$ contains no bad item of weight $>2w'$;
> - (c) $w(\Delta_G)<4w'$, where $\Delta_G=G\setminus Z$;
> - (d) $w(\Delta_B)\le 2w'$, where $\Delta_B=B\cap Z$;
> - (e) $p(\Delta_G)<8p_{\max}$;
> - hence (f) $|w(Z\cap M)-w(P\cap M)|<7w'$.

*Proof.* We repeatedly use the slack $s=t-w(Z)\ge0$.

- **(a)** $w(P)>t-w_\beta\ge t-w'$. The set $P\cup\{\beta\}\subseteq G\cup M$ weighs more than $t$, so some $i\in(G\cup M)\setminus Z$ exists. If $s\ge w'$, adding $i$ would improve $Z$.
- **(b)** Suppose a bad $b\in Z$ has $w_b>2w'$. By (a), $w(P\setminus Z)\ge w(P)-w(Z)+w_b>w_b-w'$. Take items of $P\setminus Z$ (each $\le w'$) until their weight reaches $w_b-w'$; this set $\Delta^+$ has weight $<w_b$. Then $Z-b+\Delta^+$ is feasible and gains at least $\rho(w_b-w')-\rho w_b/2>0$. Contradiction. So every item of $P\cup Z$ weighs $\le W:=2w'$.
- **(c)** Suppose $w(\Delta_G)\ge2W$. Take $\Delta^+\subseteq\Delta_G$ with $w\in[2W,3W)$. We have $w(Z\setminus P)\ge w(\Delta^+)+w(Z)-w(P)\ge w(\Delta^+)-s$. Take $\Delta^-\subseteq Z\setminus P$ (each $\le W$, ratio $\le\rho$) until its weight reaches $w(\Delta^+)-s$; it weighs $<w(\Delta^+)+W$. Then $Z+\Delta^+-\Delta^-$ is feasible, and
  $$p(\Delta^+)>2\rho\,w(\Delta^+)\ge\rho\bigl(w(\Delta^+)+W\bigr)>p(\Delta^-).$$
  So $w(\Delta_G)<2W=4w'$.
- **(d)** Suppose $w(\Delta_B)>2w'$. Take $\Delta^-\subseteq\Delta_B$ with weight just above $2w'$. Then $w(P\setminus Z)>w(\Delta^-)-w'$. Take $\Delta^+\subseteq P\setminus Z$ until its weight reaches $w(\Delta^-)-w'$; it weighs $<w(\Delta^-)$. The swap gains at least $\rho(w(\Delta^-)-w')-\rho w(\Delta^-)/2>0$.
- **(e)** Suppose $p(\Delta_G)\ge8p_{\max}$. Take $\Delta^+\subseteq\Delta_G$ with $p\in[8p_{\max},9p_{\max})$, and take $\Delta^-$ exactly as in (c). Then
  $$p(\Delta^-)<\rho\bigl(w(\Delta^+)+W\bigr)<\tfrac12p(\Delta^+)+4p_{\max}\le p(\Delta^+),$$
  using $\rho W=2\rho w'\le4p_{\max}$.
- **(f)** $Z=(G\setminus\Delta_G)\cup(Z\cap M)\cup\Delta_B$ and $P=G\cup(P\cap M)$. So $|w(Z\cap M)-w(P\cap M)|\le|w(Z)-w(P)|+w(\Delta_G)+w(\Delta_B)<w'+4w'+2w'$. ∎

**Deterministic reduction.** Compute the following three things.

1. The bad part: $P_B[0..2w';\,0..2p_{\max}]$. Bad sets of weight $\le2w'$ have profit $<\rho w'\le2p_{\max}$. By Lemma D this costs $\hat O(n+w'\sqrt{p_{\max}})$.
2. The good part: for $d\le4w'$, the minimum profit of a subset of $G$ with weight $\ge d$, restricted to profit $<8p_{\max}$. This is the swapped Lemma D, at cost $\hat O(n+w'\sqrt{p_{\max}})$.
3. The medium part: $P_M$ on $T=[t'-7w',t'+7w']$, where $t'=w(P\cap M)$.

Combine the three by monotone max-plus convolutions of length $O(w')$. The value range of $P_M$ on $T$ is $\le\rho_{\max}(15w')\le60p_{\max}$ by Lemma 1. This costs $\hat O(w'\sqrt{p_{\max}})$. Since $w'\le t$, everything outside the medium tree costs $\hat O(n+t\sqrt{p_{\max}})$.

If $t'<28w'$, compute $P_M[0..t'+8w']$ directly by Lemma D, which costs $\hat O(n+w'\sqrt{\rho_{\max}w'})=\hat O(n+w'\sqrt{p_{\max}})$. Otherwise run the tree of §4–5 on $M$ with target $t'$ and root deviation allowance $7w'+w^*$. The allowance $w^*$ covers the breakpoint below $t'-7w'$.

Write $w=w^*$ for the medium maximum weight and $\rho_{\max}=\max_{i\in M}p_i/w_i\le4\rho_{\min}$. The item of weight $w$ has profit $\ge\rho_{\min}w$, so
$$\rho_{\max}\,w\le 4p_{\max},\qquad \rho_{\max}w'\le 2\rho w'\le 4p_{\max}.\tag{1}$$

## 4. Theorem A: the profit coordinate is free

**Lemma 1 (Lipschitz).** If every item of $J$ has $p_i\le\rho_{\max}w_i$ and $w_i\le w$, then for all $k,d\ge0$:
$$P_J[k+d]-P_J[k]\le\rho_{\max}(d+w).$$

*Proof.* Let $S$ attain $P_J[k+d]$. Remove items of $S$ one at a time until the removed weight is at least $w(S)-k$; if that never happens, remove all of $S$. The removed set $R$ has $w(R)<d+w$, because the last removed item weighs at most $w$. Then $w(S\setminus R)\le k$, so $P_J[k]\ge p(S)-p(R)\ge P_J[k+d]-\rho_{\max}(d+w)$. ∎

*(E1: the empirical maximum of $(P[k+d]-P[k])/(\rho_{\max}(d+w))$ over $2\cdot10^5$ random pairs is 0.87–0.93 on three instances. Half the samples range over all $d$, half over $d\le4w$.)*

**Windowed node computation.** Fix a binary partition tree of depth $q$ over $M$. Node $v$ at level $\ell$ has item set $I_v$ and target $m_\ell=t'/2^\ell$. Given a half-width $\delta_\ell$, let $W_v=[m_\ell-\delta_\ell,m_\ell+\delta_\ell]$ and $M_\ell=\lceil\rho_{\max}(2\delta_\ell+w)\rceil$. Compute
$$D_v=\mathrm{MaxConv}(C_{v'},C_{v''}),\qquad C_v=\mathrm{clip}(D_v):$$
restrict $D_v$ to indices in $W_v$, then delete the entries below $D_v[\max W_v]-M_\ell$. By monotonicity the deleted entries form a prefix. Call $x$ **$\delta$-good** for the tree if $|w(x\cap I_v)-m_\ell|\le\delta_\ell$ for every node $v$.

**Lemma 2.** Every computed entry is the profit of a real subset ($C_v\le P_{I_v}$ pointwise). Let $x$ be a Pareto witness that is $\delta$-good. Then $C_v[w(x\cap I_v)]=p(x\cap I_v)$ at every node; in particular $C_{\rm root}[w(x)]=P_I[w(x)]$. Each $C_v$ is monotone and has value range $\le M_\ell$.

*Proof.* Soundness is immediate. Induct bottom-up as in BDP Lemma 20. Suppose the children's entries for $x$ are exact. Then $D_v[k_v]\ge p(x\cap I_v)$ at $k_v=w(x\cap I_v)$, and Fact 0 gives equality, so $D_v[k_v]=P_{I_v}[k_v]$. The index $k_v\in W_v$ survives the index restriction by goodness. For the value cut, let $h=\max W_v$. By Lemma 1, $P_{I_v}[h]-P_{I_v}[k_v]\le\rho_{\max}(2\delta_\ell+w)$. Hence
$$D_v[k_v]=P_{I_v}[k_v]\ge P_{I_v}[h]-M_\ell\ge D_v[h]-M_\ell,$$
so $k_v$ survives the value cut too. The range bound holds because $\max C_v=D_v[h]$. ∎

BDP's correctness argument (Lemma 21) then goes through verbatim. That argument needs one $\delta$-good Pareto witness for every breakpoint of $P_M$ in $[t'-7w'-w,\ t'+7w']$ (Lemma 0), because breakpoints are at most $w$ apart. So **only weight balance is needed, not profit balance.**

**Cost of the merges.** A merge at level $\ell$ costs $\hat O(\delta_{\ell+1}\sqrt{\rho_{\max}\delta_{\ell+1}})$. Let
$$\delta_\ell=E_\ell m_\ell+(7w'+w)/2^\ell+O(w),\qquad \kappa_\ell=m_\ell/w .$$
The $E$-part of level $\ell$ costs, by (1),
$$2^\ell\cdot\hat O\bigl((E_\ell m_\ell)^{3/2}\sqrt{\rho_{\max}}\bigr)=\hat O\bigl(t\sqrt{p_{\max}}\cdot E_\ell^{3/2}\kappa_\ell^{1/2}\bigr).\tag{2}$$
The reduction-window part costs $\sum_\ell2^\ell(8w'/2^\ell)^{3/2}\sqrt{\rho_{\max}}=O(w'^{3/2}\sqrt{\rho_{\max}})=O(w'\sqrt{p_{\max}})$, using $\rho_{\max}w'\le4p_{\max}$ from (1). Since $w'\le t$, this is $O(t\sqrt{p_{\max}})$. This is exactly where BDP's original-$w_{\max}$ window would have been fatal, and Lemma 0 is what makes it harmless.

Leaves have $m_q=w\cdot\mathrm{polylog}$ and total relative deviation $\le1/2$. This uses $t'\ge28w'$; otherwise §3 computes $P_M$ directly. Each leaf profile up to weight $\tfrac32m_q$, with profits capped at $\rho_{\max}\tfrac32 m_q=\tilde O(p_{\max})$, costs $\hat O(|I_j|+w\sqrt{p_{\max}})$ by Lemma D. There are $2^q\le\kappa$ leaves, so the leaves cost $\hat O(n+t\sqrt{p_{\max}})$.

> **Theorem A (reduction).** Suppose that, for the medium instance, one can deterministically build a depth-$q$ partition tree ($2^q=\kappa/\mathrm{polylog}$) in which every relevant breakpoint has a Pareto witness that is $\delta$-good, with $\delta_\ell$ as above. Then, assuming Lemma D, 0-1 knapsack is solvable deterministically in
> $$\hat O\Bigl(n+t\sqrt{p_{\max}}\bigl(1+\textstyle\max_\ell E_\ell^{3/2}\kappa_\ell^{1/2}\bigr)+\text{(tree construction)}\Bigr).$$
> In particular, **full derandomization follows from any deterministic weight-only splitter with precision $E_\ell=\tilde O(\kappa_\ell^{-1/3})$ built in $\hat O(n+t\sqrt{p_{\max}})$ time.** A random partition gives the stronger $E_\ell=\tilde O(\kappa_\ell^{-1/2})$ (BDP Lemma 18, weight half only). Profit concentration is never used.

## 5. Theorem B: polynomial-quality canonical halvers

### 5.1 Weighted canonical halver

Work at one node with item set $X$, mass $m$, and $\kappa_v=m/w$. Prune every weight value $c$ to its $\lceil 2m/c\rceil$ most profitable items; relevant sets cannot use more (Fact 0 with equal-weight swaps). Weight class $a$ is $(2^{a-1},2^a]$.

**Canonical family $\mathcal C_b$** ($b$ a power of 2):

- For every class $a$, every dyadic value interval $I=(c,c+\ell]\subseteq(2^{a-1},2^a]$, every $1\le i\le b$ and every $y\in(ci,(c+\ell)i]$: one subset of $X\cap I$ with exactly $i$ items, weight $\le y$, and maximum profit. These are the $(I,i,y)$-cells, $O(b^2w\log w)$ sets of size $\le b$ per class.
- For every single weight value $c$ with $n_c$ items: the **aligned dyadic rank blocks** of size $\le b$ in profit-rank order. These are $O(n_c)$ sets of total size $O(n_c\log b)$.

**Lemma 3 (decomposition).** Let $x$ be a Pareto witness and $S=x\cap X$. Then $S$ can be replaced (Fact 0) by an equivalent $\hat S$ that is a disjoint union of $O\bigl((|S_a|/b+1)\log w\bigr)$ members of $\mathcal C_b$ inside each class $a$.

*Proof.* Follow Chan's Lemma 2.4, with the 2D modification of his Appendix A. Recursively split the class's value range into dyadic intervals until each holds $\le b$ points of $S_a$. A single-value interval can hold $j>b$ points. Those $j$ items are the top-$j$ profit ranks of that weight (Fact 0, equal-weight swaps; ties broken by a fixed order). The rank prefix $[1..j]$ is a union of $\lfloor j/b\rfloor$ aligned $b$-blocks and $\le\log b$ smaller aligned dyadic blocks, so each visited single-value leaf contributes $\le j/b+\log b$ pieces.

Each other piece $S\cap I$ with $i$ items is replaced by the canonical set for $(I,i,w(S\cap I))$. That set has weight $\le$ and profit $\ge$ the piece, so by Fact 0 all pieces are equivalent. The counting is Chan's: each dyadic level visits $O(|S_a|/b+1)$ intervals. The rank blocks add a $\log b$ factor to the "+1" term. ∎

**Lemma 4 (weighted discrepancy).** Let $\mathcal C$ be a family of subsets of $X$. In $O(\sum_{S\in\mathcal C}|S|+|X|)$ arithmetic operations one can compute a partition $X=X'\sqcup X''$ with
$$\Bigl|w(S\cap X')-\tfrac{w(S)}2\Bigr|\le\sqrt{2\textstyle\sum_{i\in S}w_i^2\ln(4|\mathcal C|^2)}\quad\text{for all }S\in\mathcal C.$$

*Proof.* Conditional expectations with the pessimistic estimator $\Phi=\sum_S2\cosh(\lambda_SD_S)\prod_{j\in S\text{ uncoloured}}\cosh(\lambda_Sw_j)$, where $D_S$ is the signed coloured weight and $\lambda_S=\sqrt{2\ln(2|\mathcal C|)/\sum_{i\in S}w_i^2}$. Initially $\Phi\le4|\mathcal C|^2$ because $\cosh z\le e^{z^2/2}$, and greedy colouring never increases $\Phi$. At the end, $e^{\lambda_S|D_S|}\le\Phi$. This is Raghavan's method, weighted; it is implemented as `color` in the example. ∎

Combine Lemmas 3 and 4 with $\sum_{i\in\text{piece}}w_i^2\le b\,4^a$ and $|S_a|\le w(S_a)/2^{a-1}$, and sum over $O(\log w)$ classes. For every relevant $S$ with $w(S)\le 2m$:
$$\Bigl|w(\hat S\cap X')-\tfrac{w(S)}2\Bigr|\le\varepsilon(b)\,m,\qquad \varepsilon(b)=\tilde O\bigl(b^{-1/2}+\sqrt b/\kappa_v\bigr)=\tilde O(b^{-1/2})\ \ (b\le\kappa_v).\tag{3}$$

### 5.2 Generating $\mathcal C_b$ deterministically

Define $Q_{I,i}[y]$ as the maximum profit of exactly $i$ items of $X\cap I$ with weight $\le y$. It is monotone in $y$ and lives on $y\in(ci,(c+\ell)i]$. Its values lie in $[0,2\rho_{\max}2^ab]$. Compute it bottom-up over the dyadic tree (the Koiliaris–Xu recursion Chan uses):
$$Q_{I,i}=\max_{i'+i''=i}Q_{I',i'}\oplus Q_{I'',i''}.$$

Each $\oplus$ is a bounded monotone max-plus convolution of length $\le\ell b$ and range $\le2\rho_{\max}2^ab$. By JPSX it costs $\hat O(\min\{(\ell b)^2,\ \ell b\sqrt{\rho_{\max}2^ab}\})$. One dyadic level has $2^a/\ell$ intervals and $b^2$ pairs $(i',i'')$, so it costs $\hat O(b^{3.5}2^{1.5a}\sqrt{\rho_{\max}})$. Summing over levels and classes and using (1):
$$G(b)=\hat O\bigl(b^{3.5}\,w\sqrt{p_{\max}}\bigr)\ \text{ per node}.\tag{4}$$
To list the sets one needs a witness per entry. **Lemma W** [standard, sketched; UNPROVEN in detail]: restrict the non-monotone side to Alon–Naor isolating index sets, using BDP Thm 8's one-monotone reduction, with restricted entries shifted by $M+1$ so the range stays bounded. This recovers witnesses of bounded monotone max-plus convolution deterministically with polylog overhead.

Listing then costs $O(b)$ per cell set. Lemma 4 costs $O(\sum_{S\in\mathcal C_b}|S|)=\tilde O(b^3w+n_v\log b)$. Pruning and reading the items costs $O(n_v\log)$. Summed over a level, $\sum_v n_v\le n$, so the rank blocks add only $O(n\log b)$ per level and $\tilde O(n)$ overall.

### 5.3 Parameter choice

Use halvers with parameter $b_\ell$ at level $\ell$, so $\varepsilon_\ell=\tilde O(b_\ell^{-1/2})$ by (3). A child's deviation is at most half its parent's plus the halver's error, $\mathrm{dev}_c\le\varepsilon_\ell m_\ell+\tfrac12\mathrm{dev}_v$. With $m_{\ell+1}=m_\ell/2$ this gives $E_{\ell+1}\le E_\ell+2\varepsilon_\ell$, hence
$$E_\ell\le E_0+2\textstyle\sum_{j<\ell}\varepsilon_j .$$
Here $E_0$ is the reduction allowance, already carried separately in $\delta_\ell$.

Choose $b_\ell=\lceil\kappa_\ell^{6/17}\rceil$, or $b_\ell=\mathrm{polylog}$ once $\kappa_\ell\le\mathrm{polylog}$. Then $\varepsilon_j=\tilde O(\kappa_j^{-3/17})$ grows geometrically with depth (ratio $2^{3/17}$), so $E_\ell=O(\varepsilon_\ell)$ with constant $\approx17$. That is $\le\tfrac12$ once the leaves are polylog-sized. Both cost terms at level $\ell$ are then equal:

- merges, by (2): $t\sqrt{p_{\max}}\,\varepsilon_\ell^{3/2}\kappa_\ell^{1/2}=t\sqrt{p_{\max}}\,\kappa_\ell^{4/17}$;
- halvers, by (4) times $2^\ell=\kappa/\kappa_\ell$ nodes: $t\sqrt{p_{\max}}\,b_\ell^{3.5}/\kappa_\ell=t\sqrt{p_{\max}}\,\kappa_\ell^{4/17}$;
- Lemma 4: $t\,b_\ell^3/\kappa_\ell+n\log b_\ell=t\,\kappa_\ell^{1/17}+\tilde O(n)$, which is dominated.

The exponent comes from balancing $b^{-3/4}\kappa^{1/2}=b^{3.5}/\kappa$, which gives $b=\kappa^{6/17}$.

Both terms decrease geometrically with depth. Adding the leaves, the reduction of §3, and the final reconstruction (BDP §3.3, $\tilde O(t)$ with witnesses):

> **Theorem B.** 0-1 knapsack can be solved **deterministically** in $\hat O\bigl(n+t\sqrt{p_{\max}}\,\kappa^{4/17}\bigr)$, where $\kappa=t'/w^*\le t$ comes from the medium instance of Lemma 0. It rests on Lemma 0 (proved), Lemma D (sketched) and Lemma W (sketched).
>
> **Corollaries.**
> - (a) $\hat O(n+t^{21/17}\sqrt{p_{\max}})$.
> - (b) The bound is never worse than deterministic $\hat O(n+t\sqrt{OPT})$. On the medium instance $p_{\max}\kappa\le 8\,OPT'$, so the gain is a factor $\kappa^{9/34}$.

**Novelty regime [INFERENCE, w.r.t. the bounds surveyed: BDP Table 1, JPSX Table 3, 2609.37449 (incl. its deterministic $n+p_{\max}^2$), 2610.06783].** Take the worst case over instances with given $(n,t,p_{\max})$ and $n\ge t$. Then Theorem B beats all of the following when $t^{14/17+\Omega(1)}\le p_{\max}\le t^{26/17-\Omega(1)}$:

- $n+w_{\max}^2$ and $n+p_{\max}^2$;
- $n+t\,p_{\max}$;
- $t\sqrt{OPT}\le t^{1.5}\sqrt{p_{\max}}$;
- $nt$;
- a deterministic $t^{2-\delta}$ with tiny $\delta$. That bound is my own inference: 2610.06783's deterministic APSP gives deterministic truly-subquadratic $(\min,+)$ convolution via the standard reduction, and Chan's Thm A.1 turns that into deterministic knapsack. 2610.06783 itself states that only its Unbounded Knapsack algorithm is deterministic.

I know of no deterministic bound below $t\sqrt{OPT}$ for ratio-balanced instances.

## 6. Obstruction to the full $\tilde O(n+t\sqrt{p_{\max}})$

1. **The real requirement is weight precision $\kappa_\ell^{-1/3}$ at the top levels.** The profit coordinate is free (Lemma 2). Polylog-quality halvers, which are what Chan and JPSX use, give $E=1/\mathrm{polylog}$, and then (2) at $\ell=0$ costs $t\sqrt{p_{\max}}\kappa^{1/2}\approx t\sqrt{OPT}$. Within this merge framework, $E_0\le\kappa^{-1/3}$ is necessary at the root: the root merge alone costs $(E_0t)^{3/2}\sqrt{\rho}$. This is a cost-accounting necessity for this framework, not a lower bound for all algorithms.
2. **Canonical-witness halvers are polynomially too expensive.**
   - The guarantee (3) adds per-piece discrepancies. Signs of different pieces can align, so precision $\varepsilon$ needs $b\gtrsim\varepsilon^{-2}$.
   - On instances with generic profits, every $(I,i,y)$ cell is a distinct canonical set, so the cells number $\Theta(b^2w)$ and Lemma 4 alone reads $\Theta(b^3w)$ items. E5 counts 277 cells for $b=2$ ($b^2w=256$) and 642 for $b=3$ ($576$). The rank blocks are extra and cost only $O(n)$.
   - At the root, $\varepsilon=\kappa^{-1/3}$ forces $b\ge\kappa^{2/3}$, i.e. $\Omega(\kappa^2w)=\Omega(t^2/w)$ work. That is $\le t\sqrt{p_{\max}}$ only when $\kappa\le\sqrt{p_{\max}}$.
   - The 2D generation (4) adds $b^{3.5}w\sqrt{p_{\max}}$, which is what produces $4/17$ rather than $0$.
   - **Conditional:** if 2D canonical generation could be done in the 1D cost $\tilde O(b^3w)$, the same scheme would give deterministic $\hat O(n+t\sqrt{p_{\max}}+t^2/w)$ **[INFERENCE from the same accounting]**.
3. **Order-based splitters fail; conjecture for the rest.** Round-robin in profit-to-weight-ratio order is broken by alternating heavy and light items. In E4, the windowed algorithm with this splitter is wrong even with full windows $[0,2m]$, and needs $c^\*=12$ (vs $c^\*\le3$ for random splitters). In E5, its level-1 imbalance is $7.30$ vs $\le2.02$ for random splitters. Local search (E3) also pushes both round-robin splitters above the random median. **Conjecture** (supported only by these experiments): every deterministic splitter achieving $E_\ell=\tilde O(\kappa_\ell^{-1/3})$ must use Pareto structure, i.e. canonical sets or the frontier itself.
4. **What a resolution needs.** Theorem A isolates one of two possible objects:
   - a deterministic family of $\kappa^{o(1)}$-size certificates per node that represents every relevant Pareto witness up to equivalence with *cancelling* errors; or
   - a splitter precision of $\kappa^{-1/3}$ obtained from structure other than canonical pieces, e.g. proximity. Greedy-prefix proximity gives $|x\triangle G|$ of weight $O(w\min(w,p_{\max}))$, which only helps at levels with $m_\ell\ge(w\min(w,p_{\max}))^{3/2}/\sqrt w$ **[INFERENCE; combining it with §5 is not worked out]**.

   I found neither. This matches the stop condition: every splitter I could make work either needs poly($\kappa$) canonical sets or the unknown Pareto frontier.

## 7. Experiments (`cargo run --release --example knapsack_derand_sim`)

| exp | setup | outcome |
|---|---|---|
| E1 | Lemma 1 on $n\in\{200,300,400\}$, all $d$ | max ratio 0.87–0.93 (bound 1) |
| E2 | exhaustive $n\le16$; best-equivalent imbalance / $\sqrt{m w}$ | all splitters 1.4–3.4 at these sizes; no separation (instances too small) |
| E3 | local search vs deterministic round-robin ($n=14$) | rr-ratio 1.56, rr-weight 1.70 vs random median 1.12–1.21; Chan $b\in\{2,3\}$: 0.83–0.88 |
| E4 | end-to-end windowed tree, **weight-only windows + Lipschitz clip**, vs Bellman | exact on all of $T$ for random splitters at $c^\*\in[1.5,3]$ and for rr-weight / Chan $b=2$ at $c^\*\le1.5$; cost 1.7–8.8× below full windows; one random split fails with full windows $[0,2m]$ (relative window 1 is not guaranteed); adversarial rr-ratio wrong even with full windows |
| E5 | one halver level, Bellman witness per breakpoint, family with rank blocks | random 0.23–2.02; Chan $b\le3$ 0.07–0.86; rr-ratio 7.30 on the adversarial instance; $(I,i,y)$ cells $\approx b^2w$ |
| E6 | **reduction window** (10 instances with light medium items, heavy good items $w'\approx100$–$400$, heavy bad items, plus a bad item of weight $t/2$) | no optimum contains a bad item heavier than $2w'$; $\lvert w(Z\cap M)-w(P\cap M)\rvert\le0.82w'$ (bound $7w'$); $w(\Delta_G)$, $w(\Delta_B)$, $p(\Delta_G)$ well inside (c)–(e); medium tree with allowance $7w'+w^*$ exact on all of $t'\pm7w'$ (random split, $c^\*\le3$) |

The experiments only support the formal statements: Lemmas 0 and 1, the sufficiency of weight-only windows, the family-size scaling, and the failure of naive deterministic splitters. E6 random instances never reach the old $\pm11w^*$ failure mode empirically, since the deviation stays $<w^*$; the fix is needed for provable correctness, not to match observed behaviour. Random instances at $\kappa\approx10^2$ are too small to show the $\kappa^{1/2}$ vs $\kappa^{1/3}$ asymptotics.

## 8. Revision log (after hostile review agent://ReviewKnapsack)

- **[P1] Reduction window.** BDP's window is $\pm11w_{\max}$ of the *original* instance, and their dummy-item fix breaks ratio balance. I replaced BDP Lemma 9 / Claim 27 with Lemma 0. It uses the break-item ratio, excludes bad items heavier than $2w'$, and gives a window of $\pm7w'$ with $w'=\max_{G\cup M}w$. The extra merge cost is $O(w'\sqrt{p_{\max}})$ because $\rho w'\le2p_{\max}$.
- **[P2] Rank blocks.** These are now aligned dyadic rank blocks, $O(n_c)$ sets of total size $O(n_c\log b)$. Lemma 4's extra cost is $\tilde O(n)$.
- **[P3] Citations and overclaims.**
  - The JPSX citation is replaced by the Lemma D sketch, with explicit cost accounting and the colour-coding step removed.
  - The deterministic $t^{2-\delta}$ is relabelled as an inference.
  - §6.3 is now a conjecture.
  - The error recursion is corrected to $E_{\ell+1}\le E_\ell+2\varepsilon_\ell$.
- **Simulation.** Added E6, the full-range E1, the rank blocks in the canonical family, and the reduction allowance in the windowed tree.

## References

- K. Bringmann, A. Dürr, A. Polak, *Even Faster Knapsack via Rectangular Monotone Min-Plus Convolution and Balancing*, ESA 2024, [arXiv 2404.05681](https://arxiv.org/abs/2404.05681) (Alg. 1, Lemmas 14–23, §4 Lemma 9, App. C).
- T. M. Chan, [arXiv 2601.01390](https://arxiv.org/abs/2601.01390) (Def. 2.2, Lemmas 2.3–2.6, App. A, §4).
- C. Jin, J. Park, B. Saha, Y. Xu, [arXiv 2605.07150](https://arxiv.org/abs/2605.07150) (Thm 1.3, Table 3 remark).
- *Simpler Algorithms for Knapsack, Subset Sum, and Min-Plus Convolution*, [arXiv 2609.37449](https://arxiv.org/abs/2609.37449) (deterministic $N+W^2$).
- *Truly Subquadratic 3SUM and Truly Subcubic APSP…*, [arXiv 2610.06783](https://arxiv.org/abs/2610.06783).
- P. Raghavan, *Probabilistic construction of deterministic algorithms*, JCSS 1988.
- N. Alon, M. Naor, *Derandomization, witnesses for Boolean matrix multiplication and construction of perfect hash functions*, Algorithmica 1996.
