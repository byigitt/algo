---
title: "Testing a distribution in O(log³(1/ε)) words: one decision rule instead of another"
date: 2026-11-27
status: draft — proofs checked by AI reviewers only, not yet by a human expert
---

# Testing a distribution in O(log³(1/ε)) words

**TL;DR.** Lebeda and Tětek (SOSA 2025) showed how to test whether a stream of samples comes
from a known distribution, under Kolmogorov distance, with the optimal O(ε⁻²) samples and only
O(log⁴(1/ε)) words of memory. They asked whether the fourth power is necessary. Keeping their
counters and schedule and changing only the rejection rule gives **O(log³(1/ε)) words** with
the same sample complexity. We also show why their rule cannot do better than log⁴: the extra
logarithm comes from testing buckets one at a time.

This post explains the problem, what we changed, why the change works, and what is still open.
Full proofs and simulation are in
[`docs/asymptotic/open_ks_memory.md`](../asymptotic/open_ks_memory.md) and
[`examples/ks_memory_sim.rs`](../../examples/ks_memory_sim.rs).

---

## 1. The problem

You know a reference distribution D\* (say, the latency profile your service should have). A
stream of i.i.d. samples X₁, X₂, … arrives from an unknown D. With probability ≥ 1 − δ you must

- **accept** if D = D\*, and
- **reject** if the Kolmogorov distance d_K(D, D\*) = sup_x |F_D(x) − F_{D\*}(x)| is at least ε.

This is the one-sample Kolmogorov–Smirnov test, but read once, with little memory.

What is known:

| Approach | Samples | Working memory |
|---|---|---|
| Store all samples, sort, compute the KS statistic | O(ε⁻²) | O(ε⁻²) words |
| Quantile-sketch KS streaming (e.g. [Lall 2015](https://personal.denison.edu/~lalla/papers/ks-stream.pdf)) | O(ε⁻²) | Ω(1/ε) words |
| [Lebeda–Tětek, SOSA 2025](https://arxiv.org/abs/2410.22123) | O(ε⁻² log(1/δ)) | **O(log⁴(1/ε))** words |
| Lebeda–Tětek remark | O(ε⁻² polylog(1/ε)) | O(1) words |
| **This post** | O(ε⁻² log(1/δ)) | **O(log³(1/ε))** words |

The model is the paper's (§2): word RAM, one pass, the reference quantiles q_x of D\* are free
oracle calls that are not charged to space. A word holds a sample or a counter of size
poly(1/ε).

The paper ends (§5) with:

> "The exponent in our algorithm is higher than one would perhaps hope. Is this inherent to the
> problem or can this be improved? Lower bounds would be especially interesting."

That is the question we answer, on the upper-bound side.

## 2. How the Lebeda–Tětek tester works

Let L = ⌈log₂(1/ε)⌉ + 2. Cut the quantile axis of D\* into dyadic buckets: at level j there are
2^j buckets, each of D\*-mass 2^{−j}. Together they form a complete binary tree of depth L.

Two facts drive everything.

**Prefix decomposition.** Every grid point y_k = q_{k·2^{−L}} has (−∞, y_k] equal to a disjoint
union of at most one bucket per level (read the binary digits of k). So

  F_D(y_k) = Σ over the chain buckets of D(bucket).

If D is ε-far from D\*, some grid prefix is off by ≥ 3ε/4 (the grid is finer than ε/4).

**Counting schedule.** A level with 2^j buckets cannot keep 2^j counters. Instead it counts
its buckets in batches of B consecutive buckets at a time, giving each batch a fresh window of
samples. All L levels run in parallel on the same stream, and every level uses the same total
number of samples n = Θ(ε⁻²). Memory is about L·B counters.

**The paper's decision rule.** Estimate each bucket's mass from its counter, and reject if **any
single bucket** deviates from 2^{−j} by more than about ε/L.

Why ε/L: a bad prefix is a sum of up to L chain buckets, so by the triangle inequality at least
one of them deviates by ε/L. To estimate one bucket to ε/L with a union bound over ~1/ε buckets,
each batch must be of size B ≈ L³. With L levels, that is **L⁴ words**.

## 3. What we changed: test prefix sums, not buckets

We keep the counters, the batches and the schedule. We shrink the batch to **B ≈ L²** and
replace the rule:

> Let e_v = (count of v)/(samples v was counted on) − 2^{−j(v)} be the error of bucket v.
> Reject if, for some grid point y_k, the **sum of e_v over the chain buckets of y_k** has
> absolute value ≥ ε/2.

In words: rebuild an estimated CDF from the multiscale counters and run the KS statistic on it,
restricted to the 2^L grid points. We call this the path-sum tester (PST).

### Why it works

The errors of the L chain buckets of one prefix are sums of independent per-sample terms; their
covariances are ≤ 0 (the buckets are disjoint). So **their variances add**:

  Var(prefix error) ≲ L · ε²/(c·B).

The bucket-by-bucket rule effectively pays for the **standard deviations** adding up (triangle
inequality), which costs an extra factor L in B. With variances adding, B ≈ L² is enough for
Bernstein's inequality plus a union bound over the 2^L ≈ 8/ε grid points.

Two details matter:

1. **Soundness needs a second look at heavy buckets.** Under the alternative, a single fine
   bucket could carry much more than its 2^{−j} mass and blow up the variance. But every chain
   bucket is an interval between two grid points, so its mass is at most 2^{−j} + 2Δ\*, where
   Δ\* is the largest grid deviation. Plugging that into Chebyshev gives a constant error bound.
2. **The maximum over 2^L prefixes must be computed online in O(L³) words.** We cannot store
   all bucket errors. But all levels sweep the quantile axis at the same speed, so a node
   finishes no earlier than all its descendants. A tiny tree DP keeps, per node, the max and
   min partial chain sum inside it:

   Mx(p) = max(Mx(left), e_left + Mx(right)),  Mn(p) = min(Mn(left), e_left + Mn(right)).

   When a level-j batch ends, its B nodes combine into B/2 parent pairs pushed up one level.
   At most B pairs are pending per level, so the extra state is O(L·B) = O(L³) words.

**Theorem A.** PST has sample complexity O(ε⁻² log(1/δ)), two-sided error ≤ δ (by majority
voting over independent copies, as in the paper), and working space at most
(3L + 2)·4L² + O(1) = O(log³(1/ε)) words.

The counting cost is unchanged. Only the decision rule and the batch size differ.

## 4. Why the paper's rule really needs log⁴

Is the fourth logarithm just loose analysis? No. We constructed a distribution G at Kolmogorov
distance exactly ε from uniform whose deviation is spread thinly along one root-to-leaf path of
the dyadic tree: every dyadic bucket, at every level, deviates by at most 3.2ε/(L − 5)
(Lemma 5; G = id + g with g a truncated logarithmic cusp at a point y whose binary expansion
has no three equal consecutive digits).

So any rule that rejects only when **some single bucket** deviates must resolve deviations of
order ε/L. With counters, that forces B = Ω(L³) per level, assuming the maximum of the null
bucket noise behaves like a Gaussian maximum — a step we measured but did not prove. Our rule
does not suffer, because the Θ(L) small deviations add up inside one prefix sum.

Simulation on real streams (n = 4/ε², same counters and samples for both rules, thresholds
calibrated to 5% false-positive rate):

| L | B | measured words | PST power on the hard "trail" | per-bucket rule power on "trail" |
|---|---|---|---|---|
| 10 | 64 | 702 | 0.86 | 0.39 |
| 12 | 256 | 2814 | 0.90 | 0.10 |

In a Gaussian surrogate over L = 8…18, the smallest B reaching power 0.9 grows like L² for PST
(B_min/L² flat, ≤ 0.035) and like L³ for the per-bucket rule on the trail (B_min/L³ flat at
≈ 0.0033).

## 5. What is not proved

- **No general lower bound.** We prove Ω(L³) only inside an idealized Gaussian model in which
  each dyadic node gives one independent observation (a second-moment argument in the style of
  [Arias-Castro, Candès, Helgason, Zeitouni 2008](https://arxiv.org/abs/math/0701668)). Real
  counters are coupled (a parent's mass is the sum of its children's) and levels share samples,
  so this is evidence, not a lower bound. Algorithms that do not use dyadic counters at all are
  not ruled out; whether o(log³) words is possible remains open.
- **Two-sample version** (the paper's other open question: both distributions unknown) is not
  addressed. PST needs the reference quantiles.
- **Constants** are not optimized (c ≈ 1.1·10⁵ in the proof; the simulations work at n = 4/ε²).

## 6. Novelty and how this was checked

- **Openness.** arXiv:2410.22123 has a single version (Oct 2024). OpenAlex and Semantic Scholar
  list no citing works as of 2026-11-27. A literature search found no O(log³)-word tester with
  O(ε⁻²) samples, before or after. Nearby results solve different problems:
  [Diakonikolas–Gouleakis–Kane–Rao, COLT 2019](https://proceedings.mlr.press/v99/diakonikolas19a/diakonikolas19a.pdf)
  and [Berg–Ordentlich–Shayevitz, COLT 2022](https://arxiv.org/abs/2206.09395) study
  memory/sample trade-offs for total variation distance on discrete domains; quantile sketches
  need Ω(1/ε) space; the paper's own O(1)-space variant pays extra log factors in samples.
  "Not found" is not proof of absence.
- **Correctness.** The proof was checked by a separate adversarial review: it re-derived the
  Bernstein exponents, the union bound and the soundness bound, and brute-force checked that the
  online tree DP equals the maximum over all 2^L prefix sums for every 3 ≤ L ≤ 9. It found no
  fatal or major issues; its corrections (scope of the Gaussian-model claim, one constant) are
  applied. Confidence 0.85.
- **How this was produced.** The result came out of an experiment in which AI coding agents
  (Anthropic Claude via omp, and OpenAI Codex with GPT-6.2 Astra) surveyed recent open problems,
  attempted them, and reviewed each other's work. Every proof step is in the write-up, but no
  human expert has verified it yet. Corrections are very welcome — especially from the paper's
  authors.

## 7. Takeaway

The structure of the Lebeda–Tětek tester was already right. Its decision rule turned a sum of L
independent errors into L separate tests, and the triangle inequality made each test pay for
the whole sum. Testing the sums directly lets the errors add in variance, which saves one
logarithm of memory at no cost in samples.

## References

1. Christian Janos Lebeda, Jakub Tětek.
   *Testing Identity of Distributions under Kolmogorov Distance in Polylogarithmic Space.*
   SOSA 2025. [arXiv:2410.22123](https://arxiv.org/abs/2410.22123),
   [DOI 10.1137/1.9781611978315.4](https://doi.org/10.1137/1.9781611978315.4).
2. Ilias Diakonikolas, Themis Gouleakis, Daniel Kane, Sankeerth Rao. *Communication and Memory
   Efficient Testing of Discrete Distributions.* COLT 2019.
   [PMLR](https://proceedings.mlr.press/v99/diakonikolas19a/diakonikolas19a.pdf).
3. Tomer Berg, Or Ordentlich, Ofer Shayevitz. *On The Memory Complexity of Uniformity Testing.*
   COLT 2022. [arXiv:2206.09395](https://arxiv.org/abs/2206.09395).
4. Ery Arias-Castro, Emmanuel Candès, Hannes Helgason, Ofer Zeitouni. *Searching for a trail of
   evidence in a maze.* Annals of Statistics 2008.
   [arXiv:math/0701668](https://arxiv.org/abs/math/0701668).
5. Ashwin Lall. *Data Streaming Algorithms for the Kolmogorov–Smirnov Test.* IEEE Big Data 2015,
   pp. 95–104. [PDF](https://personal.denison.edu/~lalla/papers/ks-stream.pdf).
