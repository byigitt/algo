---
title: "Kolmogorov identity testing in O(log³(1/ε)) words"
date: 2026-11-27
status: draft — checked by three independent AI reviews; not yet checked by a human expert
---

# Kolmogorov identity testing in O(log³(1/ε)) words

**TL;DR.** Lebeda and Tětek (SOSA 2025) showed how to test, in one pass over a stream, whether
samples come from a known distribution under Kolmogorov distance, using the optimal
O(ε⁻² log(1/δ)) samples and O(log⁴(1/ε)) words of memory. Among their open problems they ask
whether the fourth power is inherent. Keeping their counters and schedule, shrinking the batches
from L³ to L² buckets, and changing the rejection rule gives **O(log³(1/ε)) words** with the
same sample complexity. We also explain where their extra logarithm comes from: we prove a hard
instance on which every bucket deviates by only O(ε/L), so any rule that tests buckets one at a
time must resolve ε/L. That this forces L³ counters per level rests on a Gaussian approximation
we measured but did not prove.

The main idea — estimate a prefix by summing dyadic counts and let their errors add in variance
— is classical in hierarchical range-query estimation (§6). What is new, as far as we can find,
is making it work inside Lebeda–Tětek's space-saving batched schedule.

Full proofs: [`docs/asymptotic/open_ks_memory.md`](../asymptotic/open_ks_memory.md).
Simulation: [`examples/ks_memory_sim.rs`](../../examples/ks_memory_sim.rs).

---

## 1. The problem

You know a reference distribution D\*, say the latency profile a service should have. A stream
of i.i.d. samples X₁, X₂, … arrives from an unknown D. With probability ≥ 1 − δ you must

- **accept** if D = D\*, and
- **reject** if the Kolmogorov distance d_K(D, D\*) = sup_x |F_D(x) − F_{D\*}(x)| is at least ε.

This is the one-sample Kolmogorov–Smirnov test, read once, with little memory.

| Approach | Samples | Working memory |
|---|---|---|
| Store the samples, sort, compute the KS statistic | O(ε⁻² log(1/δ)) | O(ε⁻²) words per run (majority vote over runs) |
| Quantile-sketch KS streaming, e.g. [Lall 2015](https://doi.org/10.1109/BigData.2015.7363746) | O(ε⁻²) | O(ε⁻¹ log(1/ε)) words with a Greenwald–Khanna sketch; Ω(1/ε) for any such approach |
| [Lebeda–Tětek, SOSA 2025](https://arxiv.org/abs/2410.22123) | O(ε⁻² log(1/δ)) | **O(log⁴(1/ε))** words |
| Lebeda–Tětek remark (§1, sketched) | O(ε⁻² polylog(1/ε)) | O(1) words |
| **This post** | O(ε⁻² log(1/δ)) | **O(log³(1/ε))** words |

The model is the paper's (§2). It is a word RAM, one pass. The space for representing D\* and its
quantiles is not counted: the paper assumes the needed Θ(1/ε) quantiles "are either stored
efficiently or can be computed when necessary". A word holds a sample or a counter of size
O(ε⁻² + log(1/δ)). Our scaled integers are O(ε⁻² log²(1/ε)), so each fits in O(1) such words.

Among the nine open problems in §5, under "Improve the space complexity", the paper asks:

> "The exponent in our algorithm is higher than one would perhaps hope. Is this inherent to the
> problem or can this be improved? Lower bounds would be especially interesting."

This post makes progress on the upper-bound side: the exponent drops from 4 to 3. Whether 3 is
inherent remains open.

## 2. How the Lebeda–Tětek tester works

Let L = ⌈log₂(1/ε)⌉ + 2. Cut the quantile axis of D\* into dyadic buckets: at level j there are
2^j buckets, each of D\*-mass 2^{−j}. Together they form a complete binary tree of depth L.

**Prefix decomposition.** For each grid point y_k = q_{k·2^{−L}}, 0 ≤ k < 2^L, the prefix
(−∞, y_k] is a disjoint union of at most one bucket per level, read off the binary digits of k.
So

  F_D(y_k) = Σ over the chain buckets of D(bucket).

If D is ε-far from D\*, some grid prefix is off by at least 3ε/4, because the grid spacing 2^{−L}
is at most ε/4.

**Counting schedule.** A level with 2^j buckets cannot keep 2^j counters. It counts its buckets in
batches of B consecutive buckets, giving each batch a fresh window of samples. All L levels run
in parallel on the same stream, and every level uses the same total number of samples
n = Θ(ε⁻²). Memory is about L·B counters.

**The paper's decision rule.** Estimate each bucket's mass from its counter. Reject if **any
single bucket** deviates from 2^{−j} by more than Δ = max(ε/j², ε/(lg(1/ε)+3))/20. That is about
ε/(20L) on the fine levels and looser on the coarse ones.

Why ε/L: a bad prefix is a sum of up to L chain buckets, so by the triangle inequality at least
one of them deviates by about ε/L. Estimating each bucket to ε/L, with a union bound over ~1/ε
buckets, needs batches of B ≈ L³. With L levels, that is **L⁴ words**.

## 3. What we changed: test prefix sums, not buckets

We keep the counters, the batches and the schedule. We shrink the batch to **B ≈ L²**
(L² ≤ B < 2L²) and replace the rule:

> Let e_v = (count of v)/(number of samples v was counted on) − 2^{−j(v)}. Reject if, for some
> grid point y_k, the **sum of e_v over the chain buckets of y_k** has absolute value ≥ ε/2.

In words: rebuild a CDF estimate from the multiscale counters and compute its KS statistic on the
4/ε ≤ 2^L < 8/ε grid points. We call this the path-sum tester (PST).

### Why it works

The chain buckets of one prefix are disjoint, so their count errors are non-positively
correlated, even though the levels share samples. So **their variances add**:

  Var(prefix error) ≲ L · ε²/(c·B).

The bucket-by-bucket rule effectively pays for the **standard deviations** adding up (triangle
inequality), which costs an extra factor of L in B. With variances adding, B ≈ L² suffices for
Bernstein's inequality plus a union bound over the grid points.

Two details matter:

1. **Soundness needs care with heavy buckets.** Under the alternative, a single fine bucket could
   carry far more than its 2^{−j} mass and blow up the variance. But every chain bucket is an
   interval between two grid points, so its mass is at most 2^{−j} + 2Δ\*, where Δ\* is the
   largest population grid deviation. With that bound, Chebyshev at the single worst grid point
   gives a constant error probability. No union bound is needed under the alternative.
2. **The maximum over 2^L prefixes must be computed online.** We cannot store all bucket errors.
   All levels sweep the quantile axis at the same speed, so a node finishes no earlier than its
   descendants. A small tree DP keeps, per node, the max and the min partial chain sum inside it:

   Mx(p) = max(Mx(left), e_left + Mx(right)),  Mn(p) = min(Mn(left), e_left + Mn(right)).

   When a level-j batch ends, its B nodes combine into B/2 parent pairs and are pushed up one
   level. At most B pairs are pending per level, so the extra state is O(L·B) = O(L³) words.

**Theorem A.** PST has sample complexity O(ε⁻² log(1/δ)) and two-sided error at most δ, using a
majority vote over independent copies as in the paper. Its working space is at most
(3L + 2)·B + O(1) = O(log³(1/ε)) words.

The sample cost is unchanged, and the counting procedure is the same with smaller batches. Only
the decision rule and the batch size differ.

## 4. Why the paper's rule (very likely) needs log⁴

Is the fourth logarithm just loose analysis? We believe not. We construct a distribution G at
Kolmogorov distance exactly ε from uniform whose deviation is spread thinly along one
root-to-leaf path of the dyadic tree. Every dyadic bucket, at every level, deviates by at most
3.2ε/(L − 5), for ε ≤ 1/16 (so L ≥ 6). This is Lemma 5: G = id + g, where g is a truncated
logarithmic cusp at a point y whose binary expansion has no three equal consecutive digits.

So any rule that rejects only when some single bucket deviates must resolve deviations of order
ε/L. With counters, that forces B = Ω(L³) per level, *if* the maximum of the null bucket noise
behaves like a Gaussian maximum. We measured that step but did not prove it. Our rule does not
have this problem, because the Θ(L) small deviations add up inside one prefix sum.

**Full stream simulation.** This uses actual sampling and counting, not a surrogate. Settings:

- n = 4/ε², with the same counters and samples for both rules.
- Both thresholds are set to the empirical 95th percentile of 400 null runs (100 for L = 12).
- The per-bucket statistic is max |e_v| / max(1/j², 1/L), the shape of the paper's threshold.
- Power is measured on 200 alternative runs (50 for L = 12).

| L | B | measured peak words | PST power, "trail" | per-bucket rule power, "trail" |
|---|---|---|---|---|
| 10 | 64 | 702 | 0.86 | 0.39 |
| 12 | 256 | 2814 | 0.90 | 0.10 |

"Measured peak words" counts counters plus pending values, not O(1) bookkeeping. On single-scale
alternatives (a "tent" bump and its boundary-aligned variant) the per-bucket rule wins at these
sizes: power 1.0 against PST's 0.77–0.90 in the two rows above. Our Gaussian-surrogate runs
suggest both rules scale as L² there, so that is a constant-factor gap.

**Gaussian surrogate.** Independent bucket errors, n = 64/ε², L ∈ {8, 10, …, 18}, and B on a
2^{1/4} grid. The smallest B reaching power 0.9:

- stays O(L²) for PST: B_min/L² ≤ 0.035 and never grows with L;
- grows like L³ for the per-bucket rule on the trail: B_min/L³ between 0.0027 and 0.0035.

## 5. What is not proved

- **No general lower bound.** We prove Ω(L³) only inside an idealized Gaussian model in which
  each dyadic node gives one independent observation. The argument is second-moment, in the
  style of [Arias-Castro, Candès, Helgason, Zeitouni 2008](https://doi.org/10.1214/07-AOS526).
  Real counters are coupled, since a parent's mass is the sum of its children's, and levels share
  samples. So this is evidence, not a lower bound. Algorithms that do not use dyadic counters at
  all are not ruled out, and whether o(log³) words is possible remains open.
- **The two-sample version** is another of the paper's open problems: both distributions unknown.
  It is not addressed here, because PST needs the reference quantiles.
- **Constants are not optimized.** The proof uses n = c/ε² with c ≈ 1.1·10⁵. One independent
  reviewer showed that c = 1280 suffices, by bounding the coarse levels with the
  Dvoretzky–Kiefer–Wolfowitz–Massart inequality. The stream simulations use n = 4/ε² and the
  Gaussian surrogate n = 64/ε².

## 6. Prior art, novelty, and how this was checked

**What this builds on.**

- **Lebeda and Tětek.** Our algorithm builds directly on their reference-quantile dyadic buckets,
  their binary prefix decomposition (their Lemma 3.1), and their batched sampling schedule.
- **Hierarchical range-query estimation.** Reconstructing prefix or range estimates from dyadic
  counts, with the errors of the component estimates adding in variance, is classical there:
  - Hay, Rastogi, Miklau and Suciu (2010, §4.2) answer ranges by summing a minimal cover of
    noisy hierarchical counts. Before their consistency post-processing, the independent
    node-noise variances add, so the range-query mean squared error is proportional to the
    number of selected nodes.
  - Qardaji, Yang and Li (2013) analyze this additive variance in detail, including the choice
    of branching factor.
  - Cormode, Kulkarni and Srivastava (2019) combine level-sampled frequency estimates into range
    and prefix estimates with additive variance accounting.
- **Dyadic range decomposition in streaming.** It appears in Gilbert, Kotidis, Muthukrishnan and
  Strauss (2002) and in Count-Min's range-query construction (Cormode and Muthukrishnan 2005,
  §4.3). q-digest (Shrivastava et al. 2004) instead stores a compressed dyadic hierarchy and
  answers ranges through differences of rank estimates. Its error is bounded compression error,
  and Count-Min's estimates for nonnegative frequencies have one-sided error. Neither uses the
  unbiased additive-variance analysis of the privacy examples above.

**What we claim is new.** These works use hierarchical counts, compressed summaries or per-level
sketches to answer range queries, and their guarantees concern privacy noise, sketching error or
compression error. Our contribution is to apply joint prefix testing inside Lebeda–Tětek's
batched streaming schedule:

- batches of Θ(log²(1/ε)) buckets suffice;
- soundness holds despite heavy buckets under the alternative;
- the maximum prefix discrepancy can be evaluated online in O(log³(1/ε)) words;
- all of this with optimal sample complexity.

**Openness.**

- arXiv:2410.22123 has a single version (29 Oct 2024).
- As of 2026-11-27, OpenAlex and Semantic Scholar list no works citing it, and Crossref reports
  zero citations of the SOSA DOI. We could not complete Google Scholar or DBLP citation checks:
  both blocked automated queries.
- Our searches found no O(log³)-word tester with O(ε⁻²) samples, before or after.
- Nearby results solve different problems:
  - Diakonikolas, Gouleakis, Kane and Rao (COLT 2019) study memory/sample trade-offs for total
    variation distance on discrete domains.
  - Berg, Ordentlich and Shayevitz (COLT 2022) study the memory a finite-state machine needs to
    test uniformity when samples are unlimited.
  - Quantile-sketch approaches need Ω(1/ε) space (Lebeda–Tětek §4).
  - The paper's sketched O(1)-space variant pays polylog(1/ε) extra factors in samples.

"Not found" is not proof of absence. A message to the paper's authors would settle priority
better than any search.

**Correctness checks.** Three independent AI reviews checked the proof. None found a fatal or
major mathematical issue:

1. **A Claude reviewer instance** re-derived the Bernstein exponents, the union bound and the
   soundness bound.
2. **A second, fresh Claude reviewer**, with no access to the first review, re-derived every lemma
   and constant from the original paper. Its checks:
   - an independent Python implementation of the online DP matched brute force over all 2^L
     prefixes for L = 3…9 and every power-of-two B, with zero mismatches;
   - Monte Carlo runs with the proof's own constants (ε = 2⁻¹⁰, L = 12, n = 2³⁷, 100 trials per
     case) gave no false positives and full power on five alternatives.

   Its self-reported confidence was 0.93.
3. **OpenAI Codex (GPT-6.2 Astra)**, a different model family, reviewed it on a separate machine.
   Its checks:
   - its own implementation matched brute force in all 96 tests over L = 6…9;
   - with the theorem's fixed threshold it saw no errors in 500 trials per case at c = 110,000.

   Codex's one substantive comment concerned the word-size convention for the δ-amplification
   counter. That is fixed by adopting the paper's convention, as stated in §1.

The repository's own simulation also checks the online DP against brute force: 25 runs with
L ∈ {6, 7, 8}, difference 0.

**How this was produced.** The result came out of an experiment with AI coding agents:

- Anthropic's Claude, run through the omp coding harness, surveyed recent open problems, picked
  this one, and wrote the proofs and the simulation.
- Two separate Claude instances reviewed the proof, as did OpenAI Codex (GPT-6.2 Astra).
- Codex also wrote unrelated performance code in the same repository.

No human expert has verified the proof yet. Corrections are very welcome, especially from the
paper's authors.

## 7. Takeaway

The Lebeda–Tětek tester already had the right structure. Its decision rule split a sum of L
non-positively correlated errors into L separate tests, and the triangle inequality made each test
pay for the whole sum. Testing the sums directly lets the errors add in variance, a classical idea
from hierarchical range queries, and in this batched schedule that saves one logarithm of memory
at no cost in samples.

## References

1. Christian Janos Lebeda, Jakub Tětek. *Testing Identity of Distributions under Kolmogorov
   Distance in Polylogarithmic Space.* SOSA 2025, pp. 54–64.
   [arXiv:2410.22123](https://arxiv.org/abs/2410.22123),
   [DOI 10.1137/1.9781611978315.4](https://doi.org/10.1137/1.9781611978315.4).
2. Michael Hay, Vibhor Rastogi, Gerome Miklau, Dan Suciu. *Boosting the Accuracy of
   Differentially Private Histograms Through Consistency.* Proceedings of the VLDB Endowment
   3(1):1021–1032, 2010. [DOI 10.14778/1920841.1920970](https://doi.org/10.14778/1920841.1920970),
   [arXiv:0904.0942](https://arxiv.org/abs/0904.0942).
3. Wahbeh Qardaji, Weining Yang, Ninghui Li. *Understanding Hierarchical Methods for
   Differentially Private Histograms.* Proceedings of the VLDB Endowment 6(14):1954–1965, 2013.
   [DOI 10.14778/2556549.2556576](https://doi.org/10.14778/2556549.2556576),
   [PDF](https://www.vldb.org/pvldb/vol6/p1954-qardaji.pdf).
4. Graham Cormode, Tejas Kulkarni, Divesh Srivastava. *Answering Range Queries Under Local
   Differential Privacy.* Proceedings of the VLDB Endowment 12(10):1126–1138, 2019.
   [DOI 10.14778/3339490.3339496](https://doi.org/10.14778/3339490.3339496),
   [PDF](https://www.vldb.org/pvldb/vol12/p1126-cormode.pdf).
5. Anna C. Gilbert, Yannis Kotidis, S. Muthukrishnan, Martin J. Strauss. *How to Summarize the
   Universe: Dynamic Maintenance of Quantiles.* VLDB 2002, pp. 454–465.
   [DOI 10.1016/B978-155860869-6/50047-0](https://doi.org/10.1016/B978-155860869-6/50047-0),
   [PDF](https://www.vldb.org/conf/2002/S13P02.pdf).
6. Nisheeth Shrivastava, Chiranjeeb Buragohain, Divyakant Agrawal, Subhash Suri. *Medians and
   Beyond: New Aggregation Techniques for Sensor Networks.* SenSys 2004, pp. 239–249.
   [DOI 10.1145/1031495.1031524](https://doi.org/10.1145/1031495.1031524),
   [arXiv:cs/0408039](https://arxiv.org/abs/cs/0408039).
7. Graham Cormode, S. Muthukrishnan. *An improved data stream summary: the count-min sketch and
   its applications.* Journal of Algorithms 55(1):58–75, 2005.
   [DOI 10.1016/j.jalgor.2003.12.001](https://doi.org/10.1016/j.jalgor.2003.12.001),
   [preprint PDF](https://www.cs.ox.ac.uk/people/graham.cormode/pubs/papers/cm-full.pdf).
8. Ilias Diakonikolas, Themis Gouleakis, Daniel M. Kane, Sankeerth Rao. *Communication and
   Memory Efficient Testing of Discrete Distributions.* COLT 2019, PMLR 99:1070–1106.
   [PDF](https://proceedings.mlr.press/v99/diakonikolas19a/diakonikolas19a.pdf).
9. Tomer Berg, Or Ordentlich, Ofer Shayevitz. *On The Memory Complexity of Uniformity Testing.*
   COLT 2022, PMLR 178:3506–3523. [arXiv:2206.09395](https://arxiv.org/abs/2206.09395).
10. Ery Arias-Castro, Emmanuel J. Candès, Hannes Helgason, Ofer Zeitouni. *Searching for a trail
    of evidence in a maze.* The Annals of Statistics 36(4):1726–1757, 2008.
    [DOI 10.1214/07-AOS526](https://doi.org/10.1214/07-AOS526),
    [arXiv:math/0701668](https://arxiv.org/abs/math/0701668).
11. Ashwin Lall. *Data streaming algorithms for the Kolmogorov-Smirnov test.* 2015 IEEE
    International Conference on Big Data (Big Data), pp. 95–104.
    [DOI 10.1109/BigData.2015.7363746](https://doi.org/10.1109/BigData.2015.7363746).
12. Pascal Massart. *The Tight Constant in the Dvoretzky–Kiefer–Wolfowitz Inequality.* Annals of
    Probability 18(3):1269–1283, 1990. [DOI 10.1214/aop/1176990746](https://doi.org/10.1214/aop/1176990746).
