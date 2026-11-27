# Theory track: graveyard tombstones in quotient filters

Status 2026-11-27. Author: TheoryHashing (agent). No one has reviewed the proofs.
Simulation: `cargo run --release --example hashing_sim` (`examples/hashing_sim.rs`, about 12 s
at n = 2^23).

## Verdict

**KNOWN for the question as posed. Two small side results, labeled SIMPLER ALGORITHM, with
low novelty value.**

- O(x) expected cost per operation at load 1−1/x for a graveyard-style quotient filter
  follows directly from known work. A quotient filter's slot layout *is* ordered linear
  probing keyed by the quotient, so Bender–Kuszmaul–Kuszmaul (BKK) Theorem 3 applies to it
  unchanged ([arXiv 2107.01250](https://arxiv.org/abs/2107.01250), §8). ZombieHT already
  states and proves this for the RSQF layout (occupieds, runends, offsets), including a
  deamortized version: Chesetti–Shi–Phillips–Pandey, SIGMOD'25, Theorem 6 and §6
  ([PDF](https://users.cs.utah.edu/~jeffp/papers/zombieht.pdf)). ZombieHT spends one extra
  bit per slot on a tombstone bit vector. Dropping that bit is a one-line corollary: reserve
  one remainder value as the tombstone code. Metadata stays at the RSQF's 2 + 1/8 bits per
  slot, and ε grows by the factor 2^r/(2^r − 1) (§3, Corollary 1).
- Side result 1, a lower bound (Proposition 2, easy). With no offsets array, a quotient
  filter finds a run by walking back to an empty or unshifted slot, as in the classic 3-bit
  QF. Quaye–Taylor's Graveyard Filter ([arXiv 2502.20725](https://arxiv.org/abs/2502.20725))
  is such a design. For such designs the walk costs Ω(x²) in expectation no matter where the
  tombstones go, because tombstones only add occupied slots. So that paper's design cannot
  reach O(x). The simulation measures slope 1.85–2.07.
- Side result 2, anchored tombstones (Theorem 3, sketch). In the graveyard state, tombstones
  never move. A tombstone can therefore store its own displacement in its unused remainder
  field and act as a navigation anchor. The tombstone is coded with the bit pattern
  (continuation = 1, shifted = 0), which can never occur in a classic QF. The result is a
  classic 3-bit QF with no offsets, no rank/select, unchanged ε and zero extra bits, and
  O(x) expected cost per operation when 2^{r−1} ≥ C·x·log x. The simulation shows slope
  1.01 with r = 12, and the predicted breakdown with r = 8 at x ≥ 64. This saves no space
  compared with Corollary 1 (3 bits vs 2.125 bits per slot). It only removes the offsets and
  rank/select machinery. I found no prior statement of it. The idea is small, and
  Quaye–Taylor's tombstones already carry run indices of 2q bits each, though they do not use
  them to navigate.

## 1. Choosing the gap

| Option | Assessment |
|---|---|
| (a) Interlinear probing, O(x log x) upper vs Ω(x√log x) lower | Krapivin–Kuszmaul–Wang, [arXiv 2607.17494](https://arxiv.org/abs/2607.17494), July 2026. Their lower bound is "the most technical result of the paper". It covers every stable strategy, and even any strategy whose cost counts the cyclic distance an element moves. A concurrent paper by Zamir ([arXiv 2607.16390](https://arxiv.org/abs/2607.16390)) gets O(x log³ x) and asks whether O(x) is possible. Two expert groups left a polylog gap a few months ago, so the odds of closing it here are very low. |
| (b) Graveyard tombstones in quotient filters | The target is precise: O(x) cost, succinct metadata. The mechanism, BKK §8, is known. **Chosen as more tractable.** The novelty check below then showed the main claim is already known. |

## 2. Model and known bounds

- **Quotient filter (QF).** n slots. Fingerprint f(u) = (q, r): a quotient q ∈ [n] and an
  r-bit remainder. Slot positions follow *ordered linear probing* (OLP) on hash q. Items are
  stored in quotient order, and item k sits at max(q_k, pos_{k−1} + 1). Remainders never
  affect positions. There are two metadata variants:
  - The classic QF ([Bender et al., VLDB'12](https://dl.acm.org/doi/10.14778/2350229.2350275))
    stores three bits per slot: occupied, continuation, shifted. It finds run q by walking
    back from slot q to the cluster start, then forward.
  - The RSQF/CQF ([Pandey et al., SIGMOD'17](https://dl.acm.org/doi/10.1145/3035918.3035963))
    stores occupieds, runends, and an offset per 64-slot block (2.125 bits per slot). It
    locates run q in O(1 + displacement/w) word operations.
- **Cost.** Slots touched, as in BKK. A BKK run is a maximal block of non-empty slots; the
  QF literature calls it a *cluster*.
- **Load.** 1−1/x counts elements only. Tombstones, written ✝, come on top.
- **Known bounds at load 1−1/x** (BKK; Knuth for the classic case):

  | Variant | Expected insert cost |
  |---|---|
  | OLP without tombstones (Robin Hood with backshift deletes) | Θ(x²) |
  | OLP with tombstones and rebuilds every n/polylog x | Θ̃(x) amortized |
  | OLP with tombstones and rebuilds every n/(2x) | Θ̃(x^{1.5}) amortized |
  | Graveyard: plant n/(2x) tombstones at hashes 2ix, rebuild every n/(4x) operations | O(x) for every operation, including insertion-only workloads (BKK Theorem 3) |

  Queries cost Θ(x) in all of these.
- **Filter-specific prior work.**
  - Quaye–Taylor 2025 (2502.20725) is experimental only. It uses a classic QF with walk-back
    and one extra tombstone bit. Its tombstones store the predecessor and successor run
    indices and are shifted to run ends. It lists offsets ("auxiliary structures") as future
    work.
  - ZombieHT (SIGMOD'25) implements graveyard and deamortized graveyard on the RSQF layout
    with a tombstone bit vector. Its Theorem 6 gives O(x) expected for every operation,
    including incremental rebuilds. Its §6.1 says that the QF with lossy fingerprints is the
    filter and the QF with invertible fingerprints is the hash table. The analysis depends
    only on the layout.

## 3. Novelty check (done first)

Queries covered "graveyard" + "quotient filter", tombstones in quotient or ordered filters at
high load, and 2025–2026 filter papers with deletions. Hits:

- the two papers above;
- Braverman–Kuszmaul, *Tight analyses of ordered and unordered linear probing*
  ([arXiv 2501.11582](https://arxiv.org/abs/2501.11582)), which sharpens the Θ̃ results;
- Adaptive QF ([arXiv 2405.10253](https://arxiv.org/abs/2405.10253)) and Aleph/InfiniFilter,
  which do not use graveyard tombstones.

Conclusion: the O(x) claim is known by composition. Spelled out:

**Layout equivalence.** Map each fingerprint (q, r) to an OLP key with hash q, and each ✝ in
run q to an OLP tombstone with hash q. Under this map, QF insert, delete and query match OLP
insert, delete and query step for step. The cost is the same, given RSQF offsets. Two points
need care:

1. A filter delete removes *some* copy of (q, r). The copies all have hash q, and the BKK
   lemmas (15–17) only count items hashed into intervals, so they do not depend on how ties
   among equal hashes are broken. I checked the proofs of Lemmas 16 and 17 in the PDF.
2. A primitive tombstone at a quotient with no elements creates a run made only of ✝, and
   occupied[q] = 1 now means "a run exists". Queries scan that run and find no match.

**Corollary 1 (zero-bit tombstones).** In an RSQF, reserve remainder value 0 as ✝ and draw
real remainders uniformly from [1, 2^r). Run graveyard as in BKK §8, or ZombieHT for the
deamortized form. At load 1−1/x, every operation costs O(x) expected time, including
amortized rebuilds. Metadata is the RSQF's 2.125 bits per slot. The false-positive rate
becomes ε·2^r/(2^r − 1), which corresponds to log₂(2^r/(2^r−1)) ≈ 1.44·2^{−r} bits per slot.
*Proof:* layout equivalence plus BKK Theorem 3. ✝ never matches a query remainder.
Rebuilding needs O(n) time and O(n/x) scratch slots (in place: plausible, not shown).
∎ Not new.

## 4. Proposition 2: offset-free walk-back costs Ω(x²) whatever the tombstones

In a classic QF, the walk-back from slot q stops at the first slot p ≤ q that is empty or
holds an unshifted item, meaning an item whose quotient equals p. This includes an unshifted
✝, which is generous to Quaye–Taylor.

**Claim.** Let the state be any OLP layout of m = (1−1/x)n i.i.d. uniform quotients, plus any
set of tombstones. Examples are the state right after a graveyard rebuild, or after an
insertion-only fill. Then for a uniform random q the expected walk-back is Ω(x²).

**Sketch.**

1. Let a_p be the number of items with quotient p, tombstones included. The backlog
   Q(p) = max(Q(p−1) − 1, 0) + a_p is the number of items with quotient ≤ p placed at
   position ≥ p.
2. Slot p is an anchor iff Q(p−1) ≤ 1. Lindley's recursion gives
   Q(p) ≥ Σ_{i=j}^{p}(a_i − 1) for every j ≤ p.
3. Extra tombstones only increase every a_i, so it suffices to drop them.
4. Poissonize: a_i is i.i.d. Poisson(1 − 1/x). De-Poissonizing costs a constant factor
   [standard].
5. Window W1 = [q − 2L, q − L) with L = x². There, Σ(a_i − 1) has mean −x and standard
   deviation ≈ x, so P[Σ ≥ 3x] ≥ c₀ > 0 by the CLT.
6. Window W2 = [q − L, q − L + L/8], independent of W1. By Kolmogorov's inequality its partial
   sums stay above their mean minus x with probability ≥ 1 − (L/8)/x² = 7/8. Their mean
   drift is at least −x/8.
7. Hence, with probability ≥ 7c₀/8, Q ≥ 3x − x/8 − x > 1 on all of W2. A query whose q lies
   just past W2 then walks back at least L/8 = x²/8.
8. Shift the windows to take expectation over q. E[walk] ≥ (7c₀/64)·x². ∎

Gaps: the de-Poissonization step is standard but not written out. The bound is proved for
the post-rebuild state only; mid-window states are covered by the simulation, not by proof.

Consequence: any offset-free QF whose anchors are only empty or unshifted slots pays Ω(x²)
per operation, with or without graveyard. Quaye–Taylor's design is in this class. Their
practical gains therefore come from cheaper shifting, not from the asymptotics. This is easy
and probably folklore; the RSQF offsets exist for this reason.

## 5. Theorem 3: anchored tombstones (offset-free, zero extra bits)

**Encoding.** In a classic QF, the bit pattern (continuation = 1, shifted = 0) cannot occur.
A continuation follows its run's start, which sits at or after the quotient, so a
continuation is always shifted. Use that pattern as the code for ✝. The occupied bit keeps
its meaning, which concerns slot p as a canonical slot. The r-bit remainder field of ✝ holds:

- 1 bit: does ✝ start its run? (the continuation bit was consumed by the code);
- r − 1 bits: its displacement d = pos − q_✝ if d ≤ 2^{r−1} − 2, else an overflow marker.

**Lemma A (tombstones never move).**
- An insertion shifts only the elements strictly between its insertion point and the first
  ✝ or empty slot, then consumes that ✝ or empty slot.
- A delete overwrites in place.
- Rebuilds rewrite everything, and they know every final position.

So a stored d stays exact until the next rebuild. (With ZombieHT's deamortized rebuild,
pushed tombstones are touched anyway, so their d can be rewritten at O(1) extra cost
[INFERENCE].) ∎

**Navigation.** Scan outward from q in both directions until the first anchor. An anchor is
an empty slot, an unshifted element, or a ✝ with a stored d, which gives its quotient
q_a = a − d. From the anchor, count occupied bits between q_a and q, and step over that many
run starts toward run q; run starts come from the continuation bits and the ✝ start-bits.
Cost: 2·dist + |q − q_a| + |a − T(q)|, where T(q) is where run q starts or would be inserted.

**Theorem 3.** Use graveyard rebuilds (BKK §8), load 1−1/x, and 2^{r−1} ≥ C·x·log x for a
large enough constant C. Then query, insert and delete each cost O(x) expected, plus O(x)
amortized for rebuilds. Metadata is exactly the classic 3 bits per slot and ε is unchanged:
✝ is coded in the metadata, so it never matches a remainder.

**Sketch.** Fix q and any time in the window.

1. Let j₀ < q ≤ j₁ be the nearest surviving primitive tombstones' quotients. The proof of
   BKK Lemma 17 never uses that q belongs to an insertion; it counts only window insertions
   hashed into (j₀, j₁). It gives Pr[j₁ − j₀ ≥ s·x] ≤ e^{−Ω(s)}.
2. The placement error of the ✝ at j₁ (position minus quotient), the displacement T(q) − q,
   and the d of every ✝ the scan can meet are all bounded by the run-maximum β from the
   proof of BKK Lemma 16: Pr[β ≥ s·x] ≤ e^{−Ω(s)}. This uses BKK Lemma 15 on the item
   counts of intervals around q.
3. If that ✝ has not overflowed, the scan stops within (j₁ − q) + β steps, and every term of
   the cost is O(j₁ − j₀ + β). So the expected cost is O(x).
4. Overflow at the ✝ needs β ≥ 2^{r−1} − 2, which has probability
   ≤ e^{−Ω(2^{r−1}/x)} ≤ x^{−2} under the condition on r.
5. On that bad event, fall back to the classic walk. Cauchy–Schwarz bounds the extra cost by
   sqrt(E[walk²]·x^{−2}) = O(x), **assuming E[walk²] = O(x⁴)** in the graveyard state.
   [Unproven here: standard for plain linear probing, where the cluster tail is
   exp(−Θ(L/x²)), but not checked for the graveyard state.]
6. An insertion adds the BKK shift cost, O(x) by BKK Lemmas 16 and 17.
7. A delete costs one navigation plus writing d, which is known because navigation found the
   position.
8. A rebuild is one merge pass, O(n). ∎ (modulo the marked assumption)

Compared with Corollary 1 there is no space gain: 3 bits per slot versus 2.125. The value of
Theorem 3 is that it reaches O(x) in the classic QF's own bit budget, with no offsets, no
rank/select and no reserved remainder.

## 6. Simulation

`examples/hashing_sim.rs` simulates slots only, with quotients. Setup: n = 2^23, hovering
workload (alternate random delete and fresh insert) at load 1−1/x, 3 measured windows of
n/(4x) operations after one warm-up window. Mean slots touched:

**A, graveyard (BKK §8):**

| x | ins | qry | classic walk | anch r=8 | anch r=12 | anch ∞ | true load | ✝ disp/x mean, p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 6.2 | 4.6 | 45.8 | 9.8 | 9.8 | 9.8 | .885 | 0.58, 3.5 |
| 16 | 30.8 | 16.6 | 964.7 | 49.6 | 49.6 | 49.6 | .970 | 0.87, 4.3 |
| 32 | 64.3 | 31.8 | 3768 | 103.5 | 103.2 | 103.2 | .985 | 0.90, 4.3 |
| 64 | 134.2 | 65.6 | 16671 | 399.0 | 218.1 | 218.1 | .992 | 0.96, 4.3 (1.4% > 254) |
| 128 | 253.4 | 110.1 | 45415 | 3275 | 407.4 | 407.4 | .996 | 0.84, 3.6 (9.4% > 254) |

Slopes of log cost against log x, x = 16..128: ins 1.01, qry 0.91, classic 1.85, anch r=12
1.01, anch r=8 2.01.

The baselines, same columns:

| x | B: ✝, no planting, ins | B: classic | C: backshift, ins | C: classic |
|---:|---:|---:|---:|---:|
| 16 | 94.3 | 252.5 | 127.4 | 230.9 |
| 64 | 1051.5 | 4243.5 | 2056.5 | 4014.9 |
| 128 | 2974.0 | 14610 | 7020.2 | 14026 |

Slopes: B ins 1.66, consistent with BKK's Θ̃(x^{1.5}) at small rebuild windows; C ins 1.93,
consistent with Θ(x²); classic walk 1.95–1.97 in both.

What the runs support:

- BKK on the QF layout: insertion ≈ 2x and queries ≈ x under graveyard.
- Proposition 2: walk-back is quadratic and, under graveyard, about 3× worse than without
  tombstones, because tombstones raise the true load.
- Theorem 3: anchored navigation is linear (≈ 3.2x) as long as the stored displacement fits.
  The r = 8 breakdown at x ≥ 64 lines up with the measured tail of ✝ displacement
  (p99 ≈ 4.3x, so 2^{r−1} must exceed a few multiples of x·log x).
- Caveat: at x = 128, n/x² = 512 clusters, so the classic-walk numbers are noisy there.

## 7. What would be new, if pursued

- Proving the marked second-moment assumption, which would make Theorem 3 complete.
- Whether r = log₂ x + O(1) suffices, given a smarter overflow fallback such as chaining to
  the next anchor instead of the classic walk.
- Whether metadata below 2 bits per slot is compatible with O(x), which would be a real
  space question. Neither Corollary 1 nor Theorem 3 touches it.
