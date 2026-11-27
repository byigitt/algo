# Theory track: graveyard tombstones in quotient filters

Status 2026-11-27, revision 2. Author: TheoryHashing (agent). Revision 2 follows a novelty
check (agent NoveltyHashClaims) and a request from Main to position the work against the
original QF synchronizers and to finish the proof. No one has reviewed the proofs.

Simulation: `cargo run --release --example hashing_sim` (`examples/hashing_sim.rs`, about 15 s
at n = 2^23).

## Verdict

**KNOWN.** Every claim here is known or follows by composing known results. The
anchored-tombstone construction (Theorem 3) is now fully proved. It is a new *variant*, but
a known composition dominates it, so it is not a new bound.

1. **O(x) at load 1−1/x for graveyard quotient filters.** A QF's slot layout is ordered
   linear probing on the quotient, so this is BKK Theorem 3
   ([arXiv 2107.01250](https://arxiv.org/abs/2107.01250) §8) applied to that layout. ZombieHT
   proves it for the RSQF layout, deamortized as well (SIGMOD'25, Theorem 6). ZombieHT
   spends one extra bit per slot. Reserving one remainder value as the tombstone code removes
   that bit, at an ε factor of 2^r/(2^r − 1) (Corollary 1).
2. **Theorem 3, anchored tombstones.** Tombstones store their own displacement in their
   remainder field and serve as navigation anchors. The proof is now complete given BKK
   Lemmas 15 and 17. The second-moment assumption of revision 1 is now proved (Lemma 4(c)).
   Overflow is handled with an explicit failure probability of 2^{−Ω(2^b/x)} per operation,
   where b is the number of displacement bits.
   - **Positioning.** This is the *synchronizer* idea of Bender et al.
     ([VLDB'12 §3](https://arxiv.org/abs/1208.0290), "Quotient Filter Variants") moved
     inside the tombstones. Synchronizers combined with graveyard hashing give the same O(x)
     with 2 + O(log x / x) metadata bits per slot. Theorem 3 uses 3 bits per slot, so it
     does not improve the known space bound.
   - In simulation, synchronizers are also cheaper by a constant factor: about 1.0x versus
     4.2x slots per query (§6).
   - What is new is narrow: the in-band placement (no secondary array), made possible
     because graveyard tombstones never move (Lemma A).
3. **Proposition 2, Ω(x²) walk-back.** The bound holds only for the *traditional*
   navigation, where anchors are empty or unshifted slots. It is not a lower bound for
   offset-free filters in general: synchronizers and anchored tombstones both avoid it. It
   is substantially classical.

## 1. Choosing the gap

| Option | Assessment |
|---|---|
| (a) Interlinear probing, O(x log x) upper vs Ω(x√log x) lower | [arXiv 2607.17494](https://arxiv.org/abs/2607.17494), July 2026. The lower bound is the paper's most technical result. It covers every stable strategy, and even any strategy whose cost counts the distance an element moves. Zamir ([arXiv 2607.16390](https://arxiv.org/abs/2607.16390)) gets O(x log³ x) and asks whether O(x) is possible. Expert groups left a polylog gap months ago, so the odds of closing it here are very low. |
| (b) Graveyard tombstones in quotient filters | The target is precise and the mechanism, BKK §8, is known. **Chosen.** The novelty check showed the main claim is already known. |

## 2. Model and known bounds

- **Quotient filter (QF).** n slots. Fingerprint (q, r): a quotient q ∈ [n] and an r-bit
  remainder. Positions follow ordered linear probing (OLP) on hash q, with
  pos_k = max(q_k, pos_{k−1} + 1). Remainders never affect positions. Metadata variants:
  - The classic QF (Bender et al. VLDB'12) stores three bits per slot: occupied,
    continuation, shifted. It walks back to an unshifted slot, then decodes forward.
  - The same paper (§3) proposes *synchronizers*: a secondary array S[0..n/ℓ) of c-bit
    offsets from bucket iℓ to its first slot. Value 2^c − 1 is an overflow sentinel, and on
    overflow the decoder walks back to the nearest usable entry. The paper notes that
    "by choosing a large ℓ, the per-slot overhead of the QF can be arbitrarily close to two
    bits". The same section suggests reserving a remainder value for empty slots.
  - The RSQF/CQF (Pandey et al. SIGMOD'17) stores occupieds, runends, and an 8-bit offset
    per 64-slot block (2.125 bits per slot), with rank/select. In effect these are
    synchronizers with ℓ = 64.
- **Cost.** Slots touched, as in BKK. A BKK "run" is a maximal block of non-empty slots,
  which the QF literature calls a cluster.
- **Load.** 1−1/x counts elements only. Tombstones, written ✝, come on top.
- **Known bounds at load 1−1/x.** Queries cost Θ(x) in all of these.

  | Variant | Expected insert cost |
  |---|---|
  | OLP without tombstones (backshift deletes) | Θ(x²) |
  | OLP with ✝, rebuilds every n/polylog x | Θ̃(x) amortized |
  | OLP with ✝, rebuilds every n/(2x) | Θ̃(x^{1.5}) amortized |
  | Graveyard: plant n/(2x) ✝ at hashes 2ix, rebuild every n/(4x) operations | O(x) for every operation (BKK Theorem 3); refined by Braverman–Kuszmaul ([arXiv 2501.11582](https://arxiv.org/abs/2501.11582)) |

- **Filter-specific work.**
  - Quaye–Taylor ([arXiv 2502.20725](https://arxiv.org/abs/2502.20725)) is experimental.
    It uses a classic QF with walk-back plus one tombstone bit. Its ✝ payload holds the
    predecessor and successor run indices, used for insertion ordering, not navigation, and
    ✝ are moved to run ends.
  - ZombieHT (Chesetti–Shi–Phillips–Pandey, SIGMOD'25,
    [PDF](https://users.cs.utah.edu/~jeffp/papers/zombieht.pdf)) runs graveyard on the RSQF
    with a tombstone bit vector and offsets. Its Theorem 6 gives O(x) per operation. Its §6.1
    notes that lossy fingerprints give the filter and invertible ones give the hash table.
  - InfiniFilter, Aleph and Memento filters reuse payload bits or tombstones for other
    purposes, such as age or deferred deletion; none uses them for decoder synchronization
    (per NoveltyHashClaims).

## 3. Layout equivalence and Corollary 1 (known)

Map each fingerprint (q, r) to an OLP key with hash q, and each ✝ in run q to an OLP
tombstone with hash q. QF operations then match OLP operations one for one. Two points need
care:

1. A filter delete removes *some* copy of (q, r). The copies all have hash q, and BKK
   Lemmas 15–17 count only items hashed into intervals, so tie-breaking among equal hashes
   does not matter.
2. A primitive ✝ at a quotient with no elements forms a run made only of ✝, so occupied[q]
   now means "a run exists".

**Corollary 1.** Take an RSQF, reserve remainder value 0 as ✝, and run graveyard. Then every
operation costs O(x) expected, including amortized rebuilds. Metadata stays at 2.125 bits
per slot, and ε becomes ε·2^r/(2^r − 1). *Proof:* layout equivalence plus BKK Theorem 3.
Not new.

## 4. Proposition 2: Ω(x²) for the traditional walk-back only

**Scope.** This applies only to the classic decoder, whose anchors are empty or unshifted
slots. Quaye–Taylor's Graveyard Filter uses it. The bound says nothing about decoders with
other anchors, such as synchronizers (§5.4) or anchored ✝ (§5).

**Claim.** Take any OLP layout of (1−1/x)n i.i.d. uniform quotients plus any set of
tombstones, for example the state right after a graveyard rebuild. Then the traditional
walk-back from a uniform q costs Ω(x²) in expectation.

**Sketch.**

1. Let a_p be the number of items with quotient p. The backlog
   Q(p) = max(Q(p−1) − 1, 0) + a_p satisfies Q(p) ≥ Σ_{i=j}^{p}(a_i − 1) for every j ≤ p,
   and slot p is an anchor iff Q(p−1) ≤ 1.
2. Extra tombstones only raise every a_i, so it suffices to drop them. Poissonize.
3. Window W1 of length L = x²: P[Σ(a_i − 1) ≥ 3x] ≥ c₀, by the CLT (mean −x, standard
   deviation about x).
4. The next window of length L/8 is independent of W1. By Kolmogorov's inequality its
   partial sums stay above their mean minus x with probability ≥ 7/8, and its drift is at
   least −x/8. So Q > 1 throughout it.
5. A query just past that window walks back at least x²/8. ∎

Gaps: de-Poissonization is not written out, and the claim is proved for post-rebuild states
only. The simulation shows slopes of 1.85–1.97 for the classic column in every policy.

## 5. Theorem 3: anchored tombstones (proof completed)

### 5.1 Construction

- **Encoding.** In a classic QF the pattern (continuation = 1, shifted = 0) cannot occur: a
  continuation follows its run's start, which sits at or after the quotient, so a
  continuation is always shifted. That pattern codes ✝.
- **Payload.** The ✝'s r-bit remainder field holds a run-start flag (1 bit) and, in
  b = r − 1 bits, either the displacement d = pos − q_✝ (if d ≤ 2^b − 2) or an overflow
  marker.
- **Cost of the encoding.** ε is unchanged and no bits are added, because ✝ is coded in
  metadata and never matches a remainder.

**Lemma A (tombstones never move).** Between rebuilds, no ✝ changes position:

- An insertion shifts only elements, up to the first ✝ or empty slot, and then consumes
  that slot.
- A delete overwrites in place.

So a stored d stays exact until the next rebuild, which rewrites all positions. Under
ZombieHT-style incremental rebuilds, a pushed ✝ is rewritten anyway, so its d can be updated
for O(1) [INFERENCE]. ∎

**Navigation, forward-only.** This is the version that is proved and simulated.

1. Scan forward from q to the first *accepted anchor* a. An accepted anchor is one of:
   - an empty slot, with q_a := a;
   - an unshifted item, with q_a := a;
   - a ✝ with a stored d and q_a := a − d ≥ q.

   (A ✝ whose quotient is below q is skipped.)
2. Every item before a has quotient ≤ q_a, and T(q) ≤ a, where T(q) is where run q starts
   or would be inserted.
3. Count the occupied bits in [q, q_a], then step back over that many run starts. Run
   starts come from the continuation bits and the ✝ run-start flags.

Cost: (a − q) + (q_a − q) + (a − T(q)) + 1 ≤ 3(a − q) + 1, since q ≤ q_a ≤ a and T(q) ≥ q.

### 5.2 Lemmas

Fix a rebuild window: rebuild at load 1−1/x, followed by at most n/(4x) operations from an
oblivious workload, with a fully random hash.

**Hash accounting.** Let H be the multiset made of three parts:

- the hashes of the elements present at the rebuild: at most (1−1/x)n i.i.d. uniform
  values;
- the hashes of the keys inserted during the window: at most n/(4x) fresh i.i.d. uniform
  values;
- the planted quotients {2ix}.

Every item present at any time in the window is a distinct member of H. A deletion's ✝
inherits its element's member, and an insertion that consumes a ✝ removes that member.

**Lemma 4.** Fix a slot j and k ≥ 1. Let G_j(k) be the event that every interval I ∋ j
receives at most |I|(1 − 1/(8x)) + 8xk + 1 members of H. Then:

- **(a)** Pr[G_j(k)] ≥ 1 − 2^{−Ω(k)}.
- **(b)** On G_j(k), every item v with h(v) ≥ j whose cluster starts at p ≤ j has placement
  error pos(v) − h(v) ≤ 8xk + 1.
- **(c)** On G_j(k), the forward distance D from j to the first empty slot satisfies
  D ≤ 64x²k + 8x. Hence E[D²] = O(x⁴). This is the step that revision 1 left unproved.

*Proof.*

- **(a)** The random part of H has at most µn members, with µ = 1 − 3/(4x). Apply BKK
  Lemma 15 with its x set to 8x: with probability 1 − 2^{−Ω(k)}, every I ∋ j receives at
  most (1 + 1/(8x))µ|I| + 8xk random members. The planted part adds at most |I|/(2x) + 1.
  Finally, (1 + 1/(8x))(1 − 3/(4x)) + 1/(2x) ≤ 1 − 1/(8x).
- **(b)** Positions p..pos(v) hold items whose hashes lie in I = [p, h(v)], an interval that
  contains j. OLP keeps items in hash order, and no item sits before its hash. So
  pos(v) − p + 1 ≤ |I|(1 − 1/(8x)) + 8xk + 1, which gives pos(v) − h(v) ≤ 8xk + 1.
- **(c)** If D > L, some p ≤ j has [p, j + L] fully occupied, and those items hash into
  I = [p, j + L] ∋ j. So |I| ≤ |I|(1 − 1/(8x)) + 8xk + 1, i.e. |I| ≤ 64x²k + 8x. ∎

**Lemma 5** (BKK Lemma 17, restated for an arbitrary query point). Let j₁ be the smallest
quotient ≥ q among the primitive ✝ still present. Then Pr[j₁ − q ≥ kx] ≤ e^{−Ω(k)}. BKK's
proof uses only the query point and the insertions so far; I checked the text.

### 5.3 Theorem and proof

**Theorem 3.** Use graveyard rebuilds at load 1−1/x, with b ≥ 1 displacement bits. Each
query, insert and delete costs

O(x) + O(x²)·2^{−Ω(2^b/x)}

in expectation, plus O(x) amortized for rebuilds. With 2^b ≥ C·x·ln x for a large enough
constant C, this is O(x). Metadata is exactly 3 bits per slot and ε is unchanged.

*Proof.*

1. Let k* = (2^b − 3)/(8x). Fix k ≤ k* and assume G_q(k) and j₁ − q ≤ kx.
2. Let v be the ✝ at j₁, with cluster start p.
   - If p ≤ q, Lemma 4(b) gives d_v ≤ 8xk + 1 ≤ 2^b − 2. So v is stored and accepted, and
     a ≤ pos(v) ≤ j₁ + 8xk + 1.
   - If p > q, slot p − 1 ≥ q is empty and accepted, so a ≤ p − 1 < j₁.
3. Either way the cost is at most 3(9kx + 1) + 1. So
   Pr[cost > 30kx] ≤ 2^{−Ω(k)} + e^{−Ω(k)} for every k ≤ k*.
4. The cost is always at most 3D + 1, because an empty slot is always accepted. Cauchy–Schwarz
   and Lemma 4(c) give
   E[cost · 1{cost > 30k*x}] ≤ sqrt(E[(3D + 1)²] · e^{−Ω(k*)}) = O(x²)·e^{−Ω(2^b/x)}.
5. Summing the tail over k ≤ k* gives O(x). This proves the bound for queries.
6. Inserts add the BKK shift cost, O(x) by BKK Lemmas 16 and 17. Deletes add a run scan,
   O(x), and write d, which is known from navigation.
7. A rebuild is one O(n) merge every n/(4x) operations. ∎

**Overflow, explicitly.**

- Per operation, the probability that the first-choice anchor overflows is
  Pr[¬G_q(k*)] ≤ 2^{−Ω(2^b/x)}.
- The fallback (keep scanning to an empty slot) then costs O(x²) in expectation.
- So with fixed b and growing x, the bound degrades smoothly to the classic Θ(x²), once x
  is about 2^b.
- Example: b = 8 is fine up to x ≈ 32 and breaks down by x = 128 (§6).

### 5.4 Positioning against synchronizers: Theorem 3 is dominated

Take synchronizers with ℓ = x and c bits, and run graveyard. Start decoding at bucket
⌊q/ℓ⌋ℓ. The stored offset is T(iℓ) − iℓ, the backlog crossing iℓ. By Lemma 4 at j = iℓ it
is at most 8xk + 2 with probability 1 − 2^{−Ω(k)}. The same argument as for Theorem 3 then
gives O(x) + O(x²)·2^{−Ω(2^c/x)} per operation.

| Scheme | Metadata bits per slot | Notes |
|---|---|---|
| Synchronizers + graveyard (known composition) | 2 + c/x = 2 + O(log x / x) | ε unchanged; navigation needs no graveyard at all; an insertion that shifts L slots updates L/ℓ offsets |
| Anchored ✝ (Theorem 3) | 3 | dominated in space and in constant (§6: about 1.0x versus 4.2x per query) |

The synchronizer composition is not stated anywhere I found, but it combines two
published pieces directly.

What is new in Theorem 3 is only this:

- synchronization information is placed *in-band*, in graveyard tombstones, using the
  impossible metadata pattern, with no secondary array;
- the enabling fact is Lemma A, that graveyard tombstones never move.

Quaye–Taylor's ✝ payloads, which hold run indices, are the nearest precedent for reusing
the dead remainder field. Treat the in-band construction as an engineering variant, not a
result.

## 6. Simulation

Setup: n = 2^23, hovering workload at load 1−1/x, 3 measured windows of n/(4x) operations.
Mean slots touched:

- "anch" uses the proven forward-only navigation with b displacement bits.
- "sync8" uses synchronizers with ℓ = x and c = 8.
- "D²/x⁴" is the mean of (distance to the next empty slot)² / x⁴, which checks
  Lemma 4(c).

**A, graveyard:**

| x | ins | qry | classic | anch b=8 | anch b=12 | anch ∞ | sync8 | D²/x⁴ | ✝ disp/x mean, p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 6.2 | 4.6 | 45.8 | 9.9 | 9.9 | 9.9 | 4.2 | 11.5 | 0.58, 3.5 |
| 16 | 30.8 | 16.6 | 964.7 | 59.3 | 59.3 | 59.3 | 16.2 | 15.1 | 0.87, 4.3 |
| 32 | 64.3 | 31.8 | 3768 | 129.3 | 128.6 | 128.6 | 33.1 | 12.8 | 0.90, 4.3 |
| 64 | 134.2 | 65.6 | 16670 | 579.4 | 273.1 | 273.1 | 349.7 | 14.3 | 0.96, 4.3 (1.4% > 254) |
| 128 | 253.4 | 110.1 | 45415 | 4856 | 538.9 | 538.9 | 4307 | 5.8 | 0.84, 3.6 (9.4% > 254) |

Slopes of log cost against log x, x = 16..128: ins 1.01, qry 0.91, classic 1.85, anch b=12
1.06, anch b=8 2.12, sync8 2.68.

**Baselines:**

| Policy | ins slope | classic slope | anch b=12 slope | sync8 |
|---|---:|---:|---:|---|
| B: ✝ without planting | 1.66 | 1.95 | 1.72 | ≈ x up to 64 |
| C: backshift deletes | 1.93 | 1.97 | 1.99 | ≈ x up to 64 |

What the runs support:

- Insertion is linear under graveyard, as BKK predicts.
- The traditional walk-back is quadratic everywhere.
- Anchored ✝ is linear when 2^b ≫ x log x, and it needs graveyard: without planted ✝, its
  anchors are too sparse.
- Synchronizers are linear in every policy until the 8-bit offset overflows (x ≥ 64). They
  are cheaper than anchored ✝ by a constant factor.
- D²/x⁴ stays between 0.7 and 15 across x, consistent with Lemma 4(c).

## 7. Open, if pursued

- Whether QF metadata below 2 bits per slot is compatible with O(x) operations at load
  1−1/x. This would be a real space question; nothing here touches it.
- Whether b = log₂ x + O(1) suffices, given a fallback that chains anchors instead of
  scanning to an empty slot. Theorem 3 needs 2^b = Ω(x log x).
