# Fisher–Yates shuffle with batched dice rolls — results

Module: `src/shuffle/` (`mod.rs` implementation, `tests.rs` proofs and tests), bench: `benches/shuffle.rs`.

Problem: uniform random permutation of a `&mut [T]` in place (Fisher & Yates 1938; Durstenfeld,
"Algorithm 235: Random permutation", CACM 7(7) 1964). API:

```rust
algo::shuffle::shuffle(&mut v, || rng.next_u64());                // paper schedule, up to 6 dice per word
algo::shuffle::shuffle_with(&mut v, &SCHEDULE_64_K2, || rng.next_u64());  // other schedules / word widths
```

The library has no dependencies; any `rand::RngCore` plugs in through the closure.

**Status:** Correctness checks passed on the Mac and on Windows. The full Windows timings are reported below.

## Baseline

rand 0.9.5 `SliceRandom::shuffle` (`src/seq/slice.rs`, `partial_shuffle`) with the same RNG type
and seed:

- Inside-out order: `for i in 0..n { swap(i, j) }` with `j ∈ [0, i]`.
- `j` comes from `IncreasingUniform` (`src/seq/increasing_uniform.rs`). It already batches, but with
  **division**: one draw `random_range(..m(m+1)…(m+c−1))` with the product < 2^32, then one
  `%` and one `/` per die. Draws go through `next_u32`. For `Xoshiro256PlusPlus` (`SmallRng`) a
  `next_u32` is a full 64-bit generator step with the low half thrown away.
- `random_range` on `u32` uses Canon's method with one extra sample when needed. It is not exactly
  unbiased by default: rand's docs (`distr/uniform.rs`) give a worst case of "1 in 2^96 samples"
  for `u32`; the `unbiased` feature removes that. The variant here is exactly unbiased given
  uniform words (proof and exhaustive check below). In practice both biases are negligible.
- For `n ≥ 2^32 − 1`, rand falls back to one `random_range` per element.

## Technique

N. Brackett-Rozinsky and D. Lemire, "Batched Ranged Random Integer Generation", *Software:
Practice and Experience* 2024, arXiv:2408.06213. Read in full; this implements Theorem 1 and
Algorithm 4 with the paper's `shuffle_6` schedule (Appendix A).

- One 64-bit word `r0` rolls `k` dice `b_1 = i, b_2 = i−1, …, b_k = i−k+1` by the chain
  `(a_j, r_j) = b_j ⊗ r_{j−1}`: the high half of the full-width product is the die, the low half
  feeds the next die. That is one multiplication per die and no division.
- Theorem 1: `b·r0 = 2^64·a + r_k` with `a` = the mixed-radix number `(a_1…a_k)` and `b = Πb_j`.
  So if `r_k ≥ 2^64 mod b` (Lemire's criterion on the product), the `a_j` are independent and
  exactly uniform. Otherwise the whole batch is redrawn from a fresh word.
- Division is avoided with a running bound `u ≥ b`. If `r_k ≥ u`, the batch is accepted
  immediately. Only when `r_k < u` does the code compute `b` exactly, set `t = 2^64 mod b` (one
  division), loop while `r_k < t`, and keep `u = b` for later batches. This slow path is `#[cold]`.
- Schedule (`SCHEDULE_64`, as in the paper): 1 die per word above 2^30 remaining elements, then 2,
  3, 4, 5, 6 dice per word at ≤ 2^30, 2^19, 2^14, 2^11, 2^9, and one final batch for the last ≤ 6.
  Each stage starts from the paper's bound `u0` (2^60, 2^57, 2^56, 2^55, 2^54, and 720 for the
  tail). `Schedule::validate` checks every invariant the proof needs: `u0` is at least the
  largest product of the stage, that product fits in a word, and every die is ≥ 1.
- The swap order is Durstenfeld's: for the batch at `i`, swap positions `i−1−j` and `a_j`.
- The core is generic over the word width (`u8`, `u16`, `u32`, `u64`) and the schedule. The code
  checked exhaustively at `L = 8` and `L = 16` is therefore the same code that runs at `L = 64`;
  only the type parameter and the schedule table change.
- There is no `unsafe`. Swaps use bounds-checked `slice::swap`, as rand does. A measurement would be
  needed before removing the checks.

The bench also includes `batched_k2` (the paper's `shuffle_2`, at most 2 dice per word) and `k1`
(one die per word: Lemire 2019, "Fast Random Integer Generation in an Interval", ACM TOMACS
29(1)). `k1` separates the gain from multiplication instead of division from the gain from
batching.

## Correctness evidence

All tests: `cargo test --release --lib -- shuffle::` → 13 passed, 1 ignored (run separately,
below), about 3 s.

### (1) Exact uniformity, exhaustive

The claim: for words uniform on `[0, 2^L)`, every permutation of `n` elements has probability
exactly `1/n!`. Without rejection the shuffle reads an unbounded number of words, so "enumerate
all inputs" needs a precise meaning. It is defined in two layers.

**(1a) Every batch is exact, all 2^16 words, `L = 16` (`batch_exact_l16`).** The test runs the
production `roll::<u16, _, K>` for every batch shape the 16-bit word allows: `K = 1` with
`i ≤ 300`, `K = 2` with `i ≤ 256`, `K = 3` with `i ≤ 41`, `K = 4` with `i ≤ 16`, `K = 5` with
`i ≤ 11`, `K = 6` with `i ≤ 9`, and `K = 7, 8` with `i ≤ 8`. For each shape it tries every first
word `w`. Over the `2^16` words it asserts:

- exactly `t = 2^16 mod b` words are rejected;
- each of the `b` dice tuples comes from exactly `(2^16 − t)/b` accepted words;
- the accepted set is the same for `u = 2^16 − 1`, `u = b` and `u = b + 17`. So the
  division-skipping bound changes speed only, never the outcome.

**(1b) End-to-end enumeration of word sequences, `L = 8` (`exhaustive_l8_*`).** The test runs the
real `shuffle_with::<u8>` on `0..n` with a scripted RNG and walks the tree of word sequences
depth-first:

- If a prefix makes the shuffle ask for one more word, it is extended by all 256 values.
- If the shuffle consumes the prefix exactly, it is a leaf.
- Let `N_m(π)` be the number of length-`m` word sequences that produce `π` and consume exactly
  `m` words. Then `P(π) = Σ_m N_m(π)·256^−m`.

The test asserts two things:

1. For every `m` up to the depth bound `D`, `N_m(π)` is the same for all `n!` permutations.
2. The mass adds up exactly: `Σ_m Σ_π N_m(π)·256^(D−m) + (prefixes still open at D) = 256^D`,
   in exact integer arithmetic.

| schedule (L = 8) | n | min words | depth D | covers |
|---|---|---:|---:|---|
| `SCHEDULE_8` (1, 2, 3, 4 dice per word) | 2–5 | 1 | 3 | two rejections in a row |
| | 6 | 2 | 4 | two rejections, including a rejected redraw |
| | 7 | 2 | 3 | one rejection in either batch |
| | 8 | 3 | 3 | all 2^24 sequences; `N_3 = 4·2·42 = 336` per permutation |
| | 8 | 3 | 4 | one rejection anywhere (`#[ignore]`, 68 s, passed) |
| `SCHEDULE_8_K2` (2 dice per word, several batches) | 5 | 2 | 4 | bound `u` carried and lowered between batches |
| | 6 | 3 | 3 | idem |

Rejection is frequent at `L = 8`: `(7,6,5)` has `b = 210` and `t = 46`, so 18 % of words are
rejected. The rejection and bound-update paths therefore run constantly in this enumeration.

**Negative control (`exhaustive_l8_detects_missing_rejection`).** The same enumeration with the
rejection disabled (bound 0, so the slow path never runs) reports unequal counts for n = 3, 6, 7.
The test therefore does detect bias.

**Why depth D suffices.** The retry loop in `roll_slow` has state `(dice, t)` that is the same on
every iteration, and a redraw uses only the new word. So the `j`-th retry is the same function of
its word as the first retry. The enumeration checks the first retry and, for n ≤ 6, a retry of a
retry. Together with (1a) and Theorem 1, every rejection depth follows. The `L = 64` instance
differs only in the type parameter and the table, and the table's invariants are checked by
`Schedule::validate` (`schedules_valid`).

**L = 64 arithmetic (`roll_matches_reference_l64`).** For every stage of `SCHEDULE_64`, at the
largest product (top of the stage) and at small products, 2000 words per case (including 0 and
2^64−1) are compared against an independent `u128` reference. The reference computes
`⌊b·w/2^64⌋` split into mixed-radix digits and applies Lemire's criterion to `b·w mod 2^64`. The
dice, the accept/reject decision and the number of words consumed (redraws included) all match.
`w = 0` reaches the rejection path at 64 bits.

**Same swaps as textbook Durstenfeld (`equals_textbook_durstenfeld_on_same_dice`).** The test
replays the shuffle's own words through the reference dice and applies a textbook
Fisher–Yates/Durstenfeld swap loop. The result is identical for n ∈ {2, 3, 6, 7, 30, 600, 3000}.

### Why not compare output against rand

Exact output equality with rand is not the right notion. rand walks inside-out (`swap(i, j ≤ i)`
upward), draws 32-bit words, and splits them by division. This module walks downward and draws
64-bit words split by multiplication. Both are uniform shuffles, but from the same seed they
produce different permutations. The relevant properties are checked instead: exact uniformity
(1a and 1b), equality with textbook Durstenfeld on the same dice, and the statistics below.

### (2) Chi-square (fixed seeds, threshold z = 5 by Wilson–Hilferty, p ≈ 3e−7)

- All permutations, production `u64` code with `SmallRng`, about 10,000 expected per cell: n = 3,
  4, 5, 6, 7 (7! = 5040 cells, 2.0M shuffles). Also `SCHEDULE_64_K2` and `SCHEDULE_64_K1` at
  n = 5.
- Positions, as a 100 × 100 histogram of element bucket × position bucket: n = 100 (1e5
  shuffles), 1000 (StdRng), 20,000 (stages 3–6 and the tail) and 600,000 (StdRng; stages 2–6,
  crossing every boundary below 2^30).
- 32-bit words (`u32_words_work_too`): n = 4, all 24 permutations.

### (3) Determinism and edge cases

- Same seed gives the same output and leaves the RNG in the same state (the same number of words
  consumed), for SmallRng and StdRng, n ∈ {0, 1, 2, 7, 100, 513, 2049, 16,385, 524,289}. These
  are just past stage boundaries. Each output is a permutation.
- Element types: `()`, `[u8; 32]`, `String`.

## Memory

The shuffle is in place and allocates nothing. The bench installs a counting `GlobalAlloc` and
records the allocation calls and bytes made during one shuffle, for both sides, for every case
(n = 100 to 1e7, all four element types up to 1e5 and `u64` up to 1e7, both RNGs). The result is
`(0, 0)` everywhere for rand and for `batched`. Stack use is `O(k)` words.

## Random words drawn per element (measured, deterministic)

Counted with a wrapper `RngCore` on the bench seed. These counts do not depend on the hardware.

| n | rand `next_u32` / el (SmallRng; StdRng) | batched `next_u64` / el |
|---:|---:|---:|
| 1e2 | 0.200; 0.250 | 0.170 |
| 1e3 | 0.336; 0.345 | 0.183 |
| 1e4 | 0.487; 0.489 | 0.238 |
| 1e5 | 0.782; 0.781 | 0.319 |
| 1e6 | 0.978 | 0.411 |
| 1e7 | 0.999 | 0.491 |

rand draws 32-bit words. With `SmallRng`, every one of them costs a full xoshiro256++ step, so
batched makes 1.2–2.0× fewer generator calls. With ChaCha12 (`StdRng`), what matters is output
bits, because a `next_u64` consumes two buffered `u32`s. In `u32` units, batched uses 0.34, 0.37,
0.48, 0.64 and 0.98 per element at n = 1e2, 1e3, 1e4, 1e5 and 1e7, against rand's 0.25, 0.35,
0.49, 0.78 and 1.00. So at n ≤ 1e3 batched consumes **more** ChaCha bits than rand (rand packs
up to 13 small dice into one 32-bit draw), and at 1e5 it consumes 18% fewer. Bits are not the
whole story: rand also pays one division and one remainder per die, and batched pays one
64×64→128 multiply per die. On x86_64 that multiply is a single `mul`; on aarch64 it is `mul`
plus `umulh`.

## Timings

Sweep: RNG {`SmallRng` = Xoshiro256++, `StdRng` = ChaCha12} × element {`u8`, `u32`, `u64`,
`[u8; 32]`} × n {1e2, 1e3, 1e4, 1e5, 1e6, 1e7}. Each criterion group `shuffle/<rng>/<elem>/<n>`
has `rand`, `batched`, `batched_k2` and `k1`, and each iteration reshuffles the same buffer in
place. n = 1e2 to 1e5 is cache-resident (largest: 3.2 MB at 1e5 × 32 B). 1e6 × 32 B and 1e7 at
every element size spill to DRAM (up to 320 MB).

Windows 11 (build 26200), Intel Core Ultra 9 275HX (8 P-cores, 16 E-cores), rustc 1.100.0, `x86_64-pc-windows-gnu`, release profile. The launching process was pinned to logical CPU 12 (P-core, CPUID leaf 0x1A type 0x40).
Mean CPU use in the five one-second samples before launch (machine / CPU 12), in pass order, was 1.2% / 7.2%, 2.1% / 18.5%, 4.8% / 22.0% for SmallRng and 0.7% / 6.8%, 5.0% / 14.4%, 5.0% / 14.1% for StdRng.
At 4.8% / 12.3% the initial unfiltered run projected about 45 minutes per sweep. It was stopped and excluded. Each reported pass used the documented RNG filters (`shuffle/small/`, `shuffle/std/`) with `SHUFFLE_FULL=1` and Criterion plots disabled (`--noplot`). All 192 cases ran in each pass. The b32 rows use 32-byte arrays.
Warm-up was 0.5 s and the measurement target was 3 s per function. Each cell gives the median [min–max] of the three Criterion mean estimates in ns/element. Speedup is rand ÷ batched using the unrounded medians.

| rng | element | n | rand | batched | batched_k2 | k1 | speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| small | u8 | 100 | 2.55 [2.50–2.74] | 0.67 [0.65–0.67] | 1.01 [1.01–1.15] | 1.78 [1.74–1.82] | 3.81× |
| small | u8 | 1k | 2.15 [2.15–2.16] | 0.60 [0.60–0.61] | 0.90 [0.90–0.91] | 1.69 [1.69–1.71] | 3.61× |
| small | u8 | 10k | 1.92 [1.87–1.94] | 0.59 [0.59–0.63] | 0.91 [0.90–1.00] | 1.70 [1.69–1.85] | 3.27× |
| small | u8 | 100k | 2.48 [2.41–2.49] | 0.74 [0.72–0.74] | 1.00 [0.99–1.00] | 1.85 [1.84–1.85] | 3.36× |
| small | u8 | 1M | 2.38 [2.24–2.39] | 0.96 [0.96–0.99] | 1.08 [1.06–1.11] | 1.90 [1.90–1.91] | 2.46× |
| small | u8 | 10M | 3.04 [3.00–3.05] | 1.34 [1.33–1.36] | 1.34 [1.34–1.37] | 2.20 [2.20–2.22] | 2.28× |
| small | u32 | 100 | 2.31 [2.31–2.39] | 0.71 [0.70–0.72] | 1.13 [1.10–1.14] | 1.82 [1.79–1.96] | 3.24× |
| small | u32 | 1k | 1.97 [1.96–2.02] | 0.65 [0.64–0.70] | 0.95 [0.94–1.09] | 1.65 [1.64–1.87] | 3.01× |
| small | u32 | 10k | 1.83 [1.81–1.83] | 0.61 [0.59–0.64] | 0.97 [0.84–0.98] | 1.77 [1.61–1.78] | 3.00× |
| small | u32 | 100k | 2.41 [2.40–2.42] | 0.76 [0.75–0.80] | 0.98 [0.97–0.98] | 1.81 [1.81–1.82] | 3.17× |
| small | u32 | 1M | 2.37 [2.37–2.41] | 1.01 [1.00–1.03] | 1.08 [1.06–1.09] | 1.87 [1.87–1.88] | 2.35× |
| small | u32 | 10M | 5.93 [5.89–6.01] | 3.33 [3.25–3.37] | 3.53 [3.32–3.56] | 4.38 [4.29–4.47] | 1.78× |
| small | u64 | 100 | 2.31 [2.29–2.36] | 0.71 [0.70–0.73] | 1.23 [1.11–1.26] | 1.76 [1.75–1.82] | 3.27× |
| small | u64 | 1k | 1.99 [1.97–1.99] | 0.67 [0.67–0.71] | 0.94 [0.94–1.06] | 1.66 [1.65–1.67] | 2.98× |
| small | u64 | 10k | 1.88 [1.86–1.89] | 0.63 [0.62–0.64] | 0.98 [0.97–0.98] | 1.80 [1.79–1.80] | 2.96× |
| small | u64 | 100k | 2.46 [2.45–2.48] | 0.84 [0.84–0.88] | 1.00 [0.99–1.01] | 1.84 [1.84–1.85] | 2.91× |
| small | u64 | 1M | 2.87 [2.85–2.88] | 1.15 [1.14–1.18] | 1.21 [1.19–1.22] | 1.93 [1.92–1.95] | 2.51× |
| small | u64 | 10M | 13.55 [13.09–13.70] | 7.70 [7.38–8.12] | 7.49 [7.39–8.08] | 9.39 [9.05–9.61] | 1.76× |
| small | b32 | 100 | 2.79 [2.67–2.81] | 1.01 [1.01–1.03] | 1.69 [1.68–1.78] | 2.35 [2.26–2.38] | 2.75× |
| small | b32 | 1k | 2.48 [2.43–2.49] | 1.07 [0.97–1.08] | 1.49 [1.46–1.52] | 2.14 [2.12–2.17] | 2.32× |
| small | b32 | 10k | 2.65 [2.45–2.71] | 1.32 [1.17–1.44] | 1.52 [1.43–1.55] | 2.11 [2.09–2.12] | 2.00× |
| small | b32 | 100k | 3.09 [3.06–3.12] | 1.44 [1.40–1.49] | 1.62 [1.59–1.65] | 2.27 [2.26–2.28] | 2.15× |
| small | b32 | 1M | 5.78 [5.69–5.83] | 4.48 [4.30–4.49] | 4.66 [4.53–5.02] | 5.42 [5.15–6.06] | 1.29× |
| small | b32 | 10M | 28.32 [27.96–32.72] | 14.93 [14.90–16.68] | 14.90 [14.74–16.57] | 16.82 [16.60–18.65] | 1.90× |
| std | u8 | 100 | 2.81 [2.74–2.91] | 0.88 [0.87–0.88] | 1.84 [1.81–1.85] | 2.73 [2.72–2.74] | 3.21× |
| std | u8 | 1k | 2.37 [2.30–2.37] | 0.86 [0.83–0.86] | 1.45 [1.45–1.47] | 2.76 [2.73–2.80] | 2.76× |
| std | u8 | 10k | 2.34 [2.22–2.40] | 0.85 [0.84–0.86] | 1.38 [1.38–1.39] | 2.77 [2.76–2.79] | 2.76× |
| std | u8 | 100k | 2.96 [2.93–2.97] | 0.96 [0.96–1.00] | 1.42 [1.42–1.44] | 3.32 [3.28–3.86] | 3.09× |
| std | u8 | 1M | 2.84 [2.76–2.86] | 1.49 [1.38–1.52] | 1.61 [1.57–1.72] | 3.71 [3.60–3.73] | 1.91× |
| std | u8 | 10M | 3.58 [3.50–3.59] | 2.02 [1.86–2.02] | 2.06 [1.85–2.06] | 4.03 [4.01–4.06] | 1.78× |
| std | u32 | 100 | 2.56 [2.53–2.57] | 0.97 [0.97–1.00] | 1.72 [1.71–1.79] | 2.70 [2.69–2.70] | 2.64× |
| std | u32 | 1k | 2.23 [2.22–2.23] | 0.91 [0.90–0.99] | 1.55 [1.55–1.66] | 2.59 [2.58–3.55] | 2.45× |
| std | u32 | 10k | 2.17 [2.16–2.25] | 0.84 [0.84–0.91] | 1.37 [1.37–1.40] | 2.34 [2.32–3.42] | 2.58× |
| std | u32 | 100k | 2.94 [2.93–2.97] | 1.13 [1.12–1.16] | 1.64 [1.60–1.65] | 3.48 [3.47–3.48] | 2.59× |
| std | u32 | 1M | 2.93 [2.93–2.94] | 1.71 [1.71–1.75] | 1.93 [1.91–1.96] | 3.58 [3.57–3.63] | 1.72× |
| std | u32 | 10M | 6.47 [6.35–6.93] | 3.97 [3.75–4.09] | 3.86 [3.82–3.94] | 5.91 [5.69–6.23] | 1.63× |
| std | u64 | 100 | 2.61 [2.55–2.68] | 0.95 [0.95–0.96] | 1.71 [1.71–1.71] | 2.70 [2.68–2.71] | 2.74× |
| std | u64 | 1k | 2.27 [2.21–2.51] | 0.91 [0.90–1.02] | 1.54 [1.54–1.55] | 2.64 [2.60–2.64] | 2.50× |
| std | u64 | 10k | 2.21 [2.19–2.21] | 0.89 [0.89–0.94] | 1.45 [1.45–1.49] | 2.95 [2.71–3.03] | 2.48× |
| std | u64 | 100k | 2.97 [2.97–2.97] | 1.42 [1.39–1.47] | 1.79 [1.79–1.82] | 3.05 [3.00–3.06] | 2.10× |
| std | u64 | 1M | 3.40 [3.38–3.41] | 1.85 [1.85–1.92] | 2.03 [2.03–2.08] | 3.42 [3.26–3.53] | 1.83× |
| std | u64 | 10M | 13.05 [12.73–13.75] | 7.17 [7.09–7.43] | 7.33 [7.27–7.33] | 9.42 [9.37–9.43] | 1.82× |
| std | b32 | 100 | 3.04 [2.90–3.05] | 1.40 [1.39–1.40] | 2.20 [2.19–2.23] | 3.05 [3.01–3.09] | 2.18× |
| std | b32 | 1k | 2.77 [2.66–2.81] | 1.22 [1.19–1.25] | 1.93 [1.92–1.98] | 3.15 [2.93–4.19] | 2.27× |
| std | b32 | 10k | 3.07 [3.06–3.44] | 1.68 [1.68–1.83] | 2.33 [2.29–2.36] | 3.24 [3.08–3.46] | 1.83× |
| std | b32 | 100k | 3.76 [3.67–3.76] | 2.03 [2.02–2.03] | 2.46 [2.43–2.50] | 3.30 [3.25–3.46] | 1.85× |
| std | b32 | 1M | 6.19 [6.18–6.37] | 4.94 [4.79–5.00] | 4.97 [4.96–5.35] | 6.26 [6.03–6.53] | 1.25× |
| std | b32 | 10M | 30.76 [30.58–30.95] | 15.89 [15.25–16.29] | 15.91 [15.12–16.38] | 17.27 [17.14–17.38] | 1.94× |

**x86 verdict.** The paper schedule beat rand in all 48 comparisons, by 1.29–3.81× with SmallRng and 1.25–3.21× with StdRng. Its smallest lead with either RNG was at one million 32-byte elements. At ten million elements it still beat rand by 1.63–2.28×. The two-die schedule had a lower median in three of those largest cases (SmallRng u64 and b32, StdRng u32), with overlapping three-pass ranges in all three.

The Mac smoke run (Low Power Mode, a single 0.2 s sample; it only shows that the bench runs and is
not a result): `small/u32/1000` rand 3.57 µs, batched 1.36 µs.

## What to expect, and limits

- **Schedule not tuned for this hardware.** The thresholds are the paper's, derived from a cost
  model (multiply = 1, RNG = 2, division = 16 multiplies) and rounded down to powers of two. They
  were not tuned for Rust's generators, M4 or the x86 box. The bench's `batched_k2` and `k1` rows
  show how much each ingredient contributes.
- **DRAM sizes.** At 1e7 elements a shuffle is bound by the latency of the random swap target, and
  rand and batched issue the same swaps. Expect the gap to shrink toward 1×. Prefetching the
  random targets ahead (the indices of the next batch are known early) is the obvious next lever;
  it is not implemented.
- **rand may win.** Possible cases: small n with ChaCha12, where rand's 32-bit draws per die are
  cheap from the buffer and few in number, and DRAM-bound sizes. See the Windows timings above.
- **Different random stream.** The output differs from rand's for the same seed. Code that relies
  on rand's exact shuffle output (seeded reproducibility across libraries) cannot switch
  transparently.
- **Words must be uniform 64-bit values.** The proof assumes an ideal source. rand's xoshiro and
  ChaCha `next_u64` are both full-width.

## How to reproduce

Correctness (Mac, any target):

```sh
cargo test --release --lib -- shuffle::                                 # 13 tests, ~3 s
cargo test --release --lib -- shuffle:: --ignored                       # n = 8, depth 4: ~70 s
cargo clippy --release --all-targets
cargo check --target x86_64-apple-darwin --all-targets
```

Benchmarks. Record the load (`sysctl -n vm.loadavg` on macOS; on Windows note background
activity), run each sweep 3 times, and report the median:

```sh
# short sweep (n = 1e3, 1e5; u32, u64; both RNGs; 1 s per function)
cargo bench --bench shuffle
# full sweep (all RNG × element × n; 3 s per function)
SHUFFLE_FULL=1 cargo bench --bench shuffle
# one slice, e.g. xoshiro + u64 at every n
SHUFFLE_FULL=1 cargo bench --bench shuffle -- 'shuffle/small/u64/'
# heap use + words-per-element table only, no timing
SHUFFLE_FULL=1 cargo bench --bench shuffle -- __nomatch__ 2>&1 | grep heap
```

PowerShell: `$env:SHUFFLE_FULL=1; cargo bench --bench shuffle -- 'shuffle/std/'`.
`SHUFFLE_MEAS=<seconds>` overrides the measurement time. Means are in
`target/criterion/shuffle_<rng>_<elem>_<n>/<fn>/new/estimates.json`.
