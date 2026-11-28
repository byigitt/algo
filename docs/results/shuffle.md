# Fisher–Yates shuffle with batched dice rolls — results

Module: `src/shuffle/` (`mod.rs` implementation, `tests.rs` proofs and tests), bench: `benches/shuffle.rs`.

Problem: uniform random permutation of a `&mut [T]` in place (Fisher & Yates 1938; Durstenfeld,
"Algorithm 235: Random permutation", CACM 7(7) 1964). API:

```rust
algo::shuffle::shuffle(&mut v, || rng.next_u64());                // paper schedule, up to 6 dice per word
algo::shuffle::shuffle_with(&mut v, &SCHEDULE_64_K2, || rng.next_u64());  // other schedules / word widths
```

The library has no dependencies; any `rand::RngCore` plugs in through the closure.

**Status: correctness fully verified on the Mac (below). Timings are pending (Windows run):** the
Mac was in Low Power Mode during this work, so no benchmark sweep was run here. Only a seconds-long
smoke run checked that the bench executes.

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

## Timings — pending (Windows run)

Sweep: RNG {`SmallRng` = Xoshiro256++, `StdRng` = ChaCha12} × element {`u8`, `u32`, `u64`,
`[u8; 32]`} × n {1e2, 1e3, 1e4, 1e5, 1e6, 1e7}. Each criterion group `shuffle/<rng>/<elem>/<n>`
has `rand`, `batched`, `batched_k2` and `k1`, and each iteration reshuffles the same buffer in
place. n = 1e2 to 1e5 is cache-resident (largest: 3.2 MB at 1e5 × 32 B). 1e6 × 32 B and 1e7 at
every element size spill to DRAM (up to 320 MB).

| rng | elem | n | rand ns/el | batched ns/el | batched_k2 | k1 | speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| small | u64 | 1e3 | pending | pending | pending | pending | pending |
| … | | | | | | | |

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
  cheap from the buffer and few in number, and DRAM-bound sizes. That will show only in the
  Windows run.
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
