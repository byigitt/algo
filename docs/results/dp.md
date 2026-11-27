# Subset-sum reachability (0/1, bitset DP)

Semantics everywhere: each weight is used at most once; a sum `s <= C` is
reachable if some sub-multiset of `weights` adds up to `s` (0 always is).
Code: `src/dp/subset_sum.rs`, tests `src/dp/tests.rs`, bench `benches/dp.rs`.

| function | returns | what it is |
|---|---|---|
| `reachable_bytes` / `max_reachable_bytes` | `ByteSums` / `u32` | **baseline A**: textbook `dp[s] \|= dp[s - w]`, descending, one byte per sum (`max_` stops once `dp[C]` is set) |
| `reachable_naive` / `max_reachable_naive` | `SumSet` / `u32` | **baseline B**: one bit per sum, `bits \|= bits << w` over the whole bitset for every item, descending, no allocation inside the loop (`max_` stops once bit `C` is set) |
| `reachable` / `max_reachable` | `SumSet` / `u32` | optimized, described below |

`SumSet` has `contains(s)`, `max()`, `count()`, `words()`, `heap_bytes()`.

## Machine and method

- Apple M4 (4P + 6E), 128 KB L1d per P core, 16 MB P-cluster L2; macOS 26
  (darwin 25.5), Rust 1.100.0, `lto = "fat"`, `codegen-units = 1`, no
  `target-cpu`.
- `cargo bench --bench dp -- --warm-up-time 1 --measurement-time 3`
  (`DP_CASES=dense,wide` picks workloads, `DP_SKIP_BYTES=1` skips baseline A).
  Criterion mean, sample size 10. All timings include allocating the output
  and preprocessing (filtering, sorting, bundling).
- Other agents were benchmarking at the same time (load average 3-3.6). I ran
  the whole suite twice; the two runs agree within 2% on every row (opt rows
  were run a third time after the last refactor, within 5%). The
  shared tree did not compile at times because of another agent's module, so
  the numbers come from a copy of `src/dp` + `benches/dp.rs` under `/tmp`
  (same sources).
- Workloads (fixed seed 7):
  - **dense**: n = 1000, `w` uniform in [1, 1000], C = 1e6 (T = 508,118 < C).
  - **dup**: n = 10,000, `w` uniform in [1, 100], C = 1e6 (T = 503,841 < C).
  - **wide**: n = 200, `w` uniform in [1e4, 1e5], C = 1e7 (T = 11.0e6 > C).
  - **unreach**: algorithmica's residue adversary: `1, 64, 128, ..., 64*1999`,
    C = 1,000,002. Every reachable sum is 0 or 1 mod 64, so C (2 mod 64) is
    unreachable, no 64-bit word ever fills, and the answer is C - 1.

Every bench run first asserts that all three variants return the same set and
the same maximum.

## Results

Times are means; speedups are over the byte DP (A) and the plain bitset (B).

| workload | query | A: bytes | B: bitset | **opt** | A / B | opt vs A | **opt vs B** |
|---|---|---|---|---|---|---|---|
| dense | full set | 24.67 ms | 2.110 ms | **9.74 µs** | 11.7x | 2,533x | **217x** |
| dense | max | 23.82 ms | 2.084 ms | **0.656 µs** | 11.4x | 36,300x | **3,180x** |
| dup | full set | 231.8 ms | 20.59 ms | **15.2 µs** | 11.3x | 15,200x | **1,350x** |
| dup | max | 231.9 ms | 20.45 ms | **6.37 µs** | 11.3x | 36,400x | **3,210x** |
| wide | full set | 51.82 ms | 6.253 ms | **81.5 µs** | 8.3x | 636x | **77x** |
| wide | max | 47.24 ms | 5.691 ms | **34.2 µs** | 8.3x | 1,380x | **166x** |
| unreach | full set | 49.85 ms | 2.732 ms | **2.654 ms** | 18.2x | 18.8x | **1.03x** |
| unreach | max | 50.33 ms | 2.746 ms | **2.648 ms** | 18.3x | 19.0x | **1.04x** |

On **unreach** nothing can be skipped: no word saturates, C is never hit, the
complement window is larger than C, and the live prefix reaches C after 177
of the 2000 items. The optimized solver does almost the same work as baseline B
there, and its bookkeeping costs less than the 6% of words the live prefix
saves. On the other three workloads the work it does is a small fraction of
B's:

| workload | B: destination words | opt full set | opt max |
|---|---|---|---|
| dense | 15,618,542 | 1 | 0 (total shortcut) |
| dup | 156,256,291 | 1 | 0 (total shortcut) |
| wide | 31,077,918 | 302,454 | 212,806 |
| unreach | 29,253,000 | 27,411,551 | 27,453,279 |

(Counted with a temporary counter in a throwaway copy. dense and dup do 1 word
because interval mode, below, starts at the first item, `w = 1`; their time is
filtering, counting sort, `calloc`, the final fill and the mirror.)

## Memory

| workload | A: `Vec<u8>` state | B and opt: bitset | reduction |
|---|---|---|---|
| C = 1e6 (dense, dup, unreach) | 1,000,001 B | 125,008 B | **8.0x** |
| C = 1e7 (wide) | 10,000,001 B | 1,250,008 B | **8.0x** |

Opt's extra memory beyond the bitset: an open-block bitmap of C/16384 bytes
(64 B at C = 1e6, 616 B at 1e7), the bundled item list (4 bytes per item after
bundling: 3.7 KB dense, 2.8 KB dup), and, while bundling, either a counting
histogram of `4 * (max_w + 1)` bytes (when `max_w <= 4n + 4096`) or a sorted
copy of the usable weights. `max_reachable` also keeps a filtered, GCD-scaled
copy of the weights (4n bytes) for the probe and restart. Its bitset only
spans the effective capacity (complement window or `C/g`), so it is often far
smaller than `C/8` (wide: 1.13e6 bits, 141 KB instead of 1.25 MB).

## What the optimized solver does

Both entry points drive one `Engine`: a bitset over `0..=cap` plus
- **Live-prefix bound** (algorithmica): `hi = min(cap, sum of items so far)`;
  an item touches only the destination words `q..=min(hi_new/64, hi_old/64 + q + 1)`.
- **Saturated-block skipping**: a bitmap with one bit per 32-word block (2048
  sums, two 128 B lines) that is set while the block still has a zero. An
  all-ones word is a fixed point of OR, so closed blocks are never visited
  again: a closed run of blocks costs one bitmap word to skip. Fullness is
  found by AND-reducing the words an item writes (fused into the kernel).
  This takes the place of algorithmica's per-word `incomplete`/`summary`
  index plus adaptive switching: the update stays the dense SIMD loop, only
  over open blocks, so there is no slow scalar mode to switch away from.
- **Detection backoff**: the fused AND costs a vector op per two words (up
  to +50% on the OR-only path, measured), so an item that closes no block
  doubles the gap to the next detecting item (max 16); one that closes a
  block resets it to 1. Non-detecting items process each run of adjacent
  open blocks with one kernel call (runs are found with leading-ones counts).
- **Interval mode** (the "lowest non-full word" tactic, taken to its limit):
  once every sum in `0..=hi` is reachable, the set after item `w <= hi + 1`
  is exactly `0..=hi + w`, so the item costs O(1) and no memory traffic.
  Entry is checked after detecting items (lowest open block + at most two
  blocks of words); bits are written only when an item leaves the interval
  or on output.
- **Ascending order + binary-split duplicates**: weights are counting-sorted
  when `max_w <= 4n + 4096` (else `sort_unstable`), each run of `c` copies of
  `w` becomes `w, 2w, 4w, ..., rest*w` (pieces above the capacity dropped;
  every multiplicity stays representable), and the pieces are sorted
  ascending. dup: 10,000 items become 700.
- **Kernel**: eight destination words per step, all sources loaded before any
  store, so in-place descending updates stay correct even when `q < 8`.
  NEON `ushl` by `r` and `r - 64` on aarch64; a separate shift-free OR
  variant for `r == 0`; a portable fixed-array version elsewhere (tested
  equal to the NEON one). Baseline B calls the same kernel, so opt-vs-B is
  only the effect of the tactics, not of code generation.

Full set only (`reachable`):
- **Mirror** (borrowed from algorithmica's complement window): sums are
  symmetric, `s` reachable iff `T - s` is. Build only `0..=ceil(T/2)` and
  fill `(ceil(T/2), min(C, T)]` with bit-reversed windows of the low half.
  32 destination words whose sources lie in closed blocks are filled with a
  `memset`.

Max only (`max_reachable`), algorithmica's portfolio, unchanged:
- one pass for filtering, total `T`, max `M` and GCD `g` (GCD calls stop at 1);
- **total shortcut**: `T <= C` returns `T` (dense, dup);
- **GCD scaling** of weights and capacity;
- **complement window**: `max{x <= C} = T - min{y >= T - C}`, and that `y`
  is below `T - C + M`, so when `U = T - C + M - 1 < C` the DP runs only to
  `U` (wide: 1.13e6 instead of 1e7);
- **target exit**: stop as soon as bit `C` (or `T - C` in the complement
  window) is set;
- **original-order probe** of the first 64 items; if `n <= 256` continue in
  caller order, else restart with the sorted, bundled items.

### Ablation (full set, µs, min of a 0.4 s loop)

Each row disables one tactic in a throwaway copy (`KNOBS` env switch, not in
the shipped code). "advhalf" is an extra unsaturated case,
`1, 64, ..., 64*499`, C = 5,000,002 (T = 7.98e6, so the mirror applies).

| variant | dense | dup | wide | unreach | advhalf |
|---|---|---|---|---|---|
| **shipped** | **8.3** | **14.0** | **79** | **2,599** | **2,547** |
| no interval mode | 21.1 | 20.8 | 80 | 2,602 | 2,543 |
| no saturation skipping (and so no interval mode) | 262 | 139 | 1,993 | 2,574 | 2,549 |
| no mirror | 8.7 | 13.9 | 97 | 2,605 | 2,858 |
| caller order, no bundling | 10.3 | 24.8 | 138 | 2,560 | 2,540 |
| sorted, no bundling | 8.2 | 54.2 | 77 | 2,561 | 2,538 |
| no live-prefix bound | 275 | 287 | 1,543 | 2,749 | 4,789 |
| none of sat / mirror / sort / bundle | 532 | 5,347 | 3,271 | 2,520 | 2,852 |

Saturation skipping and the live-prefix bound are the two big levers; each
is worth 10-25x on its own on the saturating workloads. Bundling matters only
with duplicates (dup 54 → 14 µs), and the mirror only once the middle
saturates more slowly than the ends, or not at all (wide, advhalf).

## What worked, what failed

- **rustc does not vectorize these loops.** The literal byte loop
  `for s in (w..=C).rev() { dp[s] |= dp[s - w] }` ran dense in 376 ms
  (bounds checks + unknown alias distance); the same loop over 32-byte
  load-then-store chunks runs in 24.7 ms (44 G byte-updates/s, the same rate
  as clang's auto-vectorized loop in the algorithmica article). It compiles to
  scalar 8-byte SWAR, not NEON, and is still 15x faster. Baseline A uses the
  chunked form so the comparison is fair. Likewise the word-level
  `[u64; 9]`-array kernel compiled to scalar `ldp`/`lsl`/`orr`/`stp` (the SLP
  vectorizer gives up on variable shifts) and a raw-pointer loop got no
  vectorization either. The literal indexed word loop took 8.07 ms on dense,
  the array kernel 2.37 ms, NEON intrinsics 2.09 ms (~7.5 G words/s, close to
  the 2 words/cycle that M4's load and vector ports allow). That is why the
  NEON version is `unsafe`.
- **NEON `ushl` by -64 for `r == 0`** gives correct zeros but made the
  word-aligned adversary 45% slower (4.4 vs 3.0 ms) than a plain OR, so there
  is a const-generic shift-free variant.
- **Fused saturation detection without backoff** made opt 2x slower than B on
  unreach (5.96 vs 2.98 ms). Raising the block size from 32 to 128 words
  did not help, so the cost was in the AND and the per-block calls, not in
  the bitmap. Backoff plus run coalescing fixed it (2.65 vs 2.73 ms, 3%
  faster than B). Block sizes 16/32/64 words and gaps 4/16/64 are all within
  ±5% on dense/dup. unreach prefers long gaps (gap 4 is 4-14% slower). wide
  ranged 74-92 µs (best: 64 words, gap 4; worst: 16 words). 32 words with
  gap 16 (80 µs) is the shipped compromise.
- **The first mirror (per-word branches, no saturation fill) made wide 25%
  slower** (124 vs 98 µs): computing a reversed window for every word cost
  more than the mostly-skipped DP above `T/2`. With the fill for closed
  source blocks it is 18% faster on wide and 11% on advhalf.
- **Ascending order stops the set from ever fully saturating** (the frontier
  moves until the last item), so caller order was faster on dense (14 vs
  24 µs) before interval mode. Interval mode removes that: once the prefix is
  full, ascending items cost O(1) each.
- Not done: algorithmica's scalar per-word index. The block bitmap with a
  vectorized kernel already gets dense/dup to ~1 word of DP work and wide to
  1% of B's words. On unreach the article's index stays off, same as here.

## Caveats

- unreach is the honest bound: when nothing saturates and no shortcut
  applies, opt is B plus ~3%. The 9-18x over bytes there is just bit packing.
- `max_reachable` on dense/dup is the O(n) total shortcut (T < C); the work
  being measured is one pass over the weights.
- Weights above `C` and zeros are ignored. Sums are `u64` internally, so
  totals above `u32::MAX` are fine. `C` is a `u32`.
- x86_64 uses the portable scalar kernel (`cargo check --target
  x86_64-apple-darwin` passes). An AVX2 kernel (`vpsllvq`/`vpsrlvq`) was not
  written or measured.

## Next ideas

- AVX2 kernel for x86_64, measured on the 275HX.
- Witness recovery (algorithmica's Hirschberg-style recursion) reusing the
  engine.
- Combine mirror and complement for `max_reachable` when `T / 2 < U`.
