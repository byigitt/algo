# Open addressing at high load: graveyard, elastic and funnel hashing

Module `src/oa/` (`lp`, `olp`, `uniform`, `elastic`, `funnel`, `hash`), sweep
`examples/oa_sweep.rs`, tests `cargo test --release --lib -- oa::` (10 tests: every table
against `HashMap` with updates, misses, keys `0` and `u64::MAX`, and deletes for the
linear-probing family; structural invariants after every rebuild; `φ` injectivity).
All tables are `u64 -> u64` maps with a fixed number of slots `n`.

Apple M4, shared machine. Probe counts are exact and deterministic (same seeds give the
same counts in every repetition; the sweep asserts it). Times are medians of 3 and drift
by up to 3× between neighbouring rows when other jobs run (for example uniform probing's
mean insert reads 261 ns at δ = 2⁻⁶ and 76 ns at 2⁻⁸ in the same run). Compare only
same-row ratios.

Reproduce (≈ 4 min and ≈ 8 min):

```sh
cargo run --release --example oa_sweep -- lp 24 1024     # graveyard family, n = 2^24
cargo run --release --example oa_sweep -- oa 22 14 3 2   # elastic / funnel, n = 2^22, 3 trials, c = 2
```

## Theorems

Load `1 − 1/x` (with deletions) or `1 − δ` (insertion only).

- **Linear probing, insertion only** (Knuth 1963). An insertion, or a negative query, at load
  `1 − 1/x` costs `½(1 + x²)` expected probes. A successful query costs `½(1 + x)`.
- **Ordered linear probing with tombstones**, rebuilt every `R = n/(2x)` insertions,
  hovering workload (alternating inserts and deletes): `Õ(x^1.5)` amortized insertion,
  with a lower bound of `Ω(x^1.5 √(lg lg x))`. Source: Bender, Kuszmaul, Kuszmaul,
  *Linear Probing Revisited: Tombstones Mark the Death of Primary Clustering*, FOCS'21,
  [arXiv 2107.01250](https://arxiv.org/abs/2107.01250), Theorem 1 and its corollary for
  `R = Θ(n/x)`.
- **Graveyard hashing** (same paper, §8, Theorem 3). Operations are those of ordered
  linear probing. If a rebuild happens at load `1 − 1/x`, the next one happens `n/(4x)`
  *operations* later (insertions and deletions both count, footnote 21). Each rebuild
  removes every tombstone and then creates `n/(2x)` new tombstones, one for each hash
  `2ix`, `i ∈ [n/(2x)]`. Each operation at load `1 − 1/x` costs `O(x)` expected time, and
  rebuilds add `O(x)` amortized. The proof assumes fully random hashing; the remark after
  Theorem 3 extends it to tabulation and 5-independent hashing. **These are the exact
  parameters implemented.**
- **Uniform probing** (insertion only, greedy): `Θ(log δ⁻¹)` amortized expected probes, and
  `Θ(1/δ)` worst-case expected (the last insertion).
- **Elastic hashing**: Farach-Colton, Krapivin, Kuszmaul, *Optimal Bounds for Open
  Addressing Without Reordering*, [arXiv 2501.02305](https://arxiv.org/abs/2501.02305),
  Theorem 1. Non-greedy, no reordering. `O(1)` amortized expected probe complexity,
  `O(log δ⁻¹)` worst-case expected probe complexity, and `O(log δ⁻¹)` worst-case expected
  insertion time. Both bounds are optimal (§5).
- **Funnel hashing** (ibid., Theorem 2). Greedy. `O(log² δ⁻¹)` worst-case expected probes,
  `O(log δ⁻¹)` amortized. `Ω(log² δ⁻¹)` is a lower bound for every greedy scheme
  (Theorem 4), which refutes Yao's conjecture that `Θ(1/δ)` is optimal.

## Implementation

- **Hashing** (`hash.rs`). Home slots come from 64-bit simple tabulation (8 × 256 seeded
  words), mapped to `[0, n)` by multiply-shift, which preserves order. That is the
  provable choice for linear probing (Pătraşcu–Thorup) and for graveyard (BKK's remark).
  Probe sequences for uniform, elastic and funnel are the SplitMix64 finalizer applied to
  `(tabulation hash, sequence salt, j)`. This is a strong mixer with no independence proof,
  while those theorems assume fully random sequences; it is the standard heuristic
  substitute. Keys in the sweeps are `mix64(counter ^ seed)`, so they are distinct by
  construction.
- **Linear probing family** (`lp.rs`, `olp.rs`). Each slot holds a `u32` with the home slot
  (and a tombstone bit), plus a `[key, value]` pair. The array extends past `n` instead of
  wrapping, which BKK §2 allows; it grows on demand and always ends in an empty slot.
  - `lp`, `Tombstone`: classical unordered linear probing. An insertion must prove the key
    absent, so it scans to an empty slot and then reuses the first tombstone it passed.
    Rebuilds every `n/(2x)` insertions, where `x = n/free` at the previous rebuild. A
    rebuild sorts each run by home and re-lays it as `pos = max(home, prev + 1)`, in place
    per run.
  - `lp`, `BackwardShift`: Knuth's Algorithm R. The table is always as if the deleted keys
    had never been inserted, so in steady state it has the insertion-only `Θ(x²)` structure.
    It is the clean "classical" baseline.
  - `olp`, `Tombstone`: BKK ordered linear probing, `R = n/(2x)` insertions. An insertion
    walks to the first slot whose hash exceeds its own, inserts there, and shifts entries
    right up to the first tombstone or free slot, which it consumes. Probes count every slot
    from the home slot through the consumed slot, which is the paper's running time. One
    extra rule: a tombstone with exactly the key's hash, met during the walk, is reused in
    place, which keeps the order.
  - `olp`, `Graveyard`: the same operations with the §8 rebuild. A left-compaction pass
    drops tombstones. A second left-to-right pass merges the `⌊free/2⌋` tombstone hashes
    `⌊2i·n/free⌋` into the sorted layout and computes new positions (all at or after the
    old ones); a right-to-left pass then moves the entries. `rebuild_moves` counts entries
    relocated and `rebuild_slots` counts slots scanned.
  - `bulk_load` places keys sorted by home in `O(n)`, which gives the state right after a
    rebuild. The sweep uses it to reach load `1 − 1/x` without replaying `n` insertions.
    The run structure is identical to inserting the keys one by one; graveyard then
    rebuilds, which places its tombstones.
- **Uniform probing**: random probing with replacement, greedy.
- **Elastic** (`elastic.rs`): arrays `|A_{i+1}| = ⌈rest/2⌉`, batches `B_0, B_1, …`, cases
  1–3, and `f(ε) = c·min(log₂² ε⁻¹, log₂ δ⁻¹)`, exactly as in §2. The paper only says `c` is
  "a large constant". With `c = 1`, Case 3 (uniform probing into a nearly full array) fires
  thousands of times, and the worst case becomes `Θ(1/δ)` again (table below). `c = 2` is
  the smallest power of two with zero Case-3 insertions at every measured size, and the
  sweep uses it. Queries probe in increasing `φ(i, j)` order, merging the per-array streams.
  Each array's stream stops at a free slot, or after `max_j[i]`, the largest index ever
  used in that array. That rule is ours; the paper does not treat negative queries.
  `insert_new` is the paper's insertion; `insert` adds a lookup first for map semantics.
  `probe_complexity(k)` returns the paper's measure, `φ(i, j)`.
- **Funnel** (`funnel.rs`): `α = 4⌈log δ⁻¹⌉ + 10` levels with buckets of
  `β = 2⌈log δ⁻¹⌉` slots, level sizes `a_{i+1} = ⌊3a_i/4⌋` (+1 on the first levels so the
  sizes sum exactly), a special array of `⌈δn/2⌉ + ((n − ⌈δn/2⌉) mod β)` slots (half
  uniform probing with `⌈log log n⌉` attempts, half two-choice buckets of `2⌈log log n⌉`
  slots), and the paper's `δ ≤ 1/8` convention (`δ = 2⁻², 2⁻³` use the `1/8` layout). The
  paper's rare table failure (both `C` buckets full) goes to a linear stash. No sweep
  insertion reached the special array, so the stash is exercised only by a test.
  **Finite-`n` truncation:** level `i` has `≈ n/(4β)·(3/4)^i` buckets, so at `n = 2^22`
  only 35–37 of the `α` levels are non-empty for `d ≥ 8` (`α = 66` at `d = 14`). The full
  `Θ(log²)` shape needs `n ≳ 4β(4/3)^α ≈ 2^34` at `d = 14`.

## Experiment 1: graveyard family, `n = 2^24`, hovering at load `1 − 1/x`

Each run fills the table by bulk load, then performs pairs of (insert a fresh key, delete a
uniformly random live key). `lp_tombstone` measures exactly one classical window starting
at a rebuild (`free/2` pairs, so one rebuild is included). `lp_backshift` is history
independent and needs no warm-up; it measures `min(free, 2^31/x²)` pairs, only 2048 at
`x = 1024`. The ordered variants warm up for `free/2` pairs (4 graveyard windows) and
measure `free` pairs (8 graveyard windows, 2 classical windows). Queries are 32 batches of
64 positive (random live keys) and 64 negative (never-inserted keys), spread over the
measured span.

**Insertion probes** (the quantity in the theorems):

| x | Knuth ½(1+x²) | lp_backshift | lp_tombstone | olp_tombstone | graveyard | olp_tomb / x^1.5 | graveyard / x |
|---|---|---|---|---|---|---|---|
| 4 | 8.5 | 8.5 | 12.0 | 7.9 | 6.4 | 0.98 | 1.61 |
| 8 | 32.5 | 32.4 | 43.7 | 24.3 | 14.3 | 1.07 | 1.79 |
| 16 | 128.5 | 126.5 | 162.4 | 75.2 | 30.9 | 1.17 | 1.93 |
| 32 | 512.5 | 516.2 | 633.9 | 236.5 | 65.2 | 1.31 | 2.04 |
| 64 | 2048.5 | 2113.4 | 2470.8 | 735.5 | 133.6 | 1.44 | 2.09 |
| 128 | 8192.5 | 7706.1 | 8852.3 | 2164.3 | 266.9 | 1.49 | 2.09 |
| 256 | 32768.5 | 28258.7 | 30277.8 | 6319.9 | 523.0 | 1.54 | 2.04 |
| 512 | 131072.5 | 102675.2 | 107056.4 | 19034.5 | 1057.8 | 1.64 | 2.07 |
| 1024 | 524288.5 | 381088.7 | 398984.7 | 56806.3 | 1906.7 | 1.73 | 1.86 |

Fitted log-log slopes of insertion probes against `x` (all `x` | `x ≥ 64`): lp_backshift
**1.94 | 1.87**, lp_tombstone **1.88 | 1.83**, olp_tombstone **1.60 | 1.57**, graveyard
**1.03 | 0.97**. The backshift table matches Knuth's formula to 3 % up to `x = 64`, then
falls below it: at `x ≥ 256`, `x² ≥ n/256` and the runs of length `Θ(x²)` start to feel
the finite table (and `x = 1024` has only 2048 samples). `olp_tombstone / x^1.5` creeps up
from 1.0 to 1.7, which is consistent with the extra `√(lg lg x)` / polylog factors of
Theorem 1.

**Query and delete probes:**

| x | pos: backshift | lp_tomb | olp_tomb | graveyard | neg: backshift | lp_tomb | olp_tomb | graveyard |
|---|---|---|---|---|---|---|---|---|
| 4 | 2.4 | 2.9 | 2.9 | 4.1 | 8.4 | 11.6 | 3.4 | 4.7 |
| 16 | 8.1 | 9.7 | 9.9 | 16.5 | 128.5 | 167.0 | 10.0 | 16.3 |
| 64 | 32.5 | 40.6 | 35.3 | 63.5 | 2172.8 | 2512.4 | 36.6 | 65.6 |
| 256 | 138.3 | 149.2 | 131.5 | 225.7 | 29980.7 | 31737.0 | 131.9 | 233.3 |
| 1024 | 418.6 | 449.4 | 469.7 | 687.0 | 390616.2 | 413666.4 | 485.8 | 694.8 |

Positive queries are `Θ(x)` everywhere (slopes 0.92–0.94). Negative queries are `Θ(x²)`
for unordered linear probing and `Θ(x)` for both ordered variants, because a query stops
at the first larger hash. Graveyard's queries cost 1.4–1.8× those of the ordered table
with classical tombstones: the `n/(2x)` primitive tombstones sit in every run. Deletes cost
a positive query, except under backward shift, where they pay `Θ(x²)` to scan to the end
of the run (374 k probes at `x = 1024`).

**Rebuild and shifting work, per operation** (insert or delete):

| x | shift moves: olp_tomb | graveyard | rebuild moves: lp_tomb | olp_tomb | graveyard | rebuild slots: classical | graveyard |
|---|---|---|---|---|---|---|---|
| 4 | 2.3 | 0.9 | 1.4 | 1.3 | 15.8 | 4.0 | 16.0 |
| 16 | 32.5 | 7.1 | 9.7 | 9.5 | 98.0 | 16.0 | 64.0 |
| 64 | 349.4 | 34.5 | 48.4 | 48.9 | 456.7 | 64.0 | 256.0 |
| 256 | 3094.4 | 147.2 | 217.4 | 223.6 | 1944.1 | 256.0 | 1024.1 |
| 1024 | 28166.9 | 613.2 | 933.4 | 951.8 | 7943.7 | 1024.1 | 4096.6 |

All rebuild work is exactly linear in `x`: `n` slots every `n/(4x)` operations is `4x`
slots per operation for graveyard, against `x` for the classical window. Graveyard moves
`≈ 7.8x` entries per operation in rebuilds, because the new tombstones push nearly every
entry right once in each of the two passes. Its shift moves are `≈ 0.6x` at large `x`, while the ordered
table with classical tombstones shifts `Θ(x^1.5)`.

**Wall time** (ns per churn operation, rebuilds included, and per query):

| x | backshift | lp_tomb | olp_tomb | graveyard | pos q: olp_tomb | graveyard | neg q: lp_tomb | graveyard |
|---|---|---|---|---|---|---|---|---|
| 4 | 214 | 195 | 165 | 396 | 71 | 87 | 144 | 150 |
| 8 | 293 | 328 | 245 | 553 | 103 | 129 | 238 | 184 |
| 16 | 451 | 598 | 335 | 818 | 144 | 153 | 414 | 195 |
| 32 | 967 | 1224 | 524 | 1359 | 168 | 187 | 956 | 224 |
| 64 | 3415 | 3396 | 1189 | 2338 | 250 | 228 | 3253 | 263 |
| 128 | 9899 | 8817 | 2106 | 4705 | 281 | 319 | 10625 | 353 |
| 256 | 45348 | 24525 | 5141 | 14120 | 406 | 549 | 35134 | 674 |
| 512 | 143816 | 85785 | 15044 | 23246 | 589 | 772 | 135669 | 725 |
| 1024 | 551362 | 311178 | 48734 | 38093 | 1258 | 863 | 527614 | 856 |

Time slopes for `x ≥ 64`: lp_backshift 1.85, lp_tombstone 1.63, olp_tombstone 1.36,
graveyard 1.04.

**Crossovers.** In probes, graveyard is the cheapest insertion at every `x ≥ 4`, and the
gap grows as `x` (backshift) or `√x` (olp_tombstone). In time, rebuilds dominate graveyard
(at `x = 1024`: `≈ 1.9x` insertion probes against `4x` slots scanned and `7.8x` entries
moved per operation). Graveyard overtakes classical unordered linear probing between
`x = 32` (1359 vs 1224 ns) and `x = 64` (2338 vs 3396 ns), and is 8.2× faster at
`x = 1024`. It overtakes ordered linear probing with classical tombstones only between
`x = 512` (23.2 vs 15.0 μs) and `x = 1024` (38.1 vs 48.7 μs).

## Experiment 2: elastic and funnel vs uniform probing, `n = 2^22`, insertion only to `1 − δ`

`δ = 2⁻ᵈ`, `d = 2..14` (`δn` from 2²⁰ down to 256), 3 trials (independent table seeds and
keys). After the fill, every key is queried once, plus `clamp(δn/4, 64, 16384)` negative
queries. *Worst-window* statistics are the best feasible estimate of "worst-case
expected": insertions are grouped in windows of `δn/8` consecutive operations, each
window's mean is taken over all trials (`≥ 96` samples per window), and the maximum over
windows is reported. For uniform probing, the last window's expectation is
`8 ln(9/8)/δ ≈ 0.94/δ`. Window noise biases the maximum upward, most for flat profiles.
The `d` runs share key prefixes (common random numbers), which is why uniform's single
worst insertion is the same 67617 at `d = 13` and `14`.

**Worst-window insertion probes** (`1/δ` for reference):

| d | 1/δ | uniform | elastic (c=2) | funnel |
|---|---|---|---|---|
| 2 | 4 | 3.8 | 3.7 | 32.2 |
| 3 | 8 | 7.5 | 5.9 | 54.0 |
| 4 | 16 | 15.0 | 8.2 | 92.4 |
| 5 | 32 | 30.2 | 10.6 | 140.1 |
| 6 | 64 | 60.0 | 12.9 | 197.2 |
| 7 | 128 | 120.9 | 15.2 | 263.8 |
| 8 | 256 | 241.7 | 17.5 | 339.0 |
| 9 | 512 | 498.5 | 19.7 | 420.9 |
| 10 | 1024 | 949.2 | 21.9 | 512.1 |
| 11 | 2048 | 1908.8 | 24.0 | 605.1 |
| 12 | 4096 | 3648.2 | 26.1 | 699.8 |
| 13 | 8192 | 8906.5 | 28.3 | 804.3 |
| 14 | 16384 | 14127.8 | 30.7 | 903.6 |

The single worst insertion over all trials at `d = 14`: uniform 67617, elastic 55, funnel 912.
Fits for `d ≥ 6`: uniform `log₂(worst)` grows **0.998 per unit `d`**, so worst `∝ δ^−1.00`.
Elastic worst `∝ d^1.01`, i.e. `Θ(log δ⁻¹)` (about `2.2d`). Funnel worst `∝ d^1.80`; over
`d = 3..7`, before the level truncation, the slope is 1.87 (the theorem says 2). For
`d ≥ 8`, funnel's ceiling is (non-empty levels) × `β` = 592 … 980, against 339 … 904
measured.

**Mean insertion probes:** uniform 1.8 → 9.7 (`= ln(1/δ)/(1−δ)`, slope 0.98 against `d`);
elastic 2.3 → 10.4, 0.5–0.7 above uniform at every `d`; funnel 13.1 → 98.3 (slope 1.03,
the `O(log δ⁻¹)` amortized bound).

**Successful queries.** *Rank* is the number of probes a real φ-order query makes. *φ* is the
paper's probe complexity, the index in the one-dimensional sequence; rank `≤ φ`, which a
test checks. For the greedy tables both equal the insertion probes.

| d | mean: uniform | elastic rank | elastic φ | funnel | worst window: uniform | elastic rank | elastic φ | funnel |
|---|---|---|---|---|---|---|---|---|
| 2 | 1.8 | 3.8 | 92 | 13.1 | 3.8 | 7.7 | 346 | 32.2 |
| 4 | 3.0 | 7.8 | 151 | 25.3 | 15.0 | 18.9 | 673 | 92.4 |
| 6 | 4.2 | 11.7 | 219 | 40.9 | 60.0 | 33.4 | 1061 | 197.2 |
| 8 | 5.6 | 14.7 | 278 | 55.8 | 241.7 | 70.2 | 3292 | 339.0 |
| 10 | 6.9 | 17.8 | 363 | 70.2 | 949.2 | 103.1 | 6062 | 512.1 |
| 12 | 8.3 | 20.7 | 414 | 84.3 | 3648.2 | 143.2 | 8803 | 699.8 |
| 14 | 9.7 | 23.3 | 446 | 98.3 | 14127.8 | 190.6 | 12142 | 903.6 |

Fits for `d ≥ 6`: elastic mean rank `∝ d^0.83`, mean φ `∝ d^0.90`, worst rank `∝ d^1.96`,
worst φ `∝ d^2.77`. **Elastic's search bounds are not visible at these sizes**: amortized
search should be `O(1)` and worst case `O(d)`. This is a constant-factor regime, not a
refutation. Lemma 3 bounds the Case-1 term by `O(i·ε·f(ε)³)`. Here `f = c·min(log² ε⁻¹, d)`
equals `c·d` for every `ε < 2^−√d`, so the term behaves like `i·c³·d³·2^−√d` and keeps
growing until `d ≈ 75`. At `d ≤ 14`, keys placed deep in a nearly full array (`j ≈ cd`)
dominate both the mean and the worst windows.

**Negative queries** (mean probes): uniform 4 → 16490 (`≈ 1/δ`); funnel 34 → 910 (equal
to its worst insertion, since it is greedy); elastic 20 → 461 with our `max_j` stream caps
(without them, negative queries in full tail arrays need not terminate).

**Cache lines touched**, worst window (8-byte keys, 8 per 64 B line; random probes count 1
each):

| d | 4 | 6 | 8 | 10 | 12 | 14 |
|---|---|---|---|---|---|---|
| uniform (ins = query) | 15.0 | 60.0 | 241.7 | 949.2 | 3648.2 | 14127.8 |
| elastic insert | 8.2 | 12.9 | 17.5 | 21.9 | 26.1 | 30.7 |
| elastic query | 18.9 | 33.4 | 70.2 | 103.1 | 143.2 | 190.6 |
| funnel (ins = query) | 11.9 | 33.3 | 42.8 | 77.2 | 87.9 | 129.5 |

Funnel's worst lines grow `∝ d^1.61`; its queries touch fewer lines than elastic's from
`d = 7` on.

**Wall time** (ns; mean over all operations, and over the last window of `δn/8`
insertions and the queries for those keys):

| d | mean ins: uniform | elastic | funnel | mean query: uniform | elastic | funnel | last-window ins: uniform | elastic | funnel | last-window query: uniform | elastic | funnel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 61 | 69 | 107 | 60 | 244 | 90 | 106 | 56 | 178 | 108 | 345 | 139 |
| 4 | 77 | 100 | 143 | 90 | 445 | 122 | 180 | 51 | 317 | 205 | 694 | 318 |
| 6 | 261 | 238 | 364 | 268 | 1429 | 328 | 1074 | 83 | 1525 | 1387 | 3797 | 1289 |
| 8 | 76 | 74 | 198 | 86 | 655 | 174 | 1217 | 48 | 696 | 1460 | 2256 | 708 |
| 10 | 76 | 70 | 190 | 80 | 719 | 214 | 4447 | 42 | 923 | 4594 | 2761 | 895 |
| 12 | 95 | 94 | 301 | 101 | 1032 | 436 | 19052 | 58 | 1290 | 20878 | 4538 | 1573 |
| 14 | 378 | 214 | 271 | 346 | 2175 | 273 | 270832 | 69 | 1371 | 452763 | 9711 | 1503 |

Last-window insertion time: uniform grows `0.92` in `log₂` per unit `d` (`∝ δ^−0.92`),
elastic stays flat at 40–80 ns, and funnel grows `∝ d^0.85`.

**Crossovers.**
- Worst-case insertion. Elastic beats uniform from `d = 3` in probes and from `d = 2` in
  time (56 vs 106 ns), and is 3900× cheaper in time at `d = 14`. Funnel beats uniform
  from `d = 9` in probes (421 vs 499; uniform still wins at `d = 8`, 242 vs 339), and from
  `d ≈ 7` in time, because a contiguous bucket scan costs less per probe than a random
  probe.
- Worst-case query. Elastic beats uniform from `d = 5` in probes and from `d ≈ 9–10` in
  time (noisy: 2608 vs 2741 ns at `d = 9`, 2761 vs 4594 at `d = 10`). Funnel beats uniform
  from `d = 9` in probes and from `d ≈ 6` in time.
- Average cost. Uniform is best at every `d`: its mean insertion equals elastic's and is
  1.5–3× faster than funnel's; its mean query is 4–10× faster than elastic's φ-order
  merge. Elastic's `O(1)` amortized search never shows up.

**Elastic's constant `c`** (`n = 2^20`, 1 trial; the expensive case is Case 3):

| c | d | worst ins | worst query (rank) | mean query (rank) | worst φ | Case-3 insertions |
|---|---|---|---|---|---|---|
| 1 | 8 | 431 | 1676 | 15.8 | 4.4·10⁶ | 3753 |
| 1 | 14 | 17901 | 64269 | 30.3 | 8.0·10⁹ | 601 |
| 2 | 8 | 17.7 | 66 | 14.7 | 3027 | 0 |
| 2 | 14 | 33.0 | 287 | 23.0 | 21388 | 0 |
| 4 | 14 | 58.5 | 465 | 30.1 | 66104 | 0 |
| 8 | 14 | 113.8 | 1040 | 36.5 | 278824 | 0 |

With `c = 1`, the worst case is `Θ(1/δ)` (`log₂` slope 0.96 per unit `d`): Lemma 2 fails
and Case 3 fires. For `c ≥ 2`, insertion is `Θ(d)` with slope `≈ c`, and every search
statistic grows with `c`, so the smallest safe `c` is best.

## Verdict

- **Graveyard `O(x)` vs classical `Θ(x²)`: confirmed, cleanly.** Insertion slopes are 0.97–1.03
  against 1.87–1.94, with an `x^1.5` middle ground for ordered tombstones (slope 1.57–1.60),
  as BKK predict. Graveyard is 200× cheaper than backshift in insertion probes at
  `x = 1024`. Rebuild costs `Θ(x)` per operation with a constant of about 4 slots scanned
  plus 8 entries moved, which dominates wall time. As a result, the time advantage over
  ordered linear probing with classical tombstones appears only at `x ≈ 1024` (load
  `1 − 2⁻¹⁰`). Classical unordered linear probing loses from `x ≈ 64`.
- **Funnel `O(log² δ⁻¹)` worst case vs uniform `Θ(1/δ)`: confirmed.** Fitted exponents
  are 1.80 against `d` (1.87 before finite-`n` truncation) for funnel, and 0.998 per unit
  `d` for uniform. The probe crossover is at `δ ≈ 2^−8.5`.
- **Elastic `O(log δ⁻¹)` worst-case insertion: confirmed.** The exponent is 1.01 against
  `d`, about `2.2d` probes, flat wall time, and it beats uniform at every `δ ≤ 1/8`. It
  needs `c ≥ 2`; with `c = 1`, the expensive case returns `Θ(1/δ)`.
- **Elastic `O(1)` amortized and `O(log δ⁻¹)` worst-case search: not visible at
  `δ ≥ 2⁻¹⁴`.** Measured exponents are `d^0.83` (mean) and `d^1.96` (worst rank). The
  constants in Lemma 3 grow like `d³·2^−√d` until `d ≈ 75`, far beyond any table that
  fits in memory (`δn ≫ 1` needs `n ≫ 2^75`). Even so, the worst-case search is 74×
  smaller than uniform's at `d = 14`. On average, elastic's queries cost 2.4× uniform's
  probes and 4–10× its time.

## Possible new bound

Two of our engineering tactics change the cost *model* rather than the probe count: packed
metadata scanned with word or SIMD operations (the NEON tag compare in `cache`, the
broadword scans in `sets`/`scan`), and laying out what a step reads contiguously. Neither
lowers the probe bounds above, which are tight within their families (Knuth's `Θ(x)`
successful query for linear probing; FKK's `Ω(log² δ⁻¹)`
greedy lower bound). Combined with these tables, they give bounds in other measures:

1. **Graveyard queries in `O(1 + x/w)` word-RAM time** (instead of `O(x)`).
   Store the ordered table in quotient-filter form: an occupied bit and a run-end bit per
   slot, plus a tombstone bit, with a per-64-slot-block offset (Pandey et al.'s RSQF
   layout). Probing slot by slot becomes rank/select over `w`-bit words.
   *Proof sketch.* By BKK Theorem 3, the expected number of slots between `h(u)` and the
   end of `u`'s search is `O(x)`. With block offsets, a query reads `O(1 + L/w)` metadata
   words to cover `L` slots, and compares full keys only within its own hash run, which
   holds `O(1)` keys in expectation (`Poisson(1 − 1/x)` keys plus at most one primitive
   tombstone per hash). Linearity of expectation gives `O(1 + x/w)`. *Unproven / caveats:*
   (a) maintaining block offsets under BKK's shifting insertions costs `O(1 + s/w)` per
   shift of `s` slots. That is fine, but updates still move `Θ(x)` entries (measured
   `≈ 0.6x` shift moves plus `≈ 7.8x` rebuild moves per operation), so **updates stay
   `Θ(x)`; only queries improve**. (b) The tombstone hashes must be recoverable from the
   quotient encoding (primitive tombstones have hashes `⌊2ix⌋`, so a counter suffices; a
   deletion's tombstone keeps its run slot). This was not checked line by line.
   (c) It is not a new state of the art: tiny-pointer / iceberg-style tables achieve `O(1)`
   operations at load `1 − o(1)`. It only improves the linear-probing family. Not implemented.
2. **Funnel hashing in `O(log δ⁻¹)` cache lines worst case, while staying greedy.**
   Give each bucket a contiguous array of `f`-bit fingerprints compared with one SIMD
   operation. *Proof sketch.* By construction, an operation visits at most one bucket per
   level (`α = O(log δ⁻¹)` buckets) plus `O(1)` expected and `O(log log n)` worst-case
   slots in the special array (Theorem 2's proof). If `β·f ≤ 8B` bits (`B` = line size in
   bytes), each bucket is one or two lines. A fingerprint false positive costs one key-line
   access with probability `β·2⁻ᶠ` per level, so `f ≥ log₂(αβ)` keeps the expected extra
   accesses `O(1)`. The total is `O(log δ⁻¹)` lines, and `O(log δ⁻¹)` word-RAM time when
   `w ≥ β·f = Θ(log δ⁻¹ · log log δ⁻¹)`. That matches elastic's worst-case *probe* bound
   with a greedy scheme and contiguous memory. It does not contradict the `Ω(log² δ⁻¹)`
   lower bound, which counts slots, not lines. *Evidence:* with plain 8-byte keys (8 per
   line), funnel's worst lines already grow only `∝ d^1.61` against `d^1.80` for its probes,
   and its query lines drop below elastic's from `d = 7`. *Unproven:* we found no
   statement of this corollary in the literature, but did not search exhaustively. For
   fixed `w = 128` (NEON) and `B = 64`, the condition `β·f ≤ 512` holds up to `d ≈ 25`, so
   on real hardware this is a constant-factor gain. Not implemented.
3. **Graveyard rebuild constant: constants only.** The rebuild can be done in one
   out-of-place merge pass (about 4x moves per operation instead of 7.8x) or spread over
   the window. The `Θ(x)` amortized term is inherent to rebuilding `n` slots every
   `n/(4x)` operations.

Neither 1 nor 2 is a provably better bound than the best known for the problem; each is a
better bound than the table it modifies, in a cost model the original theorem does not
address.

## Caveats

- `n` is fixed per experiment: `2^24` for the deletion workloads (so `n/x² ≥ 16`) and `2^22`
  for insertion only (so `δn ≥ 256`). Finite-`n` effects are visible at `x ≥ 256` for
  `Θ(x²)` tables and in funnel's level count for `d ≥ 8`.
- The probe sequences for uniform, elastic and funnel come from a heuristic mixer, not from
  the fully random functions the theorems assume. Homes come from tabulation hashing, which
  is provably sufficient only for the linear-probing results.
- "Worst-case expected" is estimated by the maximum window mean, which is biased upward by
  noise. Uniform's last-window ratios (0.86–1.09 of `1/δ` at `d = 13, 14`) show the size of
  that noise.
- The `max_j` cap on elastic's query streams, the equal-hash tombstone reuse in ordered
  insertion, and the stash in funnel are our additions; each is noted where it appears above.
- Wall times come from a shared machine: medians of 3, with outlier rows (for example
  `d = 6` and `d = 14` in the insertion-only table) inflated 2–4× by other jobs.
