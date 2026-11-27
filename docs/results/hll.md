# hll: HyperLogLog with compressed registers (HyperLogLogLog)

Distinct counting over 64-bit hashes, precision `p` in 4..=18 (`m = 2^p` registers). Module
`algo::hll`: reference [`RefHll`](../../src/hll/reference.rs) (u8 per register), [`Dense6`](../../src/hll/dense6.rs)
(6-bit packed, the Redis layout), [`Hlll<K>`](../../src/hll/hlll.rs) (`Hlll3`, `Hlll4`: HyperLogLogLog,
Karppa & Pagh, KDD'22). Estimators in [`mod.rs`](../../src/hll/mod.rs): Ertl's improved raw estimator
(arXiv 1702.01284, Alg. 6) and the classic estimator with linear counting. Bench: `benches/hll.rs`.

Register `j` = top `p` hash bits. Rank = 1 + leading zeros of the other `64 - p` bits, capped at `65 - p`.
Items are hashed with `mix64` (MurmurHash3 `fmix64`, a bijection, so `mix64(0..n)` gives exactly `n`
distinct hashes).

Machine: Apple M4 MacBook Air, macOS 26.5, Rust 1.100, `lto = "fat"`, `codegen-units = 1`. Other agents
ran benchmarks at the same time. The last runs were about 2× slower across the board than the earlier
quiet runs, so absolute times below come from the quiet stats run unless noted. Ratios within a run held.

## Correctness

All sketches produce the same register values as the u8 reference on every stream, so the estimates
match to the bit. Both estimators read only the register histogram, through one shared function. The
tests (`cargo test --release --lib -- hll::`, 13 tests) compare registers, histogram and both estimates
after every chunk of single and batch inserts, for p = 4..14. They cover:

- uniform hashes;
- hashed counters;
- skewed ranks;
- rising ranks with laggard registers, which create exceptions below the window;
- ranks near the maximum (`65 - p`), and every register saturated at it (p = 4, 9, 12, 18);
- one item repeated 1000 times;
- empty sketches, including empty-into-full, full-into-empty and empty+empty merges;
- merges across fill levels 0 .. 300m, so the bases differ in both directions, plus self-merge;
- inserts after a merge;
- a forced rebase to every base from 0 to 64−2^K, followed by inserts and merges.

`check_invariants` recomputes every cached field (window counts, min and its count, exception lists,
markers, edge counters, spare-bit flags, padding) after each step.

The forced-rebase test found a real bug: a no-op rebase (`nb == base`) dropped the above-window list.
It is fixed.

## Memory (bytes per sketch: inline struct + live heap, from a counting allocator)

Stream `mix64(0..n)`. Final size at 1e9, peak over the whole stream in parentheses (sampled every 4096
inserts):

| p | u8 ref | `hyperloglockless` | `hyperloglogplus` (1e8) | dense6 | **hlll3** | hlll4 |
|---|---:|---:|---:|---:|---:|---:|
| 12 | 4120 | 4144 | 10320 | 3098 | **2138 (2375)** | 2222 (2273) |
| 14 | 16408 | 16432 | 40286 | 12314 | **7853 (8285)** | 8369 (8429) |
| 16 | 65560 | 65584 | 162452 | 49178 | **31283 (31877)** | 33026 (33053) |

- **hlll3 vs dense6:** −31 % at p = 12, −36 % at p = 14 and p = 16.
- **hlll3 vs u8:** −48 % at p = 12, −52 % at p = 14 and p = 16.
- **hlll4:** −28 % to −33 % vs dense6. It has almost no exceptions (2–22), so its size barely changes
  over the stream.
- **Over the stream:** hlll3 grows from about 3.05 bits/register (empty) to its peak around n ≈ 10m–100m,
  then stays flat. The peak is 2–11 % above the final size.

The hlll3 dense part takes 3.05 bits/register: 21 three-bit fields per `u64`, so one spare bit per word.
The exception list held 1.5–3 % of registers, which matches the analytic optimum of 2.5–3.1 % for an
8-value window. At p = 16 the exceptions are 1922 × 3 B.

In the paper's accounting (`3m + |S|(p + 6)` bits, no struct, no slack) the p = 16 sketch at 1e9 is 3.65
bits/register: 39 % below 6-bit, as the paper reports. Our measured 3.82 bits/register adds 24-bit list
entries, word padding, the 6 % growth slack of the lists and about 150 B of struct.

## Insert speed (ns/insert, hashing excluded)

Steady state: the ns/insert within the last decade (1e8, 1e9] of the stream (quiet run):

| p | u8 ref | u8 batch | `hyperloglockless` | `hyperloglogplus` (1e8 decade) | dense6 | **hlll3** | hlll3 batch | hlll4 | hlll4 batch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 0.57 | 0.65 | 1.10 | 1.37 | 1.17 | **0.42** | 0.38 | 0.41 | 0.39 |
| 14 | 0.47 | 0.54 | 0.92 | 1.18 | 0.97 | **0.42** | 0.38 | 0.43 | 0.39 |
| 16 | 0.67 | 0.71 | 0.93 | 1.15 | 1.01 | **0.45** | 0.42 | 0.43 | 0.41 |

Once warm, HLLL is 2.2–2.6× faster than the 6-bit dense layout and 1.1–1.6× faster than the byte
reference. The reason is work skipping: an insert with `rank <= min register` returns after computing the
rank, without touching memory. At n = 1e9 and p = 16, min = 11, so only 1 in 2048 inserts goes further.

The loaded final run gave the same ranking: hlll 0.77–0.91 ns, u8 0.9–1.3 ns, dense6 1.8–2.3 ns.

**Cold phase (n ≲ 30m): HLLL is slower.** Decade (1e5, 1e6] at p = 16:

| sketch | ns/insert |
|---|---:|
| u8 ref | 0.67 |
| dense6 | 0.97 |
| hlll4 | 3.5 |
| hlll3 | 6.8 |

Rerun after the spare-bit flag (below), with a micro-benchmark of fresh sketches × 1e6 inserts at
p = 16: hlll3 went from 9.5 to 5.8 ns, against dense6 at 1.1 ns. Cumulative ns/insert over the whole
1e9 stream is below the u8 reference anyway: 0.43–0.49 at all three p.

Criterion, 65536 fresh items into a sketch warmed with 1e7 items (λ = n/m only 150 at p = 16, so not
fully warm), quiet run:

| p | u8 ref | dense6 | hlll3 | hlll4 |
|---|---:|---:|---:|---:|
| 12 | 0.87 | 1.41 | 0.51 | 0.47 |
| 14 | 0.60 | 1.16 | 0.61 | 0.61 |
| 16 | 0.65 | 1.30 | 1.10 | 1.41 |

All values in ns/item.

## Merge and estimate

Two sketches of 1e7 disjoint items each (`merge`), and 1e7 ∪ 1e5 (`merge_small`, bases differ). Numbers
are from the final, loaded run, so compare within a column. Estimate times are from the quiet run.

| p = 16 | u8 ref | dense6 | hlll3 | hlll4 | `hyperloglockless` | `hyperloglogplus` |
|---|---:|---:|---:|---:|---:|---:|
| merge | 3.8 µs | 15.0 µs | 123 µs | 87 µs | 86 µs | 165 µs |
| merge_small | 4.1 µs | 15.6 µs | 68 µs | 41 µs | – | – |
| estimate | 65 µs | 57 µs | **4.0 µs** | **0.13 µs** | 1.4 ns (sum kept incrementally) | 60 µs |

At p = 14: merge took 38 µs (hlll3) and 10 µs (hlll4), against 4.3 µs for dense6. Estimate took 0.92 µs
and 0.075 µs, against 15 µs for u8.

- **Estimate:** HLLL keeps per-offset counts of the window, so the histogram costs
  `O(exceptions + 64)` instead of `O(m)`. That is 16× (hlll3) to 500× (hlll4) faster than a register
  scan. `hyperloglockless` keeps the harmonic sum up to date on every insert, so its estimate is O(1),
  but its inserts are about 2× slower.
- **Merge:** HLLL merges without decoding registers one by one.
  - The other sketch's 3- or 4-bit offsets are shifted to this sketch's base with a SWAR saturating
    subtract, then combined with a SWAR field-wise max.
  - Only registers that are exceptions in either sketch are computed exactly.
  - A SWAR popcount recount rebuilds the window counts.
  - Moving the base after the merge is also SWAR: a per-word mask finds the registers that leave the
    window.
  - SWAR merge and SWAR rebase cut merge time 3.6× (442 → 123 µs at p = 16) and merge_small 10×
    (681 → 68 µs).
  - It is still 4–8× slower than dense6 and 20–30× slower than the u8 max loop. The recount (8 or 16
    compare-and-popcount passes over the words) and the exception passes dominate.

## Design (hlll.rs)

- **Dense part:** `K`-bit offsets from `base`, `64 / K` per word (`K = 3` gives 21 per word with a
  spare top bit).
- **Exceptions:** registers outside `[base, base + 2^K)` live in two sorted lists, one below and one
  above the window. Each entry is 3 bytes, `(j << 6) | value`. The entry's dense field holds a marker:
  `0` for below, `2^K − 1` for above. The markers let the dense field decide almost every update without
  looking at the lists.
- **Insert fast path:**
  - `rank <= min` returns at once.
  - Otherwise a register that is dense and stays in the window is updated branch-free: max, window
    count −1/+1, min-count. A branch here mispredicted on about half of the cold updates.
  - The lists are searched only for a `0` field while the below list is non-empty, or for a `2^K − 1`
    field with a rank above the window.
- **Spare-bit flag (K = 3):** bit 63 of each word is set iff the word holds a below-window exception, so
  most `0` fields skip the search. This cut the p = 16 cold phase from 9.5 to 5.8 ns/insert.
- **Exception lists:** a sorted main run plus a sorted tail of at most 64 entries. A full tail is merged
  into the main run in place, so an insert does not shift the whole list. Lookups use interpolation
  search, because the indices are uniform hashes. The lists grow by 6 % instead of doubling and give
  memory back after removals.
- **Base choice:** counters of exceptions at `base + 2^K` and at `base − 1` trigger a one-step move in
  O(1) whenever moving the window by one would hold more registers. A full-histogram check runs each time
  the lists grow by 1/8 and catches far moves, such as all registers jumping from 0 to the maximum. The
  base is always one-step optimal, and the tests assert it.
- **Dense6:** register `j` sits at bit `6j`, read and written through one unaligned 2-byte window
  (`6j mod 8 <= 6`). Set is branch-free: max and an unconditional store. Merge is a SWAR 6-bit max over
  6-byte chunks.
- **Batch insert:** filters `rank <= min` branch-free in blocks of 64 and prefetches the survivors' words
  when p >= 16. While `min < 3` it skips the filter, because almost nothing would be filtered.

## What failed or did not help

- **Single sorted exception list with O(len) inserts:** in the cold phase at p = 16 every new exception
  shifted about 11 KB. The tail buffer fixed the shifting, but the gain was small, because the real cost
  was elsewhere.
- **Full histogram on every exception growth (HLLL\* trigger):** `O(|S|)` per growth made the cold phase
  2× slower. The O(1) edge counters plus the 1/8-growth check replaced it.
- **One-step trigger alone:** it never moves the base far, so a saturated sketch (all registers
  0 → 61) stayed with every register as an exception. The tests caught this, and the 1/8-growth full check
  fixed it.
- **Data-dependent branches in the dense fast path** (`r <= old`, `r < base`): about 50 % mispredicted in
  the cold phase. Removing them made the cold phase about 1.4× faster.
- **Maintaining the window counts is not the bottleneck:** removing them, which breaks correctness, saved
  nothing measurable. Each `min_cnt` or trigger memory read-modify-write costs about 0.3–0.6 ns.
- **Interpolation search:** no measurable change. The lookups were too few to matter once the flag
  existed.
- **Forcing `base = min`** (the paper's HLLLB) would remove below-window lookups. It doubles the
  exceptions in the steady state (6.1 % vs 3.1 % analytically at p = 16, λ = 2^14), so it was not
  adopted.
- **Prefetch in batch insert:** neutral to slightly negative at p <= 16. Every layout fits the M4's
  128 KB L1D at these p (hlll3 at p = 16 is 25 KB). Batch is 0–10 % faster in the warm phase, from the
  branch-free filter, not from the prefetch.
- **hlll4 vs hlll3:** hlll4 is 5–7 % larger but has nearly no exceptions. That makes its cold phase
  about 2× faster, its estimate 10–30× faster and its merge 1.4–3.5× faster. Pick hlll3 for memory,
  hlll4 for mixed workloads.

## Next ideas

- **Cold phase:** while the below-window list is large (n ≈ m..30m), most of the remaining time is the
  list lookup for `0` fields. Options:
  - a small Bloom filter or hashed bitmap over the below list;
  - allow a base above `min` only once the below list would be tiny;
  - start in dense6 or u8 mode and compress once `min >= 2`.
- **Recount after merge:** NEON byte-level nibble histograms instead of 8/16 SWAR passes. Merge the two
  exception passes into the SWAR word loop.
- **Entries:** `(p + 6)`-bit entries or Elias–Fano coded indices would shrink exceptions by a further
  10–25 %, which matters most at p = 12.
- **x86:** compiles, but was not benchmarked.

## Reproduce

```sh
cargo test --release --lib -- hll::
HLL_STATS_ONLY=1 cargo bench --bench hll            # stream tables (HLL_P=14, HLL_MAX_N=1e8 to limit)
HLL_BENCH_ONLY=1 cargo bench --bench hll -- --warm-up-time 1 --measurement-time 3
```
