# Exact top-k (k smallest) in O(k) memory — results

Module: `src/topk/` (`mod.rs` API, baselines and driver; `kernel.rs` block kernels; `radix.rs`
final sort; `tests.rs`), bench: `benches/topk.rs`.

Semantics: `k_smallest(&[u32], k)` / `k_smallest_f32(&[f32], k)` / streaming
`KSmallest::<u32|f32>` return the k smallest values, sorted ascending, as a multiset (ties
included). If `k >= n`, they return all `n` values. The input is never mutated or copied.
`f32` is ordered like `f32::total_cmp`, using the monotone key `bits ^ (sign ? !0 : 0x8000_0000)`:
`-NaN < -inf < … < -0.0 < +0.0 < … < +inf < +NaN`. NaNs take part like any other value:
positive NaNs are the largest keys, negative NaNs the smallest, and payloads survive the round
trip. The tests compare bit patterns.

## Design

`KSmallest` holds a candidate buffer of `cap = max(4k, k + 64)` keys plus a 64-key landing zone,
and a bound `lim`. Keys `<= lim` are accepted. Once the buffer has held `k` keys, `lim` is the
current k-th smallest minus one. Equal keys are indistinguishable, so rejecting ties with the
k-th never changes the multiset. If the k-th smallest becomes 0, the scan stops early.

1. **Block skip** (`kernel::min64`): input is read in blocks of 64. A block is skipped when its
   minimum exceeds `lim`. On NEON that is a 15-op `umin` tree and one `uminv`, with no
   per-lane compare.
2. **Compaction** (`kernel::compact64`): a block with a hit is compacted into the buffer with
   the 16-entry `tbl` shuffle table ported from `scan::compact`, at 6.5 ns per 64 keys
   (portable branchless scalar: 17 ns).
3. **Shrink**: when the buffer reaches `cap`, `select_nth_unstable(k-1)` keeps the k smallest
   and tightens `lim`. Each shrink costs O(cap) and frees at least `cap - k >= 3k` slots, so the
   worst case is linear.
4. **Interleave** (transplanted from `scan`/`sets`): the two halves of the slice, or of each
   streamed chunk, are filtered in one loop, so two independent reduction chains and two
   prefetch streams run at once. A hit in either half re-checks each block before
   compacting it.
5. **Warm start** (slice API): 128 evenly spaced runs of 16 keys (2048 keys, 128 cache
   lines) are copied into the buffer. `lim` is seeded with their j-th smallest, where
   `j = max(e + 3√e + 2, 17)` and `e = k·2048/n` is the expected sample rank of the k-th
   smallest. The floor of 17 (one more than a run) means a sorted input cannot put all `j`
   sample keys inside one run.
   - If `j >= k`, the seed is provably safe: at least k input keys are `<= seed`.
   - Otherwise it is an estimate. If fewer than `k` keys pass, the slice is rescanned with
     the safe seed (`j = k`, when `k <= 2048`) or without a seed, so the result stays exact.
6. **Final sort** (`radix.rs`): select the k smallest of the surviving candidates, then sort
   them with a 3×11-bit LSD radix sort. The sort skips constant digits and borrows its
   scratch space from the buffer's spare tail (`cap >= 4k`). For `k < 2048` it uses
   `sort_unstable`.

## Machine and method

- Apple M4 (4 P + 6 E cores), P-core L1D 128 KiB, L2 16 MiB, 16 GB RAM, 128-byte cache lines,
  macOS 26.5. Rust 1.100.0, `lto = "fat"`, `codegen-units = 1`.
- Criterion 0.7, `--warm-up-time 1 --measurement-time 3`, 10 samples, mean estimate, in µs.
  Other agents benchmarked at the same time (load average 3–6), so expect ±10–20 % noise, and
  more on the DRAM-sized `n = 1e7` rows. In the `n = 1e7` table, the heap, copy + select and
  pruned columns for uniform/ascending with `k <= 1e4` come from a quieter repeat run; the
  itertools columns come from the first run.
- Every iteration runs on the same, already-generated slice, so `n = 1e6` (4 MB) sits in L2 and
  `n = 1e7` (40 MB) comes from DRAM.
- Inputs:
  - `uniform`: random `u32`.
  - `ascending` / `descending`: `i·⌊2^32/n⌋`, all distinct.
  - `dups`: random values in `0..64`.
- Baselines:
  - `BinaryHeap` max-heap of size k with `peek_mut` replacement.
  - itertools 0.14 `k_smallest` (a heap) and `k_smallest_relaxed` (a 2k buffer plus select).
  - copy + `select_nth_unstable` + `sort_unstable` of the prefix, which needs O(n) memory.
- "pruned" is `k_smallest` with `DEFAULT` (`factor 4, min_slack 64`, interleave and warm start
  on). "vs best O(k)" compares against the fastest of the three O(k)-memory baselines.

## Headline: slices, time in µs (lower is better)

### n = 1e6

| input | k | `BinaryHeap` | itertools `k_smallest` | `k_smallest_relaxed` | copy + select (4n B) | **pruned** | vs best O(k) | vs copy+select |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 10 | 361 | 349 | 428 | 1,284 | **65.8** | 5.3× | 19.5× |
| uniform | 100 | 349 | 363 | 469 | 1,178 | **71.7** | 4.9× | 16.4× |
| uniform | 10,000 | 1,969 | 2,404 | 1,119 | 1,365 | **308** | 3.6× | 4.4× |
| uniform | 100,000 | 15,856 | 15,443 | 3,857 | 2,226 | **746** | 5.2× | 3.0× |
| ascending | 10 | 325 | 304 | 456 | 1,192 | **49.8** | 6.1× | 23.9× |
| ascending | 100 | 378 | 302 | 447 | 1,136 | **46.7** | 6.5× | 24.3× |
| ascending | 10,000 | 518 | 596 | 565 | 1,619 | **143** | 3.6× | 11.3× |
| ascending | 100,000 | 2,358 | 2,601 | 1,289 | 1,840 | **555** | 2.3× | 3.3× |
| descending | 10 | 7,943 | 8,045 | 4,666 | 854 | **44.0** | 106.1× | 19.4× |
| descending | 100 | 13,096 | 14,044 | 3,756 | 1,070 | **66.6** | 56.4× | 16.1× |
| descending | 10,000 | 16,826 | 17,076 | 3,277 | 1,200 | **131** | 25.1× | 9.2× |
| descending | 100,000 | 20,507 | 20,020 | 3,196 | 1,825 | **657** | 4.9× | 2.8× |
| dups | 10 | 430 | 366 | 460 | 942 | **3.3** | 110.9× | 285.4× |
| dups | 100 | 285 | 325 | 435 | 917 | **4.5** | 63.5× | 204.1× |
| dups | 10,000 | 1,837 | 1,499 | 986 | 1,044 | **189** | 5.2× | 5.5× |
| dups | 100,000 | 10,349 | 10,579 | 2,311 | 1,200 | **735** | 3.1× | 1.6× |

### n = 1e7

| input | k | `BinaryHeap` | itertools `k_smallest` | `k_smallest_relaxed` | copy + select (4n B) | **pruned** | vs best O(k) | vs copy+select |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 10 | 2,539 | 3,556 | 5,156 | 8,782 | **539** | 4.7× | 16.3× |
| uniform | 100 | 2,550 | 2,627 | 4,496 | 8,776 | **506** | 5.0× | 17.3× |
| uniform | 10,000 | 5,407 | 6,488 | 7,086 | 8,642 | **1,332** | 4.1× | 6.5× |
| uniform | 100,000 | 26,585 | 26,343 | 8,788 | 9,368 | **2,475** | 3.6× | 3.8× |
| ascending | 10 | 2,518 | 2,577 | 4,651 | 9,342 | **514** | 4.9× | 18.2× |
| ascending | 100 | 2,530 | 6,489 | 9,129 | 9,152 | **503** | 5.0× | 18.2× |
| ascending | 10,000 | 2,838 | 2,706 | 3,907 | 9,563 | **559** | 4.8× | 17.1× |
| ascending | 100,000 | 4,434 | 4,428 | 4,570 | 9,763 | **965** | 4.6× | 10.1× |
| descending | 10 | 65,493 | 66,303 | 40,145 | 7,912 | **560** | 71.7× | 14.1× |
| descending | 100 | 91,961 | 102,070 | 26,882 | 7,259 | **581** | 46.2× | 12.5× |
| descending | 10,000 | 125,130 | 125,530 | 21,837 | 7,277 | **651** | 33.6× | 11.2× |
| descending | 100,000 | 173,700 | 172,690 | 22,639 | 8,051 | **1,007** | 22.5× | 8.0× |
| dups | 10 | 2,518 | 2,520 | 3,798 | 8,589 | **1.8** | 1423.7× | 4855.7× |
| dups | 100 | 2,522 | 2,536 | 3,798 | 10,864 | **3.1** | 826.7× | 3561.7× |
| dups | 10,000 | 3,554 | 3,402 | 4,131 | 8,602 | **128** | 26.7× | 67.4× |
| dups | 100,000 | 16,103 | 16,215 | 7,117 | 8,873 | **2,423** | 2.9× | 3.7× |

Across all 32 cells, pruned beats the best O(k)-memory baseline by 2.3–111× at `n = 1e6`
(2.9–1400× at `1e7`), and beats the O(n)-memory copy + select by 1.6–285× (3.7–4900×). The
largest factors come from `dups` with small k: once k zeros are held, the scan stops.
Without the `dups` rows, the gain over copy + select is 2.8–24× (3.8–21×).

Speed in input values per second: with `k <= 100`, pruned filters at 14–23 G values/s from L2
and 17–20 G values/s from DRAM. A plain `fold(min)` over the same data reaches 25 (L2) and 17
(DRAM) G values/s, so for small k the filter runs at memory speed.

## Ablation (µs)

`no interleave` = one stream; `no warm start` = no sample seed; `neither` = both off;
`portable` = both transplants on, but auto-vectorized min + branchless scalar compaction instead
of NEON.

| input | n | k | pruned | no interleave | no warm start | neither | portable |
|---|---:|---:|---:|---:|---:|---:|---:|
| uniform | 1e+06 | 10 | 65.8 | 63.5 | 49.6 | 66.0 | 68.4 |
| uniform | 1e+06 | 100 | 71.7 | 68.1 | 61.7 | 78.9 | 90.8 |
| uniform | 1e+06 | 10,000 | 308 | 309 | 416 | 398 | 426 |
| uniform | 1e+06 | 100,000 | 746 | 731 | 1,504 | 1,098 | 856 |
| ascending | 1e+06 | 10 | 49.8 | 65.1 | 57.1 | 61.3 | 56.7 |
| ascending | 1e+06 | 100 | 46.7 | 50.4 | 49.8 | 52.8 | 49.3 |
| ascending | 1e+06 | 10,000 | 143 | 156 | 137 | 133 | 106 |
| ascending | 1e+06 | 100,000 | 555 | 551 | 890 | 984 | 678 |
| descending | 1e+06 | 10 | 44.0 | 49.6 | 1,182 | 2,083 | 58.8 |
| descending | 1e+06 | 100 | 66.6 | 68.7 | 920 | 1,742 | 68.2 |
| descending | 1e+06 | 10,000 | 131 | 132 | 966 | 1,792 | 134 |
| descending | 1e+06 | 100,000 | 657 | 672 | 1,533 | 1,722 | 707 |
| dups | 1e+06 | 10 | 3.3 | 3.6 | 0.6 | 0.6 | 3.4 |
| dups | 1e+06 | 100 | 4.5 | 4.3 | 3.1 | 3.8 | 5.1 |
| dups | 1e+06 | 10,000 | 189 | 178 | 310 | 285 | 243 |
| dups | 1e+06 | 100,000 | 735 | 654 | 1,354 | 1,209 | 945 |
| uniform | 1e+07 | 10 | 539 | 590 | 564 | 564 | 567 |
| uniform | 1e+07 | 100 | 506 | 567 | 629 | 576 | 633 |
| uniform | 1e+07 | 10,000 | 1,332 | 1,200 | 2,775 | 1,431 | 1,666 |
| uniform | 1e+07 | 100,000 | 2,475 | 2,313 | 3,345 | 3,211 | 3,310 |
| ascending | 1e+07 | 10 | 514 | 560 | 667 | 557 | 693 |
| ascending | 1e+07 | 100 | 503 | 564 | 1,404 | 591 | 720 |
| ascending | 1e+07 | 10,000 | 559 | 642 | 618 | 665 | 632 |
| ascending | 1e+07 | 100,000 | 965 | 1,064 | 1,224 | 1,552 | 1,165 |
| descending | 1e+07 | 10 | 560 | 588 | 8,359 | 15,412 | 547 |
| descending | 1e+07 | 100 | 581 | 653 | 6,581 | 12,747 | 638 |
| descending | 1e+07 | 10,000 | 651 | 706 | 6,126 | 11,269 | 670 |
| descending | 1e+07 | 100,000 | 1,007 | 1,084 | 6,442 | 11,225 | 1,009 |
| dups | 1e+07 | 10 | 1.8 | 1.7 | 0.4 | 0.4 | 1.9 |
| dups | 1e+07 | 100 | 3.1 | 3.0 | 3.8 | 2.5 | 3.3 |
| dups | 1e+07 | 10,000 | 128 | 136 | 314 | 278 | 198 |
| dups | 1e+07 | 100,000 | 2,423 | 2,450 | 8,256 | 14,539 | 3,153 |

What the ablation shows:
- **Warm start** makes descending input cheap. Every descending key is a new minimum, so the
  running threshold never prunes: without a seed, every block is compacted and the buffer
  shrinks every `cap - k` keys. At `1e7` that takes 11–15 ms with neither transplant and
  6–8 ms with interleave alone, both slower than copy + select. The sample's last run is the
  input's tail, so the seed admits about k keys: 0.56–1.0 ms. It also halves
  the large-k cases (k = 1e5: 1.50 → 0.75 ms uniform at `1e6`, 8.3 → 2.4 ms dups at `1e7`),
  because it skips the "accept everything until the buffer first fills" phase. It costs
  2–3 µs (128 strided cache lines plus a 2048-key select), which shows only where the answer
  is found within microseconds anyway (`dups`, k ≤ 100: 0.4–0.6 → 1.8–3.3 µs).
- **Interleave** is worth 5–15 % on DRAM-resident input (`1e7`: e.g. uniform k = 100 567 →
  506 µs, ascending k = 1e4 642 → 559 µs), because two prefetch streams and two independent
  `umin` chains are in flight. From L2 (`1e6`) it is within noise. Its other benefit is
  robustness. Without a warm start (`no warm start` vs `neither`) it halves the descending
  cost, because the second half's small keys tighten the bound for the first half. The same
  holds for streamed chunks: the stream bench's descending k = 10 case dropped 162 → 90 ms
  when `extend_from_slice` started interleaving the halves of each 4096-key chunk.
- **NEON vs portable**: the skip test auto-vectorizes, so the portable build is within noise
  whenever few blocks hit. NEON compaction (6.5 vs 17 ns per 64-key block, measured in
  isolation) pays when many blocks hit: k = 1e5 is 8–34 % faster, and `dups` k = 1e4 is
  1.3–1.5× faster.

## f32 (uniform in [-1, 1), n = 1e6, µs)

| k | heap (`total_cmp`) | copy + select (`total_cmp`) | **pruned f32** | pruned f32 portable | pruned u32 (same run) |
|---:|---:|---:|---:|---:|---:|
| 10 | 384 | 836 | **69.9** | 72.4 | 65.8 |
| 100 | 400 | 831 | **85.1** | 103 | 71.7 |
| 10,000 | 2,622 | 899 | **338** | 387 | 308 |
| 100,000 | 17,496 | 1,785 | **654** | 642 | 746 |

The key transform costs 3 NEON ops per 4 lanes (`sshr`, `orr`, `eor`) and stays within 20 %
of the `u32` path (at k = 1e5, f32 measured faster, which is noise). `total_cmp` baselines pay
for the comparator on every comparison.

## Streaming, n = 1e8 generated on the fly (ms)

Values are generated 4096 at a time into a stack array (murmur3 finalizer of the index for
`uniform`), so no input array exists. `generate_only` XOR-folds the generated values. Its cost
is a floor that every variant pays.

| input | k | generate only | `BinaryHeap` | **`KSmallest`** |
|---|---:|---:|---:|---:|
| uniform | 10 | 18.9 | 66.6 | **18.2** |
| uniform | 100 | 18.9 | 66.6 | **18.3** |
| uniform | 10,000 | 18.9 | 69.8 | **20.5** |
| uniform | 100,000 | 18.9 | 101.4 | **30.0** |
| ascending | 10 | 11.0 | 58.3 | **10.1** |
| ascending | 10,000 | 11.0 | 58.4 | **10.1** |
| ascending | 100,000 | 11.0 | 60.3 | **11.0** |
| descending | 10 | 14.2 | 648.8 | **92.1** |
| descending | 100 | 14.2 | 939.0 | **82.5** |
| descending | 10,000 | 14.2 | — | **139.2** |
| descending | 100,000 | 14.2 | — | **130.4** |

For uniform and ascending streams, filtering is hidden behind generation; `KSmallest` is
3.4–5.8× faster than the heap. The descending rows are from the repeat run, after
`extend_from_slice` started interleaving. The heap baseline was not run for descending
k ≥ 1e4, because it would take seconds per iteration.

## Memory (bytes of extra state vs k)

`KSmallest` allocates `4·(cap + 64)` bytes at most, `cap = max(4k, k + 64)`. The buffer
grows lazily. The slice API also puts the 2048-key warm-start sample in that buffer (at least
8 KiB), and the final radix sort uses a 24 KiB stack histogram (only for k ≥ 2048). The radix
sort's k-key scratch is the buffer's spare tail. The `memory_is_bounded_by_k` test asserts
the bound.

| k | pruned stream | pruned slice | `BinaryHeap` / itertools `k_smallest` | `k_smallest_relaxed` | copy + select |
|---:|---:|---:|---:|---:|---:|
| 10 | 552 B | 8 KiB | 40 B | 80 B | 4n (4 MB at 1e6) |
| 100 | 1.8 KiB | 8 KiB | 400 B | 800 B | 4n |
| 10,000 | 160 KiB (+24 KiB stack) | same | 40 KiB | 80 KiB | 4n |
| 100,000 | 1.6 MB (+24 KiB stack) | same | 400 KB | 800 KB | 4n |

Memory is 4× a heap's (16 B·k vs 4 B·k). The tuning table below shows that factor 2 (8 B·k)
gives up little except on `dups`.

## Tuning: buffer factor c and min slack s (n = 1e6, µs)

| input | k | c2 s64 | c2 s1024 | c2 s8192 | c4 s64 | c4 s1024 | c4 s8192 | c8 s64 | c8 s1024 | c8 s8192 | c16 s64 | c16 s1024 | c16 s8192 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 10 | 38.5 | 48.0 | 69.6 | 40.9 | 50.2 | 69.7 | 44.6 | 53.0 | 70.9 | 40.4 | 59.8 | 99.3 |
| uniform | 100 | 64.4 | 79.2 | 158 | 55.8 | 65.9 | 166 | 78.7 | 86.4 | 174 | 71.3 | 70.9 | 149 |
| uniform | 10,000 | 345 | 413 | 354 | 336 | 355 | 347 | 323 | 288 | 329 | 304 | 295 | 295 |
| uniform | 100,000 | 652 | 671 | 676 | 812 | 749 | 698 | 699 | 720 | 705 | 698 | 723 | 818 |
| descending | 10 | 47.1 | 45.6 | 47.5 | 47.7 | 47.0 | 55.7 | 51.4 | 49.0 | 48.9 | 45.1 | 36.8 | 37.1 |
| descending | 100 | 51.3 | 45.8 | 44.6 | 53.7 | 55.6 | 55.0 | 56.5 | 54.2 | 45.4 | 44.5 | 44.7 | 51.7 |
| descending | 10,000 | 107 | 106 | 90.4 | 90.5 | 106 | 90.2 | 90.3 | 90.2 | 90.2 | 90.4 | 90.4 | 90.2 |
| descending | 100,000 | 534 | 533 | 533 | 533 | 532 | 533 | 533 | 538 | 532 | 533 | 533 | 533 |

A small slack wins for small k (uniform k = 100: s64 56 µs vs s8192 166 µs). Until the first
shrink, the bound is only the seed, so a large slack admits many more keys before tightening.
For descending input, a larger buffer amortizes the shrinks better (stream c16 s1024: 67 vs
90 ms at k = 10), but costs 4× the memory. In an earlier sweep (harness, min of 30 runs),
`dups` k = 1e4 with c = 2 was 2.3× slower (520 vs 222 µs): with 64 distinct values, the buffer
refills almost immediately after each shrink. c = 4, s = 64 is the default.

## When filtering stops paying

Pruning pays when few keys survive. Three cases make many keys survive:

1. **Descending order** (for k smallest, descending is the adversary; ascending is the easy
   case). Each key is a new minimum.
   - With the warm start or interleaving, the slice API handles it (table above).
   - A pure stream has no sample. Interleaving within each chunk only halves the work:
     0.8–1.4 ns/key (82–139 ms per 1e8) vs the heap's 6.5–9.4 ns/key. It is still 7–11×
     faster than the heap, but 4–8× slower than on a random stream.
2. **A sample-fooling adversary.** Both halves descend, the second half lies above the
   first, and every sampled run holds `u32::MAX`. The seed is then useless, and the
   interleave has nothing to gain. Harness, min of 20 runs, n = 1e6:

   | k | heap | copy + select | pruned | pruned c16 s1024 |
   |---:|---:|---:|---:|---:|
   | 10 | 3,392 | 917 | 783 | 490 |
   | 100 | 5,167 | 916 | 644 | 523 |
   | 10,000 | 6,128 | 975 | 659 | 577 |
   | 100,000 | 9,126 | 1,662 | 1,036 | 1,342 |

   The worst case stays linear: each shrink costs O(cap) and frees at least 3k slots. It is
   still slightly faster than copy + select, with O(k) memory, and 4–9× faster than the heap.
   (A first version of this adversary with halves at exactly n/2 did not fool the interleave:
   its second stream starts at a multiple of 64 below n/2, inside the first half's tail.)
3. **Large k/n.** Uniform input, n = 1e6, harness, min of 20 runs:

   | k/n | 0.001 | 0.01 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.9 |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | copy + select (µs) | 783 | 833 | 1,116 | 1,491 | 2,359 | 3,347 | 5,335 | 9,360 |
   | pruned (µs) | 104 | 223 | 350 | 486 | 770 | 1,081 | 1,692 | 2,810 |
   | heap (µs) | 397 | 1,758 | 6,755 | 12,223 | 20,688 | 26,720 | 33,748 | 41,253 |

   Above about k/n = 0.05, filtering itself gains little: most blocks hit. The remaining
   win comes from the 3×11-bit radix sort of the output (2.4 ns/key vs `sort_unstable`'s
   7.8 ns/key at 1e5 keys), and copy + select could use that sort too. Compared like that,
   at k/n ≥ 0.1 the two approaches cost about the same, and pruned keeps the O(k) memory.

## Correctness

`cargo test --release --lib -- topk::` passes 9 tests:
- `matches_baseline_small` and `matches_baseline_large` cover:
  - n = 0..=300, 511–513, 1000, 4097, 16 384, 100 003 and 300 000;
  - 9 value modes: uniform, ascending, descending, `0..16`, all-equal, all-0, all-MAX,
    {0, 1, MAX−1, MAX}, and MAX − small;
  - k ∈ {0, 1, 2, 3, 63, 64, 65, n/2, n−1, n, n+1, random} (large inputs: k up to n−1);
  - 24 configs: SIMD on/off × interleave × warm start × (factor, slack) ∈ {(4,1024), (2,1),
    (3,64)}.

  The heap baseline and `k_smallest` must also match copy + select exactly.
- `matches_itertools`: itertools `k_smallest` and `k_smallest_relaxed` agree too.
- `streaming_matches_baseline`: random chunk sizes 0..5000, mixing `push` and
  `extend_from_slice`, k up to above n, three configs.
- `misleading_sample_falls_back`: the sample runs hold the 2048 smallest keys, so the
  estimated seed admits fewer than k. The test asserts that the fallback path runs, then
  checks the result against copy + select.
- `f32_key_is_total_order` (200 000 random pairs, including ±NaN with payloads, ±0, ±inf
  and subnormals) and `f32_matches_baseline`: bit-exact against `total_cmp`-based heap and
  copy + select.
- `radix_sort_matches_sort_unstable`, `memory_is_bounded_by_k`.

`cargo clippy --release --all-targets` reports nothing in `topk`.
`cargo check --target x86_64-apple-darwin --all-targets` passes: off aarch64, the portable
kernels are used.

## What did not work

- **Contiguous 64-key sample blocks with a small j.** On sorted input, the sample's j
  smallest keys all sit in one block, so the seed admitted only j < k keys. Every
  ascending/descending call then fell back to a full rescan, and the fallback (no seed)
  restored the descending worst case: 777 µs at `1e6`. Fixes: runs of 16 with `j ≥ 17`,
  and a fallback to the provably safe `j = k` seed.
- **A `1.5·e` margin on the sample rank.** It admitted about 1.4× more keys than
  `e + 3√e + 2` at k = 1e5 with no measurable gain in safety.
- **`min_slack = 1024`** (the first default). For k = 10 on uniform input, 1720 of 15 625
  blocks were compacted before the first shrink tightened the bound: 55 µs vs 42 µs with 64.
- **Compacting both blocks** whenever either half had a hit. This doubled compaction work;
  each block is now re-checked first.
- **A seed of 0 waited for the buffer to fill** (`dups`, 20 µs). A held count of k zeros now
  ends the scan at once (2 µs).
- **`sort_unstable` for the output.** It was 820 µs of the 1.0 ms total at k = 1e5. The
  3×11-bit LSD radix sort takes 240 µs. A 4×8-bit radix sort beat both at 2000 keys (5 vs
  9 µs) but was slower from 5000 keys up. Only the 11-bit sort is kept, with `sort_unstable`
  below `MIN_LEN` = 2048, which leaves a few µs on the table for k ≈ 1000–4000.
- **Radix-sorting all survivors instead of select + sort.** Select costs 0.8 ns/key and
  radix 2.4, so select first.

## Next ideas

- A histogram-based approximate shrink: one 11-bit histogram pass picks a bucket boundary
  holding at least k keys, then NEON compaction keeps that bucket. This would replace
  `select_nth_unstable` on the hot shrink path for high-survival inputs such as descending
  streams.
- An adaptive buffer for streams: grow c when shrinks recur within a few blocks (a
  descending stream), shrink it back when the bound stabilizes.
- AVX2 kernels for x86 (`vpminud` tree plus the `scan::compact` permute table). They are
  unmeasured; the portable path is already auto-vectorized there.
- Top-k of (key, payload) pairs: filter on keys and keep indices in the same buffer.
