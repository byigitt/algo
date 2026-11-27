# Static sorted-u32 lower bound

Semantics everywhere: `sorted.partition_point(|&x| x < q)`, the index into the
original sorted array. Code: `src/search/` (`Sorted`, `Eytzinger`,
`STree<16>`, `STree<32>`, common trait `LowerBound`). Bench: `benches/search.rs`.

## Machine and method

- Apple M4 (4P + 6E), 128 B cache lines, P-core L1d 128 KB, P-cluster L2 16 MB,
  16 GB RAM; macOS 26 (darwin 25.5), Rust 1.100.0, `lto = "fat"`,
  `codegen-units = 1`, no `target-cpu`.
- Keys: `2^k` uniform random `u32`, sorted (duplicates allowed). Queries:
  1e5 uniform random `u32`, generated outside the timed loop.
- `cargo bench --bench search -- --warm-up-time 1 --measurement-time 3`
  (`SEARCH_LOGS=10,22` env var restricts sizes). Criterion mean / 1e5 =
  ns per query.
- Modes:
  - **single**: independent `lower_bound` calls in a loop (throughput;
    out-of-order execution overlaps consecutive queries).
  - **batch**: one `lower_bound_batch` call (queries interleaved in lockstep).
  - **latency**: each query is xored with the previous answer's low bit, so no
    overlap: pure dependent latency.
- Other agents were benchmarking on the same machine (load average ~3);
  repeated runs moved individual numbers by up to ~15%.

## Results (ns/query, lower is better; speedup vs std in parentheses)

| keys | footprint | mode | std | Eytzinger | STree16 | STree32 |
|---|---|---|---|---|---|---|
| 2^10 | 4 KB | single | 4.11 | 6.16 (0.67x) | **2.43 (1.7x)** | 2.75 (1.5x) |
| 2^10 | | batch | 3.92 | 3.35 (1.2x) | **2.02 (1.9x)** | 2.35 (1.7x) |
| 2^10 | | latency | 18.6 | 22.9 (0.81x) | 18.4 (1.0x) | **15.2 (1.2x)** |
| 2^14 | 64 KB | single | 7.42 | 8.88 (0.84x) | **3.76 (2.0x)** | 5.44 (1.4x) |
| 2^14 | | batch | 7.10 | 4.23 (1.7x) | **3.05 (2.3x)** | 3.91 (1.8x) |
| 2^14 | | latency | 26.7 | 30.1 (0.89x) | 26.1 (1.0x) | **24.2 (1.1x)** |
| 2^18 | 1 MB | single | 25.2 | 13.8 (1.8x) | **6.53 (3.9x)** | 10.3 (2.4x) |
| 2^18 | | batch | 21.6 | 7.78 (2.8x) | **4.72 (4.6x)** | 5.72 (3.8x) |
| 2^18 | | latency | 84.5 | 42.1 (2.0x) | 43.4 (1.9x) | **35.1 (2.4x)** |
| 2^22 | 16 MB | single | 52.0 | 19.2 (2.7x) | **9.37 (5.5x)** | 13.7 (3.8x) |
| 2^22 | | batch | 46.2 | 8.91 (5.2x) | **4.58 (10x)** | 6.74 (6.8x) |
| 2^22 | | latency | 197 | 55.6 (3.5x) | **52.1 (3.8x)** | 53.0 (3.7x) |
| 2^25 | 128 MB | single | 239 | 48.3 (4.9x) | 29.5 (8.1x) | **22.4 (11x)** |
| 2^25 | | batch | 226 | 26.5 (8.5x) | **6.58 (34x)** | 9.33 (24x) |
| 2^25 | | latency | 750 | 164 (4.6x) | **122 (6.1x)** | 124 (6.1x) |

Rule of thumb: `STree<16>` batched is the fastest throughput at every size
(34x std at 128 MB); `STree<32>` has the lowest dependent-query latency at
small sizes (fewer levels, 128 B node = one M4 line) and the best single-query
throughput once the data is in DRAM. Eytzinger only wins over std once the
array leaves L1, and is beaten by the S+ tree everywhere.

## Memory (extra bytes vs the 4n-byte sorted array)

| keys | Eytzinger | STree16 | STree32 |
|---|---|---|---|
| 2^10 | 3.1% | 9.4% | 3.1% |
| 2^14 | 0.20% | 6.4% | 3.3% |
| 2^18 | 0.012% | 6.3% | 3.1% |
| 2^22 | 0.001% | 6.25% | 3.1% |
| 2^25 | 0.000% (128 B) | 6.25% | 3.1% |

- Eytzinger: `n + 1` keys rounded up to a 128 B line. No index array: the
  answer node's sorted index is computed from its BFS number (in-order rank in
  the perfect tree minus the absent last-level nodes before it, ~10 ALU ops).
- STree: internal layers add `~n/B` keys; padding of the last leaf and the
  top node are `u32::MAX`. Leaves come first and *are* the sorted array, so the
  result is `leaf * B + rank` with no index mapping.
- Both copy the keys; neither needs the original sorted `Vec` afterwards.

## Design

- **Eytzinger**: 1-indexed BFS array, 128 B-aligned. Levels `0..depth` are
  complete, so the descent is a fixed-trip branchless loop
  (`k = 2k + (b[k] < q)`); only the last, partial level uses a clamped load and
  treats absent nodes as "key < q", which strips back to the same ancestor as
  the classic `while k <= n` loop. Answer node = `k >> (trailing_ones(k) + 1)`.
  Single queries prefetch `b[k << 4]` (the 16 descendants 4 levels down = one
  aligned 64 B block). Batch: 64 queries descend in lockstep.
- **STree<B>** (B = 16 or 32): nodes of B keys / B+1 children, child `j` of
  node `k` = node `k*(B+1)+j` of the layer below; internal key `j` = min key
  under child `j+1`. Rank = NEON `vcltq_u32` on B/4 vectors, masks (each lane
  −1) summed in a pairwise tree, `vaddvq_u32`, negate. A rank of B in a leaf
  lands on the first key of the next leaf, which is exactly the answer, so no
  fix-up step. Batch: 64 queries per layer in lockstep, prefetching each
  query's next node as soon as its rank is known.
- Portable: x86_64 uses AVX2 (`cmpgt` after sign flip, `movemask` + popcount)
  when compiled with `target-feature=+avx2`, otherwise a scalar count; checked
  with `cargo check --target x86_64-apple-darwin` both ways. Prefetch is
  `prfm pldl1keep` / `prefetcht0`.

## What worked / what failed (all measured on M4)

| Idea | Result |
|---|---|
| S+ tree with NEON rank | Biggest win: 1.7x (4 KB) to 8–11x (128 MB) single, 34x batched. |
| Batching 64 queries (STree) | 2^25: 9.8 → 6.2 ns vs 32-query batches; 128 no better. |
| Batching 64 queries (Eytzinger) | 2^22: 13.4 → 8.9 ns vs 16-query batches. |
| STree batch prefetch of next node | 2^25: 8.8 → 6.3 ns; 2^22: 5.3 → 4.9 ns. Kept. |
| Eytzinger prefetch distance | 4 levels (64 B) best: 2^22 single 19 ns vs 23 (5 levels = full 128 B line), 25 (6), 21 (3). The "one M4 line = 5 levels" hypothesis lost. |
| Eytzinger prefetch past the array end | **Failed badly**: unbounded `prfm` to unmapped addresses cost ~10x at 2^10 (60 ns/query) — page walks. Fixed by prefetching only on levels whose target is inside the array. |
| Eytzinger prefetch for small arrays | Loses while data fits L1 (2^14 single: 8.6 ns without vs 11.8 with); enabled only for arrays >= 256 KB. |
| Eytzinger prefetch in batched mode | No gain with 64-wide batches (2^25: 23.0 vs 23.5 ns), loses at 2^18/2^22 → removed. |
| NEON rank via narrowing to a nibble mask + `trailing_ones` (vs `addv` sum) | Not better: mixed ±10%, worse at 2^18 (6.6 vs 5.9 single, 4.2 vs 3.7 batch) and in latency → removed. |
| `dyn LowerBound` in the bench | Blocks inlining; replaced by a generic bench function. |

## Next ideas

- Prefix partitioning (curiouscoding): index the top bits of `q` into a small
  table of subtree roots to skip the top 1–2 layers; also enables u16 keys per
  partition (halves node size, B=32 in 64 B).
- Interleave the last layers of one batch with the first layers of the next
  (software pipelining) to keep the memory system busy at batch boundaries.
- Specialise the descent on tree height (const-generic or unrolled `match`) to
  drop the per-layer `offsets[h]` load and loop branch in single-query mode.
- x86_64 (Core Ultra 9 275HX) numbers: 64 B lines may favour STree16 more
  strongly; run `RUSTFLAGS="-C target-cpu=native" cargo bench --bench search`.
- Huge pages for the 128 MB case (TLB misses dominate the latency mode).
