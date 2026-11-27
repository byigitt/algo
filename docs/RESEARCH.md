# Research log

Baselines: Rust 1.100 std (`binary_search` already branchless via `select_unpredictable`;
`sort_unstable` = ipnsort with cyclic branchless partition; `select_nth_unstable` shares it;
`HashMap` = hashbrown). Wins that only remove branches from these are already gone.

Machines: Apple M4 (aarch64, NEON, 128 B lines) and Intel Core Ultra 9 275HX (x86_64, AVX2, no AVX-512).

## Chosen increments (ranked by evidence ÷ effort)

| # | Target | Baseline | Technique | Published evidence |
|---|---|---|---|---|
| 1 | Static sorted search | `slice::binary_search` / `partition_point` | Eytzinger layout + descendant prefetch; S+tree (implicit B+ tree, 16-key nodes, SIMD rank) | ~1150 → 200 ns/query on 1 GB ([curiouscoding](https://curiouscoding.nl/posts/static-search-tree/)); up to 8×/15× vs `lower_bound` ([algorithmica](https://en.algorithmica.org/hpc/data-structures/s-tree/)) |
| 2 | Prefix sum (u32) | scalar scan | NEON 4-lane in-register scan + interleaved blocks; AVX2 equivalent | 3.9 → 8.9 Gvalues/s on M4 ([Lemire 2026](https://lemire.me/blog/2026/03/08/prefix-sums-at-tens-of-gigabytes-per-second-with-arm-neon/)) |
| 3 | SSSP, integer weights | Dijkstra + `BinaryHeap` (petgraph-style) | Dial circular buckets for small max weight, radix heap otherwise, CSR graph, dense dist array | radix-heap push/pop 97.8 vs 507 µs ([radix-heap](https://docs.rs/radix-heap/)) |

## Backlog (researched, not started)

- Direction-optimizing BFS with bitmap frontiers (Beamer SC'12: 2.4–4.6×).
- Subset-sum via shift-OR bitsets with live-prefix bound (9–13× vs byte DP, 8× less state on M4 Max).
- Fused merge + dedup of sorted u32 arrays (SIMD compaction; avoids a pass).
- Guarded fixed-point interpolation search (SIP/TIP, 2–4× on friendly distributions).
- Union-find with packed parent/rank and Rem's interleaved union.
- Rank/select tuned for 128 B lines (Orzo-style metadata compression).

## Rejected (incumbent already SOTA or proven impractical)

- Branchless partition / BlockQuicksort: ipnsort already does it.
- Duan et al. 2025 O(m log^{2/3} n) SSSP: faithful C++ evaluation shows Dijkstra 3–4× faster ([arXiv 2511.03007](https://arxiv.org/html/2511.03007v3)).
- Generic substring search: `memchr::memmem` already SOTA.
- SA-IS rewrite: `libsais` already SOTA (~16 KB extra space).

## Wave 2 (space-focused; ranked)

1. Fused compressed-integer consumption: StreamVByte/bitpacking decode → delta scan → consumer
   without the expanded array. Plain NEON ports already exist (`bitpacking`, FastPFOR-rs,
   streamvbyte 36–41 GB/s on M4 Max), so only the fusion is new.
2. Bounded-workspace stable merge sort vs driftsort's n/2 buffer (GrailSort 164 vs 195 ms at
   2047 keys; glidesort with constant scratch degrades to O(n log² n)).
3. SIMD-pruned streaming top-k in O(k) memory vs `itertools::k_smallest` (heap / 2k buffer).
4. Compact S3-FIFO / SIEVE caches (count ghost queue and index bytes, not just status bits).

Rejected in wave 2: Elastic/Funnel hashing (NEON measurement: 12 % less memory but 12.7 vs
5.3 ns hits), generic float parsing (fast-float already in core), plain filter ports (`xorf`,
`qfilter` cover them).

## Wave 3 (ranked by evidence per effort)

1. Fenwick tree with cache-conflict padding, then a wide SIMD prefix tree: up to 3× on large
   Fenwick arrays, >10× queries and up to 4× updates vs Fenwick
   ([algorithmica](https://en.algorithmica.org/hpc/data-structures/segment-trees/)).
2. Interleaved bit-parallel edit distance (Myers) over many pairs: 103.6 → 37.6 ms scalar → NEON on
   M3 Max for 200k reads ([myers-batch](https://github.com/bmouler/myers-batch)); `rapidfuzz`
   evaluates targets one at a time.
3. HyperLogLogLog: lossless 37 % smaller HLL sketches ([arXiv 2205.11327](https://arxiv.org/html/2205.11327v1)).
4. NEON rank (BiRank: inline metadata + prefetch, ≈1.5× then ≈2×; `quadrank` is AVX2-only).
5. CSR SpMV with row interleaving + gather prefetch (1.8× avg vs MKL, Zhao et al.).

Rejected in wave 3: Aho-Corasick/Teddy and JSON/CSV (incumbents saturated), FFT (`rustfft`
already fuses), k-d tree layout (`kiddo` already Eytzinger + SIMD).

## Asymptotic track (literature survey 2026-11-27)

Goal changed to asymptotic (bound-level) improvements. Survey filter: provably better bound,
implementable in days, gap visible at n ≤ 1e9 on a laptop.

Chosen (bound → experiment):

- Open addressing at load 1−δ: linear probing insert Θ(x²) (x = 1/δ) → graveyard hashing
  O(x) expected amortized ([Bender–Kuszmaul–Kuszmaul FOCS'21](https://arxiv.org/abs/2107.01250));
  uniform probing worst-op Θ(1/δ) → elastic O(log 1/δ), funnel Θ(log² 1/δ)
  ([Farach-Colton–Krapivin–Kuszmaul](https://arxiv.org/abs/2501.02305)). Experiment: probes vs x.
- Edit distance: O(n²/w) bit-parallel → O(n + k²) with LCE (Landau–Vishkin; deterministic
  version via suffix-array LCE, [Ding et al. ESA'23](https://arxiv.org/abs/2306.17461)).
  Experiment: time vs n at fixed k, and vs k at fixed n.
- Prediction-augmented search and sort: O(log n) → O(log(1+η)) search with worst case
  O(log n) ([Dinitz et al. 2024](https://arxiv.org/abs/2411.16030)); sorting O(n log n) →
  O(Σ log(2+η_i)) ([Bai–Coester NeurIPS'23](https://papers.neurips.cc/paper_files/paper/2023/file/544696ef4847c903376ed6ec58f3a703-Paper-Conference.pdf)).
  Transplant: our interpolation/radix-table predictors as the prediction source.

Rejected for this track (no laptop-scale crossover or weeks of work): Duan SSSP (Dijkstra 3–4×
faster up to 1e7; fitted crossover > 1e67), negative-weight SSSP (BNW, Fineman), almost-linear
max flow, Williams APSP, Thorup undirected SSSP, Han–Thorup integer sort (fixed-width radix is
already linear), optimal-redundancy dictionaries, iceberg hashing (needs AVX-512 / page model).

Open gaps noted by the survey (research-level, no proof attempted yet): graveyard technique for
quotient filters; interlinear probing O(x log x) vs Ω(x√log x); time-optimal Double-Hoover
sorting with one-sided-error comparators; PCF learned sort beyond bounded densities.
