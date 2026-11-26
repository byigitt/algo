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
