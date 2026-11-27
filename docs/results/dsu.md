# Disjoint-set union (union-find) — results

Module: `src/dsu/` (`mod.rs` trait and prefetch helper, `textbook.rs`, `compact.rs`, `index.rs`, `rem.rs`, `workload.rs` drivers, `tests.rs`). Bench: `benches/dsu.rs`.

Semantics: sets over `u32` elements `0..n`. The `UnionFind` trait has `find`, `union` (returns `true` iff two different sets were merged) and `same`. Two drivers are generic over the variant:
- `count_components::<D, DIST>(n, edges)`: connected components over an edge stream. It stops early once one component is left.
- Kruskal minimum spanning forest weight (`u64`). `kruskal_sorted` takes pre-sorted edges, `kruskal` includes copy + `sort_unstable_by_key`, plus two sort replacements: `filter_kruskal` and `bucket_kruskal`. All of them stop after n−1 merges.

`DIST` is the software-prefetch distance in edges (0 = off). Every variant gives the same component partition and the same MST weight as petgraph.

## Machine and method

- Apple M4 (4 P + 6 E cores), P-core L1D 128 KiB, L2 16 MiB, 16 GB RAM, 128 B lines, macOS 26.5. Rust 1.100.0, `lto = "fat"`, `codegen-units = 1`. Single thread.
- Criterion 0.7, `--warm-up-time 1 --measurement-time 3`, 10 samples, mean estimate. Each iteration allocates and initializes the structure (n slots), then processes the whole stream. So ns/edge includes initialization (one sequential write of 4–9n bytes; estimated at 1–2 % of the total, not measured separately).
- Other agents were benchmarking at the same time (load average 3.3–7.4), and run-to-run noise is ±15 %. I ran 3 sessions over ~45 minutes: runs 1 and 2 are the full suite, run 3 repeats the key rows. The tables use the **median** of the available runs. Speedups compare that median with petgraph's median.
- The shared tree did not compile at the time because of another agent's `src/sets` module. I benchmarked a copy of the tree with `sets` removed. The dsu code is identical.

Workloads (generators in `graph::generate`, deterministic seeds):

| workload | n | edges | notes |
|---|---:|---:|---|
| `cc/er1e6` | 10⁶ | 4·10⁶ | G(n, m) with replacement; 337 components. 4 MB of state fits in L2 |
| `cc/er1e7` | 10⁷ | 4·10⁷ | 3330 components; 40–90 MB of state, DRAM-bound |
| `cc/rmat20` | 2²⁰ | 16·2²⁰ | Graph500 Kronecker (a=.57, b=c=.19), ids permuted; 402,453 components; hubs |
| `kruskal/grid1000` | 10⁶ | 1,998,000 | 1000×1000 4-neighbor grid, uniform random `u32` weights |
| `kruskal/er1e6` | 10⁶ | 4·10⁶ | G(n, m), uniform random `u32` weights |

## Headline

| workload | petgraph | textbook | best | speedup vs petgraph | vs textbook |
|---|---:|---:|---|---:|---:|
| CC er1e6 | 7.36 ns/edge | 8.21 | `rem_pf16`: 5.17 (`rem` 5.55) | **1.42×** | 1.59× |
| CC er1e7 | 20.10 | 27.47 | `rem_pf64`: **8.11** | **2.48×** | 3.39× |
| CC rmat20 | 3.18 | 4.22 | `rem` (no prefetch): **1.71** | **1.86×** | 2.47× |
| Kruskal grid, presorted | 13.77 | 16.22 | `rem_pf32`: 7.50 | **1.84×** | 2.16× |
| Kruskal er1e6, presorted | 7.92 | 7.62 | `rem_pf16`: 4.57 | **1.73×** | 1.67× |
| Kruskal grid, incl. sort | 36.81 | 38.73 | `bucket_rem_pf16`: 21.20 | **1.74×** | 1.83× |
| Kruskal er1e6, incl. sort | 32.27 | 31.24 | `bucket_rem`: 14.76 | **2.19×** | 2.12× |

Memory: **4 B/element** for every optimized variant, against 5 B (petgraph: `u32` parent + `u8` rank) and 9 B (textbook: `usize` parent + `u8` rank). That is −20 % and −56 %: 40 MB instead of 50 MB / 90 MB at n = 10⁷.

## Variants

| name | state | linking | compaction | bytes/element |
|---|---|---|---|---:|
| `petgraph` (baseline 1) | `Vec<u32>` parent + `Vec<u8>` rank | rank | path splitting (`find_mut`) | 5 |
| `textbook` (baseline 2) | `Vec<usize>` parent + `Vec<u8>` rank | rank | full two-pass compression | 9 |
| `size_{full,split,halve}` | one `Vec<i32>`; a root stores `-size` | size | full / splitting / halving | 4 |
| `index_{split,halve}` | one `Vec<u32>`; roots self-loop | fixed pseudo-random priority `x·0x9E3779B1` (bijective) | splitting / halving | 4 |
| `rem` | one `Vec<u32>`; invariant parent ≥ child | index (Rem) | splicing, interleaved | 4 |
| `rem_hash` | same | hashed index (same bijection) | splicing | 4 |
| `*_pfD` | — | — | the driver prefetches the slots of edge i+D and the parent slots of edge i+D/2 | +0 |

petgraph 0.8.3 source check: `union` = union by rank with `try_find_mut`. `find_mut` replaces each node's parent with its grandparent and steps to the old parent, which is **path splitting**, not recursion (despite the name `find_mut_recursive`).

## Full tables (ms per run of the whole workload)

Rows are sorted by median time. Variants without a run-3 value were measured only in runs 1 and 2.

### CC er1e6 (n = 10⁶, m = 4·10⁶; state in L2)

| variant | run 1 | run 2 | run 3 | median ms | ns/edge | vs petgraph |
|---|---:|---:|---:|---:|---:|---:|
| `rem_pf8` | 20.1 | 19.3 | — | 19.7 | 4.93 | 1.49× |
| `rem_pf32` | 21.8 | 17.8 | — | 19.8 | 4.95 | 1.49× |
| `rem_hash_pf16` | 20.4 | 20.3 | — | 20.4 | 5.09 | 1.44× |
| `rem_pf64` | 20.5 | 19.3 | 22.9 | 20.5 | 5.12 | 1.44× |
| `rem_pf16` | 20.9 | 17.4 | 20.7 | 20.7 | 5.17 | 1.42× |
| `rem_hash` | 19.3 | 22.4 | — | 20.9 | 5.22 | 1.41× |
| `rem_pf128` | 21.6 | 20.2 | — | 20.9 | 5.23 | 1.41× |
| `rem_pf1` | 19.2 | 22.8 | — | 21.0 | 5.25 | 1.40× |
| `rem` | 20.3 | 24.2 | 22.2 | 22.2 | 5.55 | 1.33× |
| `index_halve` | 20.3 | 24.9 | — | 22.6 | 5.65 | 1.30× |
| `size_full` | 25.3 | 29.2 | — | 27.2 | 6.81 | 1.08× |
| `index_split_pf16` | 29.5 | 27.5 | — | 28.5 | 7.13 | 1.03× |
| `petgraph` | 29.4 | 60.3¹ | 26.1 | 29.4 | 7.36 | 1.00× |
| `size_halve_pf16` | 32.1 | 27.8 | — | 30.0 | 7.49 | 0.98× |
| `size_halve` | 28.5 | 31.9 | — | 30.2 | 7.54 | 0.98× |
| `size_split` | 27.4 | 31.4 | 30.6 | 30.6 | 7.64 | 0.96× |
| `petgraph_pf16` | 32.1 | 29.0 | — | 30.6 | 7.65 | 0.96× |
| `index_split` | 27.4 | 34.7 | — | 31.0 | 7.76 | 0.95× |
| `textbook_pf16` | 29.9 | 33.5 | — | 31.7 | 7.93 | 0.93× |
| `textbook` | 32.9 | 35.7 | 30.1 | 32.9 | 8.21 | 0.90× |

¹ Outlier under load. An earlier session measured petgraph at 25.2–26.1 ms, against 16.4–16.7 ms for `rem_pf16` (1.55×).

### CC er1e7 (n = 10⁷, m = 4·10⁷; DRAM-bound)

| variant | run 1 | run 2 | run 3 | median ms | ns/edge | vs petgraph |
|---|---:|---:|---:|---:|---:|---:|
| `rem_pf64` | 324.6 | 291.1 | 326.4 | 324.6 | 8.11 | 2.48× |
| `rem_pf128` | 376.8 | 294.8 | — | 335.8 | 8.40 | 2.39× |
| `rem_pf32` | 408.4 | 313.4 | — | 360.9 | 9.02 | 2.23× |
| `rem_pf16` | 353.3 | 392.2 | 383.0 | 383.0 | 9.58 | 2.10× |
| `rem_pf8` | 395.3 | 411.8 | — | 403.6 | 10.09 | 1.99× |
| `rem_hash_pf16` | 398.3 | 445.7 | — | 422.0 | 10.55 | 1.90× |
| `rem_pf1` | 534.4 | 452.6 | — | 493.5 | 12.34 | 1.63× |
| `rem` | 520.1 | 526.4 | 452.9 | 520.1 | 13.00 | 1.55× |
| `rem_hash` | 507.1 | 553.5 | — | 530.3 | 13.26 | 1.52× |
| `size_halve_pf16` | 542.3 | 522.2 | — | 532.3 | 13.31 | 1.51× |
| `index_split_pf16` | 618.3 | 489.5 | — | 553.9 | 13.85 | 1.45× |
| `index_halve` | 730.9 | 628.0 | — | 679.4 | 16.99 | 1.18× |
| `size_split` | 692.0 | 667.4 | 782.1 | 692.0 | 17.30 | 1.16× |
| `size_halve` | 732.9 | 696.9 | — | 714.9 | 17.87 | 1.12× |
| `textbook_pf16` | 768.3 | 710.7 | — | 739.5 | 18.49 | 1.09× |
| `petgraph` | 829.9 | 763.1 | 803.8 | 803.8 | 20.10 | 1.00× |
| `index_split` | 864.7 | 784.5 | — | 824.6 | 20.61 | 0.97× |
| `petgraph_pf16` | 885.8 | 825.4 | — | 855.6 | 21.39 | 0.94× |
| `size_full` | 1044.9 | 739.2 | — | 892.1 | 22.30 | 0.90× |
| `textbook` | 1120.1 | 1008.6 | 1098.9 | 1098.9 | 27.47 | 0.73× |

### CC rmat20 (n = 2²⁰, m = 16·2²⁰; hubs, state in L2)

| variant | run 1 | run 2 | run 3 | median ms | ns/edge | vs petgraph |
|---|---:|---:|---:|---:|---:|---:|
| `rem` | 26.7 | 32.1 | 28.6 | 28.6 | 1.71 | 1.86× |
| `rem_hash` | 29.8 | 30.6 | — | 30.2 | 1.80 | 1.76× |
| `rem_pf64` | 35.2 | 36.4 | 45.7 | 36.4 | 2.17 | 1.46× |
| `rem_pf1` | 39.4 | 37.7 | — | 38.5 | 2.30 | 1.38× |
| `rem_pf16` | 39.6 | 40.8 | 39.3 | 39.6 | 2.36 | 1.34× |
| `rem_pf8` | 35.7 | 43.6 | — | 39.7 | 2.36 | 1.34× |
| `rem_hash_pf16` | 39.1 | 41.3 | — | 40.2 | 2.40 | 1.33× |
| `rem_pf128` | 39.8 | 41.8 | — | 40.8 | 2.43 | 1.31× |
| `rem_pf32` | 41.2 | 45.1 | — | 43.1 | 2.57 | 1.23× |
| `size_split` | 56.6 | 47.5 | 44.7 | 47.5 | 2.83 | 1.12× |
| `size_halve` | 45.9 | 52.2 | — | 49.1 | 2.92 | 1.09× |
| `petgraph_pf16` | 52.7 | 51.5 | — | 52.1 | 3.10 | 1.02× |
| `textbook_pf16` | 55.8 | 50.7 | — | 53.3 | 3.17 | 1.00× |
| `petgraph` | 53.3 | 45.7 | 58.6 | 53.3 | 3.18 | 1.00× |
| `size_halve_pf16` | 55.3 | 53.8 | — | 54.5 | 3.25 | 0.98× |
| `index_halve` | 58.7 | 52.9 | — | 55.8 | 3.33 | 0.95× |
| `size_full` | 61.9 | 52.8 | — | 57.3 | 3.42 | 0.93× |
| `index_split` | 58.5 | 59.9 | — | 59.2 | 3.53 | 0.90× |
| `index_split_pf16` | 64.4 | 62.8 | — | 63.6 | 3.79 | 0.84× |
| `textbook` | 70.7 | 58.3 | 70.8 | 70.7 | 4.22 | 0.75× |

### Kruskal grid1000, edges pre-sorted (sort outside the timing)

| variant | run 1 | run 2 | run 3 | median ms | ns/edge | vs petgraph |
|---|---:|---:|---:|---:|---:|---:|
| `rem_pf32` | 15.5 | 14.5 | — | 15.0 | 7.50 | 1.84× |
| `rem_pf16` | 16.6 | 14.9 | 16.2 | 16.2 | 8.12 | 1.70× |
| `rem_hash_pf16` | 14.8 | 17.6 | — | 16.2 | 8.13 | 1.69× |
| `rem` | 18.8 | 19.8 | 17.3 | 18.8 | 9.41 | 1.46× |
| `rem_hash` | 20.9 | 21.0 | — | 21.0 | 10.49 | 1.31× |
| `size_halve` | 21.9 | 23.0 | — | 22.5 | 11.24 | 1.23× |
| `size_split` | 25.0 | 22.7 | — | 23.9 | 11.94 | 1.15× |
| `index_split` | 24.5 | 25.2 | — | 24.9 | 12.44 | 1.11× |
| `size_halve_pf16` | 26.7 | 27.8 | — | 27.3 | 13.65 | 1.01× |
| `petgraph` | 23.1 | 30.6 | 27.5 | 27.5 | 13.77 | 1.00× |
| `textbook_pf16` | 27.1 | 29.9 | — | 28.5 | 14.26 | 0.97× |
| `textbook` | 33.3 | 32.4 | 26.2 | 32.4 | 16.22 | 0.85× |

### Kruskal er1e6, edges pre-sorted

| variant | run 1 | run 2 | run 3 | median ms | ns/edge | vs petgraph |
|---|---:|---:|---:|---:|---:|---:|
| `rem_pf16` | 16.0 | 18.9 | 18.3 | 18.3 | 4.57 | 1.73× |
| `rem_pf32` | 16.3 | 20.8 | — | 18.6 | 4.64 | 1.71× |
| `rem` | 17.5 | 21.7 | 19.8 | 19.8 | 4.95 | 1.60× |
| `rem_hash` | 19.5 | 21.0 | — | 20.2 | 5.06 | 1.57× |
| `rem_hash_pf16` | 17.5 | 24.7 | — | 21.1 | 5.28 | 1.50× |
| `size_halve_pf16` | 24.0 | 28.0 | — | 26.0 | 6.50 | 1.22× |
| `size_split` | 24.5 | 28.5 | — | 26.5 | 6.63 | 1.19× |
| `textbook_pf16` | 26.3 | 28.1 | — | 27.2 | 6.80 | 1.16× |
| `size_halve` | 24.5 | 32.4 | — | 28.4 | 7.11 | 1.11× |
| `index_split` | 25.9 | 33.4 | — | 29.6 | 7.41 | 1.07× |
| `textbook` | 28.6 | 31.4 | 30.5 | 30.5 | 7.62 | 1.04× |
| `petgraph` | 25.3 | 31.7 | 35.0 | 31.7 | 7.92 | 1.00× |

### Kruskal including the sort

`petgraph`, `textbook` and `rem_pf16` copy the edges, run `sort_unstable_by_key(w)` and then scan. For the `bucket_*` rows, the "run 1" column is a separate with-sort-only session, because `bucket_kruskal` was added after the first full run. The `filter_petgraph`, `filter_size_halve` and `filter_rem_hash` rows come from run 1 only; they were dropped from the bench afterwards.

| grid1000 | run 1 | run 2 | run 3 | median ms | ns/edge | vs petgraph |
|---|---:|---:|---:|---:|---:|---:|
| `bucket_rem_pf16` | 38.0 | 42.4 | 42.4 | 42.4 | 21.20 | 1.74× |
| `bucket_rem` | 44.8 | 43.6 | 47.4 | 44.8 | 22.44 | 1.64× |
| `bucket_petgraph` | 47.3 | 51.5 | — | 49.4 | 24.70 | 1.49× |
| `rem_pf16` (sort + scan) | 56.4 | 67.8 | — | 62.1 | 31.08 | 1.18× |
| `petgraph` | 73.5 | 74.8 | 73.3 | 73.5 | 36.81 | 1.00× |
| `textbook` | 77.4 | 76.0 | 78.6 | 77.4 | 38.73 | 0.95× |
| `filter_rem` | 91.4 | 100.9 | 99.0 | 99.0 | 49.57 | 0.74× |
| `filter_petgraph` | 106.3 | — | — | 106.3 | 53.20 | 0.69× |

| er1e6 | run 1 | run 2 | run 3 | median ms | ns/edge | vs petgraph |
|---|---:|---:|---:|---:|---:|---:|
| `bucket_rem` | 58.2 | 70.1 | 59.1 | 59.1 | 14.76 | 2.19× |
| `bucket_rem_pf16` | 63.5 | 65.0 | 59.0 | 63.5 | 15.88 | 2.03× |
| `bucket_petgraph` | 73.3 | 78.7 | — | 76.0 | 18.99 | 1.70× |
| `rem_pf16` (sort + scan) | 97.2 | 112.5 | — | 104.8 | 26.21 | 1.23× |
| `textbook` | 109.6 | 125.0 | 135.3 | 125.0 | 31.24 | 1.03× |
| `petgraph` | 104.0 | 134.2 | 129.1 | 129.1 | 32.27 | 1.00× |
| `filter_rem` | 112.2 | 134.5 | 138.7 | 134.5 | 33.63 | 0.96× |
| `filter_petgraph` | 140.6 | — | — | 140.6 | 35.16 | 0.92× |

`bucket_petgraph` vs `petgraph` isolates the sort replacement: 1.49× / 1.70×. `bucket_rem` vs `bucket_petgraph` isolates the DSU: 1.10× / 1.29×.

## Memory

| variant | per element | n = 10⁶ | n = 10⁷ |
|---|---:|---:|---:|
| `textbook` | 9 B (`usize` + `u8`) | 9.0 MB | 90 MB |
| `petgraph` | 5 B (`u32` + `u8`) | 5.0 MB | 50 MB |
| `size_*`, `index_*`, `rem*` | **4 B** (one `u32`/`i32`) | 4.0 MB | 40 MB |

Prefetching needs no extra memory. All three Kruskal-with-sort drivers copy the edge list once (12 B/edge). `bucket_kruskal` also needs 2 × (≤2049) `usize` bucket offsets (≤33 KB). Filter-Kruskal recurses in place (stack depth O(log m)).

## What worked

1. **Rem's algorithm with splicing** (Patwary, Blair & Manne, SEA'10, who found it fastest of 55 variants) is the best DSU on every workload here. It beats petgraph by 1.3–1.9× before any prefetching. Why it wins:
   - `union` climbs both find-paths at once, always moving the side whose parent is smaller. It stops as soon as the two parents are equal, so for an intra-component edge it usually stops at the lowest common ancestor, below the roots. This is the "immediate parent check" (ipc), applied at every step.
   - Each step splices the lower node onto the other side's parent, which compresses the paths without a second pass.
   - It needs no rank or size, so it is a single 4-byte array by construction.
   - On RMAT (hubs and many repeated intra-component edges) it is 1.86× faster than petgraph.
2. **Branch-free side selection in Rem** (new; not in the paper's pseudocode). Which side advances is a coin flip on random inputs. `std::hint::select_unpredictable` turns it into conditional selects. Each step also reuses the parent of the side that did not move, so a step costs one load instead of two. Same session, before → after:
   - er1e6: `rem` 24.2 → 19.2 ms, `rem_pf16` 20.3–21.4 → 16.7 ms.
   - er1e7: `rem` 502 → 425 ms, `rem_pf32` 326 → 278 ms.
   - `same` uses the same loop, with path splitting instead of splicing (splicing would move nodes across sets).
3. **Software pipelining of the edge stream** (`stream::<D, T, DIST>`). While handling edge i, the driver prefetches the slots of edge i+DIST, and for edge i+DIST/2 it reads the (now cached) slots and prefetches their parents. `prfm pldl1keep` on aarch64 and `prefetcht0` on x86_64, via `asm!`; both are hints that cannot fault.
   - Out of cache (er1e7), Rem goes from 13.0 to 8.1 ns/edge at DIST=64 (1.6× on its own, 2.48× over petgraph). The curve over DIST: 1 → 12.3, 8 → 10.1, 16 → 9.6, 32 → 9.0, 64 → 8.1, 128 → 8.4 ns/edge.
   - Prefetching also helps the classical variants out of cache (`textbook` 27.5 → 18.5, `size_halve` 17.9 → 13.3, `index_split` 20.6 → 13.9). It cannot fix them in cache.
   - Kruskal pre-sorted: +8–25 % for Rem even with the state in L2 (grid 18.8 → 15.0 ms, ER 19.8 → 18.3 ms).
4. **One 4-byte array** (Tarjan's negative-size root / roots that point to themselves): −20 % memory vs petgraph, −56 % vs textbook. With the same algorithm, the memory diet alone is worth little in cache: `size_split` ≈ petgraph (both use splitting; petgraph's rank array is only touched at roots). Out of cache it gives 1.16× (`size_split` vs petgraph, er1e7), and 1.59× vs the 9-byte textbook layout.
5. **`bucket_kruskal`** (new hybrid of a radix-sort partition and Filter-Kruskal) for Kruskal including the sort:
   - One min/max pass, one histogram pass and one scatter pass put the edges into ≤2048 weight-ordered buckets of ≥1000 edges, keyed on the top bits of `w − min_w`.
   - Each bucket is sorted (ipnsort) only when the scan reaches it, so the sort works on ~12–24 KB at a time in L1/L2.
   - Once the previous bucket merged fewer than half of its edges (the giant component exists), the bucket is first filtered with Rem's `same` (prefetched when DIST > 0), so only inter-component survivors get sorted.
   - Skewed weights only make some buckets bigger: they fall back to the sort, and the result stays correct. It is tested with all-equal, 3-valued, log-skewed and near-`u32::MAX` weights.
   - Result: 1.74× (grid) and 2.19× (ER) vs petgraph sort + scan.

## What failed or was neutral

- **Filter-Kruskal** (Osipov, Sanders & Singler 2009) with a random median-of-3 pivot and in-place Lomuto partition: 0.74× (grid) and 0.96× (ER) vs sort + scan. At m = 2–4·n the MST reaches high in the weight range, so the recursion partitions almost the whole 24–48 MB edge list at several levels, and each pass costs more than the ipnsort work it saves. It pays off on denser graphs. `bucket_kruskal` keeps its filtering idea with a single scatter.
- **Batched lockstep finds** (tried, removed): for each block of 64–1024 edges, walk all 2B find-paths in lockstep. Each round issues one independent load per unfinished path, without data-dependent branches; then the unions are applied in edge order from the found roots. This was on `index_*` (self-loop roots make a finished lane's step a no-op).
  - er1e6: 26.5–30.5 ms with start-node compression and 23.1 ms with lockstep halving, vs 21 ms for plain `index_halve`.
  - er1e7: 652–711 ms vs ~700 ms for `index_halve` and 264–325 ms for `rem_pf64`.
  - The rounds are as many as the deepest path in the block, and phase 2 repeats a find per edge. Prefetching the plain stream gets the memory-level parallelism more cheaply.
- **Prefetching when the state is cache-resident and the inputs are skewed:** on RMAT it costs 27–38 % (`rem` 28.6 vs `rem_pf16` 39.6 ms). The hubs are already hot, and the second-stage parent loads plus prefetch instructions are pure overhead. On er1e6 it is neutral to +7 %. Rule of thumb: prefetch (DIST 32–64) when 4n bytes exceed the L2 (16 MiB here), or for Kruskal scans; leave it off for in-cache CC.
- **Linking by pseudo-random priority** (Goel et al. SODA'14, Alistarh et al. 2019) with only a parent array (`index_*`): no better than union by size. `index_halve` reaches 1.30× on er1e6 but 0.95× on RMAT. Without rank, trees get deeper and the finds walk longer paths. This matches Alistarh et al.'s observation that rank linking "tends to produce higher-quality compressed trees".
- **Hashed keys for Rem** (`rem_hash`): 0–10 % slower than plain Rem (one multiply per comparison), with no robustness benefit on these inputs. Index order is harmless even on the row-major grid, because Kruskal feeds the edges in weight order. It is kept for adversarial id orders.
- **Full path compression** (`size_full`, `textbook`): worst out of cache (22–27 ns/edge at 10⁷), because of the second pass over the path. Halving and splitting are equal within noise, as Alistarh et al. report.
- **Unchecked indexing in Rem's loop** (`get_unchecked`, tried, reverted): about 5 % in cache (er1e6 19.2 → 17.7 ms), 0 % at 10⁷ (425 vs 467 ms, noise). The code stays free of `unsafe`, except for the prefetch hint.

## Tests

`cargo test --release --lib -- dsu::` runs 5 tests. Every variant is replayed against petgraph, operation by operation: each `union` return value, `same` probes every third edge and at the end, `find` returns a root, and the canonicalized partition (each element labeled with its set's minimum) is compared.
- 400 random multigraphs with n = 0…3000, explicit self-loops, duplicated and reversed edges, shuffled;
- n = 0, n = 1 with and without self-loops, n = 2 with every kind of edge, empty graphs, forward and reverse paths, a star;
- RMAT scale 12, a 40×70 grid, sparse and dense ER.

Every CC driver is checked with prefetch distances 0, 1, 8, 16 and 32. MST weights from all Kruskal drivers (pre-sorted, with sort, filter, bucket, with and without prefetch) are compared with petgraph and, for n ≤ 60, with a naive relabeling Kruskal. Inputs: 300 random graphs with weight ranges {2, 50, 2³²}, a 60×90 grid, ER 5000/40000 with random, 3-valued, all-equal, log-skewed and near-`u32::MAX` weights, and a two-block disconnected forest.

## Next ideas

- **Choose DIST automatically** from n (off below the L2 size, 64 above). The data above supports the rule, but a single function would hide the RMAT case, where prefetching hurts.
- **Parallel CC:** the concurrent Rem from Alistarh et al. (CAS splicing), or ConnectIt-style sampling followed by a final pass over the edges that leave the largest component.
- **`bucket_kruskal` with a radix pass inside large buckets** instead of ipnsort, and a filter threshold tuned per bucket rather than fixed at ½. Prefetching inside the bucket sort/scan is already on.
- **Edge-order locality:** sorting or blocking the CC stream by endpoint would make the out-of-cache case cache-resident. This only pays when the stream is reused.
