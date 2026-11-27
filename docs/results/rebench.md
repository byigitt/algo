# Quiet re-measurement of the README headline cases (2026-11-27)

The README main table was first filled while other agents were benchmarking (load 4–12, ±10–40 % noise).
This page re-measures exactly the headline cases of every Apple M4 row on a quiet machine.

## Method

- Apple M4, library and bench code of commit `19ba0b2` (the runs finished at `87cd76f`; the commits in
  between only add `examples/` and `Cargo.toml` example entries, no `src/` or `benches/` change).
  Benches were compiled once with `cargo bench --no-run` before the first run.
- One bench process at a time, launched by a driver script. Before every run the driver read
  `sysctl -n vm.loadavg` and waited, checking every 120 s, until the 1-min load was < 2.5 (other
  agents' simulations kept it at 9–27 until 12:48; all accepted runs started at 1.5–2.4).
- Each module's cases ran in one process, 3 times; the tables give the median, min and max of the 3 runs.
- Criterion cases: `cargo bench --bench <m> -- --warm-up-time 1 --measurement-time 3 '<filter>'`, value =
  criterion's point estimate converted to the README unit. Harness modes (`STABLE_GRID`, `CACHE_STATS_ONLY`,
  `FENWICK_QUICK`, `EDIT_TABLE`, `HLL_STATS_ONLY`) print their own min-of-k number per run; the median
  is over those 3 per-run numbers.
- A run was discarded and repeated if the 1-min load after it exceeded 3.5 (search, interp, first part of
  codec) or 4.5 (the rest), i.e. if another job started during the run. Discarded: search ×1 (load went
  1.7 → 10.0 when a simulation restarted; that run was 4–7× slower and is not used), interp ×1 and codec ×2
  (load after 3.7–4.3; their values were within 3 % of the accepted runs).
- Not re-measured: the `sssp` row (x86 machine). Parenthetical claims that need other cases were not
  re-measured and are kept as they were: `interp` "beats S+tree", `hll` "estimate 16–500×; cold insert
  3–6× slower", `cache` `lru` B/entry, and every Memory column.

## What changed

Under the earlier load, baselines often suffered more than our variants, so some ratios shrink:
`sort` u32 5.2× → 2.7× (`sort_unstable` 20.8 → 10.9 ns/el) and u64 2.2× → 1.4× (voracious 7.3 → 4.3),
`edit` dna m=200 8.1× → 7.9× (both sides faster). Others grow: `interp` uniform 7.5× → 9.2× and lognormal
13× → 16×, `fenwick` query 5.5× → 6.4×, `cache` 2.9× → 3.3×, `graph` 6.2× → 7.7×, `dsu` CC 2.5× → 2.9×,
`search` 34× → 38×. `fenwick` update (8-ary) drops 2.4× → 2.2×, `dsu` Kruskal 2.2× → 2.0×,
`sets` dedup 7× → 6.8×, `sets` intersection 5.0× → 4.9×. `codec` ranges narrow: plain decode
1.6–3.6× → 1.7–1.8× (`svb` was 12–22 GB/s, now 31), sorted sum 1.6–2.4× → 2.0–2.1×. `topk` descending
22× → 23×; the remaining rows move by ≤ 0.3×. `graph` is the only row whose baseline got clearly slower
(queue BFS 56 → 64 ms).

## Case → command

All criterion runs: `cargo bench --bench <m> -- --warm-up-time 1 --measurement-time 3 '<filter>'`; reported value is criterion's point estimate, converted to the README unit. Harness modes take no filter.

| README row | bench | env | filter / harness output used |
|---|---|---|---|
| `search` 2^25 | search | `SEARCH_LOGS=25` | `^search/2\^25/(batch/(std\|stree16)\|single/(std\|stree32))$` (÷1e5 queries) |
| `interp` uniform 2^20 / lognormal 2^24 | interp | `INTERP_DISTS=uniform-u32,lognormal-u32 INTERP_LOGS=20,24 INTERP_VARIANTS=std,radix,logradix INTERP_LATENCY=0 INTERP_RADIX_SWEEP=0` | `^interp/(uniform-u32/2\^20/single/(std\|radix-n/16)\|lognormal-u32/2\^24/single/(std\|logradix-n/16))$` |
| `scan` prefix sum / compaction, 2^20 | scan | — | `^(scan/(scalar\|neon_lemire\|dispatch)\|compact/(two_pass_scalar\|fused_neon))/1048576$` |
| `codec` plain decode / sorted sum | codec | — | `^codec_plain/decode/(svb\|neon)/(100000\|10000000)$\|^codec_sorted/sum/(svb\+scan_vec\|fused)/` |
| `sort` u32 / u64, 1e7 | sort | — | `^sort_(u32/uniform/(sort_unstable\|sort_inplace)\|u64/uniform/(voracious\|radsort\|sort_fast))/10000000$` |
| `stable` random / reversed 1e7 | stable | `STABLE_GRID='u64 n=10000000 r'` | grid rows (min of 3 interleaved reps): std, ours@0, glide@0 |
| `topk` | topk | — | `^topk/(uniform/n10000000/k100/(heap\|itertools\|copy_select\|pruned)\|descending/n10000000/k100000/(itertools\|itertools_relaxed\|pruned))$` |
| `cache` Zipf 0.8, 1e6 | cache | `CACHE_STATS_ONLY=1 CACHE_FILTER=zipf0.8/cap1e6` | stats table (min of 3 passes): `lru (fold hash)`, `ours SIEVE access` |
| `fenwick` 2^20 | fenwick | `FENWICK_QUICK=5 FENWICK_LOGS=20 FENWICK_VARIANTS=fenwick,wide32,wide8 FENWICK_MODES=query,update` | round-robin minima |
| `edit` | edit | `EDIT_TABLE=1` | `rapidfuzz batch` and `many Auto` rows, all 8 workloads |
| `hll` p=16 | hll | `HLL_STATS_ONLY=1 HLL_P=16` | "ns/insert within the decade" row 1e9: `dense6`, `hlll3` |
| `dp` wide | dp | `DP_CASES=wide` | `^full/wide/(bytes\|naive\|opt)$` (`naive` = u64 shift-OR bitset) |
| `graph` rmat20 | graph | — | `^bfs/rmat20/(queue\|dir_opt\|dir_opt\+degree)/rmat20$` |
| `sets` 1e7 | sets | — | `^(sets_balanced/intersect/(branchless\|dispatch)/n10000000_s10\|dedup/(vec_dedup\|dispatch)/n10000000_d10)$` (÷2e7 resp. 1e7) |
| `dsu` | dsu | — | `^(cc/er1e7/(petgraph\|rem_pf64)\|kruskal/er1e6/with_sort/(petgraph\|bucket_rem))$` (÷4e7 resp. 4e6 edges) |
| `sssp` | — | — | x86 row, not re-measured on M4 |

## Results

### search — sorted u32 lower bound, 2^25 keys, ns/query

1-min load before runs 1/2/3: 1.99 / 1.92 / 1.77; after: 1.92 / 1.77 / 2.16.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| `partition_point` batch | 226 | **222** | 216 | 223 |
| S+tree<16> batch | 6.6 | **5.9** | 5.87 | 6 |
| `partition_point` single | 239 | **231** | 229 | 234 |
| S+tree<32> single | 22.4 | **21.6** | 20.9 | 21.8 |

### interp — uniform u32 2^20, single, ns/query

1-min load before runs 1/2/3: 2.16 / 2.41 / 1.86; after: 2.41 / 2.29 / 2.92.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| `partition_point` | 48 | **34.1** | 32 | 34.1 |
| radix-n/16 | 6.4 | **3.71** | 3.7 | 3.74 |

### interp — lognormal u32 2^24, single, ns/query

1-min load before runs 1/2/3: 2.16 / 2.41 / 1.86; after: 2.41 / 2.29 / 2.92.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| `partition_point` | 244 | **166** | 163 | 170 |
| logradix-n/16 | 18 | **10.5** | 10.3 | 10.5 |

### scan — prefix sum 2^20, Gv/s

1-min load before runs 1/2/3: 1.63 / 1.74 / 2.19; after: 1.74 / 2.19 / 2.36.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| scalar | 3.95 | **3.96** | 3.96 | 3.97 |
| `neon_lemire` | 7.68 | **7.72** | 7.7 | 7.72 |
| `prefix_sum` dispatch | 10.5 | **10.5** | 10.5 | 10.5 |

### scan — compaction 2^20, Gv/s

1-min load before runs 1/2/3: 1.63 / 1.74 / 2.19; after: 1.74 / 2.19 / 2.36.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| two-pass scalar | 1.95 | **1.96** | 1.96 | 1.96 |
| fused NEON | 6.4 | **6.65** | 6.5 | 6.7 |

### codec — plain decode, GB/s

1-min load before runs 1/2/3: 2.36 / 1.97 / 2.30; after: 2.28 / 2.58 / 3.26.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| `svb` n=1e5 | 12.4 / 22.0 | **31.2** | 31.2 | 31.3 |
| `decode` NEON n=1e5 | 44.8 / 35.2 | **57.3** | 57.2 | 57.4 |
| `svb` n=1e7 | 21.7 / 18.2 | **30.9** | 30.6 | 31 |
| `decode` NEON n=1e7 | 35.4 / 30.3 | **53** | 52.2 | 53.8 |

### codec — sum of sorted list, ns/int (README row uses the two n=1e7 cases)

1-min load before runs 1/2/3: 2.36 / 1.97 / 2.30; after: 2.28 / 2.58 / 3.26.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| `svb`+scan to Vec gap4 n=1e5 | 0.382 / 0.446 | **0.268** | 0.267 | 0.269 |
| `SvbList::sum` gap4 n=1e5 | 0.239 / 0.183 | **0.146** | 0.145 | 0.146 |
| `svb`+scan to Vec gap64 n=1e5 | 0.342 / 0.405 | **0.268** | 0.267 | 0.27 |
| `SvbList::sum` gap64 n=1e5 | 0.179 / 0.215 | **0.146** | 0.146 | 0.146 |
| `svb`+scan to Vec gap4096 n=1e5 | 0.431 / 0.383 | **0.268** | 0.266 | 0.274 |
| `SvbList::sum` gap4096 n=1e5 | 0.234 / 0.213 | **0.146** | 0.145 | 0.147 |
| `svb`+scan to Vec gap4 n=1e7 | 0.413 / 0.526 | **0.3** | 0.292 | 0.302 |
| `SvbList::sum` gap4 n=1e7 | 0.229 / 0.257 | **0.147** | 0.147 | 0.149 |
| `svb`+scan to Vec gap64 n=1e7 | 0.453 / 0.507 | **0.302** | 0.291 | 0.304 |
| `SvbList::sum` gap64 n=1e7 | 0.241 / 0.239 | **0.146** | 0.145 | 0.146 |
| `svb`+scan to Vec gap4096 n=1e6 | 0.440 / 0.439 | **0.263** | 0.262 | 0.264 |
| `SvbList::sum` gap4096 n=1e6 | 0.223 / 0.279 | **0.146** | 0.146 | 0.146 |

### sort — u32 uniform 1e7, ns/el

1-min load before runs 1/2/3: 2.38 / 2.43 / 2.19; after: 3.77 / 2.55 / 3.73.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| `sort_unstable` | 20.8 | **10.9** | 10.9 | 11 |
| `sort_inplace` | 4.0 | **4.08** | 4.07 | 4.09 |

### sort — u64 uniform 1e7, ns/el

1-min load before runs 1/2/3: 2.38 / 2.43 / 2.19; after: 3.77 / 2.55 / 3.73.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| voracious | 7.3 | **4.34** | 4.33 | 4.42 |
| radsort | 9.6 | **5.47** | 5.46 | 5.6 |
| `sort_fast` | 3.4 | **3.06** | 3.05 | 3.13 |

### stable — u64 1e7 random, zero scratch, ns/el (grid: min of 3 interleaved reps per run)

1-min load before runs 1/2/3: 1.65 / 1.80 / 1.85; after: 1.80 / 1.85 / 2.28.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| glidesort @0 | 65.1 | **64** | 62.3 | 64.4 |
| std | 15.8 | **15.5** | 15.4 | 15.5 |
| ours @0 | 27.5 | **27.5** | 27.4 | 27.5 |

### stable — u64 1e7 reversed, ns/el

1-min load before runs 1/2/3: 1.65 / 1.80 / 1.85; after: 1.80 / 1.85 / 2.28.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| std | 10.4 | **10.5** | 10.4 | 10.6 |
| glidesort @0 | 10.0 | **9.83** | 9.75 | 10 |
| ours @0 | 1.3 | **1.32** | 1.31 | 1.32 |

### topk — 100 smallest of uniform 1e7, µs

1-min load before runs 1/2/3: 2.28 / 2.36 / 2.15; after: 2.36 / 3.65 / 2.11.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| `BinaryHeap` | 2550 | **2555** | 2519 | 2557 |
| itertools `k_smallest` | 2627 | **2555** | 2548 | 2558 |
| copy + select | 8776 | **8626** | 8592 | 8676 |
| pruned | 506 | **498** | 487 | 513 |

### topk — 1e5 smallest of descending 1e7, ms

1-min load before runs 1/2/3: 2.28 / 2.36 / 2.15; after: 2.36 / 3.65 / 2.11.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| itertools `k_smallest` | 172.7 | **173** | 173 | 174 |
| itertools `k_smallest_relaxed` | 22.6 | **22.7** | 22.7 | 23 |
| pruned | 1.0 | **0.997** | 0.997 | 1 |

### cache — Zipf 0.8, cap 1e6, ns/op (stats harness: min of 3 passes per run)

1-min load before runs 1/2/3: 2.11 / 2.10 / 2.09; after: 2.10 / 2.09 / 2.08.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| `lru` (fold hash) | 74.8 | **70.2** | 69.3 | 71.3 |
| ours SIEVE access | 25.7 | **21.5** | 21.4 | 21.6 |

### fenwick — 2^20, ns/op (FENWICK_QUICK=5: min of 5 round-robin passes per run)

1-min load before runs 1/2/3: 2.08 / 2.08 / 2.00; after: 2.08 / 2.00 / 2.00.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| Fenwick query | 14.15 | **9.82** | 9.79 | 9.83 |
| wide32 query | 2.55 | **1.53** | 1.52 | 1.61 |
| Fenwick update | 34.31 | **21.8** | 21.6 | 22 |
| wide8 update | 14.26 | **9.81** | 9.72 | 10 |

### edit — ns/pair (EDIT_TABLE=1: best of 7 interleaved rounds per run)

1-min load before runs 1/2/3: 2.00 / 2.19 / 2.00; after: 2.19 / 2.00 / 2.09.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| ascii/m8 rapidfuzz batch | 27.1 | **17** | 17 | 17.1 |
| ascii/m8 `distance_many` Auto | 7.2 | **4.7** | 4.7 | 4.7 |
| dna/m8 rapidfuzz batch | 25.1 | **16.5** | 16.4 | 16.5 |
| dna/m8 `distance_many` Auto | 6.4 | **4.1** | 4.1 | 4.2 |
| ascii/m32 rapidfuzz batch | 130 | **84.8** | 84.7 | 85 |
| ascii/m32 `distance_many` Auto | 29.8 | **19.5** | 19.4 | 19.6 |
| dna/m32 rapidfuzz batch | 130 | **84.7** | 84.5 | 85 |
| dna/m32 `distance_many` Auto | 24.3 | **15.9** | 15.8 | 15.9 |
| ascii/m64 rapidfuzz batch | 257 | **177** | 176 | 178 |
| ascii/m64 `distance_many` Auto | 89.5 | **59.4** | 59.3 | 59.7 |
| dna/m64 rapidfuzz batch | 257 | **178** | 177 | 178 |
| dna/m64 `distance_many` Auto | 72.3 | **46.8** | 46.8 | 46.9 |
| ascii/m200 rapidfuzz batch | 2689 | **1741** | 1741 | 1744 |
| ascii/m200 `distance_many` Auto | 886 | **583** | 583 | 584 |
| dna/m200 rapidfuzz batch | 2664 | **1735** | 1734 | 1738 |
| dna/m200 `distance_many` Auto | 328 | **218** | 214 | 221 |

### hll — p=16, ns/insert within (1e8, 1e9]

1-min load before runs 1/2/3: 2.09 / 1.93 / 2.16; after: 3.04 / 2.16 / 2.28.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| dense6 | 1.01 | **0.79** | 0.76 | 0.82 |
| hlll3 | 0.45 | **0.34** | 0.34 | 0.34 |

### dp — wide (n=200, C=1e7), full set

1-min load before runs 1/2/3: 2.28 / 2.14 / 2.11; after: 3.10 / 2.50 / 2.73.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| byte DP, ms | 51.82 | **51.6** | 51.5 | 51.9 |
| u64 bitset, ms | 6.253 | **6.32** | 6.3 | 6.33 |
| opt, µs | 81.5 | **82.5** | 82.5 | 83.6 |

### graph — BFS rmat20, ms per BFS

1-min load before runs 1/2/3: 2.35 / 2.13 / 2.35; after: 3.04 / 2.72 / 3.08.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| queue | 56.1 | **64.3** | 63.1 | 66.4 |
| dir_opt | 9 (8.5–9.6) | **8.31** | 8.3 | 8.4 |
| dir_opt+degree | 3.4–3.8 | **3.37** | 3.37 | 3.39 |

### sets — 1e7, sel 10 %, ns/el

1-min load before runs 1/2/3: 1.53 / 2.30 / 2.18; after: 2.30 / 3.83 / 2.19.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| intersect branchless | 1.966 | **1.7** | 1.68 | 1.8 |
| intersect dispatch | 0.395 | **0.35** | 0.35 | 0.356 |
| `Vec::dedup` | 0.910 | **0.846** | 0.843 | 0.889 |
| `dedup_sorted` dispatch | 0.130 | **0.124** | 0.123 | 0.132 |

### dsu — ns/edge

1-min load before runs 1/2/3: 2.19 / 2.10 / 2.29; after: 2.57 / 3.31 / 2.90.

| variant | old README / doc | new median | min | max |
|---|---:|---:|---:|---:|
| CC er1e7 petgraph | 20.10 | **18.1** | 17.9 | 19.1 |
| CC er1e7 `rem_pf64` | 8.11 | **6.27** | 6.16 | 6.49 |
| Kruskal er1e6 incl. sort, petgraph | 32.27 | **26.6** | 26.3 | 26.8 |
| Kruskal er1e6 incl. sort, `bucket_rem` | 14.76 | **13.1** | 12.9 | 13.3 |

