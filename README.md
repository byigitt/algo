# algo

Classic algorithms re-engineered to be faster and/or smaller than strong baselines, by
transplanting tactics from other algorithms (cache-aware layouts, prefetching, branch-free
selects, SIMD, interleaving independent streams, work skipping). Every variant is tested for
exact agreement with its baseline. Research and rejected ideas: [`docs/RESEARCH.md`](docs/RESEARCH.md).
Per-module write-ups, including what failed: [`docs/results/`](docs/results/).

Machines: Apple M4 (aarch64 NEON) unless noted; Intel Core Ultra 9 275HX (x86_64 AVX2) for
`sssp` and [`docs/results/x86.md`](docs/results/x86.md). Numbers were taken with other benchmarks
running concurrently (≈ ±10–15 % noise); ratios are against a baseline measured in the same run.

| Module | Problem | Baseline | Best variant | Speedup | Memory |
|---|---|---|---|---|---|
| `search` | sorted u32 lower bound, 2^25 keys | `partition_point` 226 ns | S+tree, batched 6.6 ns | 34× (11× single query) | +3–6 % |
| `interp` | lower bound in place, uniform u32 2^20 | `partition_point` 48 ns | guarded SIP + 2^k radix table, 6.4 ns | 7.5× (beats S+tree, which needs a copy) | ≤ 6.25 % |
| `interp` | lower bound in place, lognormal u32 2^24 | `partition_point` 244 ns | exponent-bucketed radix + guarded SIP, 18 ns | 13× | ≤ 6.25 %; paper's SIP is 3800× slower here |
| `scan` | inclusive prefix sum u32, 2^20 | scalar 3.95 Gv/s | NEON + scalar streams in one loop, 10.5 Gv/s | 2.7× (1.37× over Lemire 2026) | 0 |
| `scan` | stream compaction (filter → offsets) | two-pass 1.95 Gv/s | fused NEON, 6.4 Gv/s | 3.3× | no offsets array |
| `codec` | StreamVByte decode, plain u32 | `svb` crate 12–22 GB/s | integer-side offsets + NEON shuffle, 30–45 GB/s | 1.6–3.6× | 1.25–2.6 B/int |
| `codec` | sum of a sorted compressed list, n=1e7 | `svb` + prefix sum to `Vec` 0.34–0.53 ns/int | fused delta decode → consumer, 0.18–0.28 | 1.6–2.4× | 40 MB temporary → 0 B |
| `sort` | u32 uniform 1e7, in place (< 200 KiB extra) | `sort_unstable` 20.8 ns/el | sample-guided MSD radix + 4096-key finishing buffer, 4.0 | 5.2× | no O(n) buffer |
| `sort` | u64 uniform 1e7, O(n) buffer allowed | voracious 7.3 ns/el, radsort 9.6 | diverting LSD on `key − min`, varying bits only, 3.4 | 2.2× vs voracious | n keys + < 96 KiB |
| `stable` | stable sort u64 1e7 random, zero scratch | glidesort with empty buffer 65.1 ns/el (std 15.8 but allocates 40 MB) | block merge with an internal buffer of 2√n distinct keys, 27.5 | 2.4× vs glidesort; 0.57× std | 0 heap bytes |
| `stable` | 1e7 reversed with ties | std / glidesort ≈ 10 ns/el | tie-aware run detection, 1.3 | 7.7× | 0 heap bytes |
| `topk` | 100 smallest of 1e7 u32, O(k) memory | best of `BinaryHeap` / itertools 2550 µs | NEON block-min skip + compaction into 4k buffer, 506 µs | 5.0× (17× vs copy + select) | 4·(4k+128) B, input untouched |
| `topk` | 1e5 smallest of descending 1e7 | itertools 22.6 ms | + sampled warm-start threshold, 1.0 ms | 22× | idem |
| `cache` | SIEVE cache u64→u64, Zipf 0.8, 1e6 entries | `lru` 74.8 ns/op, 68–77 B/entry | 3-byte linked queue + keyless cuckoo index (NEON tag compare), 25.7 | 2.9× (hit ratio 0.54 vs 0.50) | 23.7 B/entry |
| `fenwick` | dynamic prefix sums, 2^20 i64, query | textbook Fenwick 14.2 ns | wide 32-ary prefix tree, one load per level, 2.55 | 5.5× (update 2.4× with 8-ary) | i32-leaf variant 4.3 B/el vs 8 |
| `edit` | Levenshtein, 1 query vs 1e5 DNA targets, m=200 | rapidfuzz `BatchComparator` 2664 ns/pair | lockstep NEON Myers lanes + scalar lanes + sampled band choice, 328 | 8.1× (2.9–8.1× across 8 workloads) | per-thread match table |
| `hll` | HyperLogLog p=16, warm insert (1e9 items) | 6-bit dense 1.01 ns, 49.2 KB | HyperLogLogLog base + offsets + exceptions, min-register skip, 0.45 | 2.2× (estimate 16–500×; cold insert 3–6× slower) | 31.3 KB (−36 %), identical registers |
| `dp` | subset-sum reachability, n=200, C=1e7 | u64 shift-OR bitset 6.25 ms | live prefix + saturated-block skip, 81.5 µs | 77× (636× vs byte DP) | 8× smaller than byte DP |
| `graph` | BFS, RMAT scale 20 | queue BFS 56 ms | direction-optimizing + n/64 floor, 9 ms | 6.2× (15–17× with degree relabel) | bitsets n/8 |
| `sssp` | integer SSSP, 1e6 nodes, w ≤ 1000 (x86) | `BinaryHeap` Dijkstra 180 ns/edge | Dial with block-pooled buckets, 47 ns/edge | 3.8× | queue 16.8 → 2.7 MB |
| `sets` | sorted u32 intersection, 1e7 | branchless merge 1.97 ns/el | NEON 8×8 block merge + gallop dispatch, 0.40 | 5.0× | 0 |
| `sets` | `dedup_sorted`, 1e7 | `Vec::dedup` 0.91 ns/el | NEON shifted compare + compaction, 0.13 | 7× | in place |
| `dsu` | connected components, n=1e7, m=4e7 | petgraph `UnionFind` 20.1 ns/edge | Rem + splicing, branch-free, edge prefetch, 8.1 | 2.5× | 5 → 4 B/element |
| `dsu` | Kruskal incl. sort, n=1e6, m=4e6 | petgraph 32.3 ns/edge | lazy weight buckets + Rem, 14.8 | 2.2× | 5 → 4 B/element |

Notable findings:

- Lemire's published NEON prefix sum (2026-03-08) computes the carry vector after updating the
  carry, corrupting 4 of every 16 outputs ([`docs/results/scan.md`](docs/results/scan.md)).
- On M4, prefetching to match the 128 B line (5 Eytzinger levels) loses to 64 B (4 levels).
- Plain Beamer direction switching loses on high-diameter grids; requiring frontier arcs > n/64
  before going bottom-up removes the regression.
- The subset-sum wins come from skipping work, not codegen; with no saturation (residue
  adversary) the gain over a plain bitset is 1.03×.
- `sieve-cache` 1.2.0 is not SIEVE: `evict` uses `swap_remove`, moving the newest entry into the
  victim's slot where the hand looks next (`src/lib.rs` lines 712–745). Its hit ratio equals
  LRU's (0.248 vs true SIEVE 0.321, Zipf 0.8, 1e5 entries; [`docs/results/cache.md`](docs/results/cache.md)).
- For k smallest, descending input is the hard case, not ascending; a sampled warm-start
  threshold turns it from 11–15 ms into 0.6–1.0 ms at 1e7.

## Asymptotic track

Everything above is constant-factor engineering. This track implements bound-level
improvements from the literature and checks the bound with exact cost counts over geometric
sweeps ([`docs/asymptotic/`](docs/asymptotic/)); survey and rejections in
[`docs/RESEARCH.md`](docs/RESEARCH.md).

| Slice | Classical → improved bound | Count-level result | Wall-time verdict |
|---|---|---|---|
| `oa` | linear probing insert Θ(x²) → graveyard O(x); uniform worst Θ(1/δ) → elastic O(log 1/δ), funnel O(log² 1/δ) | slopes: graveyard 1.03 vs 1.88 tombstones; elastic worst insert d^1.01, funnel d^1.80, uniform 2^d | graveyard 8.2× faster at x=1024; elastic 40–80 ns vs 271 µs uniform worst insert at δ=2⁻¹⁴; uniform still wins on average cost; elastic needs c ≥ 2 |
| `lcedit` | O(n²/w) Myers → O(n + k²) Landau–Vishkin | exactly (d+1)² LCE calls; slope in n 1.0 vs 2.01 | 8-byte-compare LCE wins 2–210× below d ≈ n/46; the suffix-array LCE of the theorem never wins up to 1e7 |
| `predict` search | O(log n) → O(1 + log(1+η)) | 2.03·log₂(1+η) + 2.6 comparisons, flat in n | 8–11× `partition_point` at 2^26; ties `interp` |
| `predict` sort | O(n log n) → O(Σ log(2+η_i)) | 5.96 vs 10–24 comparisons/key | radix sort wins on integers at every size |
| theory | Bai–Coester §5: time-optimal sorting with predictions | Tower-Hoover: expected O(Σ log(min(ηˡ,ηʳ)+2)) time, proof reviewed (no fatal gap) | the bound already follows from van der Hoog–Rotenberg–Rutschmann 2026 + Bădoiu et al. 2007 by a short reduction; Tower-Hoover is a simpler direct algorithm, not a new bound |
| theory | graveyard tombstones for quotient filters, O(x) at load 1−1/x | already proved for RSQF by ZombieHT (SIGMOD'25); simulation slope 1.01 vs 1.93 for backward-shift deletes | known; side results: Ω(x²) walk-back for offset-free filters (sketch), anchored tombstones giving O(x) in 3 bits/slot (one unproven moment assumption) |
| theory | expected-linear sorting beyond bounded densities (open in PCF Learned Sort) | exponent-bucketed cells: 0.03–0.18 in-cell comparisons/key flat in n on Pareto, lognormal, Cauchy; data-range buckets grow 19→41 | continuous case already in Devroye–Klincsek 1981 via a log transform (PCF and Zeighami–Shahabi ICML'24 Thm 4.5 prove only O(n log log n)); atoms with 3-way quicksort classical; narrow refinement (exponent grid, Φ₁/Φ₂, tail condition sup P(\|Y\|>n)·ln n) reviewed correct, possibly new |
| open problem (Olson 2026 §4) | online sorting with colliding predictions | Theorem C: deterministic O(min{√n, n/r + √D·log(n/(D+1))}) consistency, O(r) robustness, D = max label-to-rank gap; hostile review: correct (0.85); not found in literature | **candidate new result (modest)**; the matching impossibility (Ω(√D), so no tradeoff for r = ω(√n) when D = n) is an easy corollary of Abrahamsen et al. ESA 2024 |
| open problem (Lebeda–Tětek SOSA'25 §5) | Kolmogorov identity testing, O(ε⁻²) samples | O(log⁴(1/ε)) → **O(log³(1/ε)) working words**: same dyadic counters, prefix-sum rejection rule (level errors add in variance); Ω(L³) only inside an idealised Gaussian model | **candidate new result**; hostile review: correct (0.85), online statistic brute-force checked; no prior or later O(log³) result found |
| open problem (Chan 2026 §4) | deterministic Õ(n + t√p_max) knapsack | partial: Lemma 0 (new ±7w′ reduction window, reviewed correct, exhaustively checked); Theorem B Ô(n + t√p_M·κ^{4/17}) holds **conditional on** hypothesis H_W (witnessed bounded monotone max-plus convolution in Ô(L√M)); unconditional Theorem B′ Ô(n + t^{6/5}p_M^{2/5} + t·w* + w′²) unreviewed | partial; two review rounds, no fatal issue; H_W open |

## Running

```sh
cargo test --release --lib
cargo bench --bench <search|interp|scan|codec|sort|stable|topk|cache|dp|graph|sssp|sets|dsu> -- --warm-up-time 1 --measurement-time 3
```
