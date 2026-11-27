# In-place interpolation lower bound (SIP, TIP, guarded, radix tables)

Semantics everywhere: `keys.partition_point(|&x| x < q)` on a plain sorted
`&[u32]` / `&[u64]`. Every searcher borrows the sorted slice as-is; the S+ tree
(`docs/results/search.md`) needs a rebuilt 1.06n-word copy. Code:
`src/interp/` (`Sip`, `Tip`, `GuardedSip`, `GuardedTip`, `RadixSip`,
`LogRadixSip`, trait `LowerBound<K>`). Bench: `benches/interp.rs`.
Paper: Van Sandt, Chronis, Patel, "Efficiently Searching In-Memory Sorted
Arrays: Revenge of the Interpolation Search?", SIGMOD 2019, and its code
(`UWHustle/Efficiently-Searching-In-Memory-Sorted-Arrays`, `sip.h`, `tip.h`,
`div.h`).

## Machine and method

- Apple M4 (4P + 6E), 128 B cache lines, P-core L1d 128 KB, P-cluster L2
  16 MB, 16 GB RAM; macOS 26 (darwin 25.5), Rust 1.100.0, `lto = "fat"`,
  `codegen-units = 1`, no `target-cpu`.
- Keys: `n = 2^16, 2^20, 2^24` sorted samples (duplicates kept) of
  `algo::interp::dist` distributions:
  - `uniform`: full key width.
  - `normal`: mean `2^(bits-1)`, sd `2^(bits-4)`.
  - `lognormal`: `2^(bits-16) * e^(2Z)` (paper's mu = 0, sigma = 2), clamped:
    half the keys are below `2^16`, many duplicates.
  - `zipf`: 1024 clusters of width `2^(bits-14)` at uniform centres, cluster
    popularity Zipf(1.2) — a step-shaped CDF.
  - `exp` (adversarial): `2^(bits * u)`, u uniform, i.e. `x_i ~ 2^(bits*i/n)`.
  `u32` for all five (so the S+ tree can be compared), plus `uniform` and
  `exp` as `u64`.
- Queries: 1e5 fresh samples of the same distribution (hits and misses),
  generated outside the timed loop; every variant is checked against
  `partition_point` on 1/97 of them before timing.
- `cargo bench --bench interp -- --warm-up-time 1 --measurement-time 3`,
  20 samples per bench. Criterion mean / 1e5 = ns per query. Modes as in
  `search.md`: **single** (independent queries, OoO overlaps them),
  **latency** (query xor previous answer's low bit: dependent chain),
  **batch** (S+ tree's 64-wide interleaved `lower_bound_batch`; the
  interpolation searchers have no batch mode).
- The machine was shared with several other agents' benchmarks all session
  (load 3–8). The same std configuration moved by up to 2x between runs
  (2^24 `normal` std: 188–576 ns), so only compare within one table; the
  speedups (vs std measured in the same group seconds apart) are the
  meaningful numbers. The shared tree did not compile for part of the
  session (another agent's `src/sort`), so the final run used a copy of
  the tree under `/tmp` with only `search`, `graph`, `interp`.

## Variants

| name | type | extra memory | worst case |
|---|---|---|---|
| `std` | `slice::partition_point` (branchless) | 0 | O(log n) |
| `sip` | paper SIP, faithful port | 0 (3 words) | O(n) |
| `tip` | paper TIP, faithful port (real comparisons) | 0 (4 words) | O(n) |
| `gsip` | SIP predictor + block probes + progress guard | 0 | O(log n) |
| `gtip` | TIP predictor + block probes + progress guard | 0 | O(log n) |
| `radix-n/16` | linear radix table (top bits) + guarded in-bucket SIP | <= n/16 + 2 entries x 4 B (6.25%) | O(log n) |
| `logradix-n/16` | HDR (exponent + mantissa bits) table + guarded in-bucket SIP | <= n/16 + 2 entries x 4 B (3.5–6.25%) | O(log n) |
| `stree16` | `crate::search::STree<16>` (rebuilt copy) | +1.0625n words (it is a copy; 6.25% if the original is dropped) | O(log n) |

## Results (ns/query, lower is better; speedup vs std in parentheses)

`*N (skip)*`: paper variant pre-timed at N ns/query on 2000 queries, more
than 20x std, so not run under criterion (it would take minutes per sample).

#### uniform-u32

| n | mode | std | sip | tip | gsip | gtip | radix-n/16 | logradix-n/16 | stree16 |
|---|---|---|---|---|---|---|---|---|---|
| 2^16 | single | 16.2 | 14.3 (1.14x) | 34.0 (0.48x) | 9.5 (1.70x) | 20.1 (0.81x) | **3.5 (4.59x)** | 5.8 (2.78x) | 5.2 (3.14x) |
| 2^16 | latency | 55.0 | 27.1 (2.03x) | 56.6 (0.97x) | 22.2 (2.48x) | 42.1 (1.31x) | **16.8 (3.26x)** | 21.9 (2.51x) | 28.2 (1.95x) |
| 2^16 | batch |  |  |  |  |  |  |  | **7.4 (2.20x)** |
| 2^20 | single | 48.3 | 22.4 (2.16x) | 63.6 (0.76x) | 18.4 (2.62x) | 30.3 (1.59x) | **6.4 (7.52x)** | 9.8 (4.93x) | 11.5 (4.21x) |
| 2^20 | latency | 132.9 | 54.5 (2.44x) | 103.2 (1.29x) | 39.7 (3.35x) | 135.5 (0.98x) | **37.4 (3.55x)** | 38.1 (3.49x) | 68.9 (1.93x) |
| 2^20 | batch |  |  |  |  |  |  |  | **6.3 (7.62x)** |
| 2^24 | single | 237.3 | 65.2 (3.64x) | 87.6 (2.71x) | 72.6 (3.27x) | 99.8 (2.38x) | 28.4 (8.35x) | **26.6 (8.91x)** | 31.2 (7.59x) |
| 2^24 | latency | 730.8 | 270.4 (2.70x) | 291.0 (2.51x) | 271.1 (2.70x) | 496.5 (1.47x) | 256.8 (2.85x) | 177.1 (4.13x) | **97.8 (7.47x)** |
| 2^24 | batch |  |  |  |  |  |  |  | **5.7 (41.86x)** |

#### normal-u32

| n | mode | std | sip | tip | gsip | gtip | radix-n/16 | logradix-n/16 | stree16 |
|---|---|---|---|---|---|---|---|---|---|
| 2^16 | single | 15.6 | 73.2 (0.21x) | 76.5 (0.20x) | 25.6 (0.61x) | 58.8 (0.27x) | 4.6 (3.44x) | 6.3 (2.49x) | **4.4 (3.55x)** |
| 2^16 | latency | 54.3 | 84.0 (0.65x) | 101.8 (0.53x) | 73.6 (0.74x) | 90.7 (0.60x) | **18.8 (2.89x)** | 25.6 (2.13x) | 29.2 (1.86x) |
| 2^16 | batch |  |  |  |  |  |  |  | **3.6 (4.39x)** |
| 2^20 | single | 39.4 | 179.5 (0.22x) | 96.9 (0.41x) | 50.0 (0.79x) | 99.3 (0.40x) | **5.7 (6.86x)** | 8.7 (4.54x) | 19.2 (2.06x) |
| 2^20 | latency | 116.6 | 195.3 (0.60x) | 142.7 (0.82x) | 134.7 (0.87x) | 153.8 (0.76x) | **24.9 (4.69x)** | 26.3 (4.44x) | 53.0 (2.20x) |
| 2^20 | batch |  |  |  |  |  |  |  | **5.7 (6.93x)** |
| 2^24 | single | 258.2 | 2334.1 (0.11x) | 299.2 (0.86x) | 244.0 (1.06x) | 298.9 (0.86x) | 18.1 (14.27x) | **15.9 (16.26x)** | 22.3 (11.57x) |
| 2^24 | latency | 869.8 | 2459.8 (0.35x) | 597.1 (1.46x) | 693.4 (1.25x) | 652.8 (1.33x) | **100.5 (8.65x)** | 115.5 (7.53x) | 168.4 (5.16x) |
| 2^24 | batch |  |  |  |  |  |  |  | **8.0 (32.37x)** |

#### lognormal-u32

| n | mode | std | sip | tip | gsip | gtip | radix-n/16 | logradix-n/16 | stree16 |
|---|---|---|---|---|---|---|---|---|---|
| 2^16 | single | 18.6 | *4132 (skip)* | 57.1 (0.33x) | 22.5 (0.83x) | 49.3 (0.38x) | 28.9 (0.64x) | 8.1 (2.29x) | **5.2 (3.57x)** |
| 2^16 | latency | 57.8 | *4132 (skip)* | 81.5 (0.71x) | 102.6 (0.56x) | 92.9 (0.62x) | 97.5 (0.59x) | **26.4 (2.19x)** | 28.8 (2.01x) |
| 2^16 | batch |  |  |  |  |  |  |  | **3.7 (5.04x)** |
| 2^20 | single | 42.7 | *55998 (skip)* | 108.4 (0.39x) | 42.6 (1.00x) | 69.8 (0.61x) | 43.0 (0.99x) | 15.1 (2.84x) | **6.5 (6.57x)** |
| 2^20 | latency | 130.7 | *55998 (skip)* | 149.7 (0.87x) | 151.0 (0.87x) | 129.5 (1.01x) | 97.5 (1.34x) | **29.8 (4.39x)** | 40.0 (3.27x) |
| 2^20 | batch |  |  |  |  |  |  |  | **3.8 (11.20x)** |
| 2^24 | single | 244.1 | *938834 (skip)* | 365.4 (0.67x) | 222.8 (1.10x) | 183.9 (1.33x) | 354.2 (0.69x) | 18.4 (13.28x) | **16.8 (14.52x)** |
| 2^24 | latency | 573.9 | *938834 (skip)* | 446.9 (1.28x) | 532.9 (1.08x) | 419.5 (1.37x) | 686.3 (0.84x) | **60.5 (9.49x)** | 107.5 (5.34x) |
| 2^24 | batch |  |  |  |  |  |  |  | **6.4 (38.13x)** |

#### zipf-u32

| n | mode | std | sip | tip | gsip | gtip | radix-n/16 | logradix-n/16 | stree16 |
|---|---|---|---|---|---|---|---|---|---|
| 2^16 | single | 16.0 | 108.5 (0.15x) | 135.4 (0.12x) | 30.5 (0.52x) | 79.8 (0.20x) | 23.9 (0.67x) | 30.5 (0.52x) | **11.6 (1.38x)** |
| 2^16 | latency | 62.1 | 135.9 (0.46x) | 144.6 (0.43x) | 110.3 (0.56x) | 127.2 (0.49x) | 44.1 (1.41x) | 60.8 (1.02x) | **39.4 (1.58x)** |
| 2^16 | batch |  |  |  |  |  |  |  | **4.7 (3.36x)** |
| 2^20 | single | 50.4 | *7328 (skip)* | 408.5 (0.12x) | 76.7 (0.66x) | 115.3 (0.44x) | 29.7 (1.70x) | 54.6 (0.92x) | **10.8 (4.67x)** |
| 2^20 | latency | 167.4 | *7328 (skip)* | 434.3 (0.39x) | 199.4 (0.84x) | 357.6 (0.47x) | 54.3 (3.08x) | 136.9 (1.22x) | **49.9 (3.35x)** |
| 2^20 | batch |  |  |  |  |  |  |  | **6.7 (7.52x)** |
| 2^24 | single | 743.9 | *195008 (skip)* | 4120.3 (0.18x) | 280.7 (2.65x) | 259.4 (2.87x) | 134.1 (5.55x) | 175.6 (4.24x) | **14.8 (50.38x)** |
| 2^24 | latency | 1248.9 | *195008 (skip)* | 4661.7 (0.27x) | 602.4 (2.07x) | 960.0 (1.30x) | 405.0 (3.08x) | 464.6 (2.69x) | **88.7 (14.07x)** |
| 2^24 | batch |  |  |  |  |  |  |  | **7.8 (95.41x)** |

#### exp-u32

| n | mode | std | sip | tip | gsip | gtip | radix-n/16 | logradix-n/16 | stree16 |
|---|---|---|---|---|---|---|---|---|---|
| 2^16 | single | 25.0 | *1990 (skip)* | 335.7 (0.07x) | 30.7 (0.81x) | 46.2 (0.54x) | 23.9 (1.05x) | 6.9 (3.62x) | **6.6 (3.79x)** |
| 2^16 | latency | 84.8 | *1990 (skip)* | 346.4 (0.24x) | 77.4 (1.10x) | 83.4 (1.02x) | 57.5 (1.47x) | **19.2 (4.43x)** | 40.2 (2.11x) |
| 2^16 | batch |  |  |  |  |  |  |  | **4.1 (6.09x)** |
| 2^20 | single | 54.9 | *22760 (skip)* | *5497 (skip)* | 60.8 (0.90x) | 89.7 (0.61x) | 37.5 (1.46x) | **9.1 (6.01x)** | 9.6 (5.74x) |
| 2^20 | latency | 160.2 | *22760 (skip)* | *5497 (skip)* | 156.6 (1.02x) | 179.5 (0.89x) | 98.7 (1.62x) | **30.6 (5.23x)** | 60.0 (2.67x) |
| 2^20 | batch |  |  |  |  |  |  |  | **6.9 (7.94x)** |
| 2^24 | single | 215.3 | *608515 (skip)* | *96102 (skip)* | 248.2 (0.87x) | 318.6 (0.68x) | 117.9 (1.83x) | **14.7 (14.61x)** | 19.2 (11.22x) |
| 2^24 | latency | 640.6 | *608515 (skip)* | *96102 (skip)* | 834.6 (0.77x) | 578.6 (1.11x) | 364.0 (1.76x) | 114.5 (5.59x) | **100.9 (6.35x)** |
| 2^24 | batch |  |  |  |  |  |  |  | **8.8 (24.33x)** |

#### uniform-u64

| n | mode | std | sip | tip | gsip | gtip | radix-n/16 | logradix-n/16 | stree16 |
|---|---|---|---|---|---|---|---|---|---|
| 2^16 | single | 42.5 | 21.9 (1.94x) | 58.9 (0.72x) | 20.5 (2.08x) | 37.2 (1.14x) | **7.6 (5.60x)** | 12.1 (3.51x) |  |
| 2^16 | latency | 116.8 | 45.4 (2.57x) | 99.7 (1.17x) | 48.9 (2.39x) | 72.6 (1.61x) | **25.7 (4.54x)** | 32.6 (3.58x) |  |
| 2^20 | single | 58.7 | 27.6 (2.13x) | 75.5 (0.78x) | 22.5 (2.61x) | 44.8 (1.31x) | **9.6 (6.11x)** | 11.5 (5.12x) |  |
| 2^20 | latency | 248.0 | 58.4 (4.25x) | 121.4 (2.04x) | 56.6 (4.38x) | 99.4 (2.49x) | 40.7 (6.09x) | **37.6 (6.59x)** |  |
| 2^24 | single | 354.0 | 104.5 (3.39x) | 121.9 (2.91x) | 80.3 (4.41x) | 112.6 (3.14x) | **41.7 (8.50x)** | 50.1 (7.06x) |  |
| 2^24 | latency | 1027.2 | 380.6 (2.70x) | 333.5 (3.08x) | 293.2 (3.50x) | 317.6 (3.23x) | 185.2 (5.55x) | **167.5 (6.13x)** |  |

#### exp-u64

| n | mode | std | sip | tip | gsip | gtip | radix-n/16 | logradix-n/16 | stree16 |
|---|---|---|---|---|---|---|---|---|---|
| 2^16 | single | 37.8 | *2362 (skip)* | 411.6 (0.09x) | 35.7 (1.06x) | 60.2 (0.63x) | 43.3 (0.87x) | **9.0 (4.19x)** |  |
| 2^16 | latency | 116.1 | *2362 (skip)* | 443.3 (0.26x) | 113.5 (1.02x) | 153.1 (0.76x) | 98.9 (1.17x) | **32.5 (3.57x)** |  |
| 2^20 | single | 74.8 | *50945 (skip)* | *8214 (skip)* | 102.9 (0.73x) | 91.5 (0.82x) | 74.6 (1.00x) | **11.2 (6.66x)** |  |
| 2^20 | latency | 313.3 | *50945 (skip)* | *8214 (skip)* | 211.8 (1.48x) | 248.7 (1.26x) | 216.8 (1.45x) | **43.6 (7.19x)** |  |
| 2^24 | single | 361.6 | *1681081 (skip)* | *387609 (skip)* | 506.6 (0.71x) | 515.2 (0.70x) | 378.5 (0.96x) | **47.0 (7.70x)** |  |
| 2^24 | latency | 984.9 | *1681081 (skip)* | *387609 (skip)* | 1026.0 (0.96x) | 927.2 (1.06x) | 789.0 (1.25x) | **150.6 (6.54x)** |  |

### Repeat run (key comparisons, same build, ~1 h later)

At 2^24 (64 MB of keys, DRAM-bound) the ranking between the radix tables
and the S+ tree flips between runs — memory traffic from the other agents'
benchmarks dominates there; trust only the large gaps. At 2^20 both runs
pick the same winner except near-ties (< 10%).

| keys | n | mode | std | sip | gsip | radix-n/16 | logradix-n/16 | stree16 |
|---|---|---|---|---|---|---|---|---|
| uniform-u32 | 2^20 | single | 54.4 | 26.4 (2.06x) | 22.5 (2.41x) | **7.5 (7.29x)** | 9.6 (5.66x) | 11.3 (4.82x) |
| uniform-u32 | 2^20 | latency | 173.1 | 42.7 (4.06x) | 58.9 (2.94x) | 39.7 (4.36x) | **36.9 (4.70x)** | 61.7 (2.81x) |
| uniform-u32 | 2^20 | batch |  |  |  |  |  | **7.3 (7.46x)** |
| uniform-u32 | 2^24 | single | 247.2 | 86.3 (2.86x) | 57.7 (4.28x) | 40.1 (6.17x) | 52.3 (4.73x) | **21.4 (11.56x)** |
| uniform-u32 | 2^24 | latency | 719.5 | 251.3 (2.86x) | 292.5 (2.46x) | **141.5 (5.08x)** | 187.2 (3.84x) | 227.3 (3.16x) |
| uniform-u32 | 2^24 | batch |  |  |  |  |  | **14.8 (16.74x)** |
| normal-u32 | 2^20 | single | 64.3 | 279.3 (0.23x) | 80.2 (0.80x) | **9.9 (6.52x)** | 12.0 (5.34x) | 11.8 (5.45x) |
| normal-u32 | 2^20 | latency | 204.6 | 384.1 (0.53x) | 165.2 (1.24x) | **38.9 (5.26x)** | 43.9 (4.66x) | 68.9 (2.97x) |
| normal-u32 | 2^20 | batch |  |  |  |  |  | **6.1 (10.57x)** |
| normal-u32 | 2^24 | single | 230.1 | 2807.7 (0.08x) | 301.2 (0.76x) | 21.3 (10.81x) | 21.0 (10.98x) | **17.3 (13.33x)** |
| normal-u32 | 2^24 | latency | 851.0 | 2804.8 (0.30x) | 757.6 (1.12x) | 131.0 (6.50x) | **111.2 (7.65x)** | 117.0 (7.27x) |
| normal-u32 | 2^24 | batch |  |  |  |  |  | **8.6 (26.60x)** |
| zipf-u32 | 2^20 | single | 50.7 | *skip* | 66.3 (0.76x) | 27.0 (1.88x) | 55.8 (0.91x) | **10.3 (4.93x)** |
| zipf-u32 | 2^20 | latency | 177.8 | *skip* | 192.1 (0.93x) | **56.5 (3.15x)** | 133.9 (1.33x) | 57.0 (3.12x) |
| zipf-u32 | 2^20 | batch |  |  |  |  |  | **6.2 (8.16x)** |
| zipf-u32 | 2^24 | single | 291.1 | *skip* | 534.5 (0.54x) | 211.3 (1.38x) | 272.7 (1.07x) | **18.9 (15.41x)** |
| zipf-u32 | 2^24 | latency | 868.6 | *skip* | 914.8 (0.95x) | 470.7 (1.85x) | 692.7 (1.25x) | **141.9 (6.12x)** |
| zipf-u32 | 2^24 | batch |  |  |  |  |  | **8.6 (33.94x)** |
| exp-u32 | 2^20 | single | 49.5 | *skip* | 61.3 (0.81x) | 41.6 (1.19x) | **9.7 (5.08x)** | 11.1 (4.45x) |
| exp-u32 | 2^20 | latency | 193.3 | *skip* | 166.0 (1.16x) | 115.1 (1.68x) | **31.8 (6.07x)** | 57.8 (3.35x) |
| exp-u32 | 2^20 | batch |  |  |  |  |  | **6.6 (7.45x)** |
| exp-u32 | 2^24 | single | 277.2 | *skip* | 261.3 (1.06x) | 144.8 (1.92x) | **15.7 (17.69x)** | 19.8 (13.97x) |
| exp-u32 | 2^24 | latency | 804.4 | *skip* | 821.8 (0.98x) | 367.0 (2.19x) | **121.4 (6.63x)** | 172.2 (4.67x) |
| exp-u32 | 2^24 | batch |  |  |  |  |  | **9.3 (29.92x)** |

## Probe counts (`probe_stats` test, 2e4 queries, u32)

Mean `W = 32`-key block probes per query / fraction of queries that hit
the progress guard and fell back to binary search. The radix tables count
only probes after the table lookup; a bucket of `<= 32` keys is answered
by the final SIMD count without any probe.

| dist | n | gsip | gtip | radix | logradix |
|---|---|---|---|---|---|
| uniform | 2^16 | 1.94 / 0.00 | 1.82 / 0.00 | 0.00 / 0.00 | 0.91 / 0.00 |
| uniform | 2^20 | 2.14 / 0.00 | 2.16 / 0.00 | 0.00 / 0.00 | 0.92 / 0.00 |
| uniform | 2^24 | 2.40 / 0.00 | 2.37 / 0.00 | 0.00 / 0.00 | 0.91 / 0.00 |
| normal | 2^16 | 2.18 / 0.98 | 4.70 / 0.00 | 0.86 / 0.00 | 1.06 / 0.00 |
| normal | 2^20 | 2.08 / 1.00 | 5.63 / 0.00 | 0.87 / 0.00 | 1.09 / 0.00 |
| normal | 2^24 | 2.06 / 1.00 | 6.35 / 0.00 | 0.86 / 0.00 | 1.11 / 0.00 |
| lognormal | 2^16 | 2.00 / 1.00 | 2.94 / 0.00 | 2.43 / 0.72 | 0.77 / 0.00 |
| lognormal | 2^20 | 2.00 / 1.00 | 3.63 / 0.00 | 2.42 / 0.59 | 0.91 / 0.00 |
| lognormal | 2^24 | 2.00 / 1.00 | 4.38 / 0.32 | 1.99 / 0.89 | 0.67 / 0.00 |
| zipf | 2^16 | 2.39 / 0.95 | 3.18 / 0.67 | 1.67 / 0.62 | 1.78 / 0.70 |
| zipf | 2^20 | 2.41 / 1.00 | 3.41 / 0.77 | 1.80 / 0.04 | 2.23 / 0.72 |
| zipf | 2^24 | 2.42 / 1.00 | 3.55 / 0.77 | 1.78 / 0.46 | 2.18 / 0.48 |
| exp | 2^16 | 1.98 / 0.97 | 2.87 / 0.69 | 1.51 / 0.60 | 0.17 / 0.00 |
| exp | 2^20 | 1.97 / 0.97 | 3.05 / 0.69 | 1.50 / 0.47 | 0.30 / 0.00 |
| exp | 2^24 | 1.97 / 0.97 | 3.25 / 0.70 | 1.49 / 0.55 | 0.43 / 0.00 |

## Radix table memory vs speed (2^20 u32 keys, single, ns/query)

Table entries are `u32` (4 B); the key array is 4 MB. Cells: linear radix /
log (HDR) radix. The HDR table at a given budget has fewer usable buckets
on uniform data (each power-of-two range gets its own `2^k`), but follows
skewed data.

| dist | <= 2^6 entries (264 B, 0.006%) | 2^10 (4 KB, 0.1%) | 2^14 (64 KB, 1.6%) | 2^18 (1 MB, 25%) | 2^22 (16 MB, 400%) |
|---|---|---|---|---|---|
| uniform | 25.0 / 28.9 | 12.0 / 28.8 | 8.5 / 9.9 | 6.1 / 10.4 | 5.8 / 5.5 |
| lognormal | 52.3 / 45.9 | 53.9 / 43.8 | 50.4 / 28.4 | 45.6 / 6.5 | 38.3 / 6.9 |
| zipf | 57.7 / 64.8 | 77.1 / 60.7 | 72.5 / 58.4 | 16.6 / 60.3 | 13.5 / 17.0 |
| exp | 64.2 / 48.1 | 59.4 / 25.4 | 31.1 / 13.6 | 28.2 / 9.2 | 29.5 / 8.7 |

## Design

- **Fixed-point slope (SIP, paper §3.4, `div.h`)**: `slope = ceil((n-1) *
  2^64 / (max - min))` once; a prediction is `umulh(q - v, slope)` —
  one multiply, no division, no float conversion. The error is below one
  position because `q - v <= max - min`. Dense arrays (`n - 1 >= range`)
  saturate the slope to ~1 (predictions then undershoot; only costs
  probes).
- **Slope reuse (SIP, §3.2)**: every later prediction extrapolates from the
  last probed key with the same slope.
- **TIP (§3.3, §4.2)**: Jarratt–Nudds linear-fraction fit through three
  points `(x_i, keys[x_i] - q)` in `f64`; first fit uses `(0, n/2, n-1)`
  with the middle key cached in the struct (a free first probe). Our port
  compares every probed key with `q` to move the bracket (the paper's code
  infers the side from the direction of the move), and always moves the
  bracket even on equal keys (the paper's skip can cycle forever between
  two equal keys; found by the duplicate tests).
- **Paper guard (`sip`, `tip`)**: when a prediction lands within `G = 8` of a
  bracket end, linear scan from that end. Our scan skips whole 16-key blocks
  with one compare each, then counts in the last block (faster than the
  paper's unrolled per-key loop, same unbounded worst case).
- **Block probes (`gsip`, `gtip`, radix)**: a probe reads the `W = 32` keys
  (128 B = one M4 line when aligned) centred on the prediction: two scalar
  compares at the block ends decide the side; if the answer is inside, one
  fixed-width SIMD compare-count (`cmhi` + adds + `addv`, accumulated at key
  width) returns it. This replaces the paper's guard + sequential scan:
  the search ends as soon as the prediction error is below `W/2`.
- **Progress guard (introsort transplant)**: every probe must either halve
  the bracket or move the prediction by less than half the smallest step
  so far. Otherwise the predictor is not converging and the search ends
  with a binary search: over the bracket if it holds `<= 4096` keys, else
  over the whole slice (its top levels are hot in cache for every query; a
  bracket-local search starts on cold lines). Each rule can accept at most
  ~log2(n) probes, so the worst case is `2 log2(n) + 2` block probes plus one
  binary search — O(log n) on any input (`guard_bounds_probes` test).
- **Radix tables (learned-index first level)**: `table[b]` = first index
  whose key is in bucket `>= b`, so the query's bucket gives its bracket
  with two adjacent loads. Every bucket is a power of two wide, so the
  bucket's own line (`count / 2^sh` as a 64-bit fixed-point slope) is a
  shift, no division. Linear bucketing = top `k` bits of `key - min`
  (RadixSpline / PGM style). HDR bucketing = exponent of `key - min` plus
  its next `k` bits (floating-point / HdrHistogram layout), `(BITS + 1 - k)
  * 2^k + 2` entries, `with_max_entries` picks the largest `k` that fits a
  budget. The bench gives both `n/16 + 2` entries, the S+ tree's 6.25%.
- No `unsafe`: bounds checks on the probe loads were not visible next to
  the cache misses; every block access is a `try_into::<&[K; W]>()` so the
  count loop has a fixed trip count.
- Portable: plain Rust, NEON / SSE come from autovectorisation of the fixed
  `W`-key count; `cargo check --target x86_64-apple-darwin --all-targets`
  clean.

## What worked / what failed (M4)

| Idea | Result |
|---|---|
| Paper SIP (fixed point, slope reuse, guard 8) on uniform | 1.1x (2^16), 2.2x (2^20), 3.6x (2^24) std single; 2.0–2.7x latency; u64 1.9–3.4x. Confirms the paper's "up to 4x" on UaR, growing with n. |
| Paper SIP/TIP on skewed data | Catastrophic, as the paper says: `sip` on `lognormal` 4 µs (2^16) to 0.94 ms (2^24) per query (145–4400x std), on `exp-u64` up to 1.7 ms (4550x). `tip` survives `lognormal` / `normal` (0.2–1.5x std) but not `exp` (88–1050x) or `zipf` (0.1–0.4x). |
| TIP on uniform | Slower than SIP and than std below 2^24: the `f64` divide + 10 dependent flops per step cost more than the probe it saves (paper reports the same ordering on x86). |
| Full SIMD count on every block probe (16 keys) | 25.7 / 52 ns (single / latency, 2^20 uniform). Two scalar end compares, count only on a hit: 20.3 / 42.7. Kept. |
| Block width `W` (2^20 uniform, gsip single / latency) | W4 34.5 / 42.5, W8 22.6 / 42.1, W16 20.3 / 42.7, **W32 18.5 / 33.4** (128 B = M4 line). Kept 32 for u32 and u64. |
| Line-aligned instead of centred blocks | Latency worse (W32: 40.6 vs 33.4 ns), single equal: centring halves the expected miss distance. Rejected. |
| Guard v1: "bracket must halve, else bisect", alternating interpolation and bisection | O(log n) but 2–5x slower than std on skewed data (2^20 lognormal 150–236 ns vs std 41 ns): two mispredicted, cache-missing probes per halving. |
| Bisection budget before giving up (0 / 1 / 2 / 4 bisections, then binary search) | Budget 0 best everywhere (2^20 exp single 37 vs 49 / 58 / 126 ns; std 34). Interleaving bisections never pays: once the slope is wrong, std's hot-top-level binary search is the cheapest finish. |
| Secant slope refresh after a bisection (regula falsi, one `f64` divide) | Cut probes on `normal` (2^24: 14.4 → 6.7) but obsolete once the guard gives up immediately; removed. |
| Guard v2: "bracket must halve" only | Rejected good probes: on 2^24 uniform, 22% of queries fell back (a one-sided approach leaves the far bracket end stale) and gsip ran 125 ns vs sip 47 ns. |
| Guard v3 (kept): bracket halves **or** prediction step halves | Uniform fallbacks 0%; skewed inputs fall back after ~2 probes. |
| Fallback binary search bracket-local vs whole slice | Bracket-local cold at 2^24 (`normal` gsip 2.6x std); whole slice 1.4x; hybrid (local only for `<= 4096` keys) as good or better in 2 repeated A/B runs. Kept the hybrid. |
| Linear radix table at the S+ tree's memory budget | No copy, <= 6.25% extra. Fastest single-query search on `uniform` (3.5 / 6.4 ns at 2^16 / 2^20 vs STree16 5.2 / 11.5; repeat 7.5 vs 11.3) and `normal` up to 2^20; latency beats STree16 up to 2^20 (uniform 2^20: 37 vs 69 ns; repeat 40 vs 62). At 2^24 the two runs disagree (single 28 vs 31 ns, then 40 vs 21; latency 257 vs 98, then 142 vs 227): DRAM-bound, a table line + a key block per query vs the tree's cached top levels, within run-to-run noise. Degrades on `lognormal` / `exp`: half the keys land in bucket 0. |
| HDR (log) radix table | Fixes exactly those: `lognormal` / `exp` drop to < 1 probe per query; best latency of all variants on `lognormal` at every size (60 vs STree16 108 ns at 2^24) and on `exp` up to 2^20; 2.3–15x std single there. Costs ~1 extra probe on uniform (half the buckets serve the sparse low exponents), still 2.8–8.9x std there. |
| `zipf` (clustered) | Hard for every table: a popular 2^18-wide cluster holds a large share of the keys in a handful of buckets; radix tables reach only 0.5–1.7x std single (1.0–3.1x latency) below 2^24, and STree16 wins. The guarded loop costs its ~2 wasted probes (0.5–0.8x std at 2^16–2^20). |
| Guarded variants on hostile inputs | The guard bounds the loss to ~2 block probes, a large fraction of a 15 ns L2-resident binary search. `gsip` vs std (single and latency, `normal` / `lognormal` / `exp`, both runs): 0.6–1.1x at 2^16, 0.8–1.2x at 2^20, 0.8–1.3x at 2^24; `zipf` 0.5–0.95x. `gtip` pays its `f64` fit on top: 0.3–1.4x. |

## Where interpolation wins

- **Uniform-ish data (`uniform`, `fb_ids`-like)**: in-place `gsip` is
  1.7–4.4x std single and 2.4–4.4x latency with zero extra memory (`sip`
  1.1–3.6x / 2.0–4.3x; `gsip` beats it in 9 of 12 uniform cells). With a
  <= 6.25% radix table and no copy, interpolation beats the S+ tree for
  single queries and latency at 2^16–2^20; at 2^24 they trade places
  between runs. The S+ tree's 64-wide batch mode stays far ahead at 2^20+
  (no interpolation batch mode exists yet).
- **Skewed data**: the paper's searchers fail (SIP by 2–3 orders of
  magnitude). `gsip` stays within 0.5–1.3x of std (worst for
  small, cache-resident arrays, where the ~2 wasted probes cost as much as
  the whole binary search); the HDR radix table turns `lognormal` / `exp`
  into 2–15x wins, matching or beating the S+ tree without copying.
- **Guard vs paper on adversarial input** (`exp`): `sip` 2 µs – 1.7 ms,
  `tip` 5 µs – 0.39 ms per query; `gsip` / `gtip` 0.6–1.5x std. The guard
  turns an O(n) worst case into O(log n) with a constant number of extra
  probes.

## Next ideas

- Batch mode: interleave 16–64 queries' interpolation steps (as STree's
  `lower_bound_batch`), prefetching each predicted block; the first probe
  needs no data, so it can be issued for all queries at once.
- Spline / PGM second level instead of a fixed radix table for clustered
  (`zipf`) data: fit error-bounded segments, keep the radix table to index
  them (true RadixSpline).
- Per-bucket learned slope: store `u16` corrections per bucket to absorb
  in-bucket skew without a second probe.
- Sampling meta-algorithm (paper §5.6): choose SIP / TIP / binary search /
  HDR table from a sample of queries at build time.
- Huge pages for the 2^24 (64–128 MB) arrays: latency mode is TLB-bound.
- x86_64 (Core Ultra 9 275HX) run: 64 B lines may favour `W = 16` there.

