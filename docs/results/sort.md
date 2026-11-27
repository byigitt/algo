# Radix sorts for `u32` / `u64` — results

Module: `src/sort/` (`mod.rs` API + key trait + presorted scan, `inplace.rs`, `lsd.rs`, `adapt.rs`, `tests.rs`), bench: `benches/sort.rs`.

Two products, both sorting `&mut [u32]` / `&mut [u64]` ascending (`T: RadixKey`):

- **(A) `sort_inplace`**: no O(n) buffer; auxiliary memory is a fixed bound independent of n (≤ 4096-key tail buffer + counters, see *Memory*). Target: std `sort_unstable` (ipnsort).
- **(B) `sort_fast`**: one n-key scratch buffer. Target: `radsort` 0.1.1, `voracious_radix_sort` 2.1.1 (`voracious_sort`, single-threaded), `rdst` 0.20.14 (`default-features = false`: single-threaded).

Both are verified against `sort_unstable` for every distribution and size in the bench (asserted before timing) and by `cargo test --release --lib -- sort::` (lengths 0–299 × 11 distributions × both key types, randomized 1000–300 001, random bit masks so arbitrary byte subsets are constant, `u32::MAX`/`u64::MAX`, all-equal, the large-n dispatch path).

## Machine and method

- Apple M4 (4 P + 6 E cores), P-core L1D 128 KiB, shared P-cluster L2 16 MiB, 16 GB RAM, 128-byte lines, 16 KiB pages, macOS 26.5. Rust 1.100.0, `lto = "fat"`, `codegen-units = 1`.
- Criterion 0.7, `--warm-up-time 1 --measurement-time 3` (10 samples from 1e6 keys up), mean estimate. `iter_batched_ref` hands each iteration a fresh copy of the input; the copy is not timed. **ns/el** = mean time / n.
- Other agents ran benchmarks on the same machine the whole time (load average 4–9, often several multi-threaded benches sharing the P-cluster L2). Repeated runs varied by ±10% in cache and up to ±30% at 1e7 (DRAM). `sort_unstable` itself moved between 10 and 21 ns/el at u32 1e7 across runs. Compare columns *within* a table: all rows of one table were measured in the same run, minutes apart. The tuning numbers in *What worked / failed* come from an interleaved dev harness (/tmp, best of 7–25 rounds per variant, variants alternating), so its comparisons are like-for-like.
- The shared tree did not compile during this work (another agent's `src/codec`), so benches ran in a throwaway crate (`/tmp/algocopy`) whose `src/sort` and `benches/sort.rs` are symlinks to this tree; the code is identical.
- Inputs (`benches/sort.rs::keys`, seed 42): `uniform` over the full key range; `small` uniform in [0, 2^16); `sorted` / `reverse` (sorted uniform, duplicates possible); `few16` = 16 random distinct values; `zipf` = ⌊u^-1.2⌋ clamped to the key maximum (44% ones, 16% twos, a tail reaching the maximum); `lowbytes` = uniform with the low byte forced to 0xFF.

## Headline (ns/el, lower is better; bold = best in row)

Where the products win (all 56 type × distribution × size cells):

- **(A) `sort_inplace` vs `sort_unstable` (ipnsort): faster in 54 of 56 cells** (u32 Zipf 1e3 by 2%). Uniform: 2.5–4.5× (u32 1e6: 2.87 vs 13.69, u64 1e7: 4.52 vs 16.14). `small` and `lowbytes`: 2–7×. `few16`: 2–6×. `sorted`: 2–9× (scan). `reverse` with duplicates: ~100× at u32 ≥ 1e5, where ipnsort sees no strictly descending run. Zipf u32: 1.6–2.4× from 1e5. **Losses: u64 Zipf at 1e3 (2.96 vs 2.02) and 1e6 (2.15 vs 1.95).** It also beats the only in-place radix competitor, `rdst` restricted to its ska_sort engine (`rdst_ska`), in every cell, 1.5–10×. At u32 1e8 it runs at 5.93 vs 18.11 ns/el.
- **(B) `sort_fast` vs the best of `radsort` / `voracious` / `rdst`: faster in 45 of 56 cells.** u64 uniform: 2.4–2.8× `radsort` and 1.5–2.2× voracious at 1e6–1e7. u32 uniform: 1.4–1.8× radsort and 1.2–1.8× voracious. `lowbytes` (constant low byte skipped): 1.7–2.1× at u32. `small`, `sorted`, `reverse` and u32 `few16`/Zipf are wins or ties. **voracious wins 11 cells, all u64:** few16 at every size (0.53 vs 0.90 at 1e6), Zipf at every size (1.58 vs 1.92–2.09), `lowbytes` at 1e3 and 1e7, `sorted` at 1e6 (0.14 vs 0.18). **Outside the 56 cells, u32 uniform at 1e8** is also a loss: `rdst` 3.52, voracious 3.83 and `radsort` 3.94 vs ours 4.37 ns/el (an earlier harness run had voracious 3.17 vs 3.66).

Caveat: the baseline columns (`sort_unstable`, `sort`, `radsort`, `voracious`, `rdst`) come from the first full run and the `sort_inplace` / `sort_fast` / `rdst_ska` columns from a second run ~1 h later on the frozen final code. Machine load differed between the runs (see *Machine*). Dev-harness A/B runs with all sorts interleaved gave the same orderings except where a cell above is within ~15%.

## Results by distribution

### sort_big_u32_uniform

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e8 | 18.11 | 19.68 | 15.19 | 5.93 | 3.94 | 3.83 | **3.52** | 4.37 |

### sort_u32_few16

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 3.23 | 2.88 | 3.37 | **1.20** | 9.54 | 1.26 | 7.90 | 1.20 |
| 1e5 | 2.91 | 2.48 | 4.28 | 0.73 | 6.08 | 0.83 | 5.70 | **0.64** |
| 1e6 | 2.99 | 2.48 | 2.24 | **0.61** | 5.13 | 1.43 | 3.38 | 0.62 |
| 1e7 | 3.58 | 4.42 | 2.22 | **0.62** | 4.78 | 1.51 | 3.57 | 0.72 |

### sort_u32_lowbytes

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 6.10 | 8.06 | 4.32 | 2.08 | 4.07 | 3.33 | 7.08 | **2.08** |
| 1e5 | 10.72 | 14.50 | 17.57 | 2.78 | 3.58 | 4.24 | 5.62 | **1.68** |
| 1e6 | 16.07 | 15.54 | 10.04 | 2.52 | 3.47 | 3.90 | 5.69 | **1.81** |
| 1e7 | 19.43 | 19.14 | 32.11 | 3.64 | 3.47 | 3.62 | 4.94 | **1.99** |

### sort_u32_reverse

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 0.52 | 0.47 | 4.76 | **0.12** | 5.14 | 0.19 | 4.90 | 0.13 |
| 1e5 | 14.02 | 1.73 | 15.21 | **0.14** | 5.27 | 0.18 | 4.01 | 0.15 |
| 1e6 | 13.69 | 4.82 | 10.18 | 0.16 | 5.00 | 0.18 | 6.64 | **0.15** |
| 1e7 | 17.17 | 14.97 | 32.01 | **0.12** | 5.88 | 0.26 | 7.05 | 0.23 |

### sort_u32_small

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 6.69 | 7.36 | 8.49 | **2.06** | 2.68 | 3.07 | 7.52 | 2.06 |
| 1e5 | 12.81 | 13.66 | 12.43 | 2.16 | 2.61 | 2.35 | 5.79 | **1.47** |
| 1e6 | 11.72 | 14.90 | 4.04 | 1.48 | 2.46 | 0.89 | 4.13 | **0.81** |
| 1e7 | 9.73 | 12.51 | 2.77 | 1.65 | 3.09 | 0.85 | 2.90 | **0.80** |

### sort_u32_sorted

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 0.39 | 0.34 | 2.30 | **0.08** | 4.38 | 0.12 | 3.23 | 0.10 |
| 1e5 | 0.40 | 0.41 | 5.37 | **0.05** | 4.84 | 0.11 | 7.29 | 0.05 |
| 1e6 | 0.50 | 0.42 | 4.50 | **0.05** | 5.36 | 0.09 | 6.50 | 0.06 |
| 1e7 | 0.44 | 0.42 | 11.11 | **0.06** | 6.81 | 0.12 | 15.67 | 0.07 |

### sort_u32_uniform

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 6.03 | 7.56 | 5.31 | **2.39** | 4.09 | 3.73 | 4.82 | 2.54 |
| 1e5 | 11.28 | 14.09 | 20.46 | 3.52 | 3.24 | 2.77 | 3.90 | **2.25** |
| 1e6 | 13.69 | 15.09 | 11.80 | 2.87 | 4.03 | 3.52 | 4.83 | **1.98** |
| 1e7 | 20.83 | 25.04 | 32.99 | 4.01 | 4.95 | 4.16 | 4.70 | **2.72** |

### sort_u32_zipf

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 2.31 | 2.39 | 8.96 | 2.27 | 5.70 | 2.31 | 11.05 | **2.27** |
| 1e5 | 2.21 | 2.26 | 3.96 | 1.43 | 7.21 | 2.84 | 5.96 | **1.42** |
| 1e6 | 3.09 | 3.02 | 3.40 | 1.27 | 10.23 | 2.27 | 5.79 | **1.27** |
| 1e7 | 2.79 | 4.07 | 3.37 | 1.29 | 8.06 | 2.66 | 4.60 | **1.23** |

### sort_u64_few16

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 3.69 | 2.96 | 6.82 | 1.84 | 19.78 | **1.49** | 20.13 | 1.79 |
| 1e5 | 3.23 | 3.06 | 8.83 | 0.89 | 18.48 | **0.77** | 10.15 | 0.98 |
| 1e6 | 2.85 | 2.99 | 5.46 | 0.84 | 17.99 | **0.53** | 3.78 | 0.90 |
| 1e7 | 2.18 | 4.02 | 5.04 | 0.89 | 13.34 | **0.55** | 3.82 | 0.88 |

### sort_u64_lowbytes

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 4.17 | 4.66 | 5.50 | 2.73 | 4.55 | **1.81** | 7.11 | 2.91 |
| 1e5 | 18.54 | 22.87 | 22.04 | 4.01 | 11.55 | 4.77 | 12.01 | **2.61** |
| 1e6 | 9.71 | 11.30 | 12.75 | 3.73 | 4.99 | 3.38 | 5.99 | **3.01** |
| 1e7 | 11.22 | 15.54 | 49.75 | 7.06 | 5.19 | **4.37** | 6.32 | 4.86 |

### sort_u64_reverse

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 0.43 | 0.48 | 6.53 | 0.30 | 7.38 | 0.30 | 7.82 | **0.30** |
| 1e5 | 0.54 | 0.66 | 18.89 | **0.31** | 9.46 | 0.41 | 8.59 | 0.32 |
| 1e6 | 0.59 | 0.60 | 11.90 | **0.32** | 10.73 | 0.76 | 18.94 | 0.38 |
| 1e7 | 1.12 | 1.18 | 34.82 | **0.42** | 14.24 | 0.58 | 10.15 | 0.43 |

### sort_u64_small

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 8.09 | 7.46 | 16.73 | **2.20** | 4.26 | 2.97 | 22.14 | 2.21 |
| 1e5 | 10.89 | 14.27 | 14.24 | 2.38 | 4.12 | 2.29 | 12.58 | **1.62** |
| 1e6 | 13.08 | 17.43 | 5.56 | 1.90 | 4.26 | 1.29 | 6.73 | **1.00** |
| 1e7 | 12.08 | 15.97 | 4.94 | 1.83 | 4.66 | 1.17 | 6.12 | **1.06** |

### sort_u64_sorted

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 0.34 | 0.54 | 2.98 | 0.15 | 20.73 | 0.21 | 3.56 | **0.15** |
| 1e5 | 0.36 | 0.37 | 6.82 | 0.15 | 7.58 | 0.19 | 9.58 | **0.15** |
| 1e6 | 0.33 | 0.33 | 5.24 | 0.17 | 7.83 | **0.14** | 5.10 | 0.18 |
| 1e7 | 0.42 | 0.45 | 15.70 | 0.18 | 9.77 | 0.19 | 16.22 | **0.17** |

### sort_u64_uniform

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 6.35 | 7.86 | 4.55 | **2.22** | 7.25 | 2.96 | 8.45 | 2.23 |
| 1e5 | 10.79 | 14.66 | 17.26 | 3.29 | 8.24 | 3.13 | 6.63 | **2.10** |
| 1e6 | 14.08 | 16.55 | 10.51 | 3.16 | 8.29 | 5.17 | 7.01 | **2.85** |
| 1e7 | 16.14 | 24.87 | 39.71 | 4.52 | 9.62 | 7.32 | 8.99 | **3.38** |

### sort_u64_zipf

| n | `sort_unstable` | `sort` | `rdst_ska` | `sort_inplace` | `radsort` | `voracious` | `rdst` | `sort_fast` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 2.02 | 2.07 | 19.00 | 2.96 | 5.40 | **1.69** | 16.65 | 3.09 |
| 1e5 | 1.96 | 1.99 | 8.48 | 1.74 | 6.20 | **1.71** | 7.15 | 1.83 |
| 1e6 | 1.95 | 1.88 | 6.71 | 2.15 | 7.35 | **1.58** | 5.33 | 2.09 |
| 1e7 | 2.29 | 3.38 | 8.39 | 2.05 | 8.15 | **1.58** | 5.52 | 1.92 |


## Design

### (A) `sort_inplace` (in `inplace.rs`)

1. Length ≤ 32: `sort_unstable`.
2. Presorted scan (`mod.rs::presorted`): non-decreasing → done; non-increasing → `reverse` (valid for an unstable sort, duplicates included). The scan tests 32 pairs per step with a branchless OR, and random input leaves after a few keys.
3. Distribution front end (`adapt::heavy`, shared with B), all in place:
   - a golden-ratio spread sample (n/16 keys, 32–256) finds *heavy* keys (≥ 1/64 of the sample). When they cover ≥ 50% of it, one pass counts them through a collision-free multiplicative hash table (16·k slots, odd multiplier found by trial; empty slots hold a heavy key that hashes elsewhere, so no sentinel is needed) into four counter lanes, compacting light keys to the front branch-free. The light keys are sorted by the main engine, or by `sort_unstable` when they are under n/4: such a remainder is a skewed tail (Zipf), where radix digits peel only a few bits per pass. Then a backward merge writes the heavy runs between them (the write index never passes the read index, so it is in place).
   - few distinct values (sample singletons ≤ 1/16 of the sample, a Good–Turing estimate of the unseen mass): every sampled value goes in the table, and the pass only counts (no stores, predictable branch); a surprise light key reruns the compacting pass.
   - short skewed inputs go to `sort_unstable`: below 512 keys when 8 spread keys repeat, and below 2048 when the sample shows repeats but not few values.
4. `dmsd`: MSD radix on `key - min` (range-compacted; min/max/lowest varying bit in one vectorized pass; digits stop at the lowest varying bit). The digit width adapts per bucket: `ceil(log2(len / target))`, at most 8 bits, so each level splits a bucket into pieces of about `target` keys. The histogram uses two counter lanes, then an in-place ska_sort-style permutation: rounds over the unfinished buckets, each key swapped straight to its bucket head, unrolled 4× with the four digits read up front (independent swaps overlap; the safety argument is in the code). Ranges < 4096 values are counting-sorted. Buckets of ≤ 4096 keys are finished by the diverting LSD (below) through one fixed 4096-key buffer; buckets ≤ 64 go to `sort_unstable`.
5. Inputs > 2^32 keys fall back to the byte-wise `afs` (usize counters).

### (B) `sort_fast` (in `lsd.rs`)

1. Length ≤ 64: `sort_unstable`; presorted scan; heavy-key front end (as above: light keys go to the DLSD, or to `sort_unstable` when under n/4).
2. `dlsd_rec`, the *diverting LSD* of Axelle (voracious): one vectorized pass computes min, max and the lowest varying bit `lo` (OR of `x ^ v[0]`), so digits cover only bits `[lo, top)` of `key - min` (`lowbytes` loses its constant byte); ranges ≤ n/4 are counting-sorted (four counter lanes up to 4096 values, 16-key block stores for runs). Otherwise a stable LSD sorts only the top `log2(n) + 3` bits of `key - min` (all bits when the range is narrower). There are `ceil(bits / 12)` digits of equal width, capped at log2(n) bits so the counter setup stays O(n). From 2^22 keys up, digits widen to 11 bits: at DRAM scale a pass costs the same at any width ≤ 11, and more sorted bits leave less for the finish.
   - one read pass builds the histograms of every digit (fused), in two lanes (front and back halves);
   - digits whose histogram has one bucket are skipped;
   - scatter: unrolled by 4, with a fast path when four consecutive keys share a digit (one head update and one 4-key store instead of four, which breaks the store-to-load-forwarding chain on skewed digits). Bounds checks stay: an unchecked version measured within 2% (0.638 vs 0.630 ns/key at 1e5 × 10-bit, 1.033 vs 1.031 at 1e6 × 12-bit, 1.017 vs 1.010 at 1e7 × 11-bit), so `src/sort` has no `unsafe`.
   - finish: one insertion pass over the whole array with a budget of n/8 moves (skips 16 in-order keys per vector test). When the budget runs out, the array is still sorted by prefix, and each group of equal prefix is finished alone: insertion sort (≤ 16), `sort_unstable` (≤ 1024: a group the prefix failed to split is skewed), or the DLSD again on its own range.
3. ≥ 2^26 keys: `roller` (one MSD scatter on the top 8 bits into the buffer, then a DLSD per bucket back into place, using the bucket's known range instead of a min/max pass and choosing the digit-count parity that ends in `v` without a copy). It ties `dlsd` at 1e8 and loses below.
4. > 2^32 keys: falls back to `sort_inplace` (u32 counters).

## Ablations (criterion, uniform keys, one run; `--measurement-time 2`)

### sort_variants_u32_uniform

| n | `afs8_cycle_c128` | `afs8_ska_c128` | `afs8_ska_c512` | `dlsd` | `dlsd_w11m3` | `dlsd_w12m1` | `dlsd_w12m3_bidi` | `dlsd_w12m3_bidi_unrolled` | `dlsd_w8m3` | `dmsd_pure` | `dmsd_pure_cycle` | `dmsd_tail1024` | `dmsd_tail4096` | `lsd11` | `lsd8` | `roller` | `sort_unstable` | `voracious` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e5 | 10.00 | 14.39 | 5.76 | 2.49 | 2.41 | 2.43 | **2.24** | 2.36 | 3.65 | 6.91 | 11.66 | 3.85 | 3.45 | 3.48 | 3.91 | 5.07 | 10.81 | 2.83 |
| 1e6 | 15.60 | 10.37 | 11.96 | 2.56 | 2.88 | **2.56** | 2.69 | 3.16 | 2.97 | 7.15 | 12.04 | 6.35 | 3.23 | 3.51 | 4.22 | 3.57 | 12.00 | 3.66 |

### sort_variants_u64_uniform

| n | `afs8_cycle_c128` | `afs8_ska_c128` | `afs8_ska_c512` | `dlsd` | `dlsd_w11m3` | `dlsd_w12m1` | `dlsd_w12m3_bidi` | `dlsd_w12m3_bidi_unrolled` | `dlsd_w8m3` | `dmsd_pure` | `dmsd_pure_cycle` | `dmsd_tail1024` | `dmsd_tail4096` | `lsd11` | `lsd8` | `roller` | `sort_unstable` | `voracious` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e5 | 10.04 | 13.35 | 5.01 | 2.26 | 2.36 | 2.73 | 2.71 | 2.77 | 3.41 | 6.62 | 14.46 | 4.61 | 4.42 | 7.30 | 8.20 | 5.23 | 7.25 | **1.79** |
| 1e6 | 13.76 | 10.05 | 10.16 | **2.80** | 3.90 | 3.71 | 3.10 | 3.74 | 3.63 | 8.15 | 14.41 | 6.98 | 3.84 | 7.15 | 10.24 | 5.65 | 12.32 | 4.72 |


Readings:
- In place: classic byte-wise AFS (`afs8_*`) is 5–15 ns/el, no better than ipnsort. The pure adaptive-width MSD (`dmsd_pure`, no tail buffer) is 6.6–8.2 ns/el. The 4096-key tail buffer (`dmsd_tail4096` = `sort_inplace` minus its front end) gives 3.2–4.4. A 1024-key tail is worse at 1e6 (6.35–6.98: one more radix level). The cycle-leader permutation is 1.7–2.2× slower than ska rounds.
- Buffer: `dlsd` (the default: 12-bit max digits, margin 3, single-stream scatter) vs classic LSD: 1.4× (`lsd11`) to 1.7× (`lsd8`) faster on u32 and 2.6–3.7× on u64. The margin and width knobs move results by ±15%, about the noise level. The bidirectional kernels win one u32 cell here (1e5: 2.24 vs 2.49) but lose at u64 and at 1e6, matching the interleaved harness, where they lost everywhere at ≥ 1e5. `roller` is slower than `dlsd` at both sizes.

## Memory (extra bytes beyond the input)

| sort | extra memory |
|---|---|
| `sort_unstable` (ipnsort) | O(1): stack scratch for small sorts |
| `sort` (driftsort) | up to n keys (n/2 for large n) |
| `radsort`, `rdst` (default), `voracious` | n keys + counters |
| `rdst_ska` | O(1) keys + per-level counters |
| **`sort_inplace`** | **no key buffer above 4096 keys; bounded for any n.** Tail buffer 4096 keys (16 KiB u32 / 32 KiB u64; n keys when n ≤ 4096), DLSD counters ≤ 8 KiB, 3 KiB per live radix level (8-bit digits; ≤ 21 levels in the worst case, 2–3 for uniform 1e6–1e8), counting sort of ranges < 4096 ≤ 80 KiB, heavy table ≤ 1024 slots × 9 B + 4 KiB lanes + 2 KiB sample. Worst case < 200 KiB; typical 40 KiB. |
| **`sort_fast`** | n keys (`vec![0; n]`) + counters (2 × digits × 2^12 × 4 B ≤ 96 KiB) + dense counting ≤ n/4 counters (≤ n bytes) |

## Dispatch constants (measured crossovers)

| constant | value | evidence (dev harness, interleaved best-of-rounds) |
|---|---:|---|
| `inplace::DCUT` / `lsd::SMALL` | 32 / 64 | DLSD loses to ipnsort below ~96–128 keys (u32 64: 3.25 vs 3.06; 128: 3.22 vs 3.76) |
| `inplace::TAIL` | 4096 keys | tail 4096 vs 1024/2048 at 1e6: 4.3 vs 7.3–7.5 ns/el; 1e5 equal |
| `inplace::Params::wmax` | 8 | 2048-bucket in-place level 2.97 ns/el vs 1.2 for 256 (1e5) |
| `inplace::COUNT_RANGE` | 4096 | counters stay L1-resident with four lanes |
| `lsd::WMAX` / `MARGIN` | 12 / 3 | d12m3 best or within noise at 1e5–1e6 in the w ∈ {10–13} × m ∈ {1–4} sweep |
| `lsd::WIDEN_MIN` / `WIDE` | 2^22 / 11 | 1e7: 11-bit digits 2.69 vs 3.05 (u32), 3.58 vs 3.96 (u64) |
| `lsd::DENSE_DIV` | 4 | counting sort when range ≤ n/4 (u32 small 1e6: 0.93 vs 1.6 for 2 radix passes) |
| `lsd::ROLLER_MIN` | 2^26 | roller loses up to 3e7 and ties at 1e8 |
| `lsd::INSERTION_BUDGET_DIV` | 8 | budget 2n wasted 1.6 ns/el on Zipf before the group fallback; n/8 cut it to 0.1 |
| `adapt::HEAVY_MIN_LEN` / `SKEW_MAX` | 512 / 2048 | sample cost vs gain on few16 / Zipf at 600–4000 keys |
| `adapt::MIN_COVER` | 50% of sample | the counting pass must remove at least half the keys |
| `inplace::REST_RADIX_DIV` | 4 | Zipf light remainder via ipnsort: in-place 1e6 2.38 → 1.41 ns/el |

## What worked

- **Diverting LSD (DLSD) on `key - min`.** Sorting only `log2(n) + 3` top bits and finishing with one budgeted insertion pass saves whole passes: u64 keys never need more than 3 passes below 2^33 keys, and u32 at 1e5–1e6 takes 2 passes instead of 3–4. This is the main reason `sort_fast` beats `radsort` by 2–3× on u64.
- **Fused histograms + constant-digit skipping.** One read pass computes every digit's histogram; digits with one bucket are skipped, so `lowbytes` and narrow ranges get the full saving.
- **Range compaction (`key - min`)** instead of raw bytes: the top digit is never wasted on bits that never vary, and the in-place MSD adapts its digit width to each bucket.
- **Four equal digits → one head update** in the scatter, a voracious trick. With **interleaved counter lanes** in histograms, counting and the heavy pass, it removes the store-to-load-forwarding chain on skewed data. Counting sort of a 2-valued 600K-key group went from 3.2 to < 1 ns/key with four lanes.
- **Heavy-key front end** (sample → collision-free hash → count + compact → sort the rest → backward merge). It is in place, so both products share it. On few16 it gives 3–4× over ipnsort. On Zipf it turns the worst case of any radix sort (the outliers stretch the digits while the head repeats) into a win over ipnsort and voracious at 1e5–1e6.
- **Branch-free heavy lookup** (`idx | (match - 1)`): Zipf pass 1.53 → 0.79 ns/key. It is kept *branchy* when the sample says every key is heavy (few16 0.58 vs 0.78 ns/key), with a count-only pass (no compaction stores).
- **Fixed tail buffer for the in-place sort.** Buckets of ≤ 4096 keys are finished by the DLSD through one 16/32 KiB buffer instead of more in-place levels or ipnsort. At u32 1e6 this cut 7.4 → 4.3 ns/el, and at 1e3, 6.2 → 2.7.
- **Wider digits at DRAM scale** (11 bits from 2^22 keys): u32 1e7 3.05 → 2.69 ns/el, u64 1e7 3.96 → 3.58 (dev harness, same run).
- **Presorted scan** with a 32-pair branchless test: sorted and reverse inputs cost 0.07–0.4 ns/el, beating ipnsort on reversed-with-duplicates (which it treats as unsorted: 7–15 ns/el).

## What failed

- **Bidirectional scatter** (the front half fills buckets upward, the back half, read backward, fills them downward: two independent head chains, stable because the streams meet exactly). It is the "interleave independent streams" tactic that won in `scan`/`sets`, and here it lost: u32 1e5 2.74 (single) vs 2.93/2.92 (bidi/bidi-unrolled), u32 1e6 2.72 vs 3.10/2.98, u64 1e6 2.49 vs 2.74/2.71 ns/el. It doubles the active write lines (2 × 2^w), which at 9–12-bit digits exceeds L1. Kept as `Kernel::Bidi*` for the ablation.
- **Software write-combining buffers (Typhoon)** in front of 8/11-bit scatters (first version, per-bucket 128 B lines + branch on full): 1.5–2× *slower* than the plain scatter at every size on M4 (e.g. u32 1e6 lsd8 3.11 vs lsd8_wc 4.62, lsd11 2.62 vs lsd11_wc 3.78). The M4's L1/L2 absorb 256–2048 streams well, and the extra copy plus branch costs more. Removed.
- **Classic byte-wise American flag sort.** The cycle-leader permutation is latency-bound (one dependent swap chain): cycle 13 vs ska 9.9 ns/el at u32 1e6. Recursing on 8-bit digits makes tiny buckets whose histogram/setup cost more than ipnsort: with cutoff 1 it runs at 55–150 ns/el. Even tuned (ska, cutoff 512) it only ties ipnsort at 1e6–1e7.
- **Wide in-place digits.** An 11-bit level costs 2.97 ns/el for the permutation alone at u32 1e5 (2048 active buckets miss L1, and ska needs ~11 rounds), vs 1.2 for 8 bits. `wmax = 8` it is.
- **"In-place diverting MSD"** (one wide digit + global insertion finish) was 20–30 ns/el. The insertion budget failed on ~1-key buckets, and the fallback recursed into thousands of 2–48-key buckets: a radix level on 48 keys costs ~460 ns, vs 125 ns for ipnsort's small sort.
- **Roller (MSD first, then per-bucket DLSD)**: slower than the plain DLSD up to 3e7 (u32 1e7 3.6 vs 3.0, u64 1e7 4.2 vs 3.6 ns/el) and a tie at 1e8 (3.66 vs 3.71). Only used from 2^26 keys.
- **8-bit digits at DRAM scale** (radsort's choice): `dlsd_w8` 3.88 vs 3.37 ns/el at u32 1e7.
- **Uninitialized vs zeroed buffer**: ≤ 5% (calloc'd pages are faulted in either way), so the safe `vec![0; n]` stays.

## Next ideas

- **u32 at DRAM scale** (1e8: 3.66 vs voracious 3.17 ns/el): voracious's rollercoaster and its *staged* (write-combining) scatter are only enabled when bucket starts alias in the cache. Port that test, plus a 2^26+ MSD pass whose buckets fit L2 *and* the TLB (16 KiB pages: 2048 streams need 2048 TLB entries).
- **Sample-based prefix length** (voracious's p95 of neighbour XOR in a sorted sample) instead of `log2(n) + 3`, for clustered data where the range overstates the bits needed.
- **Skewed short inputs** (Zipf ≤ 2000 keys) still lose 5–15% to ipnsort, because of the sample cost. A cheaper few-vs-skewed test (e.g. on the 8-key probe) would let tiny few-valued inputs keep the counting path while Zipf goes straight to ipnsort.
- **NEON digit extraction / histogram** for u32 (4 keys per vector shift+mask, scalar increments), and AVX2 equivalents for x86 (the code is portable scalar today; `cargo check --target x86_64-apple-darwin` passes).
- **Parallel** versions: the heavy pass, histograms and the MSD level split cleanly into per-thread blocks (regions sort).
