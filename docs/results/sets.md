# Sorted-set operations (intersect, union, difference, dedup) — results

Module: `src/sets/` (`mod.rs` scalar baselines + dispatch, `neon.rs` kernels, `tests.rs`), bench: `benches/sets.rs`.

Semantics:
- Set inputs are strictly increasing `&[u32]`. Each function writes into a caller buffer and returns the count.
- `dedup_sorted` runs in place on a non-decreasing slice and returns the new length.
- Output capacity (asserted): `intersect` needs `min(|a|, |b|)`, `union` needs `|a| + |b|`, `difference` needs `|a|`. The SIMD kernels write whole vectors, so `out[count..]` is unspecified.
- If the inputs are not sorted, the output is unspecified but memory-safe: every `unsafe` bound is proved without relying on sortedness.

## Machine and method

- Apple M4 (4 P + 6 E cores), P-core L1D 128 KiB, L2 16 MiB, 16 GB RAM, macOS 26.5. Rust 1.100.0, `lto = "fat"`, `codegen-units = 1`.
- Criterion 0.7 with `--warm-up-time 1 --measurement-time 3`; the crossover sweeps used `--measurement-time 2`. Tables show the mean.
- Other agents benchmarked on the machine at the same time (load average 4–5). Expect about ±10% noise from run to run, and up to ±30% on the DRAM-sized (1e7) cases. Key comparisons were repeated, and the dispatch rows come from a separate later run.
- **ns/el** means nanoseconds per element of total input, `|a| + |b|`. For dedup it is per element of `n`.
- Inputs come from `gen_pair`: distinct random 32-bit values. `n` is the size of the larger set, the smaller set has `n / r` values (`r` = skew ratio), and the two sets share `sel`% of the smaller set.
- Dedup inputs are a sorted run where each value repeats its predecessor with probability `d`%. Every dedup variant, `Vec::dedup` included, runs on a fresh copy each iteration (`iter_batched_ref`, copy not timed).

## Headline: dispatch vs scalar baselines (ns/el, sel = 10%, equal sizes)

| op | n | branchy merge | branchless merge | galloping | `Vec::dedup` | **dispatch** | vs best baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| `intersect` | 1e3 | 1.076¹ | 1.851 | 0.964 | — | **0.409** | 2.4× |
| | 1e5 | 3.348 | 1.866 | 4.287 | — | **0.382** | 4.9× |
| | 1e7 | 3.351 | 1.966 | 3.325 | — | **0.395** | 5.0× |
| `intersect_count` | 1e5 | — | 1.847 | 2.776 | — | **0.381** | 4.8× |
| `union` | 1e3 | 1.017¹ | 1.833 | 1.842 | — | **0.456** | 2.2× |
| | 1e5 | 2.950 | 1.995 | 5.258 | — | **0.499** | 4.0× |
| | 1e7 | 3.236 | 2.040 | 4.877 | — | **0.535** | 3.8× |
| `difference` | 1e5 | 3.171 | 1.999 | 3.013 | — | **0.559** | 3.6× |
| | 1e7 | 3.808 | 2.082 | 3.496 | — | **0.553** | 3.8× |
| `dedup_sorted` (d = 10%) | 1e3 | 0.644 | 0.304 | — | 0.510 | **0.121** | 2.5× |
| | 1e5 | 0.916 | 0.308 | — | 0.807 | **0.135** | 2.3× (6.0× vs `Vec::dedup`) |
| | 1e7 | 0.936 | 0.288 | — | 0.910 | **0.130** | 2.2× (7.0× vs `Vec::dedup`) |

¹ At n = 1e3, criterion replays the same ~2000-branch input thousands of times, so the branch predictor memorizes it. The branchy numbers there are not representative; at 1e5 and above they mispredict, as expected.

Skewed sizes (`n` = larger set, sel = 10%):

| op | n, r | branchless merge | scalar galloping | **dispatch** | vs galloping |
|---|---|---:|---:|---:|---:|
| `intersect` | 1e5, r10 | 1.906 | 0.688 | **0.174** | 4.0× |
| | 1e5, r100 | 1.864 | 0.143 | **0.048** | 3.0× |
| | 1e5, r1000 | 1.767 | 0.020 | **0.013** | 1.5× |
| | 1e7, r10 | 1.861 | 0.972 | **0.247–0.324** | 3.0–3.9× |
| | 1e7, r100 | 1.875 | 0.175 | **0.069–0.091** | 1.9–2.5× |
| | 1e7, r1000 | 1.799 | 0.048 | **0.032–0.041** | 1.2–1.5× |
| `union` | 1e5, r10 | 2.242 | 1.016 | **0.513** | 2.0× |
| | 1e5, r100 | 1.902 | 0.177 | **0.142** | 1.25× |
| | 1e7, r10 | 1.894 | 1.555 | **0.552** | 2.8× |
| | 1e7, r100 | 1.920 | 0.271 | **0.233** | 1.16× |
| | r1000 | ≈1.8 | 0.089 / 0.144 | **0.092 / 0.137** | ≈1× (same kernel) |
| `difference`, small `a` | 1e5, r10 | 1.853 | 0.616 | **0.170** | 3.6× |
| | 1e7, r100 | 1.877 | 0.176 | **0.083** | 2.1× |
| | 1e7, r1000 | 1.801 | 0.048 | **0.032** | 1.5× |
| `difference`, small `b` | 1e5, r10 | 1.865 | 0.889 | **0.503** | 1.8× |
| | 1e7, r100 | 1.893 | 0.271 | **0.225** | 1.2× |

Where two dispatch numbers are given, they come from two separate runs; the gap shows the noise.

## Competitor: `sosorted` 0.2 (nightly only)

`sosorted` needs `#![feature(portable_simd)]` and pins `nightly-2026-01-05`. Its `portable_simd` API no longer builds on the installed `nightly-2026-10-04`, and it does not build on stable. It therefore could not become a dev-dependency.

The comparison ran in a throwaway harness (`/tmp/sosorted_cmp`, nightly-2026-01-05, `lto = "fat"`) against a copy of `src/sets`. Both libraries got the same inputs, and the outputs were cross-checked with `assert_eq!` before timing. Each number is the median of 11 batches of about 20 ms. Below are two consecutive runs: ns/el for sosorted / algo, then the speedup of algo.

| case | op | run A | run B |
|---|---|---:|---:|
| n1e3 r1 | intersect | 0.683 / 0.377 = 1.8× | 0.907 / 0.404 = 2.2× |
| n1e5 r1 | intersect | 2.563 / 0.377 = 6.8× | 2.417 / 0.370 = 6.5× |
| n1e5 r1 | union | 3.655 / 0.583 = 6.3× | 3.922 / 0.486 = 8.1× |
| n1e5 r1 | difference | 3.452 / 0.426 = 8.1× | 3.175 / 0.422 = 7.5× |
| n1e7 r1 | intersect | 2.930 / 0.372 = 7.9× | 3.131 / 0.381 = 8.2× |
| n1e7 r1 | union | 4.222 / 0.485 = 8.7× | 4.882 / 0.535 = 9.1× |
| n1e5 r10 | intersect | 0.391 / 0.160 = 2.4× | 0.447 / 0.162 = 2.8× |
| n1e5 r100 | intersect | 0.064 / 0.040 = 1.6× | 0.081 / 0.050 = 1.6× |
| n1e5 r1000 | intersect | 0.038 / 0.012 = 3.0× | 0.037 / 0.012 = 3.0× |
| n1e7 r1000 | intersect | 0.057 / 0.038 = 1.5× | 0.085 / 0.052 = 1.6× |
| n1e5 r100 | union | 0.662 / 0.134 = 4.9× | 0.826 / 0.153 = 5.4× |
| n1e5 r100 | `large \ small` | 0.906 / 0.131 = 6.9× | 0.978 / 0.148 = 6.6× |
| n1e7 r1000 | `small \ large` | 0.160 / 0.035 = 4.6× | 0.195 / 0.039 = 4.9× |
| dedup n1e5 d10% | (sosorted out-of-place vs algo copy + in-place)² | 0.470 / 0.199 = 2.4× | 0.633 / 0.202 = 3.1× |
| dedup n1e7 d50% | | 2.868 / 0.249 = 11.5× | 4.701 / 0.277 = 17.0× |

² The algo dedup time includes copying the input into the output buffer, because sosorted's dedup is out-of-place.

Across all 39 set-operation cases and 9 dedup shapes, sosorted was slower in both runs, by 1.5–17×. On equal sizes it runs at 2.3–4.9 ns/el, slower than our branchless scalar merge (about 1.9). For intersection its own docs say it uses a scalar path up to ratio 2.

## Dispatch crossover (measured)

Sweep with the large set = 2^20 values, sel = 10%, ratio r = |large| / |small| (`sets_crossover` group, ns/el). Rows marked † come from an earlier sweep on the same inputs, so compare them only with each other. Unmarked rows come from one later sweep, which is the one the thresholds were read from. In the earlier sweep, B=32 measured 0.787 / 0.577 / 0.341 / 0.229 at r1 / r2 / r4 / r8.

| variant | r1 | r2 | r3 | r4 | r6 | r8 | r16 | r32 | r64 | r128 | r256 | r1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| intersect: scalar galloping † | 2.784 | 2.256 | — | 1.598 | — | 1.068 | 0.663 | 0.405 | 0.227 | 0.128 | 0.091 | 0.045 |
| intersect: `neon_8x8` † | 0.416 | 0.433 | — | 0.402 | — | 0.406 | 0.409 | 0.438 | 0.448 | 0.407 | 0.432 | 0.451 |
| intersect: SIMD gallop B=16 † | 0.629 | 0.521 | — | 0.385 | — | 0.291 | 0.193 | 0.077 | 0.065 | 0.059 | 0.060 | 0.036 |
| intersect: SIMD gallop B=64 † | 1.314 | 0.946 | — | 0.509 | — | 0.318 | 0.195 | 0.107 | 0.067 | 0.048 | 0.046 | 0.022 |
| intersect: `neon_8x8x2` | 0.350 | 0.484 | 0.353 | 0.457 | 0.473 | 0.490 | 0.358 | 0.362 | 0.459 | 0.498 | 0.398 | 0.440 |
| intersect: SIMD gallop B=32 | 0.763 | 0.635 | 0.401 | 0.426 | 0.328 | 0.333 | 0.121 | 0.067 | 0.054 | 0.051 | 0.049 | 0.030 |
| diff (small a): `neon_8x8` † | 0.469 | 0.428 | — | 0.419 | — | 0.418 | 0.420 | 0.421 | 0.530 | 0.627 | 0.504 | 0.485 |
| diff (small a): SIMD gallop B=32 † | — | 0.516 | — | 0.337 | — | 0.212 | 0.113 | 0.058 | — | — | — | — |
| union: `neon_bitonic8x2` | 0.537 | 0.548 | 0.457 | 0.555 | 0.419 | 0.562 | 0.429 | 0.429 | 0.514 | 0.523 | 0.516 | 0.558 |
| union: `neon_skip` (block skip) | 4.279 | 2.738 | 2.117 | 1.951 | 1.157 | 1.183 | 0.595 | 0.335 | 0.227 | 0.128 | 0.120 | 0.117 |
| union: scalar galloping (run copy) | 4.224 | 3.865 | 2.980 | 2.915 | 2.655 | 2.152 | 1.061 | 0.600 | 0.417 | 0.230 | 0.166 | 0.119 |
| diff (small b): `neon_8x8` | — | 0.553 | 0.576 | 0.613 | 0.560 | 0.589 | 0.439 | 0.438 | 0.630 | 0.604 | 0.535 | 0.586 |
| diff (small b): `neon_skip` | — | 2.539 | 2.021 | 1.729 | 1.244 | 1.108 | 0.593 | 0.338 | 0.213 | 0.136 | 0.118 | 0.111 |

More detail: at r24, union skip/bitonic8x2 is 0.473/0.428; at r40–r48 it is 0.253/0.432 and 0.225/0.433. At r24, difference skip/8x8 is 0.460/0.439.

Chosen thresholds (`skewed(small, large, R)` means `small * R <= large`):

| constant | value | measured crossover |
|---|---:|---|
| `SIMD_GALLOP_RATIO` (block merge → SIMD gallop; intersect, count, small-`a` difference) | 4 | between r3 (merge 0.353 vs gallop 0.401) and r4 (0.457 vs 0.385/0.426) |
| `WIDE_BLOCK_RATIO` (gallop B=32 → B=64) | 128 | B=64 first wins at r128 (0.048 vs 0.051) |
| `BLOCK_SKIP_RATIO` (bitonic / 8x8 → block skip; union, small-`b` difference) | 32 | r24 tie (0.47 vs 0.43), r32 skip 1.3× faster |
| `RUN_COPY_RATIO` (block skip → galloping with `copy_from_slice`) | 512 | r256 skip wins (0.120 vs 0.166); r1000–1024 tie or gallop slightly ahead (n1e7 r1000: 0.144 vs 0.171 and 0.128 vs 0.223) |
| portable `GALLOP_RATIO` (scalar merge → scalar gallop) | 8 | intersect r4–8, union r8, difference r4–8 with the scalar kernels |

The task proposed a crossover of about 32 for SIMD galloping. On M4 it sits much lower, at about 3–4. Even at r = 1, SIMD galloping with B=16 (0.63) beats the 4x4 block merge (0.68), because its "x lies in the current block" branch predicts well. Only the 8x8 kernels beat it below r ≈ 4.

## Memory

- Every kernel uses O(1) extra memory beyond the caller's output: registers, a 256-byte static shuffle table, and tail buffers on the stack (`[u32; 8]` + `[u32; 16]` for union).
- The 2-stream kernels write stream 2 at its worst-case offset and close the gap with one in-buffer `copy_within` of stream 2's output. That adds about 0.5 × output of extra traffic and no allocation.
- `dedup_sorted` is in place: write cursor ≤ read cursor, and the vector stores never overtake unread input.
- Galloping and block skip read only the touched cache lines of the larger set. As an estimate (not measured), SIMD galloping at ratio r reads about `(n/r) · (2·log₂(r/B) + B/32)` of the `n/32` 128-byte lines. That is why the skewed intersection stays fast at 1e7 (DRAM).

## What worked

### 1. Forcing GPR loads for the block maxima (1.3–1.4×)

The block merge advances with `i += 4 * (a[i+3] <= b[j+3])`. LLVM noticed that `a[i+3]` had just been vector-loaded and replaced the scalar `ldr` with `mov.s w, v[3]`. That put the vector load plus a SIMD→GPR move on the loop-carried chain. A `read_volatile` (`gpr_load`) restores a plain `ldr`:

| kernel (1e5, sel 10%) | before | after |
|---|---:|---:|
| 4x4 | 189 µs | 140 µs |
| 8x8 | 110 µs | 80 µs |

### 2. 8x8 blocks instead of 4x4

The 4x4 kernel is latency-bound. Its advance chain (`ldr` → `cmp` → `cset/add`) costs about 11 cycles per step, and each step processes only 20 SIMD ops.

The 8x8 kernel does 16 `cmeq`, 6 `ext`, 14 `orr`, 2 movemasks and 2 `tbl` per step, about 50 SIMD ops, or 12.5 cycles on 4 pipes. It is throughput-bound, and it advances twice as far per chain step.

Result: 0.40 vs 0.68 ns/el (1.7×), and 0.34 vs 0.66 for the count. Branchy 4x4, Lemire's choice, was slightly faster than branchless 4x4 (0.74 vs 0.81 at 1e5).

### 3. Two interleaved independent streams (the tactic from the scan hybrid)

`split_halves` picks the pivot `a[|a|/2]` and binary-searches it in `b`. That yields two disjoint subproblems, which run in one loop so their dependency chains overlap.

- Intersection 8x8x2: 0–15% over 8x8, for example 0.353 vs 0.394 at 1e7 r10 and 0.444 vs 0.501 at 1e5 sel 1%. It ties within noise at 1e7 with equal sizes. The 8x8 kernel is already throughput-bound, so the gain is small.
- Union: the bitonic network's loop-carried chain on the retained `hi` vector is about 7 dependent min/max/permute ops (about 14 cycles per step):

| union variant | ns/el | vs 4+4 single |
|---|---:|---:|
| 4+4 single stream | 0.76–1.12 | 1× |
| 4+4 × 2 streams | 0.51–0.82 | ~1.45× |
| 8+8 single stream | 0.50–0.70 | ~1.55× (the chain is only one min/max level longer but yields twice the outputs per step) |
| **8+8 × 2 streams** | **0.42–0.59** | **~1.8×** |

### 4. SIMD galloping (Lemire–Boytsov–Kurz)

Gallop over the last values of B-value blocks, then use one broadcast `cmeq` against the whole block, with a branchless store.

- The same loop serves three modes: store matches (intersect), count matches, and store misses (`a \ b` with a small `a`).
- Against scalar galloping it is 2–4× faster at r10–100 and 1.2–1.5× at r1000.
- The best block size grows with the ratio: B=8/16 at r ≤ 4, B=32 at r 4–100, B=64 from r128.

### 5. Block-skip copy for skewed union and small-`b` difference

Copy the large set 16 values per step with `ld1`/`st1`. When the block reaches the next small-set value `x`, a SIMD count of `block < x` gives the insertion point. Both cursors move there; the surplus lanes already copied get overwritten by the next store.

- Compared with gallop + `copy_from_slice`: 1.8× faster at r32 (0.335 vs 0.600) and 1.8× at r128 (0.128 vs 0.230). `memcpy` calls on runs of r values cost more than inline vector copies.
- From about r1000 the output dominates and `memcpy` catches up, hence the `RUN_COPY_RATIO` tier.

### 6. Dedup

Compare each vector with `vext(prev, cur, 3)`, take the 4-bit keep mask, compact with `tbl`, 16 values per iteration. Its speed is independent of the duplicate rate.

| `dedup_sorted` | ns/el | branchless | `Vec::dedup` |
|---|---:|---:|---:|
| this kernel | 0.12–0.19 | 0.29–0.37 (≈2.3× slower) | 0.39–3.2 (3–24× slower; it branches per element) |

## What failed or did not help

- **Packed movemask for dedup:** two `uzp1` narrows, one `bic` with bit weights and two `addp` give one GPR transfer for 4 vectors, instead of 4 × (`and` + `addv` + `fmov`). It measured the same (0.13–0.21 vs 0.13–0.22 ns/el across the 9 dedup shapes) and was removed.
- **Large gallop blocks at low ratio:** B=64 at r1 costs 1.31 ns/el vs 0.63 for B=16. It scans 64 values per small element when the answer is usually in the first few.
- **Block skip at low ratio:** 2–4 ns/el at r ≤ 4. It stores 16 values per small-set element. It is only dispatched from r32 on.
- **The 4x4 count:** accumulating the match masks as per-lane counters with no stores ran at 0.66 ns/el, no faster than the storing 4x4 (the chain is the same). The 8x8 count (0.34) is the one used.
- **Selectivity barely matters for the SIMD kernels** (0.38–0.48 ns/el from sel 1% to 50%). The scalar baselines get faster at 50% because more steps advance both cursors.

## Correctness

`cargo test --release --lib -- sets::` passes 6 tests. Every kernel variant is checked against simple reference implementations (`binary_search` filter, concat + sort + dedup):

- **Random small sets:** 3000 random pairs with lengths 0..70, both argument orders. Four value modes: full-range random, a dense small universe, `u32::MAX - small`, and a tiny set {0, 1, 2, 3, MAX-1, MAX}.
- **Skewed sizes:** 1:1000, 3:5000, 17:2000, 100:10⁴, 250:10⁵, 1000:1000 and 999:1001. Half of the small set is planted in the large one.
- **Edge cases:** empty, disjoint, interleaved, identical, one-element, `u32::MAX` alone and at the end, lengths 4/7/8/9, and single values at the start or end of 10⁵.
- **Large dense pairs:** 4095, 4096, 4097 and 65 537 values.
- **Exact-capacity outputs:** `out.len()` exactly `min`, `|a|+|b|` or `|a|`, so that no vector store may overrun.
- **Dedup:** 2000 random sorted inputs (lengths 0..80, half mirrored near `u32::MAX`), all-equal (16/17/37 values), no duplicates, and lengths 1000/4099/70 000. Results are compared with `Vec::dedup`.
- **Short output:** a `should_panic` test for a too-short output buffer.

Other checks:
- `cargo clippy --release --all-targets` is clean for `src/sets` and `benches/sets.rs`, on aarch64 and `--target x86_64-apple-darwin`.
- `cargo check --target x86_64-apple-darwin --all-targets` passes.
- `cargo test --release --target x86_64-apple-darwin --lib -- sets::` passes under Rosetta; that exercises the portable scalar dispatch.
- The portable path was not benchmarked on x86.

## Next ideas

- **AVX2 port:** 8×8 all-pairs with `vpermd` rotations and a 256-entry compaction table (no `vpcompressd` without AVX-512), plus an 8+8 bitonic network with `vpminud`/`vpmaxud`. Benchmark it on the native x86 machine.
- **Three streams for the 4+4 kernels:** the 4x4 step is chain-bound with idle SIMD pipes (5 of 11 cycles used). A third stream might beat 8x8x2 by about 20%. 8+8 union with 3 streams is probably throughput-bound already.
- **Multi-threaded split:** `split_halves` generalizes to K pivots (merge path), which gives K independent subproblems for threads. The worst-case output offsets plus a final compaction already work with a single `copy_within` per stream.
- **Run-copy with non-temporal stores** (`stnp`) for DRAM-sized skewed unions, where `memcpy` still beats the vector block-skip at r ≥ 1000.
- **Re-tune the thresholds** for E-cores and M4 Pro/Max (bigger L2/SLC), and expose a size-aware dispatch. The crossovers above were measured with a 2^20-value large set.
