# Prefix sum (scan) and fused stream compaction — results

Module: `src/scan/` (`mod.rs`, `neon.rs`, `avx2.rs`, `compact.rs`, `tests.rs`), bench: `benches/scan.rs`.

Semantics: in-place inclusive prefix sum over `&mut [u32]`, wrapping add —
bit-identical to `acc = acc.wrapping_add(x); *x = acc`.

## Machine

- Apple M4 (4 P + 6 E cores), P-core L1D 128 KiB, L2 16 MiB, 16 GB RAM, 128-byte cache lines, macOS 26.5.
- Rust 1.100.0, `lto = "fat"`, `codegen-units = 1`.
- Criterion 0.7, `--warm-up-time 1 --measurement-time 3`, mean estimate. Random `u32` input; in-place kernels re-run on the same buffer (their cost doesn't depend on the values).
- Other agents were benchmarking on the machine at the same time (load average about 4). The P-core seems to have run at about 3.95 GHz: the scalar loop does 1 add/cycle and measured 3.95 Gv/s. Lemire reports 8.9 Gv/s for his kernel at 4.5 GHz; we measured 7.7.
- Gv/s = 10^9 values per second.

## Headline: in-place prefix sum, Gvalues/s

| variant | 2^10 (4 KiB, L1) | 2^16 (256 KiB, L2) | 2^20 (4 MiB, L2) | 2^24 (64 MiB, DRAM) |
|---|---:|---:|---:|---:|
| `prefix_sum_scalar` (baseline) | 3.85 | 3.97 | 3.95 | 3.95 |
| `prefix_sum_iter_scan` (`iter().scan().collect()`, allocates) | 1.22 | 1.89 | 1.86 | 1.11 |
| `prefix_sum_blocked::<1024>` (algorithmica two-pass) | 5.37 | 5.22 | 5.21 | 5.21 |
| `prefix_sum_blocked::<4096>` | 5.36 | 5.17 | 5.22 | 5.23 |
| `neon::prefix_sum_naive` (4-lane in-register + carry) | 3.14 | 2.65 | 2.66 | 2.66 |
| `neon::prefix_sum_lemire` (`vld4` transposed, bug fixed) | 7.79 | 7.75 | 7.68 | 7.69 |
| `neon::prefix_sum_hybrid_tuned::<1,8,128>` (1 scalar stream) | 7.75¹ | 10.29 | 10.29 | 8.70 |
| `neon::prefix_sum_hybrid_tuned::<2,8,32>` (2 scalar streams) | 11.30 | 9.80 | 9.67 | 8.44 |
| **`prefix_sum` (dispatch → `neon::prefix_sum_hybrid`)** | **11.19** | **10.43** | **10.49** | **9.01** |
| speedup of `prefix_sum` vs scalar | 2.91× | 2.63× | 2.66× | 2.28× |
| speedup of `prefix_sum` vs Lemire | 1.44× | 1.35× | 1.37× | 1.17× |

¹ An input shorter than one 3072-value block runs only the Lemire tail.

A focused rerun (`--measurement-time 5`) gave hybrid k1/k2 = 10.29/9.82 (2^16), 10.19/9.64 (2^20), 8.64/8.28 (2^24), and 7.79/11.24 (2^10).

A crossover sweep at 2^12 to 2^15 found two scalar streams faster (11.5 vs 9.7–10.5 Gv/s) and one stream faster from 2^16 on (10.4 vs 10.3). That is why `prefix_sum_hybrid` uses k=2 up to 2^15 values (128 KiB = L1D) and k=1 above.

Reference ceiling (plain `ld1x4` → add → `st1x4`, read-modify-write): 27–30 Gv/s from L1, 17.6 from L2, 12.4 from DRAM.

**Memory overhead:** every in-place kernel uses O(1) extra space (registers plus K `u32` and 2K vectors for the hybrid). `iter_scan` allocates `4n` bytes.

## Fused filter → offsets (stream compaction), Gvalues/s

Inputs: `u32` values plus a mask of one byte per value (nonzero = keep), random 50% density. Outputs: exclusive-scan `offsets` (u32) and the compacted values. The fused kernels write whole vectors past `count`, so `out` must be at least `values.len()` long; `out[count..]` is left unspecified.

| variant | 2^10 | 2^16 | 2^20 | 2^24 |
|---|---:|---:|---:|---:|
| `filter_collect` (std `zip/filter/collect`, no offsets) | 0.99 | 0.56 | 0.38 | 0.35 |
| `compact_two_pass` (scalar scan, then branchless scatter) | 1.82 | 1.98 | 1.95 | 1.94 |
| `compact_two_pass_simd_scan` (flags → fast `prefix_sum` → scatter) | 1.98 | 1.62 | 1.63 | 1.56 |
| `compact_fused_scalar` (one pass, branchless) | 3.35 | 3.19 | 3.12 | 3.05 |
| **`compact_fused_neon` / `compact`** | **7.04** | **6.42** | **6.39** | **5.79** |
| speedup of fused NEON vs two-pass scalar | 3.9× | 3.2× | 3.3× | 3.0× |

The fused NEON kernel processes 16 values per iteration:
- `vtst` normalizes the mask.
- A 16-lane byte scan (4 `ext`+add steps) gives the counts.
- `tbl` lookups widen the exclusive counts to u32, and the running count is added to give the offsets.
- A per-group 4-bit nibble indexes a 16-entry shuffle table, and each group of 4 is stored at its position.

The group positions come from the byte-scan counts at the group ends, so the four compaction stores are independent. The only loop-carried dependency is `count += total`.

Two passes lose even with the fast scan: the scalar scatter pass dominates, and the flag write plus the re-read add traffic.

## Correctness

`cargo test --release scan` passes 5 tests:
- Randomized lengths 0..=67 × 4 value modes × 8 seeds:
  - uniform random,
  - `u32::MAX - small` (wraps almost every step),
  - {0, 1, MAX, 2^31},
  - small values with many duplicates.
- Lengths 127/128/129/1000/4095/4096/4097/8195/65536/65567.
- All-MAX, all-zero and alternating MAX/1 inputs.
- Compaction: lengths 0..=67 plus 255/256/257/1000/4099 at densities 0/1/50/99/100%. Any nonzero mask byte keeps the value. Offsets, count and `out[..count]` match a scalar reference exactly.
- A `should_panic` test for an `out` buffer that is too short.

Every kernel is compared bit-for-bit with `prefix_sum_scalar`, including hybrid parameter sets that exercise many blocks and tails (`<1,8,32>`, `<1,8,128>`, `<3,16,4>`, `<2,8,2>`).

x86_64:
- `cargo clippy --release --all-targets --target x86_64-apple-darwin` is clean.
- `cargo test --release --target x86_64-apple-darwin scan` passes under Rosetta. Rosetta's CPUID reports no AVX2, so the runtime dispatch falls back to scalar.
- With `RUSTFLAGS="-C target-feature=+avx2"` the AVX2 test really executes under Rosetta and passes.

The AVX2 path was not benchmarked; x86 numbers still need a native machine.

## What worked / what failed

### Lemire's published code has a carry bug

The post computes `prev = dup(ps[3])` and then `add = ext(prev, ps, 3)`. Lane 0 of `add` therefore receives the new block total instead of the incoming carry, which corrupts the first 4 values of every 16-value block (the first block included). Re-checked against the code in the post on 2026-11-27. We caught it on the first randomized test. The fix is to compute `add` from the incoming `prev` before updating it. With the fix, the kernel reproduces the post's ~2× over scalar (7.7 vs 3.9 Gv/s here, 8.9 vs 3.9 on his 4.5 GHz run).

### The scalar loop is not auto-vectorized

`--emit asm` shows `ldr / add / str / subs / b.ne`, not even unrolled: the loop-carried recurrence blocks LLVM's vectorizer. It runs at 1 value per cycle.

### Diagnosis: the kernels are SIMD-pipe throughput bound, not chain, latency or memory bound

Evidence, from the scratch harness (best of 5) at 1 Ki / 4 Ki / 64 Ki / 1 Mi / 16 Mi values:

| experiment (removed from tree) | Gv/s | conclusion |
|---|---|---|
| carry-decoupled Lemire (loop-carried chain = 1 add per 32 values) | 7.61 / 7.61 / 7.60 / 7.57 / 7.53 | shorter chain: no gain |
| same, 16 per iteration | 7.61 / 7.60 / 7.60 / 7.55 / 7.54 | — |
| Lemire with **no carry at all** (wrong result, timing only) | 8.55 / 8.54 / 8.51 / 8.50 / 8.29 | chain costs only ~10% |
| software-pipelined loads (next 128 B loaded before the store) | 7.48 / 7.49 / 7.47 / 7.45 / 7.26 | not memory disambiguation |
| out-of-place version | 7.61 / 7.61 / 7.61 / 7.14 / 7.55 | not in-place aliasing |
| low-depth formulation (tree vertical sums, 3 parallel shifts) | 7.40 / 7.42 / 7.38 / 7.36 / 7.14 | more uops, slower: not latency |
| `ld4` + `zip` transpose back + `st1x4` (avoid `st4`) | 7.61 / 7.59 / 7.57 / 7.55 / 7.03 | same uop count, same speed |
| row layout (4× in-register `scan4`, no transposes, 31 uops) | 8.14 / 8.14 / 8.12 / 8.13 / 7.90 | best pure-SIMD variant |
| staged bisect: `ld4` + vertical + `st4` only | 10.84 / 10.86 / 10.84 / 10.82 / 10.26 | `ld4`/`st4` permutes are the cost |
| + 1 / 2 / 3 horizontal steps | 9.9 → 9.0 → 8.5 | each extra uop costs |
| `prefix_sum_blocked::<1024>` | 5.30 / 5.34 / 5.19 / 5.17 / 4.90 | two passes = 2× the load/store |

Dougall Johnson's Firestorm tables (dougallj.github.io/applecpu/firestorm-simd.html) list `LD4`/`ST4 (multiple, 4S)` as 12 uops each: 4 memory plus 8 SIMD de-interleave uops. Lemire's kernel is therefore ~29 SIMD uops per 16 values: 13 arithmetic + 16 permute. The model `Gv/s ≈ 4 pipes × 3.95 GHz × 16 / uops` predicts:

| kernel | uops per 16 values | predicted Gv/s | measured Gv/s |
|---|---:|---:|---:|
| row variant | 31 | 8.15 | 8.1 |
| stage0 | 23 | 11.0 | 10.8 |
| Lemire | 29 | ~8.7 | 7.7 |

There is no NEON formulation much below ~28 uops per 16 values: transposing costs about 1 permute per value each way, and row-wise log-step scans cost about 1 uop per value.

### What won: hybrid SIMD + scalar streams

The integer ALUs (and scalar load/store) sit idle while NEON is saturated. Each block is split into K scalar segments and one NEON segment:
- A cheap NEON reduction (1 add per 4 values) of the scalar segments gives each segment its **exact** start offset, so no fix-up pass is needed.
- One loop then advances the K scalar recurrences (8 values per stream per iteration, 1 add/cycle each) together with one Lemire 16-value step.

Tuning steps, measured at 64 Ki / 1 Mi / 16 Mi values:

| step | 64 Ki | 1 Mi | 16 Mi | 4 Ki (L1) |
|---|---:|---:|---:|---:|
| first version (reduction at the start of each block) | 9.7 | 9.7 | 9.5 | — |
| moved the reduction of block b+1 into block b's loop | 10.3 | 10.3 | 8.7 | — |
| scalar streams use 64-bit `ldr`/`str` pairs, k=2 | — | — | — | 11.0 → 11.5 |

- The start-of-block reduction sat on the inter-block dependency chain; moving it off the chain fixed that.
- LLVM emitted unpaired `ldr w`/`str w` for the second stream. Explicit 64-bit pairs halve the load/store pressure.
- Q=16 (scalar chain 16 cycles > ~7 cycles of SIMD per iteration): 7.5–8 Gv/s, worse.
- k=3: worse beyond L1 (8.9 / 8.3 at 1 Mi / 16 Mi), probably because of too many concurrent streams.
- Software `prfm` of the next block's NEON segment: hurt (9.3 → 6.1 Gv/s at 16 Mi for some shapes). Removed.

### Other approaches

- **Algorithmica two-pass blocked:** a solid 1.35× over scalar, but it caps at about 5.3 Gv/s because it moves every value through L1 twice. It loses to the single-pass transposed scan on M4.
- **Naive 4-lane SIMD (2.7–3.1 Gv/s):** slower than scalar, as Lemire predicts. The `add`→`dup` chain costs 4 cycles per 4 values.

## Next ideas

- An x86 hybrid: AVX2 8-lane scan plus scalar streams on the integer ports. Benchmark the AVX2 path on native hardware first.
- Hybrid scalar streams inside the compaction kernel (its scatter and offset work is also SIMD-pipe bound).
- DRAM sizes (9.0 vs 12.4 Gv/s copy ceiling): multi-threaded decoupled look-back scan, or non-temporal-style stores (`stnp`) for the NEON segment.
- Re-tune the K/Q/ITERS shapes for E-cores (4 Ki blocks) and for M4 Pro/Max (different L2/SLC).
