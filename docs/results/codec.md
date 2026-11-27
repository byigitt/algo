# StreamVByte integer compression with fused consumers — results

Module: `src/codec/` (`mod.rs`, `neon.rs`, `list.rs`, `tests.rs`), bench: `benches/codec.rs`.

StreamVByte (Lemire, Kurz, Rupp 2017, arXiv:1709.08990) stores `u32` values as one control byte per 4
values (2 bits each: byte length − 1) followed by the packed little-endian bytes. Our byte stream is
identical to the reference C library and the `svb` crate's `U32Classic`; a test checks this both ways.
The delta variant stores `v[i] - v[i-1]` (wrapping), so it round-trips any sequence. On sorted posting
lists the gaps are small.

What is new here is not the codec but the consumer side:
- `SvbList` adds one skip entry per 256 values (last value, data byte offset; 8 B per 256 values = 0.03 B/int).
- Consumers get the decoded values block by block in a 1 KiB stack buffer (`for_each_block`), or entirely in
  registers (`sum`). For delta lists the prefix sum is fused into the decode.
- The full `n × 4 B` array never exists.

## Machine

- Apple M4 (P-core L1D 128 KiB, L2 16 MiB), 16 GB, macOS 26.5, Rust 1.100.0, `lto = "fat"`, `codegen-units = 1`.
- Criterion 0.7, `--warm-up-time 1 --measurement-time 3`, mean estimate.
- **Noise:** other agents were benchmarking at the same time (load average 6–11). Tables show two full runs as
  `run1 / run2`. Runs disagree by up to ±30 % on single cells, so compare ratios within a run.
- GB/s = decoded (uncompressed) output bytes per ns, `4n / t`. ns/int = time / n.
- Competitors, built from crates.io:
  - `svb` 0.3.1 with `simd-auto`: pure-Rust StreamVByte, NEON decode/encode, same format.
  - `bitpacking` 0.9.3 `BitPacker4x`: NEON SIMD bit packing in blocks of 128, with a sorted (delta) mode.
  - `streamvbyte` 0.1.1 (FFI to Lemire's C library) does not build: its CMake script needs CMake < 3.5.
- Data:
  - "log-uniform": random `u32` with a uniform bit length 0..=32.
  - Posting lists: strictly increasing, gaps uniform in `1..2g` (mean `g`) for g = 4, 64, 4096.
  - Sizes: n = 1e5 and 1e7. Gap 4096 × 1e7 does not fit in `u32`, so that case uses n = 1e6.

## Compression (bytes per integer)

| data | StreamVByte stream (= `svb`) | `SvbList` heap (stream + index + 16 B pad) | BitPacker4x |
|---|---:|---:|---:|
| log-uniform, 1e5 / 1e7 | 2.622 / 2.614 | 2.654 / 2.645 | 3.994 / 3.989 |
| sorted, gap 4 | 1.250 | 1.281 | **0.383** |
| sorted, gap 64 | 1.250 | 1.281 | **0.883** |
| sorted, gap 4096 | 2.219 | 2.250 | **1.633** |

- StreamVByte is byte-aligned: it never goes below 1.25 B/int. Bit packing compresses dense posting lists
  3.3× better.
- On log-uniform data bit packing barely compresses: each 128-block's maximum needs ~32 bits.
- The skip index costs 0.031 B/int.

## Encode, GB/s of input

| variant | 1e5 | 1e7 |
|---|---:|---:|
| `svb` (NEON) | 7.6 / 7.7 | 6.9 / 6.5 |
| `encode_scalar` | 0.4 / 0.6 | 0.6 / 0.4 |
| **`encode`** (NEON) | **11.7 / 11.9** | **9.5 / 8.9** |
| `encode_delta` (NEON) | 9.0 / 10.4 | 9.0 / 7.3 |

How the NEON encoder computes the control byte: code = `(31 - clz(x|1)) >> 3` per lane, shifted by
`[0,2,4,6]`, then `addv`; then one `tbl` packs the lanes. `svb` uses three compares plus `mul`+`addv`.

## Decode, plain (log-uniform), GB/s

| variant | 1e5 | 1e7 |
|---|---:|---:|
| `svb` decode_into (reused Vec) | 12.4 / 22.0 | 21.7 / 18.2 |
| `bitpacking4x` (no compression on this data, ≈ copy) | 34.2 / 32.4 | 21.5 / 18.8 |
| `decode_scalar` | 3.0 / 3.6 | 4.5 / 4.0 |
| `neon::decode_table` (reference loop: 1 group/iter, `LENGTHS` table) | 18.1 / 23.6 | 29.1 / 20.7 |
| **`decode`** (8 groups/step, SWAR offsets) | **44.8 / 35.2** | **35.4 / 30.3** |
| `SvbList::for_each_block` (consumer: `black_box`) | 28.7 / 24.9 | 33.4 / 24.0 |
| `SvbList::for_each_block_x2` | 28.4 / 25.0 | 24.2 / 28.3 |

Our whole-stream decode runs at 1.6–3.6× `svb` and 1.2–2.5× the same kernel with the reference
length-table loop (`decode_table`).

## Decode, sorted posting lists (delta), GB/s

| variant | g4 1e5 | g64 1e5 | g4096 1e5 | g4 1e7 | g64 1e7 | g4096 1e6 |
|---|---:|---:|---:|---:|---:|---:|
| `svb` decode + `svb::delta::decode_into` | 2.5 / 2.7 | 2.8 / 2.9 | 2.6 / 2.6 | 2.5 / 2.9 | 2.3 / 2.7 | 2.6 / 2.6 |
| `svb` decode + `crate::scan::prefix_sum` (two passes) | 13.8 / 10.7 | 12.8 / 12.0 | 12.4 / 11.5 | 10.5 / 10.8 | 10.8 / 9.9 | 11.0 / 11.3 |
| `bitpacking4x` sorted | 13.6 / 10.3 | 9.8 / 10.1 | 9.3 / 10.3 | 8.8 / 9.8 | 8.7 / 8.8 | 9.1 / 9.9 |
| `decode_delta_scalar` | 5.3 / 3.7 | 3.9 / 4.4 | 3.7 / 3.8 | 4.1 / 4.0 | 4.2 / 4.0 | 3.5 / 3.5 |
| **`decode_delta`** (scan fused after the shuffle) | **15.2 / 18.4** | **19.8 / 18.4** | **20.9 / 18.8** | **19.0 / 19.4** | **16.3 / 19.3** | **17.2 / 18.5** |
| `for_each_block` | 20.9 / 17.6 | 20.4 / 21.5 | 21.9 / 18.9 | 19.0 / 20.6 | 18.1 / 18.5 | 20.5 / 16.9 |
| `for_each_block_x2` | 20.4 / 17.1 | 24.6 / 17.7 | 20.1 / 20.8 | 19.9 / 18.4 | 18.4 / 20.7 | 20.6 / 17.7 |

Fused delta decode reaches 1.5–1.9× `svb` + our fastest prefix sum and 1.8–2.2× BitPacker4x's sorted
decoder. One noisy cell (gap 4, 1e5, run 1) shows only 1.1×. It is about 7× `svb`'s own delta layer, which
is a scalar, out-of-place second pass.

## Consumer: sum of all values, ns/int (lower is better)

Plain (log-uniform):

| variant | 1e5 | 1e7 | peak extra heap |
|---|---:|---:|---:|
| `svb` decode to `Vec` + sum | 0.248 / 0.253 | 0.452 / 0.292 | 4n B |
| `decode` to `Vec` + sum | 0.255 / 0.202 | 0.291 / 0.336 | 4n B |
| BitPacker4x, 128-value stack blocks + sum | 0.132 / 0.135 | 0.151 / 0.155 | 0 |
| `for_each_block` + sum | 0.246 / 0.187 | 0.225 / 0.226 | 0 (1 KiB stack) |
| `for_each_block_x2` + sum | 0.155 / 0.154 | 0.197 / 0.148 | 0 (2 KiB stack) |
| **`SvbList::sum`** (registers only, 2 blocks interleaved) | **0.140 / 0.092** | **0.125 / 0.106** | **0** |

Sorted (delta):

| variant | g4 1e5 | g64 1e5 | g4096 1e5 | g4 1e7 | g64 1e7 | g4096 1e6 |
|---|---:|---:|---:|---:|---:|---:|
| `svb` + `prefix_sum` to `Vec` + sum | 0.382 / 0.446 | 0.342 / 0.405 | 0.431 / 0.383 | 0.413 / 0.526 | 0.453 / 0.507 | 0.440 / 0.439 |
| BitPacker4x sorted to `Vec` + sum | 0.550 / 0.603 | 0.482 / 0.489 | 0.502 / 0.545 | 0.501 / 0.543 | 0.610 / 0.547 | 0.506 / 0.582 |
| BitPacker4x, 128-value stack blocks + sum | 0.393 / 0.361 | 0.424 / 0.427 | 0.420 / 0.514 | 0.376 / 0.426 | 0.453 / 0.452 | 0.421 / 0.427 |
| `for_each_block` + sum | 0.244 / 0.311 | 0.304 / 0.264 | 0.281 / 0.345 | 0.294 / 0.305 | 0.338 / 0.311 | 0.310 / 0.346 |
| `for_each_block_x2` + sum | 0.211 / 0.270 | 0.220 / 0.298 | 0.270 / 0.284 | 0.274 / 0.262 | 0.274 / 0.299 | 0.246 / 0.221 |
| **`SvbList::sum`** | **0.239 / 0.183** | **0.179 / 0.215** | **0.234 / 0.213** | **0.229 / 0.257** | **0.241 / 0.239** | **0.223 / 0.279** |

- Fusion, sorted lists: 1.6–2.4× the two-pass `svb` + scan pipeline and 2.1–3.3× BitPacker4x to `Vec`.
- Fusion, plain data: 1.8–3.6× the two-pass pipelines.
- Fusion helps BitPacker4x too: 128-value stack blocks beat its decode-to-`Vec` by 1.1–1.7×. On plain
  data it ties our blocked sum because it does almost no decoding there (4 B/int).

## Peak extra memory (measured, counting global allocator; sum over n = 1e7, gap 4)

| strategy | peak extra heap | extra stack |
|---|---:|---:|
| `svb` decode + `scan::prefix_sum` + sum | 40,000,000 B (4n) | — |
| `svb` decode + `svb::delta::decode` + sum | 80,000,000 B (8n) | — |
| `SvbList::to_vec` + sum | 40,000,000 B | — |
| `SvbList::for_each_block` + sum | **0 B** | 1 KiB |
| `SvbList::sum` | **0 B** | registers |
| `SvbList::intersect` | **0 B** (writes only the caller's `out`) | 8 KiB gang buffer |

Storage: 12.8 MB compressed list vs 40 MB plain array (3.1× smaller, gap ≤ 255). Decode-to-`Vec`
pipelines need the compressed list plus a 4n temporary (52.8 MB peak); fused consumers stay at 12.8 MB.

## Consumer: successor queries (`SvbList::successor`, first value ≥ x), ns/query

10,000 random queries per iteration (run 3 only):

| variant | g4 1e5 | g64 1e5 | g4096 1e5 | g4 1e7 | g64 1e7 | g4096 1e6 |
|---|---:|---:|---:|---:|---:|---:|
| plain `Vec` + `partition_point` (4 B/int) | 21.5 | 20.0 | 15.5 | 88.9 | 44.4 | 30.8 |
| `SvbList::successor` (1.28–2.25 B/int) | 54.6 | 46.9 | 56.1 | 84.6 | 116.8 | 89.1 |

How a query runs:
1. A binary search over the skip keys (`n/256` values) picks the block.
2. 8-group decode steps run until the step's last value reaches `x`.
3. A branch-free rank inside those 32 values gives the answer.

Trade-off: 2.3–3.6× slower than a plain array at 1e5 and 0.95–2.9× at the large sizes, for a 1.8–3.1×
smaller footprint.

## Consumer: intersection with a plain sorted array, ns per element of both inputs

`other` holds n/ratio values, half drawn from the list, half random. Run 3 only.

| ratio 1 | g4 1e5 | g64 1e5 | g4096 1e5 | g4 1e7 | g64 1e7 | g4096 1e6 |
|---|---:|---:|---:|---:|---:|---:|
| both plain (`sets::intersect`), 4 B/int | 0.415 | 0.465 | 0.548 | 1.113 | 0.433 | 0.485 |
| `svb` + scan to `Vec`, then `sets::intersect` | 0.804 | 0.729 | 0.778 | 1.512 | 0.850 | 0.631 |
| BitPacker4x to `Vec`, then `sets::intersect` | 0.899 | 0.676 | 0.778 | 1.487 | 0.728 | 0.695 |
| **`SvbList::intersect`** | **0.674** | **0.613** | **0.752** | **1.108** | **0.628** | 0.662 |

| ratio 100 | g4 1e5 | g64 1e5 | g4096 1e5 | g4 1e7 | g64 1e7 | g4096 1e6 |
|---|---:|---:|---:|---:|---:|---:|
| both plain (`sets::intersect` gallops) | 0.056 | 0.075 | 0.131 | 0.106 | 0.105 | 0.061 |
| `svb` + scan to `Vec`, then `sets::intersect` | 0.402 | 0.476 | 0.442 | 0.629 | 0.424 | 0.362 |
| BitPacker4x to `Vec`, then `sets::intersect` | 0.456 | 0.677 | 0.619 | 0.608 | 0.527 | 0.437 |
| **`SvbList::intersect`** | **0.243** | **0.297** | 0.470 | **0.338** | **0.262** | **0.211** |

- Blocks with no probe are skipped by galloping over the skip keys and are never decoded.
- The other blocks are decoded and handed to `crate::sets::intersect` together with the probes in their
  value range.
- Ratio 100: 1.6–1.9× faster than decode-then-intersect. The one exception is gap 4096 at 1e5 (0.94×,
  single noisy run). Plain arrays remain 2.5–4.3× faster but use 1.8–3.1× the memory.
- Ratio 1: the work is intersection-bound. We tie or beat the decode-to-`Vec` pipelines while allocating nothing.

## Correctness

`cargo test --release --lib -- codec::`: 9 tests. The same tests pass on x86_64 under Rosetta (scalar paths).
- Length tables and code boundaries.
- Plain and delta round trips (scalar and NEON encoders produce identical bytes; scalar, NEON and
  `decode_table` decoders all agree). Inputs:
  - n = 0..=17: log-uniform, all zeros, all `u32::MAX`, sorted.
  - Boundary values {0, 1, 2^8−1, 2^8, 2^8+1, 2^16±1, 2^24±1, MAX−1, MAX}.
  - Gap sequences cycling 255, 256, 65535, 65536, 2^24, 2^24−1, 1 (every byte length in the delta stream).
  - Lengths 63/64/255/256/257/511/512/513/1000/4099.
  - 20 random seeds × up to 3000 values.
  - Delta bases 0, 12345, MAX.
- Byte-for-byte format equality with `svb::U32Classic`, both encode and decode.
- A truncated stream panics instead of reading out of bounds.
- `SvbList`:
  - `to_vec`, `stream()` equal to `encode`, `for_each_block` and `_x2` concatenation, block sizes, `sum`
    against `u64` sums, plain and delta.
  - `successor` and `contains` against `partition_point` and `binary_search` on every value ±1, 0, MAX,
    and random probes.
  - `intersect` / `intersect_count` against `sets::intersect_branchy` at densities 0.01 %–100 % (exercises
    skipping, ganging, and `u32::MAX`).
- Checks: `cargo clippy --release --all-targets` reports nothing in codec files.
  `cargo check --target x86_64-apple-darwin --all-targets` is clean.

## What worked

- **SWAR offsets for 8 groups (the hybrid integer + NEON tactic).**
  - One `u64` control load gives all eight lengths with two masked adds, and their exclusive prefix with
    one multiply by `0x0101…01`. Byte sums stay ≤ 128, so they never carry.
  - The integer pipes produce eight independent data addresses while NEON only shuffles.
  - Per group this removes the control-byte load and the `LENGTHS` load; the loop-carried scalar chain
    drops to one add per 32 values.
  - Effect: `decode_table` (reference loop) → `decode`: 18–29 → 30–45 GB/s.
  - A first version unrolled 4 groups per iteration but kept `LENGTHS` lookups. It measured 24 / 27 GB/s
    (1e5 / 1e7), so most of the gain comes from dropping the table loads, not from unrolling.
- **Delta scan fused right after the shuffle.**
  - Each 16-value quad is scanned locally: `ext`+`add` twice per vector, plus three lane-3 broadcasts.
  - The incoming carry is added to all four vectors, so the loop-carried chain is a single `add` per 16 values.
  - Result: 1.5–1.9× over decode-then-`prefix_sum`, even though our `prefix_sum` is already 2.7× scalar.
- **Interleaving two blocks in one loop (x2).**
  - The skip index gives every block an independent start (data offset and delta base), so two consecutive
    blocks decode in one loop with two pointer chains and two carries.
  - It pays most where the consumer adds work: sum through `for_each_block` improved 0.246 → 0.155 ns/int
    (plain, 1e5) and ~10–20 % on sorted lists.
  - `SvbList::sum` interleaves internally.
  - For store-only decoding the gain is within noise.
- **Register-only sum.** A `Sink` trait lets the same 8-group kernel store, or accumulate with `uadalp`
  into two alternating accumulators. This is the fastest plain consumer: 0.09–0.14 ns/int.
- **Successor.** The first version advanced group by group with a per-group carry chain (scan + add +
  broadcast per 4 values). Switching to 8-group steps with the cheap chain, plus a rank inside 32 values,
  halved query time: 90–180 → 47–117 ns.
- **Ganging blocks for dense intersections.** With ≥ 32 probes in a block, up to 8 consecutive blocks are
  decoded into one 8 KiB buffer before calling `sets::intersect`. Ratio 1 went from 10–25 % slower than
  decode-to-`Vec` to parity or better.
- **Scalar decoder.** A whole 4-byte load masked to the value's length replaces a variable-length
  `copy_from_slice` (which compiled to a `memcpy` call): 0.4 → 3–4.5 GB/s. It is only the baseline and tail
  handler.

## What failed

- **Early-exit merge for sparse intersection.** For a block holding ≤ 16 (or ≤ 4) probes, we decoded 8
  groups at a time and stopped once the last probe was resolved, instead of decoding the whole block. At
  1e7 this was slower: 0.23 → 0.40 ns/el. The per-probe data-dependent branches mispredict, while the full
  unrolled block decode is branch-free and streams. At 1e5 the effect was within noise. Removed.
- **Single-probe successor path in intersection.** For blocks with exactly one probe, we used `successor`
  instead of a full decode. This was also slower than the full decode (0.33 vs 0.23 ns/el at 1e7). Removed.
- **Interleaving for store-only decode.** `for_each_block_x2` with a `black_box` consumer does not beat x1.
  The store-bound loop already overlaps independent blocks out of order, since nothing chains block b+1 to block b.
- **Compression.** StreamVByte's byte granularity puts a floor at 1.25 B/int. For dense posting lists
  (gap ≤ 64), BitPacker4x is 1.4–3.3× smaller. On M4 its sorted decoder is 1.8–2× slower than our fused
  one, but if space dominates, bit packing wins.
- **Reference C library as a competitor:** `streamvbyte-sys` 0.1.0 fails to build with current CMake
  (policy minimum < 3.5), so the comparison is against `svb`, which follows the same NEON loop as the C code.

## Next ideas

- Apply the same `Sink` fusion to BitPacker4x-style bit packing (smaller lists; fused delta scan after unpacking).
- Successor:
  - A second index level (every 64 values, +0.06 B/int) would cut in-block decode by 4×.
  - Batched queries with an S-tree over the skip keys (`crate::search`).
- Delta decode is NEON-pipe bound (~2 SIMD uops per value):
  - Run a scalar decode stream alongside on the idle integer pipes, as the `scan` hybrid does.
  - Or a byte-domain scan when a whole 8-group step has 1-byte deltas (control word 0).
- Measure on x86 (AVX2 `pshufb` kernel with the same SWAR offsets); only the scalar path is portable now.
