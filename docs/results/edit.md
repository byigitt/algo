# Levenshtein distance (`edit`) — results

Module: `src/edit/` (`mod.rs` API and dispatch, `peq.rs` match tables, `myers.rs` pair kernels, `batch.rs` scalar batch kernels and length sort, `neon.rs` NEON batch kernels, `tests.rs`), bench: `benches/edit.rs`.

Semantics: exact unit-cost Levenshtein distance over `&[u8]` and `&[char]` (and `&str` by chars, as `strsim::levenshtein`). API: `levenshtein`, `levenshtein_bounded(a, b, max) -> Option<usize>`, `levenshtein_chars[_bounded]`, `levenshtein_str`, `distance_many(query, &[targets]) -> Vec<usize>`, `distance_many_bounded`, `distance_many_chars[_bounded]`, and `distance_many_with(.., Strategy)` to pin a kernel.

## Machine

- Apple M4 (4 P + 6 E cores), 128 B lines, 16 MiB L2, macOS 26.5, Rust 1.100, `lto = "fat"`, `codegen-units = 1`.
- Heavy concurrent load from other agents' benchmarks: load average 5–10 throughout. Consecutive criterion groups drifted by up to 3× between runs. The table therefore comes from the bench's interleaved harness, `EDIT_TABLE=1 cargo bench --bench edit`: every variant runs once per round, 7 rounds, best round kept, so all variants see the same load phases. Absolute numbers carry ±20 %; ratios are much steadier (two runs 25 min apart agree within ~10 %).
- Workloads: 1e5 targets per query. "ascii" = random printable ASCII with lengths `m ± 10 %`. "dna" = the query with 10 % of positions mutated (substitution, insertion or deletion, equally likely). The mean distance is 0.7 / 2.8 / 5.6 / 17.5 for dna and ≈ `m` for ascii.
- GCUPS = `m · mean(n) / time` (DP cells per ns). `strsim` and `triple_accel` were timed on 1e4 targets (1e3 for `m >= 64`).
- Baselines: `strsim 0.11` (scalar DP), `rapidfuzz 0.5` (Hyyrö bit-parallel; `BatchComparator` caches the query pattern, `distance` is the pair API), `triple_accel 0.4` (its SIMD is x86-only, so it falls back to scalar DP on aarch64).

## Headline: `distance_many` (Auto) vs rapidfuzz `BatchComparator`

| workload | strsim | rapidfuzz batch | ours, pair loop | **ours `distance_many`** | GCUPS | speedup vs rapidfuzz |
|---|---:|---:|---:|---:|---:|---:|
| ascii m=8 | 118 ns | 27.1 | 32.9 | **7.2** | 8.9 | 3.8× |
| dna m=8 | 102 | 25.1 | 16.6 | **6.4** | 10.0 | 3.9× |
| ascii m=32 | 1100 | 130 | 163 | **29.8** | 34 | 4.4× |
| dna m=32 | 1055 | 130 | 94.5 | **24.3** | 42 | 5.3× |
| ascii m=64 | 4088 | 257 | 315 | **89.5** (Scalar4 82.9) | 46 | 2.9× |
| dna m=64 | 4261 | 257 | 263 | **72.3** (Neon 66.4) | 57 | 3.6× |
| ascii m=200 | 43490 | 2689 | 2581 | **886** | 45 | 3.0× |
| dna m=200 | 44278 | 2664 | 880 | **328** | 122 | 8.1× |

All numbers are ns/pair (second table run, load ≈ 5). The first run, at lower load, gave 5.7 / 5.0 / 22.4 / 18.2 / 67.5 / 54.0 / 747 / 402 ns for the Auto column, at 3.0–5.7× vs rapidfuzz.

### With a cutoff `k = m / 8` (`None` above it)

| workload | rapidfuzz batch | rapidfuzz pair | ours pair | **ours `distance_many_bounded`** | vs rapidfuzz batch |
|---|---:|---:|---:|---:|---:|
| ascii m=8, k=1 | 9.4 | 110 | 5.0 | 8.8 | 1.07× (pair 1.9×) |
| dna m=8, k=1 | 16.1 | 38.6 | 13.6 | **7.8** | 2.1× |
| ascii m=32, k=4 | 130 | 200 | 91.4 | **29.1** | 4.5× |
| dna m=32, k=4 | 129 | 142 | 96.1 | **23.9** | 5.4× |
| ascii m=64, k=8 | 262 | 332 | 115 | **38.2** | 6.9× |
| dna m=64, k=8 | 265 | 340 | 276 | **67.9** | 3.9× |
| ascii m=200, k=25 | 127 | 223 | 365 | **65.5** | 1.9× |
| dna m=200, k=25 | 674 | 838 | 876 | **276** | 2.4× |

### Every variant (ns/pair, same run)

| workload | Single | Scalar4 | Scalar4Sorted | Neon | NeonSorted | Auto |
|---|---:|---:|---:|---:|---:|---:|
| ascii m=8 | 19.1 | 17.7 | 15.1 | 12.1 | 7.3 | 7.2 |
| dna m=8 | 18.0 | 16.8 | 16.6 | 9.8 | 6.6 | 6.4 |
| ascii m=32 | 113 | 49.7 | 53.8 | 30.0 | 29.6 | 29.8 |
| dna m=32 | 108 | 45.1 | 62.2 | 24.3 | 25.8 | 24.3 |
| ascii m=64 | 226 | 82.9 | 99.5 | 85.9 | 93.1 | 89.5 |
| dna m=64 | 229 | 80.9 | 113 | 66.4 | 78.0 | 72.3 |
| ascii m=200 | 2539 | 1543 (scalar blocks) | — | 887 (NEON blocks) | — | 886 |
| dna m=200 | 757 (doubling band) | 1522 | — | 885 | — | 328 (NEON small band) |

- `Single`: one target at a time with a cached query table. It is the rapidfuzz-batch algorithm without the per-call overhead.
- `Scalar4`: 4 targets interleaved per loop in input order. `*Sorted`: length-bucketed first.
- `Neon`: lane kernels. For `m > 64` it is the full-block NEON kernel; long queries always sort.

**Memory:**
- `distance_many` allocates the result (8 B/target) and an id list (4 B/target).
- The length sort adds 4 B/target plus a 64 KiB histogram.
- Tables: `ceil(m/8)` × 256 B byte planes plus 2 KiB per pattern word.
- A NEON super-group uses ≤ 4 KiB of stack.
- The char batch makes one remapped byte copy of all targets (1 B/char + 16 B/target).
- rapidfuzz's `BatchComparator` keeps a copy of the query plus its pattern table; per call it allocates the block vectors.

## Correctness

`cargo test --release --lib -- edit::` runs 13 tests. All of them compare against `strsim` (bytes via `generic_levenshtein`, chars and `&str` via `levenshtein`) or against the Wagner–Fischer reference (which is itself checked against strsim):
- Pairs at lengths 0, 1, 2, 7, 8, 9, 31–33, 63–66, 127–129, 191, 200, 257 (all combinations), over alphabets ACGT, printable ASCII, all 256 bytes, and tiny random alphabets. Pairs are random or 10 %-mutated. Cutoffs `k ∈ {0, 1, d−1, d, d+1, 40, 1000}`.
- Empty, equal and affix-sharing pairs.
- Every pair of strings of length ≤ 5 over {a, b, c} with `k = 0..=4` (covers mbleven).
- Non-ASCII chars (é, ß, 中, 😀, U+10FFFF) at lengths 0–130; the char batch includes the fallback for more than 255 distinct query chars.
- Batches: every strategy at query lengths 0..=66, 100, 127–129, 200. Targets are empty, equal, mutated, random, or tiny.
- Ragged lengths across lanes and chunks.
- 300-target long-query batches that drive each sample-guided path (small band, doubling band, full blocks).
- Bounded batches; scalar and NEON small bands against DP for every `k ≤ 31`.
- `x86_64-apple-darwin`: `cargo check --all-targets` and clippy are clean. `cargo test --target x86_64-apple-darwin --lib -- edit::` passes under Rosetta; that run covers the scalar fallbacks.

## What worked

1. **Batch API plus lockstep lanes.** In the single-target loop, Myers' column step is a dependency chain of about 9 ops, so `Single` is latency-bound. Interleaving targets fills the machine:
   - Scalar sweep at m=64 (dna, heavy load): 1 stream 314 ns, 2 → 177, 3 → 132, 4 → 113, 6 → 96, 8 → 92.
   - We ship 4 streams for x86 register pressure; NEON covers aarch64.
2. **Lane width by query length, with byte-plane `tbl` lookups.** Lanes are `u8x16` for `m ≤ 8` (64 targets per super-group, 4 chains), `u16x8` for ≤16, `u32x4` for ≤32, `u64x2` for ≤64.
   - Targets are ingested as 8-byte rows and transposed 16x8 with `trn`. The match mask then comes from `ceil(m/8)` 256-byte `tbl`/`tbx` tables, zipped into lanes.
   - Only the 64-byte table quarters that hold query bytes are probed, chosen at compile time: DNA and letters need 1 `tbx` per plane instead of 4.
   - With the quarter mask a runtime loop and the plane count unknown, iterator overhead was 20 % of the m=64 profile. Making both const generics gave 85 → 71 ns.
3. **No score tracking.** `D[m][n] = n + popcount(vp) − popcount(vn)` on the last column, because `D[0][j] = j`.
   - This drops 4 of 17 ops per step and the in-lane overflow flushes.
   - Ragged lanes are frozen with `bsl` only in the masked tail.
   - The same identity gives the cutoff bound `D[i*][j]` (the diagonal through `(m, n)`) with two popcounts, checked every 16 (scalar) or 32 (NEON) columns.
4. **Complemented step, 13 NEON ops.** `s = ~ph << 1` gives `vp' = (mh << 1) | (s & ~xv)` and `vn' = xv & ~s`. This replaces the `sli` with the constant 1, which costs a register move because `sli` is destructive.
5. **NEON + scalar streams in one loop (transplanted from `scan`).** `u64x2` lanes alone only tie scalar: 7.5 NEON ops per target-step on 4 pipes vs 12 ALU ops on 6 ALUs. Stepping extra scalar targets inside the NEON column loop uses the idle integer ALUs.
   - Sweep at m=64: S=0 94 ns, 2 → 85, 4 → 76, 8 → 66, 12 → 88, 16 → 84.
   - At m=32, S=4 gave 33 → 27. At m=8, S=0 is best.
   - Shipped: 0 / 4 / 4 / 8 scalar streams for 8/16/32/64-bit lanes.
6. **Sample-guided length sort.**
   - The first counting sort cost 5.3 ns/target: runs of equal lengths serialized on one counter's store-to-load forwarding. Four interleaved counters per length cut it to 1.6 ns.
   - Sorting helps when lane groups would otherwise straddle more 8-column chunks: m=8 went 9.8 → 6.6 ns. It hurts when lengths are near-uniform (dna m=64: 66 → 78, from sort cost plus random target access).
   - Auto samples 8 contiguous runs of one group size and sorts only if input order would run ≥ 20 % more chunks. It picks the faster variant on all 8 workloads (m=64 ascii is within noise).
7. **Long queries: sample-guided band.** Exact distances of 32 evenly spaced (length-sorted) targets give a p90 hint `k`:
   - `2k < 64`: lockstep small band (Hyyrö's diagonal word; lanes share the window shift, only the gathered words differ), NEON `u64x2` × 4 chains; misses are redone per target with a wider band.
   - `4k < m`: per-target doubling band.
   - else: lockstep full blocks.
   - dna m=200: 328 ns vs 2664 ns for rapidfuzz's batch, which passes no score hint and therefore runs the full band. The scalar small band gave 402–566 ns.
   - ascii m=200: NEON full blocks with per-lane carries and gathered masks reach 886 ns vs 1543 ns for 4 scalar streams.
8. **Pairs.**
   - Band doubling now stops once the band would cover half the pattern. Doubling 31 → 62 → 124 → full made random m=200 pairs 1.5× slower than rapidfuzz; the cap gives 0.95–1.3× of rapidfuzz pair time.
   - A thread-local, all-zero match table where only the pattern's entries are set and cleared avoids the 2 KiB memset per word.
   - mbleven for `k ≤ 3`: ascii m=8, k=1 went 23.7 → 5.0 ns.
9. **Char batch by alphabet remap.** Query chars map to `1..=d` and everything else to 0. This keeps every match/mismatch, so the byte kernels apply unchanged.

## What failed / caveats

- Scalar streams beside the NEON block kernel (m > 64) slowed it down: 1.5 µs → 2.2 µs. The per-lane gathers already use the integer ALUs for address arithmetic.
- 2 vs 4 NEON chains tie for blocks. Shipped 4.
- `ours pair` with a cutoff on long patterns (m=200, k=25: 365 ns) loses to rapidfuzz pair (223 ns) and batch (127 ns). The single small-band pass is the same algorithm; the remaining gap is the affix strip plus table load per call, not yet profiled. The batch bounded path wins (65 ns).
- Exact m ≤ 64 pairs: rapidfuzz `BatchComparator` (cached table) beats our pair loop at ascii m=8/32/64. Our pair loop beats rapidfuzz's pair API at every size.
- Targets longer than 2^31 bytes are rejected by the NEON kernel (assert). `order_by_length` is not stable (results are unaffected).

## Next ideas

- `u64x2` lanes with direct gathers instead of 8 byte planes for 33 ≤ m ≤ 64 (phase A is ~40 % of NEON uops there).
- An AVX2 port of the lane kernel: `vpshufb` for the byte planes, 32 targets per `u8x32`.
- Find out why the bounded long pair loses, and add an mbleven-style early out for batch queries with `k ≤ 3`.
