# All-pairs shortest paths (Floyd–Warshall) — results

Module: `src/apsp/` (`mod.rs` API, petgraph-compatible initialisation, scalar baselines and
fallbacks; `kernel.rs` blocked schedule and register-tiled micro-kernels; `neon.rs`, `avx2.rs`
min-plus lanes; `tests.rs`). Bench: `benches/apsp.rs`.

**Status:** Correctness checks passed on the M4 and on Windows with AVX2. The Windows timings and block-size sweep are reported below.

## Baselines

- **petgraph 0.8.3 `algo::floyd_warshall`**, the reference people actually use. It builds a
  `Vec<Vec<K>>`, runs the textbook `k, i, j` loop with `overflowing_add` and a branch per
  relaxation, then copies all n² distances into a `hashbrown::HashMap<(NodeId, NodeId), K>`.
  `floyd_warshall_path` adds a `Vec<Vec<Option<usize>>>` predecessor matrix.
- **Kernel/output split.** petgraph's kernel `_floyd_warshall_path` is private, so the bench
  carries a verbatim copy (`petgraph_kernel_replica`, asserted equal to petgraph) and separately
  times the HashMap output step alone (same map type and hasher, obtained from petgraph's own
  return value, same insertion loop). Kernel ≈ total − HashMap ≈ replica.
- **Contiguous triple loop** (`naive_floyd_warshall`): flat row-major `Vec`, `k, i, j`,
  `min(d, sat_add(a, b))`, what one would write by hand. LLVM auto-vectorises its inner loop, so
  this is the honest "no blocking, no hand SIMD" baseline.
- **Checked contiguous** (`checked_floyd_warshall`): flat `Vec`, petgraph's exact arithmetic
  and order (skip on overflow, re-read `d[i][k]` per `j`). It is also the fallback when the
  SIMD precondition fails.

## Technique

1. **Blocked Floyd–Warshall** (Venkataraman, Sahni, Mukhopadhyaya, *A blocked all-pairs
   shortest-paths algorithm*, ACM JEA 8, 2003; SWAT 2000). Each round K runs:
   (1) Floyd–Warshall on the diagonal block; (2) the row panel `D[K][J]` and column panel
   `D[I][K]` relaxed through it, `k` outermost; (3) every other block
   `D[I][J] = min(D[I][J], D[I][K] ⊗ D[K][J])`, an independent min-plus product. Phase 3 holds
   almost all of the n³ work once `b ≪ n`: phases 1–2 cost about `2·b·n²` relaxations in total,
   phase 3 the remaining `n³ − 2·b·n²`.
2. **Register-tiled min-plus micro-kernel** for phase 3 (the BLAS GEMM idea applied to the
   (min, +) semiring; the CPU SIMD study we followed is Rucci, De Giusti, Naiouf,
   *Blocked APSP on Intel Xeon Phi KNL*, arXiv:1811.01201, which vectorises the same
   `FW_BLOCK` inner loop with AVX2/AVX-512 intrinsics). An `R × (C·L)` tile of `D[I][J]` stays
   in registers across the round's `b` values of `k`. For each `k` it loads `C` vectors of the
   row panel once and broadcasts `R` column-panel scalars. A row-panel strip (`b × C·L`) stays
   in L1 while every row tile streams past it.
   - NEON i32: `ld1r` + `sqadd` + `smin`, tile 4×16 (16 accumulators); 2 ALU ops per 4 relaxations.
   - NEON i64: `sqadd` + `cmgt` + `bsl` (NEON has no 64-bit `smin`), tile 4×8.
   - AVX2 i32: no 32-bit saturating add exists, so each broadcast `a` carries
     `lim = MAX − max(a, 0)` and the candidate is `a + min(b, lim)` (`vpminsd`, `vpaddd`,
     `vpminsd`), tile 4×16. AVX2 i64 builds the missing `vpminsq` from `vpcmpgtq` + `vpblendvb`.
   - Dispatch: NEON at compile time on aarch64; on x86_64 `is_x86_feature_detected!("avx2")`
     at run time, with a portable fallback that LLVM vectorises to SSE2.
   - Codegen was checked in the emitted assembly (`--emit=asm`). The first version passed
     closures to the schedule, and LLVM refused to inline those closures into the AVX2
     `#[target_feature]` entry points (3 out-of-line calls per round). With a trait of
     `#[inline(always)]` methods, all six entry points are fully inlined with no vector spills:
     i32 NEON has 19 `sqadd` + 19 `smin`, i32 AVX2 has 22 `vpminsd`.
3. **Padding.** The stride is `N = ⌈n/16⌉·16`. Every block boundary is a multiple of 16, the
   last block may be partial, and padded vertices are isolated. The precondition below makes
   them provably inert.
4. **Path variant (i32 only)**: `floyd_warshall_paths` runs the i64 kernel on keys
   `(d << 32) | hops` plus a next-hop matrix (`nx[i][j] = nx[i][k]` on strict improvement).
   **The hop tie-break is required, not cosmetic.** Plain next-hop tracking is loop-free in
   classic Floyd–Warshall, but it **forms pointer cycles under the blocked schedule** when
   zero-weight cycles exist. Phase 3 copies `nx[i][k]` from the column panel after the panel
   has already been relaxed through later vertices of the same block. Measured: n = 130, edge
   probability 0.3, weights 0–2, 5 graphs: 239 of 155,625 pairs had cycling chains with the
   blocked kernel, 0 with the classic loop. With hop counts in the low key half, every cycle has
   a positive key, which rules cycles out (proof below).

## Exact equality with petgraph: semantics and proof

petgraph's semantics, all reproduced:
- Parallel edges keep the minimum weight. An edge of weight `MAX` is no edge. In an undirected
  graph each edge is used in both directions.
- The diagonal is set to 0 *after* the edges are loaded, so self-loops, including negative
  ones, are ignored.
- `MAX` is a large ordinary number, not an absorbing ∞. If `0 → 1` has no path but `2 → 1`
  costs −5, petgraph stores `d(0,1) = MAX − 5`. Ours does the same (unit test
  `unreachable_pairs_get_petgraph_max_minus_x_values`). So an all-`MAX` row cannot be skipped.
- `Err(NegativeCycle)` iff some `d[i][i] < 0` at the end.

**Setting.** Let G′ be the complete digraph on the N (padded) vertices. Edge (u,v) has the
minimum real edge weight if one exists, otherwise the phantom weight `MAX`. Let
`W = max(0, −min real non-loop weight)`. The precondition is
**A: 2(N−1)·W ≤ 2^(bits−1)**. A is checked with i128 arithmetic before every run; if it fails,
the scalar petgraph replay runs instead. Under A:

- (a) Every simple path in G′ weighs at least −(N−1)W > `MIN`. Any cycle through a phantom edge
  weighs at least `MAX − (N−1)W > 0`, so the negative cycles of G′ are exactly the negative
  cycles of the real graph. A path through a padded vertex uses two phantom edges, weighs more
  than `MAX`, and never wins.
- (b) **Upper bound.** Let `P_k(i,j)` be the minimum weight of a simple path (i = j allowed,
  i.e. a cycle) with intermediates ≤ k. Claim: a schedule that updates every pair through
  k = 0, 1, … in order, and reads operands that already include all updates through k−1, keeps
  `d[i][j] ≤ P_k(i,j)` after the pair's k-update.
  - Proof: values only decrease, and a simple path through k splits into two simple paths with
    intermediates < k. For saturating addition, a + b > `MAX` gives `MAX` ≥ d (no change, and
    w(p) ≥ a + b > d). a + b < `MIN` gives `MIN` ≤ w(p). Otherwise the sum is exact.
  - Venkataraman's schedule satisfies the operand condition. Phase 3 reads round-final panels.
    Phase 2 reads the final diagonal block and the panel's own rows or columns up to k−1.
    Phase 1 is the classic loop. Within each pair, k is ascending.
  - The naive loop skips row k at step k. That update corresponds to the non-simple path
    k → k → j, so the claim does not need it.
- (c) **Lower bound.** With no negative cycle and no downward overflow, every stored value is
  either the weight of a walk in G′ or a saturated `MAX`. Both are ≥ dist_G′. Operands are
  ≥ −(N−1)W, so a sum is ≥ −2(N−1)W ≥ `MIN` by A. So downward overflow never happens, and
  (b) + (c) give **d = dist_G′ exactly** for the blocked SIMD kernels, the naive loop and the
  AVX2 `lim` form (equal to saturation whenever downward overflow cannot occur).
- (d) **petgraph equals dist_G′ too.** Its upward-overflow skips are harmless, because the
  candidate exceeds `MAX` ≥ d. Downward overflow cannot occur by (c), and it runs the classic
  schedule, so (b) and (c) apply.
- (e) **Negative cycles.**
  - Ours: by (b), the cycle's highest vertex v ends with `d[v][v] ≤ w(C) < 0`, hence `Err`.
    Saturation keeps (b) valid even once values run away.
  - petgraph's skip on downward overflow could break (b), but only after a diagonal is already
    negative. By induction, if every diagonal entry is ≥ 0 when outer iteration k starts:
    - Each stored value is a walk whose cycles use vertices < k only, and a negative such cycle
      would already have made a diagonal negative by (b).
    - So walks are ≥ −(N−1)W and nothing overflows during iteration k. Row k and column k are
      constant during iteration k because `d[k][k] ≥ 0`.
    - Hence (b) holds up to the first negative diagonal, and diagonals never increase afterwards.
  - So petgraph returns `Err` iff a negative cycle exists, iff ours does.

The theorem: under A, every entry point returns the same `Ok`/`Err` as petgraph and the same
n² distances, bit for bit. Without A, the checked fallback *is* petgraph's arithmetic and order
on an unpadded matrix (n, not N), hence equal by construction.

**Path variant.**
- Keys: real edge `w·2³² + 1`, phantom `MAX·2³² + 1`, diagonal 0. With no negative cycle,
  every key cycle is > 0: weight ≥ 0 and hops ≥ 1. A on N implies the i64 analogue for keys,
  so (b) and (c) give exact shortest *key* distances.
- The optimum is a simple path, so its hops are ≤ N − 1 < 2³², and `key >> 32` is exactly
  dist_G′. Distances are therefore identical to `floyd_warshall`'s. The diagonal key is
  negative iff the distance is.
- **Pointer invariant.** At every time t,
  `K_t[i][j] ≥ key(i, h_t) + K_fin[h_t][j]` for `h_t = nx_t[i][j] ≠ NONE`.
  - Initially it is equality.
  - An update via k sets `K_t[i][j] = K[i][k] + K[k][j]` exactly. Updates require
    candidate < acc ≤ `MAX`, so no saturation occurs. Then
    `K_t[i][j] ≥ key(i,h) + K_fin[h][k] + K_fin[k][j] ≥ key(i,h) + K_fin[h][j]`, by the
    final triangle inequality.
- **No cycles.** Summing the invariant around a repeated chain gives 0 ≥ key(cycle) > 0, a
  contradiction. So every chain is simple.
- **Soundness.** If a chain reaches j, summing gives `K[i][j] ≥ key(path) ≥ K[i][j]`, so the
  path's weight equals `dist(i,j)`.
- **Completeness.** The same induction shows that a `NONE` entry holds a key
  ≥ (`MAX` − (N−1)W)·2³². So `path(i,j)` is `Some` whenever `dist(i,j) < MAX − 2(N−1)W`.
  Above that bound, `dist` may be one of petgraph's `MAX − x` values with no real path.
- **Fallback path.** Without A, the variant uses petgraph-order scalar Floyd–Warshall with next
  hops, then validates every chain in i128. Any pair whose chain cycles, dead-ends or
  mis-sums loses its hop. The fallback guarantees soundness only.
  `precondition_fallback_is_exact` caught real chain cycles there before validation existed.

### Tests (`cargo test --release --lib -- apsp::`, 10 tests, all pass)

Every case compares against petgraph's `HashMap` entry by entry, including `Ok`/`Err`. Each
case runs blocked with b ∈ {16, 32, 48, 64, 128}, the default, naive, checked, and paths.

- Dense and sparse graphs, n ∈ {0, 1, 2, 3, 7, 15, 16, 17, 31, 33, 64, 65, 100, 150},
  directed and undirected.
- Disconnected components plus isolated vertices.
- Negative edges with no negative cycle (Johnson-style potential reweighting) and zero-weight
  cycles, in i32 and i64.
- 300 random graphs, more than 30 of each outcome, compared on `Ok`/`Err`. Undirected
  negative edges count as 2-cycles. Negative self-loops are ignored.
- Near overflow: weights around `MAX/2`, within 100 of `MAX`, mixes of `MAX`, `MAX−1`, 0 and
  −1, big positives mixed with negatives (the `MAX − x` cases), and i64 analogues near
  `i64::MAX`.
- Precondition boundary (`fast_ok`) and 200 random graphs with weights down to `i32::MIN`
  (fallback path, both outcomes), plus i64 at ±2⁶², and potential graphs with huge negative
  edges.
- Parallel edges and undirected graphs, i32 and i64.
- n = 257 and 300 (partial last block).
- Paths: no next-hop chain cycles, every returned path consists of real edges summing to the
  distance, and completeness below the proved bound, on multi-block graphs with zero-weight
  cycles (n = 65…200).

## Memory (counting global allocator, peak live heap bytes during one call)

Measured on the smoke run (n = 256, i32). Byte counts do not depend on clock speed. The formulas
are exact apart from allocator rounding.

| implementation | peak at n = 256 | formula |
|---|---:|---|
| petgraph `floyd_warshall` | 1.88 MiB | `n²·4 + n·24` matrix + hashbrown map: `next_pow2(n²·8/7)` buckets × (12 B entry + 1 B control) |
| petgraph `floyd_warshall_path` | 2.89 MiB (Windows) | above + `n²·16 + n·24` (`Vec<Vec<Option<usize>>>`) |
| petgraph HashMap output alone | 1.63 MiB | 131,072 buckets × 13 B |
| checked / naive contiguous | 0.25 MiB | `n²·4` |
| **blocked SIMD i32** | **0.25 MiB** | `N²·4`, N = ⌈n/16⌉·16 (7.5× less than petgraph here) |
| blocked SIMD i64 | 0.50 MiB | `N²·8` (petgraph i64: 2.63 MiB) |
| blocked + paths (i32) | 1.25 MiB | peak 20 B per padded pair while converting keys; result 8 B per pair |

At n = 2048, petgraph needs 16 MiB of matrix plus 8,388,608 buckets × 13 B = 104 MiB of map
(≈ 120 MiB). Blocked i32 needs 16 MiB.

## How to reproduce

Every timed result must be the median of 3 timed runs after 1 warm-up. Record the load average
(`sysctl -n vm.loadavg` is printed automatically on macOS; on Windows note the Task Manager CPU
load) and repeat any comparison whose runs differ by more than 10 %.

```sh
# correctness
cargo test --release --lib -- apsp::
cargo clippy --release --all-targets
cargo check --target x86_64-apple-darwin --all-targets   # from macOS; native build on x86

# smoke (n = 256, 1 run): ~1–2 min on a loaded laptop
cargo bench --bench apsp

# full sweep: n = 256, 512, 1024, 2048, dense and sparse, 3 runs each
APSP_SWEEP=full cargo bench --bench apsp | tee apsp_full.txt
# PowerShell:
#   $env:APSP_SWEEP="full"; cargo bench --bench apsp | Tee-Object apsp_full.txt

# if petgraph at n = 2048 exceeds ~2 min per run, cap it (the 2048 SIMD rows still run and are
# checked against the scalar petgraph replay):
APSP_SWEEP=full APSP_PETGRAPH_MAX=1024 cargo bench --bench apsp
# PowerShell: $env:APSP_PETGRAPH_MAX="1024"

# subsets: positional substring filter on the case name, explicit sizes, reps
APSP_SIZES=1024 APSP_REPS=5 cargo bench --bench apsp -- "blocked SIMD"
cargo bench --bench apsp -- "b=32"       # block-size sweep only
```

Every case asserts its output equal to petgraph (or, above `APSP_PETGRAPH_MAX`, to the checked
replay) before it is timed. Columns: median ms, min ms, max ms, **G relax/s = n³ / median** (the
"GFLOP-equivalent": one relaxation = one add + one min), peak MiB.

## Results

Windows 11 (build 26200), Intel Core Ultra 9 275HX (8 P-cores, 16 E-cores), rustc 1.100.0, `x86_64-pc-windows-gnu`, release profile. The launching process was pinned to logical CPU 12 (P-core, CPUID leaf 0x1A type 0x40).
Mean CPU use in the five one-second samples before launch (machine / CPU 12) was 7.2% / 16.8%.
The full sweep used one warm-up and three timed runs per case. Times are median [min–max] in ms.
Cases with max/min > 1.10 were repeated once on the same graph. The table uses the repeat for those cases.
24 of 110 cases were repeated. 10 reported ranges still exceeded 10% at displayed precision.

| graph | n | petgraph total | petgraph kernel | HashMap only | naive | checked | best blocked (b) | G relax/s | speedup vs total / naive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 256 | 13.02 [12.87–13.09] | 12.2 [12.16–12.44] | 0.65 [0.62–0.66] | 3.03 [2.9–3.18] | 9.19 [9.19–9.55] | 0.74 [0.73–0.74] (32) | 22.81 | 17.59× / 4.09× |
| dense | 512 | 92.65 [91.33–94.59] | 90.77 [89.55–91.47] | 2.42 [2.25–2.63] | 24.3 [24.16–24.54] | 65.54 [65.34–66.04] | 6 [5.98–6.01] (256) | 22.37 | 15.44× / 4.05× |
| dense | 1024 | 652.62 [650.26–654.6] | 640.49 [639.91–642.6] | 11.89 [11.8–12.03] | 191.55 [189.5–191.7] | 451.04 [449.95–451.06] | 50.29 [49.98–50.53] (32) | 21.35 | 12.98× / 3.81× |
| dense | 2048 | 4,868.62 [4,830.34–4,987.91] | 4,785.74 [4,763.14–4,897.59] | 65.76 [65.14–66.06] | 1,597.51 [1,585.41–1,654.13] | 3,309.46 [3,288.94–3,417.63] | 394.66 [394.07–395.69] (256) | 21.77 | 12.34× / 4.05× |
| sparse | 256 | 12.52 [12.28–14.27] | 11.71 [11.67–15.42] | 0.59 [0.59–0.59] | 2.89 [2.86–3.35] | 8.83 [8.76–10.86] | 0.71 [0.7–0.71] (32) | 23.78 | 17.63× / 4.07× |
| sparse | 512 | 83.67 [83.16–84.26] | 82.05 [81.8–83.2] | 2.39 [2.31–2.42] | 23.92 [23.82–23.98] | 59.55 [59.44–62.79] | 5.84 [5.83–5.96] (256) | 22.99 | 14.33× / 4.10× |
| sparse | 1024 | 626.14 [624.33–626.24] | 622.43 [619.98–623.2] | 11.62 [11.37–12.17] | 190 [189.95–193.81] | 439.23 [436.87–453.95] | 49.83 [49.56–50.4] (32) | 21.55 | 12.57× / 3.81× |
| sparse | 2048 | 5,295.92 [5,290.14–5,480.37] | 6,038.44 [5,797.94–6,251.51] | 69.14 [69–71.05] | 1,583.6 [1,582.89–1,624.3] | 3,656.38 [3,614.48–3,744.55] | 385.61 [385.55–390.73] (256) | 22.28 | 13.73× / 4.11× |

**Block-size sweep, i32 (ms)**

| graph | n | b = 32 | b = 64 | b = 128 | b = 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 256 | 0.74 [0.73–0.74] | 0.84 [0.84–0.84] | 0.89 [0.89–0.9] | 1.01 [1–1.02] |
| dense | 512 | 6.07 [5.99–6.16] | 6.22 [6.16–6.35] | 6.32 [6.31–6.37] | 6 [5.98–6.01] |
| dense | 1024 | 50.29 [49.98–50.53] | 58.39 [58.25–59.31] | 63.81 [63.31–64.75] | 54.4 [53.16–55.2] |
| dense | 2048 | 555.64 [544.63–557.02] | 505.94 [497.14–508.87] | 467.55 [466.83–467.8] | 394.66 [394.07–395.69] |
| sparse | 256 | 0.71 [0.7–0.71] | 0.8 [0.8–0.8] | 0.86 [0.86–0.92] | 0.96 [0.96–0.97] |
| sparse | 512 | 6.14 [6.01–6.19] | 6.03 [5.98–6.04] | 6.18 [6.15–6.28] | 5.84 [5.83–5.96] |
| sparse | 1024 | 49.83 [49.56–50.4] | 57.65 [57.19–59.02] | 62.36 [62.27–63.36] | 52.08 [51.83–52.11] |
| sparse | 2048 | 485.66 [482.43–487.21] | 461.26 [448.18–469.69] | 463.99 [454.2–475.42] | 385.61 [385.55–390.73] |

**i64 distances and i32 paths (ms)**. The harness times i64 petgraph through n = 1024.

| graph | n | i64 petgraph | i64 naive | i64 blocked | petgraph paths | blocked paths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 256 | 13.69 [13.42–15.33] | 6.42 [6.42–6.68] | 2.58 [2.58–2.59] | 14.89 [13.96–17.56] | 5.09 [5.07–5.1] |
| dense | 512 | 92.99 [91.69–93.32] | 49.51 [49.22–52.96] | 22.67 [22.33–22.79] | 97.64 [96.59–99.42] | 42.29 [42.25–43.53] |
| dense | 1024 | 685.57 [683.97–687.94] | 396.3 [396.06–397.85] | 192.19 [191.26–198.61] | 691.51 [691.34–694.59] | 329.48 [325.48–330.03] |
| dense | 2048 | — | 7,510.13 [7,358.92–7,659.18] | 1,881.41 [1,872.09–1,907.09] | 5,099.54 [5,098.61–5,535.77] | 3,133.53 [3,077.15–3,576.41] |
| sparse | 256 | 16.49 [13.46–16.93] | 6.54 [6.42–9.02] | 2.75 [2.75–2.76] | 13.46 [13.28–13.95] | 4.1 [4.09–4.12] |
| sparse | 512 | 90.47 [86.67–91.36] | 50.92 [50.65–50.98] | 22.93 [22.84–24.76] | 90.88 [90.4–91.5] | 42.26 [41.77–42.7] |
| sparse | 1024 | 666.86 [664.7–667.09] | 395.94 [395.14–396.35] | 191.29 [190.2–191.73] | 683.1 [672.63–707.08] | 324.62 [316.48–325.49] |
| sparse | 2048 | — | 6,544.67 [6,334.19–6,837.27] | 1,844.31 [1,803.1–1,855.67] | 5,684.54 [5,654.86–6,042.08] | 3,115.67 [3,093.25–3,183.42] |

**x86 verdict.** The lowest median on both graph families came from b = 32 at n = 256 and 1024, and b = 256 at n = 512 and 2048. The dense n = 512 ranges for those two settings overlap. If using one block size across this grid, b = 256 gives the lowest sum of medians. With the per-size choice, i32 beats petgraph by 12.34–17.63× and the naive contiguous loop by 3.81–4.11×. Path reconstruction narrows the lead over petgraph to 1.63–3.28× and takes 5.77–8.08× as long as our best distance-only run.

Smoke run on the M4 for orientation only: Low Power Mode, load average 33.9, 1 run each, **not
a result**. At n = 256 dense: petgraph total 45.8 ms (HashMap 0.9 ms of it), naive contiguous
3.35 ms, blocked b = 32 2.04 ms / b = 64 2.43 ms, paths 10.9 ms. At this size b = 64 spends
half its relaxations in the streaming phases 1–2 (`2·b·n² / n³ = 0.5`), which is why the sweep
over b is part of the bench.

## What worked, what failed, limits

- **Worked:** exact equality with petgraph, including its `MAX − x` quirk, `Ok`/`Err`, and the
  overflow edges. It is backed by a proof (precondition A) plus a fallback that is exact by
  construction. All dispatch paths inline fully. Memory is 7.5× below petgraph at n = 256 and
  about 7.5× at 2048 (the HashMap dominates).
- **Failed: plain next-hop matrices under blocking.** Pointer chains formed cycles through
  zero-weight cycles (239 of 155,625 pairs). Fixed with the hop-count key, at a cost: the path
  variant runs on 2-lane i64 vectors (≈ 4–5× slower than plain i32 in the smoke run) and peaks
  at 20 B per pair.
- **Failed: closures as the schedule's callbacks.** They were not inlined into the AVX2
  `#[target_feature]` functions. Replaced with an `#[inline(always)]` trait.
- **Limits.**
  - Single-threaded, as is petgraph. Blocked FW parallelises phase 3 trivially; not done.
  - Phases 1–2 are row-streaming (load, op, store per vector), not register-tiled, so small n
    favours small b. See the Windows block-size sweep above for the measured choice at each n.
  - AVX2 i32 needs 3 ALU ops per 8 relaxations (no saturating add); i64 AVX2 needs 5.
  - The path variant is i32-only: an i64 key would need i128.
  - On Windows the AVX2 dispatch passed the release tests, including overflow and negative-cycle cases. The full sweep also checked distances against the reference.
