# Single-source BFS (hop distances) — results

Module: `src/graph/` (`mod.rs` CSR, `bfs.rs`, `relabel.rs`, `generate.rs`, `tests.rs`), bench: `benches/graph.rs`.

Semantics: undirected graph as a symmetric CSR (`u32` offsets and targets); `bfs*(g, src) -> Vec<u32>`
of hop distances, `u32::MAX` (`UNREACHED`) for other components. Self-loops and multi-edges are allowed.
Every variant returns the same vector as the `VecDeque` baseline.

## Machine and method

- Apple M4 (4 P + 6 E cores), P-core L1D 128 KiB, L2 16 MiB, 16 GB RAM, 128 B lines, macOS 26.5. Rust 1.100.0, `lto = "fat"`, `codegen-units = 1`. Single thread.
- Criterion 0.7, `--warm-up-time 1 --measurement-time 3`, 20 samples, mean estimate. Each iteration runs one BFS, cycling through 8 fixed random sources with degree > 0. Graph generation and relabeling happen outside the timing; each timed BFS includes allocating its output.
- Other agents were benchmarking at the same time (load average 4–6). I report two independent runs: run 1 is the full suite, run 2 repeats the key rows about 30 minutes later.
- MTEPS is computed Graph500-style: undirected edges incident to reached vertices (arcs / 2), averaged over the sources, divided by the time per BFS. It is computed from run 1.

Graphs (generators in `graph::generate`, own wyrand PRNG, deterministic seeds):

| graph | n | arcs (2×edges) | reached from a source | depth | traversed edges |
|---|---:|---:|---:|---:|---:|
| `rmat20`: Graph500 Kronecker, scale 20, edgefactor 16, a=.57 b=c=.19, ids randomly permuted | 1,048,576 | 33,554,432 | 645,562 (rest isolated or tiny components) | 5 | 16.78 M |
| `er1m_d16`: G(n, m) with n=10⁶, m=8·10⁶ (avg degree 16) | 1,000,000 | 16,000,000 | 999,999 | 7 | 8.00 M |
| `grid1000`: 1000×1000 4-neighbor grid, row-major ids | 1,000,000 | 3,996,000 | 1,000,000 | 1645 (source 0) | 2.00 M |

## Headline

| graph | `queue` baseline | `dir_opt` (no preprocessing) | best with preprocessing |
|---|---:|---:|---:|
| rmat20 | 56.1 ms, 299 MTEPS | **8.5–9.6 ms, 6.2× avg** | `dir_opt+degree` 3.4–3.8 ms, **15–17×**; 13.9× including the 0.3 ms remap. `dir_opt+hubsfirst` 6.1 ms, 9.1×, needs no remap |
| er1m_d16 | 75–86 ms, 93 MTEPS | **13.4–14.9 ms, 5.7×** | `dir_opt+degree` 12.2–13.3 ms, 6.3× |
| grid1000 | 7.0–8.3 ms, 241 MTEPS | **6.2–7.6 ms, 1.09–1.14×** (never goes bottom-up; does not lose) | `queue+bfsorder` 5.7 ms, 1.46× |

## Full tables (ms per BFS; speedup vs `queue` in the same run)

### rmat20

| variant | run 1 | run 2 | MTEPS | speedup, run 1 | speedup, run 2 |
|---|---:|---:|---:|---:|---:|
| `vecdeque` (baseline 1) | 56.68 | — | 296 | 0.99× | — |
| `queue` (baseline 2) | 56.14 | 56.56 | 299 | 1.00× | 1.00× |
| `bitset` (top-down, bitset visited) | 50.92 | — | 329 | 1.10× | — |
| `dir_opt_beamer` (α=14, β=24, no floor) | 8.99 | 8.91 | 1866 | 6.24× | 6.35× |
| **`dir_opt`** (α=8, β=24, γ=1) | 9.57 | 8.52 | 1753 | 5.87× | 6.64× |
| `dir_opt+hubsfirst` | 6.13 | 6.26 | 2737 | 9.16× | 9.04× |
| `queue+degree` | 36.16 | — | 464 | 1.55× | — |
| `dir_opt+degree` | 3.38 | 3.78 | 4964 | 16.61× | 14.96× |
| `queue+bfsorder` | 27.86 | — | 602 | 2.02× | — |
| `dir_opt+bfsorder` | 3.35 | 3.58 | 5008 | 16.76× | 15.80× |
| `remap_to_original` (gather after a relabeled BFS) | 0.30 | — | | | |

### er1m_d16

| variant | run 1 | run 2 | MTEPS | speedup, run 1 | speedup, run 2 |
|---|---:|---:|---:|---:|---:|
| `vecdeque` | 124.7¹ | — | 64 | 0.69× | — |
| `queue` | 86.15 | 75.26 | 93 | 1.00× | 1.00× |
| `bitset` | 72.69 | — | 110 | 1.19× | — |
| `dir_opt_beamer` | 16.07 | 13.93 | 498 | 5.36× | 5.40× |
| **`dir_opt`** | 14.93 | 13.38 | 536 | 5.77× | 5.62× |
| `dir_opt+hubsfirst` | 13.97 | 12.39 | 573 | 6.17× | 6.07× |
| `queue+degree` | 75.98 | — | 105 | 1.13× | — |
| `dir_opt+degree` | 13.26 | 12.17 | 603 | 6.50× | 6.18× |
| `queue+bfsorder` | 77.71 | — | 103 | 1.11× | — |
| `dir_opt+bfsorder` | 14.45 | 12.78 | 554 | 5.96× | 5.89× |
| `remap_to_original` | 0.38 | — | | | |

¹ Outlier under load (wide confidence interval, 107–144 ms). An earlier session measured `vecdeque` 70.8 ms against `queue` 73.4 ms, so the two baselines are equal.

### grid1000 (high diameter)

| variant | run 1 | run 2 | MTEPS | speedup, run 1 | speedup, run 2 |
|---|---:|---:|---:|---:|---:|
| `vecdeque` | 8.22 | — | 243 | 1.01× | — |
| `queue` | 8.30 | 7.00 | 241 | 1.00× | 1.00× |
| `bitset` | 8.14 | — | 245 | 1.02× | — |
| `dir_opt_beamer` | 8.50 | 7.86 | 235 | 0.98× | 0.89× |
| **`dir_opt`** | 7.60 | 6.16 | 263 | 1.09× | 1.14× |
| `dir_opt+hubsfirst` | 7.72 | 6.68 | 259 | 1.08× | 1.05× |
| `queue+degree` | 8.38 | — | 238 | 0.99× | — |
| `dir_opt+degree` | 8.46 | 8.03 | 236 | 0.98× | 0.87× |
| `queue+bfsorder` | 5.70 | — | 351 | 1.46× | — |
| `dir_opt+bfsorder` | 6.28 | 5.82 | 318 | 1.32× | 1.20× |

Direction per level, from the first bench source (T = top-down, B = bottom-up): rmat20 `TTBBBT`, er1m_d16 `TTTTTBBT` (`TTTTBBBT` with α=14), grid1000 all 1646 levels T.

### Preprocessing cost (one-off, single thread)

| graph | `by_degree` | `by_bfs` | `hubs_first` | break-even vs `dir_opt`, `by_degree` |
|---|---:|---:|---:|---:|
| rmat20 | 247–303 ms | 307–382 ms | 376–491 ms | ≈ 50 BFS runs |
| er1m_d16 | 137–169 ms | 272–320 ms | 190–244 ms | ≈ 120 BFS runs |
| grid1000 | 8–10 ms | 18–21 ms | 5–6 ms | `by_bfs` with `queue`: ≈ 7 runs |

Each figure covers building the permuted CSR plus sorting the adjacency lists. The relabeled variants also pay `to_original`, one gather (0.3–0.4 ms), on every BFS whose result must be in original ids.

## Memory

All variants share the `Csr`: 4(n+1) + 4·arcs bytes (`u32` offsets save 4n bytes against `usize`: 4 MiB at n=2²⁰). Extra memory per BFS, besides the 4n-byte output:

| variant | extra working memory | n = 2²⁰ |
|---|---|---:|
| `vecdeque` | ring buffer that doubles up to the largest pending range (≤ 4n, amortized) | ≤ 4 MiB |
| `queue` | `Vec` FIFO reserved at 4n; only the touched pages (4 B × reached vertices) become resident | ≤ 4 MiB |
| `bitset` | FIFO (≤ 4n) + visited bitset n/8 | 4.1 MiB |
| `dir_opt` | two frontier arrays 4n each (calloc'd, swapped per level; only touched pages resident) + visited n/8 and two frontier bitmaps n/4 (allocated on the first bottom-up switch; top-down levels before it test `dist`) | ≤ 8.4 MiB virtual, typically ~1–2 MiB resident |

On rmat20 the top-down levels discover at most ~0.2 M vertices, so the resident FIFO stays under 1 MiB.

Revision after the x86 run ([`x86.md`](x86.md)): the single FIFO with `Vec::push` and the
in-loop degree sum were replaced by index-written double frontier arrays and a separate degree
pass, because both cost ~1.5× on the 275HX E-cores. Same-process M4 comparison: grid 15.1 →
13.9 ms, RMAT and ER unchanged (noisy, load 3–9). The tables above predate this revision.

Relabeling keeps `new_of_old` (4n) and a second CSR while it builds (the original can be dropped afterwards). `hubs_first` copies the CSR once and keeps the same ids.

## What worked

1. **Direction-optimizing BFS** (Beamer SC'12). In a bottom-up level, every unvisited vertex probes its neighbors against the frontier bitmap and stops at the first hit. The unvisited vertices are found by iterating the set bits of `!visited` with `trailing_zeros`, so a finished word costs one load per 64 vertices. Speedup without preprocessing: 6.2× on RMAT, 5.7× on ER. The levels where most vertices join take 3.5 ms (RMAT, 529k found) and 12 ms (ER, 604k found).
2. **Isolated-vertex folding.** On the first bottom-up switch, zero-degree vertices are ORed into `visited`. RMAT has many of them (38% of its vertices lie outside the giant component); bottom-up never revisits them, and their distance stays `UNREACHED`. Padding bits past n are preset as visited.
3. **Exact switch test, mostly skipped.** Beamer needs m_f, the sum of degrees over the frontier. Summing `deg(v)` for each discovered vertex inside the expansion loop cost +2 ms (+35%) on the grid. Instead:
   - `m_open` (arcs of unvisited and frontier vertices) is updated for free from `nb.len()` during expansion.
   - The test first checks the bound n_f · max_degree · (α+1) ≤ m_open. When the bound holds, no switch is possible and the degree pass is skipped. Otherwise one exact pass over the frontier runs.
   - The decisions are the same as Beamer's.
4. **Bottom-up floor γ** (new): switch only if m_f > γ·⌈n/64⌉ as well. A bottom-up level always pays ⌈n/64⌉ word loads. Without the floor, plain Beamer flips about 30 tail levels of the grid to bottom-up (measured: 29–30 of 1000–2000 levels for 4 sources). With γ=1, the grid never goes bottom-up. This is the `dir_opt_beamer` (0.89–0.98×) vs `dir_opt` (1.09–1.14×) gap on the grid.
5. **α tuned to 8** (Beamer and GAP use 14–15). The `tune/*` sweep, α ∈ {2,4,8,14,32,128} × β ∈ {4,24,96,∞}:
   - rmat20: α = 2–8 gives 7.8–7.9 ms, α=14 gives 8.3, α=32 gives 9.0, α=128 gives 10.0.
   - er1m_d16: α = 4–8 gives 11.8–12.0 ms, α=14 gives 12.7, α=2 gives 13.4, α=32 gives 15.8.
   - Smaller α switches to bottom-up later. On one core, a top-down level over a mid-sized frontier (ER level 5, 68k vertices) beats a bottom-up sweep of 930k unvisited vertices.
   - β ∈ {24, 96, ∞} are within 2% of each other; β=4 is up to 6% worse. β stays at 24.
6. **Out-of-line level kernels.** With the top-down loop inlined into the driver, LLVM produced a loop 1.7× slower than the standalone `bitset` BFS (11.5 vs 6.7 ms on the grid). Moving each level into an `#[inline(never)]` function fixed it.
7. **Locality relabeling** pairs best with bottom-up. Degree order or BFS order puts hubs at low ids, so the frontier bits that are probed most share a few cache lines. Bottom-up on RMAT becomes 2.7× faster (3.5 → 1.3 ms for the big level), and `dir_opt+degree` reaches 5.0 GTEPS on one core. Top-down alone gains much less (`queue+bfsorder` 2.0×, `queue+degree` 1.55×). On the grid, BFS order helps (1.46×) but degree order hurts (degrees 2/3/4 scatter the boundary vertices).
8. **`hubs_first`** (new, no relabeling): sort each adjacency list by neighbor degree, descending. The ids are unchanged, so no remap is needed. Bottom-up probes the likeliest parents first: RMAT 8.5 → 6.2 ms (1.4×), ER about 7%.

## What failed or was neutral

- **Bitset visited in top-down only** (`bitset`): 1.02–1.19×. Top-down is bound by the random `dist` writes and the CSR reads, not by the visited test.
- **`unsafe` unchecked indexing** in the bottom-up kernel: no measurable change (8.2 vs 8.3 ms on RMAT; 13.9 vs 14.4 ms on ER, within noise). Reverted; the code has no `unsafe`.
- **Chunked bottom-up probe** (OR of 4 frontier bits, then one branch): neutral to worse on RMAT (4.2 vs 3.5 ms for the big level), neutral on ER. Reverted.
- A separate pre-pass over the queue for m_f: no gain over the in-loop sum (the bound skip in item 3 is what removed the cost).

## Tests

`cargo test --release --lib -- graph::` runs 8 tests. Every variant, 6 parameter sets (including forced always-bottom-up, immediate switch-back, and α=β=γ=0), relabeled graphs and `hubs_first` are checked against `bfs_vecdeque` on:
- 300 random multigraphs with 1–4 disconnected blocks, self-loops and duplicate edges, 3 sources each;
- n=0, n=1 (with and without self-loops), an isolated source with n not a multiple of 64, a star, a path;
- RMAT scale 12, sparse and dense ER, and a 40×70 grid.

A direction-trace test asserts that the grid is all top-down, that RMAT starts top-down and goes bottom-up, and that forced parameters stay bottom-up.

## Next ideas

- **Parallel bottom-up.** Word ranges are independent: each thread owns its slice of `visited`, `next` and `dist`. With 10 cores this is the obvious next 3–6×. Top-down needs atomic `fetch_or` on the visited words.
- **Bottom-up by degree-sorted chunks.** Process high-degree unvisited vertices first, so the frontier bitmap's hot lines stay in L1.
- **Compressed or `u16` distances** when the depth is known to be < 65535: halves the output, and with it the bandwidth of the random writes.
- **Grid-like inputs:** detect a large diameter early (several levels with tiny frontiers) and skip the switch test entirely. It already costs almost nothing, thanks to the bound skip.
