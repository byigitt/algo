# Dynamic prefix sums (Fenwick tree and wide prefix trees)

Semantics everywhere: `n` `i64` values with wrapping arithmetic;
`add(i, delta)`, `prefix_sum(k)` = sum of `a[0..k]` (`0 <= k <= n`), and
`lower_bound(target)` = smallest `i` with `prefix_sum(i + 1) >= target` (values
non-negative). Code: `src/fenwick/` (`Fenwick`, `PlainArray`, `HoleFenwick<S>`,
`WideTree<L, U>`, `NarrowTree<L, U>`, common trait `PrefixSum`). Bench:
`benches/fenwick.rs`. Tests (`cargo test --release --lib -- fenwick::`) check
every variant against the textbook Fenwick on random op sequences for 34 sizes
(0, 1, powers of two ±1 up to 2^14+1, other non-powers of two, 70 000), with
deltas over the full `i64` range (constant wrapping), `i64::MIN`/`MAX`
deltas, negative deltas, the batched paths, rebuilds from values, and
`lower_bound` against its definition. The textbook Fenwick itself is checked
against a naive array and against the `fenwick` crate.

## Machine and method

- Apple M4 (4P + 6E), 128 B cache lines, P-core L1d 128 KB, P-cluster L2 16 MB,
  16 GB RAM; macOS 26 (darwin 25.5), Rust 1.100.0, `lto = "fat"`,
  `codegen-units = 1`, no `target-cpu`.
- Values uniform in `[0, 1000)`; each pass is 2^20 operations generated
  outside the timed loop: uniform indices, update deltas in `[0, 1000)` (so
  `lower_bound` stays valid between passes), mix = 50/50 updates and queries,
  `lower_bound` targets uniform in `[0, total]`.
- Modes: **single** (independent calls in a loop, out-of-order execution may
  overlap them), **batch** (`prefix_sum_batch` / `add_batch` / `apply_batch`:
  same order and results, prefetching the operation 32 positions ahead),
  **latency** (each query index xored with the previous result's low bit).
- Main table: `FENWICK_QUICK=5 cargo bench --bench fenwick`, which runs every
  (variant, mode) pass round-robin 5 times (each right after one untimed warm
  pass) and keeps the minimum. Other agents were benchmarking concurrently
  (load average 4–12, so passes land on E-cores at random): criterion means
  moved by up to 2x between identical runs under that load, round-robin minima
  by ≤ 10 % (and every variant sees the same load phases). The main table is
  from one run on the final code at load ≈ 4–6; an earlier run at load ≈ 3
  was ~10 % faster across the board with the same ratios.
- Throughput per op = pass time / 2^20. Bytes/element = heap bytes / n.

## Results (ns/op, speedup vs textbook Fenwick in parentheses)

Best non-baseline variant per row in bold. `wideL` = `WideTree<L>`, `wideLxU` =
`WideTree<L, U>`, `narrow` = `NarrowTree<32, 16>`, `narrowLxU` =
`NarrowTree<L, U>`; `narrow*` assume the `i32` in-block precondition (see
Design). Footprint in parentheses is the Fenwick array's.

| n | workload | fenwick | crate | hole8 | wide8 | wide16 | wide32 | wide16x8 | narrow | narrow16x8 | narrow32x8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2^10 (8 KB) | query | 7.95 | 8.09 (1.0x) | 8.60 (0.9x) | 1.32 (6.0x) | 1.08 (7.4x) | **0.83 (9.6x)** | 1.18 (6.7x) | 1.17 (6.8x) | 1.17 (6.8x) | 1.17 (6.8x) |
|  | query batch | 8.13 | 8.06 (1.0x) | 8.61 (0.9x) | 1.62 (5.0x) | **1.38 (5.9x)** | 1.40 (5.8x) | 1.51 (5.4x) | 1.47 (5.5x) | 1.74 (4.7x) | 1.47 (5.5x) |
|  | query latency | 8.69 | 8.69 (1.0x) | 9.36 (0.9x) | 4.87 (1.8x) | 4.58 (1.9x) | **4.27 (2.0x)** | 4.91 (1.8x) | 4.91 (1.8x) | 4.90 (1.8x) | 4.90 (1.8x) |
|  | update | 10.34 | 8.77 (1.2x) | 11.36 (0.9x) | 6.26 (1.7x) | 9.88 (1.0x) | 11.88 (0.9x) | 6.55 (1.6x) | 9.52 (1.1x) | **5.49 (1.9x)** | 7.06 (1.5x) |
|  | update batch | 10.60 | 9.18 (1.2x) | 11.46 (0.9x) | 5.91 (1.8x) | 9.09 (1.2x) | 11.71 (0.9x) | 6.49 (1.6x) | 9.86 (1.1x) | **5.85 (1.8x)** | 6.65 (1.6x) |
|  | mix | 14.91 | 14.60 (1.0x) | 16.05 (0.9x) | 9.48 (1.6x) | 11.13 (1.3x) | 12.52 (1.2x) | 9.77 (1.5x) | 11.96 (1.2x) | **9.30 (1.6x)** | 9.85 (1.5x) |
|  | mix batch | 13.20 | 12.08 (1.1x) | 16.88 (0.8x) | 11.89 (1.1x) | 12.29 (1.1x) | 13.97 (0.9x) | 12.28 (1.1x) | 13.50 (1.0x) | **11.74 (1.1x)** | 12.20 (1.1x) |
|  | lower_bound | 9.20 | 23.89 (0.4x) | 12.11 (0.8x) | 6.68 (1.4x) | 7.14 (1.3x) | 7.34 (1.3x) | 5.81 (1.6x) | 10.38 (0.9x) | **5.15 (1.8x)** | 7.16 (1.3x) |
| 2^16 (512 KB) | query | 11.51 | 11.31 (1.0x) | 10.99 (1.0x) | 2.20 (5.2x) | **1.60 (7.2x)** | 1.65 (7.0x) | 2.21 (5.2x) | 1.75 (6.6x) | 2.25 (5.1x) | 2.20 (5.2x) |
|  | query batch | 11.33 | 11.13 (1.0x) | 11.11 (1.0x) | 2.33 (4.9x) | **1.74 (6.5x)** | 2.10 (5.4x) | 2.45 (4.6x) | 1.89 (6.0x) | 2.46 (4.6x) | 2.29 (4.9x) |
|  | query latency | 13.32 | 14.50 (0.9x) | 13.00 (1.0x) | 9.55 (1.4x) | 9.12 (1.5x) | 9.05 (1.5x) | 8.99 (1.5x) | **7.64 (1.7x)** | 8.89 (1.5x) | 7.93 (1.7x) |
|  | update | 15.18 | 12.52 (1.2x) | 14.99 (1.0x) | 9.88 (1.5x) | 14.60 (1.0x) | 23.05 (0.7x) | 11.27 (1.3x) | 14.88 (1.0x) | **9.16 (1.7x)** | 10.46 (1.5x) |
|  | update batch | 15.25 | 12.70 (1.2x) | 14.87 (1.0x) | **9.66 (1.6x)** | 15.11 (1.0x) | 21.80 (0.7x) | 11.56 (1.3x) | 16.14 (0.9x) | 9.69 (1.6x) | 11.64 (1.3x) |
|  | mix | 19.13 | 17.84 (1.1x) | 19.21 (1.0x) | 11.66 (1.6x) | 13.18 (1.5x) | 18.97 (1.0x) | 13.04 (1.5x) | 13.83 (1.4x) | **11.61 (1.6x)** | 12.84 (1.5x) |
|  | mix batch | 16.93 | 15.61 (1.1x) | 19.94 (0.8x) | **13.27 (1.3x)** | 14.74 (1.1x) | 20.31 (0.8x) | 14.53 (1.2x) | 15.48 (1.1x) | 13.89 (1.2x) | 14.39 (1.2x) |
|  | lower_bound | 18.75 | 78.58 (0.2x) | 23.30 (0.8x) | 15.39 (1.2x) | **12.62 (1.5x)** | 23.25 (0.8x) | 13.60 (1.4x) | 16.48 (1.1x) | 12.63 (1.5x) | 15.24 (1.2x) |
| 2^20 (8 MB) | query | 14.15 | 13.50 (1.0x) | 12.49 (1.1x) | 3.76 (3.8x) | 3.21 (4.4x) | **2.55 (5.5x)** | 4.85 (2.9x) | 3.11 (4.5x) | 4.34 (3.3x) | 3.37 (4.2x) |
|  | query batch | 13.92 | 12.85 (1.1x) | 12.49 (1.1x) | 3.99 (3.5x) | 2.77 (5.0x) | **2.63 (5.3x)** | 4.00 (3.5x) | 2.82 (4.9x) | 3.93 (3.5x) | 3.67 (3.8x) |
|  | query latency | 23.69 | 20.78 (1.1x) | 16.33 (1.5x) | 18.25 (1.3x) | 18.31 (1.3x) | 15.74 (1.5x) | 18.31 (1.3x) | 15.07 (1.6x) | 15.99 (1.5x) | **14.50 (1.6x)** |
|  | update | 34.31 | 32.44 (1.1x) | 16.55 (2.1x) | **14.26 (2.4x)** | 21.85 (1.6x) | 35.10 (1.0x) | 19.78 (1.7x) | 23.59 (1.5x) | 16.10 (2.1x) | 16.50 (2.1x) |
|  | update batch | 36.18 | 40.43 (0.9x) | 16.71 (2.2x) | **12.05 (3.0x)** | 19.56 (1.8x) | 30.84 (1.2x) | 17.63 (2.1x) | 22.78 (1.6x) | 18.52 (2.0x) | 16.02 (2.3x) |
|  | mix | 23.40 | 21.69 (1.1x) | 20.28 (1.2x) | 17.05 (1.4x) | 20.26 (1.2x) | 24.63 (1.0x) | 18.65 (1.3x) | 19.76 (1.2x) | 17.38 (1.3x) | **16.35 (1.4x)** |
|  | mix batch | 20.55 | 22.04 (0.9x) | 20.93 (1.0x) | **14.64 (1.4x)** | 18.62 (1.1x) | 25.11 (0.8x) | 18.06 (1.1x) | 19.81 (1.0x) | 18.89 (1.1x) | 16.92 (1.2x) |
|  | lower_bound | 76.58 | 232 (0.3x) | 38.23 (2.0x) | **21.31 (3.6x)** | 21.56 (3.6x) | 29.73 (2.6x) | 25.91 (3.0x) | 26.85 (2.9x) | 25.46 (3.0x) | 23.71 (3.2x) |
| 2^24 (128 MB) | query | 25.92 | 26.79 (1.0x) | 27.37 (0.9x) | 21.04 (1.2x) | 15.95 (1.6x) | **13.47 (1.9x)** | 20.09 (1.3x) | 14.79 (1.8x) | 19.27 (1.3x) | 18.57 (1.4x) |
|  | query batch | 26.27 | 26.89 (1.0x) | 16.54 (1.6x) | 6.67 (3.9x) | 5.33 (4.9x) | **4.64 (5.7x)** | 6.00 (4.4x) | 4.67 (5.6x) | 5.65 (4.6x) | 5.10 (5.2x) |
|  | query latency | 132 | 133 (1.0x) | 124 (1.1x) | 109 (1.2x) | 104 (1.3x) | 101 (1.3x) | 104 (1.3x) | **94.99 (1.4x)** | 99.38 (1.3x) | 95.33 (1.4x) |
|  | update | 45.43 | 47.52 (1.0x) | **30.67 (1.5x)** | 38.66 (1.2x) | 59.17 (0.8x) | 85.04 (0.5x) | 45.20 (1.0x) | 54.53 (0.8x) | 37.80 (1.2x) | 42.45 (1.1x) |
|  | update batch | 47.59 | 45.56 (1.0x) | 23.01 (2.1x) | **13.48 (3.5x)** | 20.88 (2.3x) | 32.39 (1.5x) | 16.87 (2.8x) | 22.33 (2.1x) | 15.63 (3.0x) | 17.48 (2.7x) |
|  | mix | 34.60 | 34.86 (1.0x) | 33.47 (1.0x) | 32.71 (1.1x) | 39.59 (0.9x) | 51.37 (0.7x) | 32.87 (1.1x) | 35.76 (1.0x) | **29.92 (1.2x)** | 30.04 (1.2x) |
|  | mix batch | 33.94 | 34.50 (1.0x) | 25.02 (1.4x) | **13.64 (2.5x)** | 17.53 (1.9x) | 25.28 (1.3x) | 15.27 (2.2x) | 17.75 (1.9x) | 14.61 (2.3x) | 15.81 (2.1x) |
|  | lower_bound | 314 | 890 (0.4x) | 202 (1.6x) | 45.49 (6.9x) | 50.87 (6.2x) | 84.85 (3.7x) | 42.81 (7.3x) | 55.68 (5.6x) | **38.83 (8.1x)** | 43.52 (7.2x) |

Plain array (n = 2^10 only): query 39.0, update **0.57**, mix 25.2,
lower_bound 0.70 — it only wins when queries are rare. The `fenwick` crate
(`Vec<Wrapping<i64>>`, 0-based iterator paths) matches the textbook tree; its
`lower_bound` column is a binary search over prefix sums (the crate has no
search). The baselines have no prefetch hook, so their batch columns are the
single-op loop.

Rule of thumb:

- **Queries**: `WideTree<32>` (or `NarrowTree<32, 16>` at half the memory):
  9.6x at 2^10, 7x at 2^16, 5.5x at 2^20; at 2^24 1.9x single and **5.7x
  batched**.
- **Updates / mixed**: `WideTree<8>` for any `i64`, `NarrowTree<16, 8>` when
  every 16-element block sum fits in `i32`: updates 1.7–1.9x (2^10),
  1.5–1.7x (2^16), 2.1–2.4x (2^20), 1.2x single / **3.0–3.5x batched** (2^24);
  50/50 mix 1.6x in cache, 1.4x at 2^20, 2.5x batched at 2^24.
- **lower_bound**: `NarrowTree<16, 8>` / `WideTree<8>`: 1.8x (2^10), 1.5x
  (2^16), 3.0–3.6x (2^20), **8.1x** (2^24; the Fenwick descent is a chain of
  24 dependent DRAM loads, the wide descent 6–8 mostly cached ones).
- **Fenwick-compatible drop-in** (same layout, any `i64`): `HoleFenwick<8>`:
  updates 2.1x at 2^20 and 1.5x / 2.1x batched at 2^24, lower_bound 1.6–2x,
  queries unchanged, for 0.4 % memory. Below 2^20 it is 0–10 % slower
  (lower_bound 25–30 %).
- At 2^24 (DRAM) the single-op loop is bound by memory-level parallelism and
  page walks: the batched drivers' explicit prefetch is worth 2.4–3.4x on the
  wide trees and 1.3–1.7x on the holed Fenwick.

## Memory (bytes per element)

| n | Fenwick / crate | hole4 | hole8 | hole12 | wide8 | wide16 | wide32 | wide16x8 | narrow (32×16) | narrow16x8 | narrow32x8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2^10 | 8.008 | 8.508 | 8.039 | 8.008 | 9.250 | 8.625 | 8.250 | 8.625 | 4.375 | 4.625 | 4.375 |
| 2^24 | 8.000 | 8.500 | 8.031 | 8.002 | 9.143 | 8.533 | 8.258 | 8.571 | 4.267 | 4.571 | 4.286 |

- `WideTree<L, U>`: leaves `8·⌈n/L⌉·L` bytes plus upper layers
  `≈ 8n/L · (1 + 1/U + …)`; the `i64` tree costs 3–14 % more than Fenwick.
- `NarrowTree<L, U>`: leaves are `i32` (`4n` bytes), upper layers `i64`:
  **47 % less memory than Fenwick** (4.27 vs 8.00 B/el) while being faster.
- `HoleFenwick<S>`: `n / 2^S` extra slots.

## Design

- **Fenwick** (baseline): 1-indexed `Vec<i64>`, `k &= k - 1` query,
  `k += lowbit(k)` update, O(n) build, classic power-of-two descent for
  `lower_bound`.
- **HoleFenwick<S>** (algorithmica's "holes"): entry `k` stored at
  `k + (k >> S)`. The batched drivers prefetch the first 8 nodes of the
  operation's path 32 operations ahead (the later, high-lowbit nodes are hot),
  only when the tree exceeds the 16 MB L2.
- **WideTree<L, U>** (algorithmica's "wide segment tree"): leaf blocks of `L`
  lanes hold *inclusive* prefix sums within the block; upper nodes of `U`
  lanes hold *exclusive* prefix sums of their children's totals. So
  `prefix_sum(k) = leaf[k-1] + Σ_h upper_h[(k-1) >> shift_h]`: one load per
  layer, all addresses known from `k` (no dependency chain), `k = 0` handled by
  a select. Update: one masked add per layer, `node[l] += x & mask[l]` where
  the mask is a sliding 128-entry window (`MASKS[64-p..][..B]`, 1 KB) instead
  of algorithmica's `B×B` table; LLVM emits 2-lane NEON `and`+`add` per 16 B.
  Nodes are 128 B-aligned. Padding lanes hold block totals, which lets
  `lower_bound` descend with "count lanes `< rem`" per node without bounds
  checks once `target <= total` (tracked in a field) is established.
- **NarrowTree<L, U>**: same, leaves are `i32` storing the in-block inclusive
  sum modulo 2^32, upper layers exact wrapping `i64`. Exact iff every in-block
  partial sum (≤ `L` consecutive elements from a multiple of `L`) lies in
  `i32` at query time — e.g. counters, frequency tables (the typical
  Fenwick use). Deltas themselves may be any `i64` (only the sum matters).
  Violations give wrong sums, never UB. Tested at `i32::MIN`/`MAX` in-block
  sums with totals far beyond `i32`.
- **Batched API** (the S+tree tactic): `prefix_sum_batch`, `add_batch`,
  `apply_batch` keep program order and results; each structure exposes
  `prefetch_sum` / `prefetch_add` hooks that touch only "cold" layers
  (> 4 MiB for wide trees; for updates every line of the node, `prfm pstl1keep`).
- `unsafe` is limited to unchecked node/lane addressing in the wide trees
  (each with a SAFETY argument from the layout) and the `prfm` / `prefetcht0`
  hints. Portable: x86_64 uses `prefetcht0`, other targets no-op; the lane
  loops are plain Rust that LLVM vectorises on any target.

## What worked / what failed (all measured on M4)

Rows other than the first come from exploratory round-robin runs (same
method, different load), so compare numbers within a row only.

| Idea | Result |
|---|---|
| Wide tree, one load per layer | Biggest query win: 6–9.6x in cache, 3.8–5.5x at 2^20, 5.7x batched at 2^24. |
| Larger nodes for queries (B = 8 → 16 → 32) | Queries keep improving (2^24 single 21.0 → 16.0 → 13.5 ns) since layers drop 8 → 6 → 5. |
| Larger nodes for updates | **Fails**: update cost is linear in lanes (B/2 NEON RMWs per layer): 2^16 update 11.3 (B=8) → 15.1 (16) → 32.7 ns (32). Algorithmica's 4x update gain was for 32-bit lanes in 64 B nodes. |
| Mixed widths (`L` leaf, `U` upper) | `16×8` good for updates/lower_bound; `8×16`, `32×8`, `32×16` never best (2^24 batch update 17.1, 16.7, 19.6 vs 11.9 for wide8). |
| `i32` leaves (`NarrowTree`) | Halves memory **and** speeds up: 32 leaves per 128 B line shrink the upper layers 2x. `narrow16x8` is best on update/mix/lower_bound at 2^10–2^16 and lower_bound at 2^24, within 20 % of `wide8` elsewhere. `64×16` fails: lower_bound 159 ns at 2^24 (64-lane `i32 → i64` compare loop). |
| Fenwick holes, `S` sweep 4/6/8/10/12 | **Queries: no gain on M4** (2^24: 27.4 vs 25.9 ns; the x86 aliasing cliff does not appear). **Updates: 1.5–2.1x** at 2^20/2^24. S = 4…12 equal for updates (S = 6, 10 matched 8 in an exploratory run); S = 12 loses lower_bound at 2^20 (45.8 vs 38.2), S = 4 costs 6 % memory. |
| Hole path prefetch depth (2^24 batch) | 2: no gain; 4: query 23.4 → 22.8; 8: → 13.9 and update 42 → 19; 12: worse (17.5). Below the 16 MB L2 it costs (2^20 query_batch 11.0 → 13.3) → disabled there. |
| Batch lookahead 8 / 16 / 32 / 64 (2^24) | 32 best: wide16 query_batch 12.8 / 7.4 / 5.5 / 5.4, update_batch 22.9 / 18.2 / 19.5 / 21.5 (wide8: 19.0 / 12.6 / 12.0 / 13.5). |
| Wide prefetch threshold 128 KiB / 4 MiB / 16 MiB | 4 MiB best (5–25 % over 128 KiB at 2^20/2^24); 16 MiB skips the 2^24 wide8 leaf-parent layer: query_batch 7.1 → 15.8. |
| Batching below L2 size | Neutral for queries, slightly worse for mixes (2^10 mix 7.7 → 9.7 ns: the lookahead `match` + hook calls cost more than the hits they hide). Use single ops in cache. |
| Mask from per-lane compare vs sliding table vs copying the node to locals | Same machine code shape and speed within noise; kept the table (no peeled lane 0, simpler asm). |
| Criterion with 1e5-op passes (first attempt) | **Misleading at 2^24**: repeating the same 1e5 queries keeps their 12.8 MB of leaf lines L2-resident, so criterion reported wide32 queries at 4.3 ns vs 13 ns on fresh data. Passes are now 2^20 ops (128 MB of distinct lines). |

## Criterion cross-check

`FENWICK_LOGS=20,24 cargo bench --bench fenwick -- --warm-up-time 1
--measurement-time 3` (criterion mean ns/op, 20 samples), run at load average
3.6 → 7.0 while the edit-distance benches were running. Absolute numbers are
1.5–5x above the round-robin minima and the Fenwick baseline was hit hardest
(2^24 update_batch 227 ns vs 48 in the main table), so read only the
direction: every wide/narrow variant matches or beats the Fenwick baseline in
every row (closest: 2^24 single query, wide8 34.3 vs 34.1), and the 2^24
batched rows keep 2–10x gaps. An earlier criterion run at
load ≈ 3 (1e5-op passes, before the methodology fix in the table above) gave 2^20 query
Fenwick 9.8 / wide16 3.7 / wide32 3.3 / narrow 3.0 ns and update Fenwick 24.1
/ hole8 17.6 / wide8 10.1 ns, matching the main table's ratios.

| n | mode | Fenwick | hole8 | wide8 | wide32 | narrow16x8 |
|---|---|---|---|---|---|---|
| 2^20 | query | 20.4 | 19.8 | 5.5 | 2.4 | 4.3 |
| 2^20 | update | 40.2 | 27.9 | 20.3 | 31.6 | 32.1 |
| 2^20 | update batch | 42.7 | 24.9 | 17.5 | 33.7 | 19.7 |
| 2^20 | mix batch | 34 | 28.5 | 16.9 | 22.8 | 16.8 |
| 2^20 | lower bound | 152.5 | 98.7 | 30.2 | 30.9 | 65.2 |
| 2^24 | query | 34.1 | 59.6 | 34.3 | 16.3 | 23 |
| 2^24 | update | 139.5 | 53.5 | 55.7 | 115.3 | 40.3 |
| 2^24 | update batch | 226.5 | 48 | 30.7 | 65.9 | 21.2 |
| 2^24 | mix batch | 103.9 | 50.2 | 25.4 | 41.4 | 19.5 |
| 2^24 | lower bound | 770.6 | 610.7 | 92.2 | 146.6 | 66.8 |

## Next ideas

- Sort or radix-bucket a batch of updates by leaf block before applying (adds
  commute): turns random RMWs into sequential ones and merges same-block
  deltas; queries in a batch can be answered against the sorted update log.
- `i16`/`i8` leaves with algorithmica's buffered-overflow counter (spill into
  the `i32`/`i64` parent every 127 updates) for ±1 counter workloads: 64-lane
  leaves, ~2.2 B/el.
- Suffix-only updates (start the masked add at vector `p/2` via a jump table)
  to halve update work in 128 B nodes; costs one indirect branch per layer.
- TLB: dependent latency at 2^24 is ~100 ns for every variant (DRAM + page
  walk); 16 KB pages cover only 8 K pages of the 128 MB tree. Superpages or
  packing the hot upper layers at the front of one allocation.
- x86_64 (Core Ultra 9 275HX, 64 B lines): wide16 = 2 lines per node, so
  `16×8` / `narrow16x8` (64 B nodes) should win more; the classic Fenwick
  aliasing cliff should reappear there and make the holes pay off for queries.
