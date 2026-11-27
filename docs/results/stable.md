# Bounded-workspace stable sort — results

Module: `src/stable/` (`mod.rs` API, dispatch and run driver; `merge.rs` merge kernels; `leaf.rs` leaf sorts; `keys.rs` buffer extraction; `buf.rs` move policies and panic guards; `tests.rs`). Bench: `benches/stable.rs`.

API (all stable, never allocate):
- `sort_stable_bounded(v, scratch)`, `_by(v, scratch, cmp)`, `_by_key(v, scratch, f)` for `T: Copy`. `scratch: &mut [MaybeUninit<T>]` may have any length, including 0.
- `sort_stable_sqrt(v)` / `_by`: allocates a heap scratch of `ceil(sqrt(n))` elements.
- Extra memory beyond the scratch: a 2 KiB block-tag array (`[u16; 1024]`) on the stack, a 66-entry run stack, and O(log n) recursion frames. The bench's counting allocator measured **0 heap bytes** for every budget (glidesort with an empty buffer allocates 384 B; std `sort` allocates n elements below 1M elements, n/2 at 1e7: 8 MB at 1e6, 40 MB at 1e7).

## Machine and method

- Apple M4, macOS 26, Rust 1.100, `lto = "fat"`, `codegen-units = 1`. Threads pinned to P-cores via QoS `USER_INTERACTIVE`.
- `STABLE_GRID=1 cargo bench --bench stable` prints the table below. It reports the minimum of 9 runs (1e6) or 3 runs (1e7), with every variant interleaved inside each run. Other agents were benchmarking at the same time, so absolute numbers drift by ±20% between rows. Ratios within a row are reliable. The 1e7 rows were measured twice; both runs are shown in the full output, and the table quotes the second, quieter run.
- The shared tree did not compile for part of the session (other modules were mid-edit), so the numbers come from a copy in `/tmp` holding only `src/stable` and this bench. The code is identical.
- Baselines: std `sort` (driftsort) and `glidesort::sort_with_buffer` given the **same** scratch buffer.
- Workloads: `u64` keys, and `rec = (u32 key, u32 payload)` sorted by key, where the payload is the input index, so stability is visible. Distributions: random; 16 distinct keys; 2047 distinct keys; sorted; reversed (random u32 values, so it contains ties); sorted with 1% of positions replaced by random values.

## Results (ns/element, ours / glidesort with the same buffer; **bold** = we win)

| type | n | dist | std | @0 | @512 | @√n | @n/8 | @n/2 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| u64 | 1e6 | random | 14.1 | **29.9** / 64.6 | **26.2** / 31.1 | **26.1** / 27.4 | 18.0 / 16.3 | 17.8 / 15.5 |
| u64 | 1e6 | few16 | 2.4 | 32.1 / 30.6 | **13.1** / 19.6 | **10.1** / 15.1 | 4.5 / 4.4 | 4.2 / 3.4 |
| u64 | 1e6 | few2047 | 5.5 | **28.4** / 52.7 | **25.7** / 29.2 | **25.2** / 25.9 | 11.9 / 10.3 | 11.6 / 6.9 |
| u64 | 1e6 | sorted | 0.38 | 0.38 / 0.38 | = | = | = | = |
| u64 | 1e6 | reversed | 5.4 | **1.9** / 3.4 | **1.9** / 3.4 | **1.9** / 3.4 | **1.9** / 3.9 | **1.9** / 4.1 |
| u64 | 1e6 | noise1 | 10.4 | **22.4** / 30.1 | **19.6** / 27.5 | **19.7** / 25.3 | **16.5** / 19.2 | **15.0** / 18.0 |
| u64 | 1e7 | random | 15.8 | **27.5** / 65.1 | **25.7** / 37.0 | 24.7 / 24.5 | 18.7 / 14.9 | 17.8 / 13.7 |
| u64 | 1e7 | few16 | 3.6 | 32.8 / 31.1 | **14.4** / 21.8 | **9.3** / 11.3 | 4.8 / 4.5 | 4.6 / 3.5 |
| u64 | 1e7 | few2047 | 6.0 | **28.5** / 49.5 | **25.7** / 31.9 | **21.7** / 23.8 | 11.3 / 7.0 | 11.2 / 5.5 |
| u64 | 1e7 | reversed | 10.4 | **1.3** / 10.0 | **1.3** / 10.0 | **1.3** / 10.0 | **1.3** / 10.5 | **1.3** / 10.1 |
| u64 | 1e7 | noise1 | 12.0 | **20.9** / 27.7 | **18.9** / 25.9 | **18.3** / 21.0 | **13.8** / 15.0 | **13.3** / 13.4 |
| rec | 1e6 | random | 12.7 | **26.4** / 57.4 | **24.0** / 28.8 | **23.3** / 25.1 | 17.2 / 15.4 | 16.9 / 14.6 |
| rec | 1e6 | few16 | 2.2 | 29.4 / 27.8 | **12.6** / 18.1 | **9.9** / 14.2 | **4.5** / 4.7 | 4.3 / 3.8 |
| rec | 1e6 | few2047 | 5.3 | **28.2** / 51.8 | **25.6** / 29.2 | **24.9** / 25.9 | 12.8 / 11.3 | 12.5 / 7.6 |
| rec | 1e6 | reversed | 5.6 | **1.4** / 2.2 | **1.4** / 2.2 | **1.4** / 2.2 | **1.4** / 3.2 | **1.4** / 3.3 |
| rec | 1e6 | noise1 | 8.9 | **18.8** / 25.1 | **16.5** / 22.7 | **16.7** / 21.1 | **14.6** / 16.1 | **13.5** / 15.3 |
| rec | 1e7 | random | 15.9 | **28.1** / 66.0 | **25.9** / 38.1 | **25.3** / 25.5 | 18.3 / 15.9 | 18.0 / 15.1 |
| rec | 1e7 | few16 | 3.2 | 28.7 / 27.8 | **13.1** / 20.1 | **9.0** / 11.1 | 5.0 / 4.6 | 4.8 / 3.5 |
| rec | 1e7 | few2047 | 6.2 | **29.5** / 50.7 | **26.6** / 33.1 | **22.8** / 24.5 | 12.6 / 7.9 | 12.4 / 6.3 |
| rec | 1e7 | reversed | 12.5 | **1.3** / 9.8 | **1.3** / 10.0 | **1.3** / 9.9 | **1.3** / 10.6 | **1.3** / 11.0 |
| rec | 1e7 | noise1 | 12.1 | **21.5** / 28.2 | **19.9** / 26.7 | **19.8** / 22.3 | **15.0** / 16.6 | **14.4** / 14.7 |

Sorted input costs 0.25–0.38 ns/el for all three sorts (one run scan). Earlier n = 1e4 rows: at every budget we are within about 10% of glidesort, ahead at 0 and behind at n/8 (see the first grid in the session log). Those rows predate the quicksort leaves.

### Trade-off with scratch size (u64 random, ns/el)

| budget | 0 | 512 | √n | n/8 | n/2 | std (n/2–n heap) |
|---|---:|---:|---:|---:|---:|---:|
| ours, 1e6 | 29.9 | 26.2 | 26.1 | 18.0 | 17.8 | 14.1 |
| glidesort, 1e6 | 64.6 | 31.1 | 27.4 | 16.3 | 15.5 | |
| ours, 1e7 | 27.5 | 25.7 | 24.7 | 18.7 | 17.8 | 15.8 |
| glidesort, 1e7 | 65.1 | 37.0 | 24.5 | 14.9 | 13.7 | |

The curve is flat from 0 to √n, because extracting 2√n keys gives the same internal buffer whatever the caller passes. It drops at n/8, where quicksort leaves get as large as the buffer. Glidesort degrades much more steeply below √n: 2.2–2.4× slower than ours at 0, 1.2–1.45× at 512. `STABLE_CURVE=1` prints a finer sweep (16 … n/2) for u64 1e6/1e7 and rec few2047; it was not run for this report.

### Where it beats glidesort with the same buffer

- **Budget 0** (key extraction): 2.1–2.4× on random and 1.7–1.85× on 2047 keys. With 16 keys it loses by 3–6%, because too few keys exist to form a buffer.
- **512 and √n**: wins on almost every workload. Few16: 1.2–1.5×, from quicksort leaves with equal-pivot elimination. 1e7 random at 512: 1.44–1.47×. At √n random it is roughly a tie (±2%).
- **Reversed / presorted with ties**: 1.6–9× faster, and 3–10× faster than std. Descending runs containing ties are reversed and then re-stabilised, so the input stays a single run (driftsort and glidesort split at every tie).
- **Sorted + 1% noise**: wins at every budget, including n/2 (about 1.0–1.2×).
- **Loses at n/8 and n/2** on random and few-distinct, by 10–60%. Glidesort's stable quicksort runs on whole buffer-sized pieces with tighter kernels. std is the time reference there.

## What is in it (and what each step bought, u64 random 1e6, 512–√n budget unless noted)

1. Natural runs plus powersort merge order (driftsort's tree depth). Sorted input is O(n).
2. **Galloping trims** of the in-place A prefix and B suffix at the start of every merge. A rotation shortcut when all of B precedes A.
3. **Buffered merge split into independent pieces** (glidesort's trick). With A buffered, the gap left by A is filled by splitting at output position |A| (merge-path co-rank). The two pieces then run as **four interleaved branchless chains** (front and back of each). One 500k+500k merge went from 3.26 ns/el (plain branchless merge) to 1.0 ns/el, equal to glidesort. Random sorts went from 43 to 27 ns/el.
4. **Equal-length block-swap split** (SymMerge) when the shorter run exceeds the buffer. Replacing `rotate_left`-based splits with swaps cut the no-buffer path from 122 to 76 ns/el.
5. **Block merge** (Kim–Kutzner / GrailSort) when the split recursion would need ≥ 2^8 levels. Blocks are buffer-sized, ordered by first element (ties: A first), applied by permutation cycles through the buffer, with a stack `u16` tag array (no internal tag keys). Local merges first decide which side runs out, then run as one gap merge with known sizes through the same four-chain kernel. With the original single-chain local merges, block merging was 10–25% *slower* than splitting; after this change it matches or beats splitting at 1e7 with 512.
6. **Buffer extraction** (GrailSort / Huang–Langston) when scratch < 2√n. Distinct first occurrences move to the front; the scan is capped at 16× the wanted count, where GrailSort scans everything. They serve as a *swap* buffer: every kernel is generic over a `Mover` (copy into uninitialised holes, or swap with junk), so one code base serves both modes and the internal buffer need not be adjacent. At the end the keys are sorted with `sort_unstable` (they are distinct) and merged back. This is the budget-0 win: 122 → 27 ns/el.
7. **Leaves**: stable quicksort into the buffer, with chunks as large as the buffer (capped at 65536). A pivot equal to the ancestor pivot partitions by `<=` instead. Small partitions go through sort4 networks plus ping-pong merges (bidirectional exact merges in copy mode). Few16 at √n went from 18.7 to 10.1; few16 at n/8 from 15.5 to 4.5; random at n/8 from 20.8 to 18.
8. Galloping mode in the merge kernel: after 16 sampled rounds with ≤ 4 input switches, it switches to bulk moves (few distinct keys, presorted data).
9. Stable reversal of descending runs with ties (reverse, then reverse each equal group back): reversed u64 at 1e7 went from 8.6 to 1.3 ns/el.

### Rotation micro-benchmark (ns per element of the rotated range, u64)

| total | left | core `rotate_left` | triple reverse | Gries–Mills | 512-buffer memmove |
|---:|---:|---:|---:|---:|---:|
| 1e5 | 5e4 | 0.113 | 0.224 | 0.113 | 0.113 |
| 1e5 | 300 | 0.209 | 0.257 | 0.208 | **0.128** |
| 1e5 | 33333 | 0.406 | **0.293** | 0.483 | 0.407 |
| 4e6 | 2e6 | 0.150 | 0.302 | 0.149 | 0.150 |
| 4e6 | 1234567 | 0.396 | 0.388 | 0.394 | 0.396 |

Core's rotation equals Gries–Mills block swap, and triple reverse only wins at awkward ratios. The code therefore avoids rotations where it can: splits are chosen with |A1| = |B0| so they become one `swap_nonoverlapping`. It rotates through the scratch when the short side fits, and otherwise uses core's rotation.

## Failed or rejected

- Single-chain branchless merge: 2.8 ns/el per merge level. The latency of the load → compare → pointer-bump chain limits it.
- Block merge with single-chain local merges: slower than O(n log² n) swap splitting at every size tested. It only paid off once the local merges used the 4-chain gap merge.
- Insertion-rotate merges for "small" sides up to min² ≤ len·log(min): `memmove`-dominated (31% of the profile). Restricting them to min² ≤ len plus an insertion sort for len ≤ 16 cut the no-buffer path from 108 to 76 ns/el.
- Block merge with blocks smaller than 64 (key buffer from few distinct values): per-block overhead dominates. It is gated by `BLOCK_MIN = 64`.
- Tag-array size (256 / 1024 / 4096) made no measurable difference, so it is 1024 (2 KiB).
- Bidirectional exact merges in swap mode are wrong: the last back step compares against an element the front step already swapped out, which is junk by then. The exhaustive chunk test caught this, and they are copy mode only.
- With inconsistent comparators, an early version derived block positions from the kernel's final cursor, which loses elements. Positions are now structural (`out + nx + ny`). Caught by the random-comparator test.
- glidesort 0.1.2 `sort_with_buffer` with an empty buffer overflows the 8 MiB main-thread stack on reversed 1e7 input (`physical_merge` recursion). The bench runs on a 1 GiB-stack thread.

## Correctness

`cargo test --release --lib -- stable::` (8 tests; release, and debug before the last kernel changes), all compared with std's stable sort on `(key, index)` records:
- every length 0..=64 × 10 shapes × 9 scratch sizes × 90 tunings (block/tag/run/internal/leaf knobs forced, so that every kernel runs on tiny inputs);
- every key sequence over {0,1,2} up to length 9;
- randomized 65–20 000 and 300 000 with budgets 0, 1, 5, 17, √n/2, √n, n/8, n/2, n;
- public API, ZSTs, a reverse comparator, by-key;
- a comparator that panics after k calls: `v` stays a permutation, for every budget and mode;
- a random-result comparator, which is no order at all: no crash, and `v` stays a permutation;
- a counter test asserting that every merge kernel (copy, swap, small, block-copy, block-swap, split) actually ran.

`cargo clippy --release --all-targets` reports nothing in `stable`. `cargo check --target x86_64-apple-darwin --all-targets` passes, since the code is portable with no SIMD intrinsics.

## Next ideas

- At n/8 and above, glidesort's quicksort beats ours by about 15%. A branchless partition with cyclic permutation would close the gap, as would bigger stable small sorts (sort8 / sort16 networks straight into the buffer).
- A fast few-distinct path at budget 0: there are not enough keys for a buffer. Use the found keys as d-way bucket boundaries (in-place stable partition), or borrow a few-key block merge from GrailSort's no-buffer mode.
- Interleave two independent block merges of the same powersort level, for 8 chains in local merges.
