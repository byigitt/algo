# cache: compact SIEVE and S3-FIFO, `u64 -> u64`

Bounded single-threaded caches (capacity in entries), `get` / `insert` plus a fused
`access` (get-or-insert, one probe). Module `algo::cache`: [`Sieve`](../../src/cache/sieve.rs),
[`S3Fifo`](../../src/cache/s3fifo.rs), index [`table.rs`](../../src/cache/table.rs), reference
models [`reference.rs`](../../src/cache/reference.rs). Bench: `benches/cache.rs`.

Machine: Apple M4 MacBook Air (fanless, so it throttles under sustained load), macOS 26.5,
Rust 1.100, `lto = "fat"`, `codegen-units = 1`. Other agents' benchmarks ran at the same time.
Every ns/op below is the **minimum of 3 stats passes** (all three are listed in the full
tables); single runs varied by up to ±40 %. Baselines: `lru` 0.19.2 (hashbrown and a doubly
linked list), `quick_cache` 0.7.0 `unsync` (its S3-FIFO-like CLOCK-Pro, default foldhash),
`sieve-cache` 1.2.0. `moka` has no unsync cache in current releases, so it is not included.
"fold hash" means the same folded-multiply hash we use, passed in as a `BuildHasher`.

## Result

| workload (cap) | ours SIEVE | `lru` (fold) | `quick_cache` | `sieve-cache` | ours S3-FIFO |
|---|---|---|---|---|---|
| Zipf 0.8 (1e5) | **0.321**, 21.3 ns | 0.249, 29.3 ns | 0.327, 23.0 ns | 0.248, 19.9 ns | **0.337**, 42.7 ns |
| Zipf 1.0 (1e5) | 0.688, 20.8 ns | 0.643, 16.3 ns | 0.693, 10.9 ns | 0.642, 11.5 ns | 0.698, 27.2 ns |
| Zipf 1.2 (1e5) | 0.929, 8.6 ns | 0.923, 7.6 ns | 0.929, 5.3 ns | 0.923, 3.8 ns | 0.929, 9.2 ns |
| loop 1.5× (1e5) | 0.000, 14.7 ns | 0.000, 26.0 ns | 0.491, 12.0 ns | 0.675, 13.6 ns | 0.400, 19.0 ns |
| Zipf 0.8 (1e6) | 0.540, **25.7 ns** | 0.498, 74.8 ns | 0.544, 34.6 ns | 0.498, 23.9 ns | 0.548, 38.3 ns |
| Zipf 1.0 (1e6) | 0.817, **16.8 ns** | 0.810, 17.6 ns | 0.817, 21.6 ns | 0.810, 14.2 ns | 0.815, 20.7 ns |
| Zipf 1.2 (1e6)\* | 0.956, 4.4 ns | 0.956, 11.4 ns | 0.956, 5.2 ns | 0.956, 4.6 ns | 0.956, 7.4 ns |
| loop 1.5× (1e6) | 0.000, 20.1 ns | 0.000, 70.6 ns | 0.500, 18.8 ns | 0.750, 12.9 ns | 0.350, 21.2 ns |
| **heap B/entry (full)** | **23.7** | 67.7–76.6 | 94.4–131.1 | 59.7–68.6 | **31.7** (ghost included) |

Cells are hit ratio and ns/op. One op is "get; on a miss insert"; our rows use `access`, and a
get+insert row in the full tables shows the same times within noise.

\* At Zipf 1.2 over 1e7 keys, the 10e6-access trace touches only 386 706 distinct keys, so the
1e6 cache never fills and never evicts. That row times the hit path only, and its B/entry
figures (61 B for us) count the preallocated capacity against 387 k entries.

- **Memory.** SIEVE takes **23.7 B/entry** against 16 B of payload: 2.9–3.2× less than `lru`,
  2.5–2.9× less than `sieve-cache`, 4–5.5× less than `quick_cache`. S3-FIFO takes 31.7 B with
  its ghost queue included.
- **Time.** At 1e6 entries our SIEVE is 2.9–3.5× faster than `lru` on miss-heavy traces and
  about equal at Zipf 1.0. At 1e5, where everything fits in L2, it is 1.1–1.3× slower than
  `lru` at Zipf 1.0–1.2. `quick_cache` is the fastest baseline at 1e5; we are 1.9× slower than
  it at Zipf 1.0 there and 1.3× faster at Zipf 0.8 / 1e6.
- **Hit ratio.** True SIEVE beats LRU by 0.006–0.072 absolute wherever the cache evicts.
  S3-FIFO beats SIEVE by 0.008–0.016 at Zipf 0.8–1.0, except Zipf 1.0 / 1e6, where SIEVE is
  0.002 ahead. S3-FIFO is the only policy of ours that keeps part of a looping scan.

## Memory

Measured with a counting `GlobalAlloc` once the cache is full (`B/entry = live heap bytes / len`):

| structure | per entry | SIEVE | S3-FIFO |
|---|---|---:|---:|
| `(key, value)` arena | 16 B | 16 | 16 |
| links: 23-bit next index + visited bit / 22 bits + 2-bit counter, packed in 3 B | 3 B | 3 | 3 |
| index: `u32` slots at load 0.85 | 4/0.85 per indexed item | 4.71 | 8.94 (1.9 c items: residents + ghost) |
| ghost ring of `u32` fingerprints (0.9 c) + live bits | 4.11 × 0.9 | – | 3.70 |
| **total, measured** | | **23.7** | **31.7** |
| `lru` 0.19 | | 67.7 (1e6) – 76.6 (1e5) | |
| `sieve-cache` 1.2 | | 59.7 – 68.6 | |
| `quick_cache` 0.7 unsync | | 94.4 – 131.1 | |
| reference S3-FIFO (`HashMap` + `VecDeque`s, exact-key ghost) | | | 85 – 136 |

## Design

- **A record arena that never moves.** An evicted slot is refilled by the insert that caused
  the eviction, so the 16 B records need no free list and no pointer fix-ups.
- **Links instead of a ring.** The task suggested an implicit ring of `u32` slot indices.
  SIEVE removes entries from the middle of its queue, wherever the hand stops, while survivors
  keep their order. A ring therefore collects holes, and they pile up without bound when the
  hand chases the head (FIFO-like phases). Compacting costs `c/slack` moves per eviction, and
  the ring needs `4·(1 + slack)` B/entry. A singly linked list does the same job in 3 B. It works
  because the hand only moves from old to new: it carries its older neighbour (`hand_older`)
  and unlinks the victim without a back pointer. The visited bit (SIEVE) or 2-bit counter
  (S3-FIFO) sits in the link's top bits.
- **24-bit links.** The links are packed 3 B each, with one trailing pad byte. Every access is
  then a single unaligned 4-byte load, or a load, merge and store. This takes SIEVE from 24.7 to
  23.7 B/entry. The cost is a capacity limit of `2^23 − 1` (SIEVE) and `2^22 − 1` (S3-FIFO).
- **Index: bucketized partial-key cuckoo.** Buckets are 16 `u32` slots (64 B), and a slot is
  `[tag | alt | idx+1]`. Bucket 1 comes from the top bits of a 32-bit fingerprint. Bucket 2 is
  bucket 1 plus an offset hashed from the tag alone. An `alt` bit replaces the cuckoo-filter XOR
  trick, so the bucket count need not be a power of two. This lets a kick move an entry without
  reading its key. A lookup is one NEON compare of `(tag, alt)` across 16 lanes per bucket
  (nibble mask via `shrn`; SSE2 on x86_64). Delete clears one slot. Insert takes the first free
  slot in bucket 1, then bucket 2; if both are full, a random walk of kicks runs. If the walk
  fails, the index is rebuilt with more buckets. That is tested with a 1-bucket table and was
  never seen at load 0.85.
- **Ghost in the same index.** The S3-FIFO ghost is a ring of 32-bit fingerprints (no keys). Its
  slots are indexed as `idx = cap + g` in the same table, so one probe on a miss answers both
  "resident?" and "ghost?". The ring holds the full fingerprint, so a ghost match compares all
  32 bits, not only the tag.
- **Saturation skip.** A hit does not store when the visited bit is already set or the counter
  is already 3. Single-threaded, this made no measurable difference (hot hits 9.3 vs 9.4 ns with
  an unconditional store). We kept it because it avoids dirtying lines.

### S3-FIFO semantics

The cache follows the authors' libCacheSim `S3FIFO.c`: small queue `⌊c/10⌋`, main queue
`c − ⌊c/10⌋`, ghost `⌊0.9 c⌋`, move-to-main threshold 2, counter capped at 3, objects moved to
the main queue restart at 0. It evicts from the main queue when `M > c − s` or `S = 0`. Before
the first eviction, inserts overflow into M. Three deliberate differences, all mirrored in the
reference model:

1. The ghost is a window over the last `⌊0.9 c⌋` ghost insertions. libCacheSim keeps a count of
   live entries instead. A ghost hit leaves a dead ring slot instead of shrinking the FIFO.
2. The ghost is consulted only on a miss. libCacheSim also removes a matching ghost entry when a
   key hits in M; that can only happen through a fingerprint collision.
3. Ghost identity is the 32-bit fingerprint. Inserting a fingerprint that is already there does
   nothing, as libCacheSim's `ghost->get` does. An exact-key-ghost reference gives **identical
   hit ratios to 4 decimals on all 8 workloads** (see the full tables).

## Correctness

`cargo test --release --lib -- cache::` runs 6 tests.

- Ours vs `RefSieve` (`HashMap` plus a doubly linked list, written straight from the NSDI'24
  pseudocode) and vs `RefS3Fifo` (`HashMap` plus `VecDeque`s):
  - every `access` / `get` result is compared;
  - the full queue order with visited bits / counters, and the ghost contents, are compared
    every 997 ops and at the end;
  - capacities 1–4096, key universes 0.5–8× capacity, skewed random traces of 30 k ops mixing
    `access`, `get` and `insert` (updates).
- The same comparison on traces built from 16 pairs of keys with **colliding 32-bit
  fingerprints** (found by a birthday search), at capacities 2–40. This covers ghost/resident
  collisions and same-tag candidates.
- The same comparison with a forced 1-bucket index, so kick walks fail and rebuilds run
  repeatedly.
- On the 1.5× loop, SIEVE gets 0 hits (no hit ever sets a visited bit, so it is FIFO) and
  S3-FIFO keeps more than 25 % of accesses.
- A memory check: SIEVE < 24 and S3-FIFO < 32 B/entry at 1e5.
- The SSE2 path was run as well: the same 6 tests pass on an Intel Core Ultra 9 275HX
  (x86_64-pc-windows-gnu, with a local stand-in for `rand`, because `getrandom` does not build
  with that toolchain). `cargo check --target x86_64-apple-darwin --all-targets` is clean, and
  so is clippy for these files.

## What worked, what failed (in order)

| step | measurement | verdict |
|---|---|---|
| Robin Hood linear probing, `u32` buckets `[tag\|dist\|idx]`, load 0.9, 20 B packed records | SIEVE 129–152 ns/op on Zipf 0.8 / loop at 1e5 (`lru` 29–33). At load 0.9 the clusters are ~100 buckets, and each delete+insert of a full cache walks them. | rejected |
| Bucketized cuckoo, first fit, kicks re-hash the victim's key from the arena, load 0.95 | 3.6–4.3× faster than RH (35 ns/op), but 388 k kick steps per 308 k inserts (Zipf 1.2 / 1e5); each step costs a random record read | replaced |
| Partial-key cuckoo (`alt` bit, offset from tag) | kicks touch only the table | kept |
| Two-choice balanced placement vs first fit (load 0.85, Zipf 1.2 / 1e5; hot hits / fresh misses) | balanced 7.4 / 22.5 ns, first fit 4.8 / 15.7 ns: bucket 1 holds most keys, so most hits read one line | first fit |
| NEON 16-lane tag compare vs scalar loop | small gain on its own (noise-level); necessary once buckets are 16 wide | kept |
| 20 B packed `(key, value, link)` records → separate 16 B kv and links | not isolated (changed together with the table); lets the hand walk a 3–4 B/entry array | kept |
| `u32` → 24-bit links | 24.7 → 23.7 B/entry, no measurable time change | kept |
| Load-factor sweep (table below) | above 0.85, kick walks and bucket-2 entries grow quickly | 0.85 |
| Prefetch bucket 2 at the start of every lookup | seq 25.7 vs 27.4 ns (Zipf 0.8 / 1e6), 15.9 vs 18.8 ns (Zipf 1.0 / 1e6) | kept |
| Branch-free first candidate (select bucket 1's or bucket 2's first match, both masks always computed) | SIEVE / `lru` ratio with the select vs with the branch, 2 interleaved runs: 1e5 Zipf 1.0–1.2: 0.79–1.09 vs 1.02–1.27; 1e6 Zipf 1.0: 0.93–0.97 vs 0.65–0.68; 1e6 Zipf 0.8: 0.29–0.32 vs 0.36–0.37. S3-FIFO / `lru`: 1.53–1.90 vs 1.18–1.25 (Zipf 1.2 / 1e5), 1.41–1.57 vs 0.85–0.86 (Zipf 1.0 / 1e6) | reverted: bucket 2's load lands on every hit's critical path |
| **Batched lookups with prefetch**: buckets of key `i+8` | SIEVE seq 25.9 vs batch 29.0 ns (Zipf 0.8 / 1e6), 16.2 vs 18.1 ns (Zipf 1.0) | **removed** |
| Two-stage batch: buckets at `i+16`, record and link of the first tag match at `i+8` | 26.1 vs 29.8, 16.9 vs 18.9 ns | removed |
| Prefetch the next eviction victim (SIEVE hand target; S3 queue tails; next overwritten ghost slot's buckets) | SIEVE fresh misses 23.6–25.7 vs 26.4 ns (1e6), S3-FIFO ±1 ns: within noise | removed |

Batching lost because M4's out-of-order window already overlaps consecutive independent
lookups. The extra fingerprint and bucket math per key (~2–3 ns) costs more than the latency
it hides. The batch API is gone: it was a slower duplicate of `access`.

Load-factor sweep, final code, min of 5 rounds. Hot = the 2000 hottest keys after a Zipf 0.8
warm-up (all hits). Fresh = keys never seen before (every op evicts).

| load | SIEVE B/entry | 1e5 hot / fresh ns | 1e6 hot / fresh ns | S3-FIFO B/entry | 1e5 hot / fresh | 1e6 hot / fresh |
|---:|---:|---:|---:|---:|---:|---:|
| 0.95 | 23.2 | 9.7 / 34.8 | 8.7 / 44.2 | 30.7 | 10.3 / 61.7 | 4.8 / 55.4 |
| 0.90 | 23.4 | 10.2 / 22.7 | 5.5 / 28.8 | 31.2 | 10.9 / 47.6 | 4.6 / 45.7 |
| **0.85** | **23.7** | 9.7 / 17.2 | 4.5 / 24.8 | **31.7** | 9.0 / 43.3 | 4.8 / 44.9 |
| 0.80 | 24.0 | 7.5 / 15.7 | 4.4 / 22.6 | 32.2 | 6.9 / 41.2 | 4.9 / 44.0 |
| 0.70 | 24.7 | 4.6 / 14.1 | 4.3 / 19.7 | 33.6 | 4.9 / 41.2 | 4.8 / 44.5 |
| `lru` (fold) | 67.7–76.6 | 4.6 / 34.8 | 5.1 / 126.1 | | | |

At 1e5, hot hits get slower above load 0.7. About a third of keys then sit in bucket 2, which
is random per key, so the bucket-1 branch mispredicts. That branch is the cost of the
"branch-free first candidate" trade-off above. 0.85 is the highest load that stays under
24 B/entry with 1e6 hits at or below `lru`.

## Findings

- **`sieve-cache` 1.2.0 does not implement SIEVE.** It stores nodes in a `Vec` and evicts with
  `swap_remove`. That moves the *newest* node into the victim's slot, which is exactly where the
  hand looks next. Newly inserted objects are therefore the next candidates instead of the
  oldest unvisited ones. Its hit ratio matches LRU, not SIEVE (Zipf 0.8 / 1e5: 0.248 vs SIEVE
  0.321), and it gets 0.675–0.75 on the loop trace, where true SIEVE is FIFO and gets 0. Its
  speed comes from scanning a contiguous array; the semantics are wrong.
- SIEVE on a cyclic scan larger than the cache gets exactly 0 hits, the same as LRU. The scan
  resistance claimed for SIEVE needs some reuse to set visited bits. S3-FIFO's ghost sends the
  second lap into M and keeps 35–40 %.
- A 32-bit fingerprint ghost costs nothing measurable in hit ratio against an exact-key ghost
  on these traces.

## Caveats

- The ns/op figures are noisy: a fanless M4 shared with concurrent benchmarks. The minimum of
  3 passes is reported. Most differences of 1.3× or more keep their sign in every pass, but not
  all: `quick_cache` ranged from 23 to 49 ns at Zipf 0.8 / 1e5 and once came out slower than our
  S3-FIFO. Small differences (for example SIEVE vs `lru` at Zipf 1.0 / 1e6) flip between passes. Criterion short runs
  (`-- --warm-up-time 1 --measurement-time 3`) were noisier still and disagreed in places:
  Zipf 1.0 / 1e6 gave ours SIEVE 70 ms, S3-FIFO 46 ms and `lru` 81 ms per 4e6 ops, so S3-FIFO
  came out ahead of SIEVE there, the opposite of the stats passes.
- Zipf 1.2 / 1e6 never fills the cache (see above).
- The capacity limits come from the 24-bit links: SIEVE `< 2^23 − 1`, S3-FIFO `< 2^22 − 1`
  entries. The index also needs `idx` plus a tag in 32 bits; at 8 M entries the tag shrinks to
  7 bits.

## Next ideas

- Remove the S3-FIFO overwritten-ghost unindex (one random bucket per S eviction) with lazy
  deletion. A slot pointing at ghost `g` is stale unless `ghost[g]` still hashes to that
  bucket and tag; reclaim stale slots when a bucket is full.
- Hold bucket 1 at a lower load than bucket 2 (for example, kick into bucket 2 before bucket 1
  overflows), so the 1e5 hit path stays one line without the select's critical-path cost.
- A two-bucket "mini table" of 8 slots per 32 B half-line, for caches that fit in L2.

## Full tables (3 stats passes; ns/op = best, all runs listed)

Warm-up 2e6 accesses (1e5) / 6e6 (1e6), then 2e6 / 4e6 measured accesses. B/entry = live
heap bytes after warm-up / len. The exact-key reference row reports hit ratio only.

#### zipf0.8/cap1e5

| cache | hit ratio | ns/op (min of 3) | ns/op runs | B/entry |
|---|---:|---:|---|---:|
| `lru` (SipHash) | 0.2487 | 28.3 | 42.6 / 28.3 / 31.7 | 76.6 |
| `lru` (fold hash) | 0.2487 | 29.3 | 44.8 / 29.6 / 29.3 | 76.6 |
| `quick_cache` unsync | 0.3268 | 23.0 | 48.6 / 23.0 / 47.3 | 131.1 |
| `sieve-cache` (fold hash) | 0.2482 | 19.9 | 27.9 / 19.9 / 27.0 | 68.6 |
| **ours SIEVE** get+insert | 0.3209 | 20.6 | 26.7 / 20.6 / 24.0 | 23.7 |
| **ours SIEVE** access | 0.3209 | 21.3 | 25.9 / 21.3 / 24.2 | 23.7 |
| **ours S3-FIFO** access | 0.3368 | 42.7 | 46.4 / 45.1 / 42.7 | 31.7 |
| ref S3-FIFO, exact-key ghost | 0.3368 | – | – | – |

#### zipf1.0/cap1e5

| cache | hit ratio | ns/op (min of 3) | ns/op runs | B/entry |
|---|---:|---:|---|---:|
| `lru` (SipHash) | 0.6428 | 16.2 | 21.7 / 18.1 / 16.2 | 76.6 |
| `lru` (fold hash) | 0.6428 | 16.3 | 22.5 / 17.9 / 16.3 | 76.6 |
| `quick_cache` unsync | 0.6927 | 10.9 | 13.0 / 12.1 / 10.9 | 131.1 |
| `sieve-cache` (fold hash) | 0.6424 | 11.5 | 12.2 / 11.6 / 11.5 | 68.6 |
| **ours SIEVE** get+insert | 0.6884 | 20.5 | 20.7 / 21.2 / 20.5 | 23.7 |
| **ours SIEVE** access | 0.6884 | 20.8 | 22.6 / 21.1 / 20.8 | 23.7 |
| **ours S3-FIFO** access | 0.6981 | 27.2 | 32.2 / 28.4 / 27.2 | 31.7 |
| ref S3-FIFO, exact-key ghost | 0.6981 | – | – | – |

#### zipf1.2/cap1e5

| cache | hit ratio | ns/op (min of 3) | ns/op runs | B/entry |
|---|---:|---:|---|---:|
| `lru` (SipHash) | 0.9230 | 7.8 | 12.2 / 11.6 / 7.8 | 76.6 |
| `lru` (fold hash) | 0.9230 | 7.6 | 10.9 / 10.3 / 7.6 | 76.6 |
| `quick_cache` unsync | 0.9287 | 5.3 | 7.7 / 6.6 / 5.3 | 118.0 |
| `sieve-cache` (fold hash) | 0.9231 | 3.8 | 5.3 / 4.6 / 3.8 | 46.3 |
| **ours SIEVE** get+insert | 0.9289 | 8.4 | 11.3 / 10.3 / 8.4 | 23.7 |
| **ours SIEVE** access | 0.9289 | 8.6 | 11.6 / 10.4 / 8.6 | 23.7 |
| **ours S3-FIFO** access | 0.9287 | 9.2 | 12.7 / 11.1 / 9.2 | 31.7 |
| ref S3-FIFO, exact-key ghost | 0.9287 | – | – | – |

#### loop1.5x/cap1e5

| cache | hit ratio | ns/op (min of 3) | ns/op runs | B/entry |
|---|---:|---:|---|---:|
| `lru` (SipHash) | 0.0000 | 27.0 | 38.7 / 29.5 / 27.0 | 76.6 |
| `lru` (fold hash) | 0.0000 | 26.0 | 36.9 / 27.5 / 26.0 | 76.6 |
| `quick_cache` unsync | 0.4909 | 12.0 | 16.8 / 13.2 / 12.0 | 118.0 |
| `sieve-cache` (fold hash) | 0.6750 | 13.6 | 18.5 / 14.5 / 13.6 | 46.3 |
| **ours SIEVE** get+insert | 0.0000 | 14.7 | 21.5 / 15.8 / 14.7 | 23.7 |
| **ours SIEVE** access | 0.0000 | 14.7 | 20.8 / 15.3 / 14.7 | 23.7 |
| **ours S3-FIFO** access | 0.4000 | 19.0 | 25.5 / 19.4 / 19.0 | 31.7 |
| ref S3-FIFO, exact-key ghost | 0.4000 | – | – | – |

#### zipf0.8/cap1e6

| cache | hit ratio | ns/op (min of 3) | ns/op runs | B/entry |
|---|---:|---:|---|---:|
| `lru` (SipHash) | 0.4983 | 78.1 | 93.3 / 78.1 / 84.8 | 67.7 |
| `lru` (fold hash) | 0.4983 | 74.8 | 90.1 / 74.8 / 76.7 | 67.7 |
| `quick_cache` unsync | 0.5435 | 34.6 | 50.6 / 38.7 / 34.6 | 104.9 |
| `sieve-cache` (fold hash) | 0.4983 | 23.9 | 32.4 / 25.2 / 23.9 | 59.7 |
| **ours SIEVE** get+insert | 0.5404 | 25.5 | 35.1 / 25.5 / 34.8 | 23.7 |
| **ours SIEVE** access | 0.5404 | 25.7 | 34.9 / 25.7 / 27.4 | 23.7 |
| **ours S3-FIFO** access | 0.5482 | 38.3 | 59.3 / 42.2 / 38.3 | 31.7 |
| ref S3-FIFO, exact-key ghost | 0.5482 | – | – | – |

#### zipf1.0/cap1e6

| cache | hit ratio | ns/op (min of 3) | ns/op runs | B/entry |
|---|---:|---:|---|---:|
| `lru` (SipHash) | 0.8096 | 20.0 | 28.6 / 20.1 / 20.0 | 67.7 |
| `lru` (fold hash) | 0.8096 | 17.6 | 24.2 / 18.4 / 17.6 | 67.7 |
| `quick_cache` unsync | 0.8172 | 21.6 | 28.0 / 24.8 / 21.6 | 94.4 |
| `sieve-cache` (fold hash) | 0.8097 | 14.2 | 17.5 / 14.9 / 14.2 | 59.7 |
| **ours SIEVE** get+insert | 0.8174 | 15.2 | 23.2 / 15.2 / 19.0 | 23.7 |
| **ours SIEVE** access | 0.8174 | 16.8 | 25.8 / 16.8 / 18.2 | 23.7 |
| **ours S3-FIFO** access | 0.8153 | 20.7 | 29.2 / 20.7 / 23.2 | 31.7 |
| ref S3-FIFO, exact-key ghost | 0.8153 | – | – | – |

#### zipf1.2/cap1e6

| cache | hit ratio | ns/op (min of 3) | ns/op runs | B/entry |
|---|---:|---:|---|---:|
| `lru` (SipHash) | 0.9562 | 12.8 | 18.1 / 15.0 / 12.8 | 124.2 |
| `lru` (fold hash) | 0.9562 | 11.4 | 16.5 / 12.9 / 11.4 | 124.2 |
| `quick_cache` unsync | 0.9562 | 5.2 | 7.9 / 5.9 / 5.2 | 61.0 |
| `sieve-cache` (fold hash) | 0.9562 | 4.6 | 7.5 / 5.3 / 4.6 | 154.3 |
| **ours SIEVE** get+insert | 0.9562 | 5.0 | 7.9 / 5.7 / 5.0 | 61.3 |
| **ours SIEVE** access | 0.9562 | 4.4 | 7.7 / 5.8 / 4.4 | 61.3 |
| **ours S3-FIFO** access | 0.9562 | 7.4 | 12.7 / 8.7 / 7.4 | 81.9 |
| ref S3-FIFO, exact-key ghost | 0.9562 | – | – | – |

#### loop1.5x/cap1e6

| cache | hit ratio | ns/op (min of 3) | ns/op runs | B/entry |
|---|---:|---:|---|---:|
| `lru` (SipHash) | 0.0000 | 71.7 | 111.0 / 87.7 / 71.7 | 67.7 |
| `lru` (fold hash) | 0.0000 | 70.6 | 108.0 / 81.3 / 70.6 | 67.7 |
| `quick_cache` unsync | 0.5000 | 18.8 | 23.6 / 19.0 / 18.8 | 94.4 |
| `sieve-cache` (fold hash) | 0.7500 | 12.9 | 15.2 / 12.9 / 13.1 | 59.7 |
| **ours SIEVE** get+insert | 0.0000 | 19.6 | 21.1 / 19.6 / 20.8 | 23.7 |
| **ours SIEVE** access | 0.0000 | 20.1 | 20.4 / 20.1 / 21.6 | 23.7 |
| **ours S3-FIFO** access | 0.3500 | 21.2 | 21.2 / 24.4 / 22.6 | 31.7 |
| ref S3-FIFO, exact-key ghost | 0.3500 | – | – | – |
