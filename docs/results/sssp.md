# Integer-weight single-source shortest paths

On the Intel Core Ultra 9 275HX, `shortest_paths` ran **1.59–3.82× faster** than lazy-deletion binary-heap Dijkstra and used **68–84% less peak queue storage** across the four workloads. The three queues returned identical distances for every vertex on all four.

## Time per stored directed edge

Criterion mean estimates in ns/edge, lower is faster. The dispatcher has its own timing samples. For each optimized variant on each graph, the upper endpoint of its 95% interval was below the lower endpoint for the binary heap.

| Graph and weight range | Binary heap | Dial | Radix | Dispatcher | Dispatcher speedup |
|---|---:|---:|---:|---:|---:|
| Sparse 1–16 | 144.46 | 41.36 | 52.87 | 40.84 | 3.54× |
| Sparse 1–1,000 | 179.88 | 46.70 | 61.67 | 47.06 | 3.82× |
| Sparse 1–1,048,576 | 160.39 | 76.06 | 97.99 | 83.63 | 1.92× |
| Grid 1–10 | 20.70 | 11.91 | 13.41 | 13.00 | 1.59× |

Dial also won on elapsed time at the widest weight range. Radix used 5.26 MB of queue storage there, compared with 12.99 MB for Dial. This is the workload where the dispatch policy trades speed for memory.

## Peak queue storage

Bytes include reserved backing-array capacities and their container headers, including the radix heap's fixed tables. The pool and binary heap retain their high-water capacities until the solve ends. This measures queue-owned storage. The shared CSR, returned distances, temporary stack variables, allocator bookkeeping, and transient copies inside a reallocation are excluded. The dispatcher uses the storage of its selected queue.

| Graph and weight range | Binary heap (B) | Dial (B) | Radix (B) | Selected |
|---|---:|---:|---:|---|
| Sparse 1–16 | 8,388,632 | 2,668,968 | 5,257,768 | Dial |
| Sparse 1–1,000 | 16,777,240 | 2,676,840 | 5,257,768 | Dial |
| Sparse 1–1,048,576 | 16,777,240 | 12,985,376 | 5,257,768 | Radix |
| Grid 1–10 | 65,560 | 12,948 | 26,308 | Dial |

## Measurement

Intel Core Ultra 9 275HX, 64-bit Windows 11 Home (build 26200), Rust 1.100.0 targeting `x86_64-pc-windows-gnu`. The crate's bench profile inherits release with fat LTO and one codegen unit. The Windows GNU build used Zig's dlltool to generate import libraries.

Each input has 1,000,000 vertices. The three sparse inputs share 4,000,000 directed edges drawn uniformly with replacement. Separate seeded `StdRng` streams generate endpoints and inclusive integer weights. The 1000 × 1000 grid has 3,996,000 directed edges, with an independently weighted edge in each direction between horizontal and vertical neighbors. Source 0 is a corner of the grid.

Graphs are built once per workload. Before timing, the benchmark checks the full Dial and radix output vectors against the binary heap and records queue capacities. Each timed solve allocates and initializes its distances, traverses the graph, and drops its queue and output. The denominator is the number of stored directed edges, including edges in unreachable components. Criterion 0.7 uses 10 flat samples per variant, a one-second warm-up and a five-second measurement target.

## Dispatch

`shortest_paths` selects Dial through maximum edge weight **65,536**. In a separate sweep on the same sparse topology, five solves per variant alternated execution order. At 65,536 the median was 56.41 ns/edge for Dial and 68.80 for radix. The queues used 5,121,056 and 5,257,768 bytes respectively. At the next sampled bound, 131,072, Dial still led on time (61.75 vs 72.41 ns/edge), but its queue grew to 5,645,344 bytes. The threshold gives priority to the smaller queue after this crossover. The time and memory tradeoff depends on graph topology and frontier size.

## Implementation findings

- Counting-sort CSR uses its offset array as insertion cursors. Its array payload is `8m + 4(n + 1)` bytes for `m` edges and `n` vertices. All solvers use the same graph, neighbor iterator, and `8n`-byte distance vector.
- A first Dial implementation linked individual eight-byte entries and grew its pool geometrically. On the sparse weight-16 graph it retained 8,388,724 bytes, slightly exceeding the baseline. The final pool stores 32 vertex IDs per link for small ranges, reuses empty blocks across buckets, and grows by 25% once large. The queue fell to 2,668,968 bytes. For maximum weights above 4,096, single-entry blocks limit waste in sparsely occupied buckets. Direct Dial calls above 2²⁰ use radix to bound ring size.
- With a separate reusable vector for each radix bucket, successive redistributions left capacity stranded in empty buckets. This cost 321,584 bytes on the grid and 16,911,280 bytes on the widest sparse input. A shared pool reduced these to 26,308 and 5,257,768 bytes. Radix tracks a minimum per bucket and uses a bit mask to find the next occupied bucket.
- Radix entries need eight bytes. A pending key lies between the last extracted minimum and that minimum plus `u32::MAX`. Its low 32 bits and the vertex ID suffice, even across a 32-bit wrap. Classification, path arithmetic and returned distances use `u64`. All implementations use safe Rust.

## Reproduction

On this machine the bundled GNU dlltool lacked its assembler. With Zig available on PATH, the following PowerShell setup selects its import-library tool for the build.

```powershell
$ssspToolDir = [System.IO.Path]::GetTempPath()
$mingwBin = Join-Path (rustc --print sysroot) 'lib/rustlib/x86_64-pc-windows-gnu/bin/self-contained'
Set-Content (Join-Path $ssspToolDir 'sssp-dlltool.cmd') '@zig dlltool %*' -Encoding ascii
$env:Path = "$ssspToolDir;$mingwBin;$env:Path"
$env:RUSTFLAGS = '-C dlltool=sssp-dlltool.cmd'
```

```powershell
cargo test --release sssp
cargo clippy --release
cargo bench --bench sssp -- --warm-up-time 1 --measurement-time 5
```

Set `SSSP_SWEEP=1` in the environment when running the bench to reproduce the separate dispatch sweep.
