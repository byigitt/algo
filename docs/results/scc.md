# Strongly connected components

The iterative CSR traversal matched petgraph’s ordered output on the entire benchmark grid. On the million-vertex path it took 12.23 ns/edge, compared with 71.13 for big-stack Tarjan. On the native main stack, recursive Tarjan first failed at 16,133–16,138 vertices across three probes.

## Research

Tarjan's DFS finds all maximal mutually reachable vertex sets in linear time. If a dependency is an edge from a consumer to a prerequisite, SCC postorder places prerequisites first and groups dependency cycles. [Tarjan, SIAM Journal on Computing, 1972](https://doi.org/10.1137/0201010)

Pearce's Algorithm 3 uses one rank per vertex. Zero marks undiscovered vertices, small positive ranks identify active local roots, and completed components receive labels from the high end. A strict rank decrease clears the local-root flag. Finishing a nonroot puts it on a pending stack. Finishing a root consumes the pending suffix whose ranks are at least its own. Algorithm 4 replaces recursive calls with vertex and outgoing-edge continuations. Its theoretical space bound depends on sharing storage between stacks. [Pearce, Information Processing Letters 116, 47–52 (2016), §§3–4](https://whileydave.com/publications/Pea16_IPL_preprint.pdf)

* **petgraph 0.8.3** already implements Pearce. `tarjan_scc` creates a fresh `TarjanScc` and copies each callback slice to a vector. `TarjanScc::run` uses recursive `visit`, one nullable nonzero machine-word rank per node slot, and a pending stack. It delivers the suffix in forward storage order with the root last. Both emit components sink-first. Only component postorder is contractual. The struct can reuse its buffers and answer `node_component_index` queries. Its component counter persists across runs, so a reused instance continues numbering. [Source](https://docs.rs/petgraph/0.8.3/src/petgraph/algo/scc/tarjan_scc.rs.html)
* **petgraph Kosaraju** is iterative. The first DFS records finishing order on a reversed graph view. The second walks outgoing edges in decreasing finishing order. It returns nested vectors in sink-first order with independent tie and member order. [Source](https://docs.rs/petgraph/0.8.3/src/petgraph/algo/scc/kosaraju_scc.rs.html)
* **strongly-connected-components 1.0.0** stores outgoing edges in a separate `Vec<usize>` for each vertex. Its iterative Tarjan seeds the DFS stack with *all* vertices, pops the highest root first, and pushes an exit record plus all successors on discovery. Multiple pending entries can refer to the same vertex. It returns SCC member lists and a node-to-component lookup. Its documented “topological” iteration places the target of a cross-component edge first. [Graph](https://docs.rs/strongly-connected-components/1.0.0/src/strongly_connected_components/internal/graph.rs.html) · [Traversal](https://docs.rs/strongly-connected-components/1.0.0/src/strongly_connected_components/internal/tarjan_algorithm.rs.html) · [Ordering contract](https://docs.rs/strongly-connected-components/1.0.0/strongly_connected_components/struct.SccDecomposition.html#method.iter_sccs)

## Representation and exact order

`Csr::from_edges(n, edges)` accepts dense vertex IDs starting at zero, including vertices absent from the edge list. Prefix sums of outgoing counts give row ends. Writing each target at the decremented end of its source row leaves the final row starts in the same array. This costs exactly `4(n + 1 + m)` heap bytes for CSR, preserves parallel edges and self-loops, and reproduces the newest-edge-first neighbor iteration of a directed petgraph `Graph`. [petgraph neighbor order](https://docs.rs/petgraph/0.8.3/petgraph/graph/struct.Graph.html#method.neighbors)

`components().iter()` yields borrowed slices into a flat member array. One cumulative end per SCC delimits the slices. The result also supports `component_id(vertex)`. Call `component_ids()` to compute only that lookup. Both APIs reuse the completed rank array, decoding a label as `u32::MAX - rank` on lookup.

**Why the ordered outputs agree.** Start vertices have the same ascending order, and CSR rows have the same edge order. At each descent, the explicit stack saves the parent and the first edge after the child. On return, the child's final rank relaxes the parent's rank exactly once, before that next edge. An already visited neighbor relaxes the parent immediately. Only a strict decrease sets the nonroot bit. By induction on DFS events, the two traversals enter and leave the same vertices, preserve the same live ranks and root flags, and push the same finished nonroots. Completed labels are above all remaining live ranks, so differences in machine-word width cannot change a comparison. At a root, both algorithms relabel the same suffix, append the root last, emit the slice in forward order and reclaim its visitation ranks. Thus the entire sequence of member slices agrees, including ties between unrelated SCCs. Membership then follows from Pearce's correctness result. [Pearce, Algorithms 2–4](https://whileydave.com/publications/Pea16_IPL_preprint.pdf)

The high vertex bit in a suspended frame holds the nonroot flag. The graph supports up to 2³¹ vertices and 2³²−1 edges. An active rank is at most the number of vertices still unassigned. Before each assignment, the next high label is at least `u32::MAX - number_already_assigned`, so active ranks and assigned labels remain disjoint. Each edge is scanned once and each pending vertex is appended and consumed once. A suffix scan can additionally inspect one stopping vertex per emitted SCC. This gives O(n + m) time and O(n) auxiliary heap space. The implementation uses separate growable buffers for suspended frames and pending vertices, so their capacity peaks can coincide. The measured peaks below include this capacity.

The release tests compare both levels of ordering, without sorting, on all 66,067 directed graphs through four vertices with at most one edge per ordered pair (loops included), seeded sparse and dense multigraphs, isolated vertices, chains, cycles and branching DAGs. They check both lookup APIs against each emitted position. The million-vertex path and cycle checks compare minimum-member labels with iterative Kosaraju. The benchmark also checks full ordered outputs against big-stack petgraph Tarjan, per-vertex IDs against fresh `TarjanScc`, and partitions against both independent iterative incumbents.

## Measurement

Windows 11 build 26200, Intel Core Ultra 9 275HX, rustc 1.100.0 (LLVM 23.1.5), `x86_64-pc-windows-gnu`, crate bench profile with fat LTO and one codegen unit. The driver pins itself and its children to logical CPU 12. Windows reports efficiency class 1 for this core and seven others, and class 0 for the sixteen E-cores. The algorithm and all timed calls are single-threaded.

Each method gets the same seeded edge sequence. Random graphs have exactly 4 or 16 outgoing edges per vertex, grouped by source, with independently uniform targets sampled with replacement. R-MAT uses scale 20, 8 edges per vertex on average, and quadrant percentages 57/19/19/5. Loops, duplicate edges and isolates survive construction. The path follows ascending vertex IDs. The cycle adds the closing edge. The binary out-tree is a shallow control with the same vertex and edge counts as the path.

Each cell summarizes three consecutive calls in one worker, including its first call. Each call constructs a fresh result. The CSR worker measures ordered members before IDs-only, keeping the last ordered result for validation. Times exclude input generation, thread creation, validation and result destruction. Construction is timed separately, starting from an existing edge list. petgraph reserves nodes and edges exactly. The other crate requires a temporary table of opaque node handles during construction. The last built graph feeds the traversal. For recursive methods the timer runs inside the selected thread. `TarjanScc` uses fresh state, an empty slice callback and per-vertex lookup validation after timing.

The global allocator counts peak live **requested heap bytes above the phase's starting level**. SCC figures include all scratch and the returned object. Construction figures include the destination graph and temporary allocations. The input edge list costs an additional 8m bytes during construction and is dropped before SCC timing. Counting excludes native stack, allocator metadata, committed pages, driver state and reference outputs. A successful realloc changes the live count by the size difference. Construction and SCC peaks are separate phases and need not coincide.

## Stack overflow

All nine million-vertex probes overflowed with Windows status `0xc00000fd`. The linked PE32+ executable reserves 2,097,152 bytes and initially commits 4,096. To measure a 1 MiB **main** stack on the same machine code, the driver changes only `SizeOfStackReserve` in a temporary copy. The 8 MiB worker uses Rust's explicit `stack_size`. A binary search locates the vicinity, then one process tries consecutive sizes with the same caller. Each cell below is the exact last success → first failure in that process. The stack headroom varied between launches.

| Stack | Probe 1 | Probe 2 | Probe 3 |
|---|---:|---:|---:|
| 1 MiB main | 7,934 → 7,935 | 7,944 → 7,945 | 7,937 → 7,938 |
| 2 MiB native main | 16,132 → 16,133 | 16,137 → 16,138 | 16,136 → 16,137 |
| 8 MiB worker | 65,286 → 65,287 | 65,283 → 65,284 | 65,295 → 65,296 |

The worker accepts a stack overflow only for the native overflow status or an unsuccessful exit with Rust's explicit stack-overflow diagnostic. A near-limit probe can report that diagnostic and then exit with `0xc0000409` (fail-fast). An unrelated process failure stops the sweep. Call depth, compiler, optimization and surrounding stack frames all affect these thresholds.

## Results

Random row labels give vertices × out-degree. **Other** is strongly-connected-components 1.0.0. **Big** requests `max(64 MiB, 256 × n bytes)` of stack, up to 2,560,000,000 bytes for 10M vertices. This is the requested reserve. Native stack high-water use was outside the heap measurement. OF denotes an observed stack overflow.

### SCC call, median ns/edge

| Graph | CSR lists + IDs | CSR IDs | Tarjan big | TarjanScc IDs big | Kosaraju | Other |
|---|---:|---:|---:|---:|---:|---:|
| 100k × 4 | 8.30 | 7.98 | 14.09 | 12.87 | 27.39 | 30.56 |
| 100k × 16 | 3.38 | 3.45 | 10.52 | 10.55 | 55.85 | 26.87 |
| 1M × 4 | 23.78 | 21.70 | 59.70 | 57.05 | 138.60 | 77.14 |
| 1M × 16 | 13.63 | 13.31 | 25.74 | 25.04 | 156.24 | 36.35 |
| 10M × 4 | 113.04 | 111.24 | 130.73 | 131.15 | 258.45 | 146.87 |
| 10M × 16 | 42.74 | 47.25 | 68.01 | 71.77 | 206.90 | 72.75 |
| Path, 1M | 12.23 | 7.78 | 71.13 | 19.27 | 52.47 | 88.30 |
| Cycle, 1M | 11.14 | 10.11 | 31.64 | 23.27 | 15.53 | 59.33 |
| R-MAT, 2²⁰ | 5.72 | 5.16 | 121.13 | 119.09 | 346.88 | 39.83 |
| Tree, 1M | 10.36 | 5.32 | 44.69 | 7.86 | 58.75 | 87.92 |

### SCC call, peak heap bytes

| Graph | CSR lists + IDs | CSR IDs | Tarjan big | TarjanScc IDs big | Kosaraju | Other |
|---|---:|---:|---:|---:|---:|---:|
| 100k × 4 | 1,856,768 | 1,448,576 | 1,773,440 | 1,324,288 | 2,201,696 | 16,474,848 |
| 100k × 16 | 2,372,880 | 1,972,864 | 1,724,384 | 1,324,288 | 5,268,000 | 54,748,704 |
| 1M × 4 | 20,713,984 | 16,582,912 | 16,980,736 | 12,194,304 | 18,130,784 | 163,071,424 |
| 1M × 16 | 20,582,928 | 16,582,912 | 16,194,400 | 12,194,304 | 42,193,152 | 545,388,736 |
| 10M × 4 | 215,266,304 | 174,217,728 | 193,400,320 | 147,108,864 | 280,402,048 | 1,678,956,608 |
| 10M × 16 | 281,326,608 | 241,326,592 | 187,108,960 | 147,108,864 | 673,588,768 | 5,504,217,920 |
| Path, 1M | 20,582,928 | 12,388,624 | 37,165,840 | 8,000,016 | 45,610,160 | 122,554,432 |
| Cycle, 1M | 20,582,928 | 16,582,912 | 16,194,400 | 12,194,304 | 12,833,024 | 97,388,736 |
| R-MAT, 2²⁰ | 15,728,640 | 7,340,032 | 39,845,888 | 10,485,760 | 59,758,992 | 354,923,296 |
| Tree, 1M | 12,194,576 | 4,000,272 | 37,165,840 | 8,000,016 | 45,610,160 | 122,554,432 |

### Graph construction, median ns/edge / peak heap bytes

| Graph | CSR | petgraph DiGraph | Other |
|---|---:|---:|---:|
| 100k × 4 | 2.47 / 2,000,004 | 4.46 / 7,200,000 | 14.80 / 7,145,728 |
| 100k × 16 | 2.57 / 6,800,004 | 4.25 / 26,400,000 | 10.31 / 16,745,728 |
| 1M × 4 | 3.27 / 20,000,004 | 5.61 / 72,000,000 | 16.59 / 65,165,824 |
| 1M × 16 | 3.14 / 68,000,004 | 4.93 / 264,000,000 | 12.16 / 161,165,824 |
| 10M × 4 | 3.13 / 200,000,004 | 22.72 / 720,000,000 | 52.42 / 802,653,184 |
| 10M × 16 | 3.06 / 680,000,004 | 22.81 / 2,640,000,000 | 40.98 / 1,762,653,184 |
| Path, 1M | 2.74 / 8,000,000 | 5.63 / 23,999,984 | 53.61 / 65,165,792 |
| Cycle, 1M | 2.68 / 8,000,004 | 5.06 / 24,000,000 | 52.56 / 65,165,824 |
| R-MAT, 2²⁰ | 6.06 / 37,748,740 | 6.17 / 142,606,336 | 26.68 / 133,902,080 |
| Tree, 1M | 3.75 / 8,000,000 | 6.25 / 23,999,984 | 34.92 / 49,165,824 |

### Recursive tarjan_scc across stack sizes, median ns/edge

| Graph | 1 MiB main | 2 MiB native main | 8 MiB worker | Big worker |
|---|---:|---:|---:|---:|
| 100k × 4 | OF | OF | 13.66 | 14.09 |
| 100k × 16 | OF | OF | OF | 10.52 |
| 1M × 4 | OF | OF | OF | 59.70 |
| 1M × 16 | OF | OF | OF | 25.74 |
| 10M × 4 | OF | OF | OF | 130.73 |
| 10M × 16 | OF | OF | OF | 68.01 |
| Path, 1M | OF | OF | OF | 71.13 |
| Cycle, 1M | OF | OF | OF | 31.64 |
| R-MAT, 2²⁰ | OF | OF | OF | 121.13 |
| Tree, 1M | 44.63 | 44.77 | 44.66 | 44.69 |

Every successful stack configuration returned the same ordered member lists and used the same peak heap bytes as the corresponding big-stack call. The tree and path have the same counts. Their different DFS depths determine whether the ordinary stacks suffice.

### Verdict

Across these ten inputs, ordered CSR delivered 1.16×–21.19× the throughput of big-stack petgraph Tarjan and 1.39×–60.70× that of Kosaraju. Its throughput relative to the other iterative Tarjan ranged from 1.30× to 8.49×. The measurements include representation, neighbor access and output construction. CSR and petgraph's Tarjan both implement Pearce. The wrapper comparison also includes the cost of materializing nested vectors in petgraph.

At 10M × 16, construction plus the ordered call cost 45.80 ns/edge for CSR and 90.82 ns/edge for petgraph Tarjan (sums of phase medians). During traversal the graph plus call peaked at 961,326,612 requested heap bytes for CSR and 2,827,108,960 for petgraph, excluding the native stack. The SCC allocation alone was 281,326,608 bytes for CSR versus 187,108,960 for Tarjan and 147,108,864 for the callback-based struct. CSR stores its suspended DFS frames on the heap. Recursive Tarjan also consumes native stack space proportional to DFS depth. The IDs-only API avoids storing ordered members and component ends.

The reported path, cycle, tree and R-MAT samples were repeated after compilation finished. The tables use those complete repetitions. Of 94 successful three-sample measurements, 38 had a slowest/fastest ratio above 1.10. The largest was 3.10 for big-stack `TarjanScc` on the million-vertex path. Small timing differences should be read at that precision.

## Two implementation choices

Each cell gives two independently measured three-run medians for ordered output in ns/edge (first batch / repeat). Variant order rotated across inputs. Wide and compact both update the current vertex's rank directly. The cached variant also holds that rank in a local variable while scanning a row.

| Graph | Wide cursor, 16-byte frame | Compact cursor, 8-byte frame | Compact + cached rank |
|---|---:|---:|---:|
| Path, 1M | 16.49 / 16.41 | 12.21 / 12.18 | 12.02 / 12.21 |
| Cycle, 1M | 15.21 / 16.91 | 11.50 / 11.94 | 11.52 / 11.84 |
| Tree, 1M | 9.65 / 10.13 | 9.27 / 10.43 | 9.21 / 9.70 |
| R-MAT, 2²⁰ | 5.91 / 7.89 | 5.65 / 12.24 | 5.67 / 13.13 |
| Random, 100k × 4 | 8.94 / 9.47 | 7.96 / 9.00 | 7.43 / 7.46 |
| Random, 100k × 16 | 3.69 / 3.73 | 3.39 / 3.37 | 3.30 / 3.31 |
| Random, 1M × 4 | 21.41 / 41.42 | 19.48 / 27.86 | 19.68 / 29.18 |
| Random, 1M × 16 | 12.92 / 14.37 | 12.78 / 14.04 | 13.83 / 16.28 |

The compact cursor reduced median time on all eight inputs in the first batch and six in the repeat. The tree and R-MAT favored the wide cursor in the repeat. On the path and cycle, the compact frame saved 8,388,608 peak heap bytes in both batches. We kept it. Caching the current rank helped the small random graphs in both batches but cost 8% and 16% on 1M × 16. We kept direct rank updates.

To repeat the width comparison in a disposable checkout, change the DFS pair to `(u32, usize)` and cast the two offset loads that initialize or reset `cursor` to `usize`. Leave the CSR arrays as `u32`. For the cached variant, start with the shipped code and load `let mut local_rank = ranks[v]` before scanning the current row. Compare and lower that local in the neighbor loop, flush it to `ranks[v]` immediately before descent and before pushing a finished nonroot, and use it as the root's rank when consuming the pending suffix. Run the same `csr` benchmark worker for each build.

## Reproduce on Windows

Run from the crate root with Rust GNU, Zig and Python 3 on PATH. The bench launches the driver, which sets affinity only on itself and its children. Each recursive stack probe has its own process. The driver emits the individual nanoseconds, edge counts and exact byte peaks as well as the medians.

```powershell
$env:PATH = "$HOME\.cargo\bin;$env:PATH"
$t = [System.IO.Path]::GetTempPath()
$mingwBin = Join-Path (rustc --print sysroot) 'lib/rustlib/x86_64-pc-windows-gnu/bin/self-contained'
Set-Content (Join-Path $t 'sssp-dlltool.cmd') '@zig dlltool %*' -Encoding ascii
$env:Path = "$t;$mingwBin;$env:Path"
$env:RUSTFLAGS = '-C dlltool=sssp-dlltool.cmd'

cargo test --release --lib -- scc::
cargo clippy --release --lib --tests --bench scc
cargo bench --bench scc | Tee-Object target/scc-results.log
```

For a subset, obtain the executable path from Cargo. The driver accepts `--cpu` for a different processor mapping.

```powershell
$artifacts = cargo bench --bench scc --no-run --message-format=json | ConvertFrom-Json
$exe = ($artifacts | Where-Object { $_.target.name -eq 'scc' -and $_.executable }).executable
python benches/scc/sweep.py $exe --probes only
python benches/scc/sweep.py $exe --probes skip --family random --vertices 1000000 --methods csr,pet,big,struct,other
```
