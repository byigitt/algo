# Dominator trees

The best CSR variant beat petgraph on 33 of 34 graphs. SEMI-NCA was 24.6× faster on the million-block structured CFG. Balanced LT was 3.90× faster on the 80-million-edge random graph. Petgraph won when the reachable nodes were spread sparsely across the ID range.

## Research and baseline selection

An immediate dominator is the closest strict dominator on the path back to the entry. Removing a vertex and searching from the entry gives an independent definition-based check. Lengauer and Tarjan derive semidominators in DFS preorder, use buckets to defer relative dominators, and resolve them in a forward pass. Their two link/eval implementations use simple linking with path compression, O(m log n), and balanced linking with compression, O(m α(m,n)), on the reachable flowgraph. [Lengauer & Tarjan, TOPLAS 1(1), pp. 122, 125–132 and Appendix, pp. 139–140](https://www.cs.princeton.edu/courses/archive/spr03/cs423/download/dominators.pdf)

Cooper, Harvey and Kennedy’s 2001 algorithm uses repeated reverse-postorder sweeps. At a join, intersecting the already defined predecessor chains amounts to moving the finger with the lower postorder number up its current dominator tree. Their reported crossover around 30,000 nodes describes their implementations and workloads. [CHK, *A Simple, Fast Dominance Algorithm*, Fig. 3, p. 6 and Tables 1–2, pp. 10–11](https://www.cs.tufts.edu/comp/150FP/archive/keith-cooper/dom14.pdf)

Georgiadis, Tarjan and Werneck compute semidominators with simple link/eval, then find each immediate dominator by walking up from its DFS parent until the preorder number is at most its semidominator's. Lemma 3 identifies this vertex as the nearest common ancestor of the parent and semidominator in the dominator tree. The walk can take quadratic total time. Their timings identify cases favoring each link/eval strategy and the effect of graph shape. [GTW, JGAA 10(1), §§2.2–2.3, pp. 75–79, §3, pp. 79–82 and Table 4, p. 89](https://jgaa.info/index.php/jgaa/article/download/paper119/2847)

* **petgraph 0.8.3** implements CHK. Starting at the root, `DfsPostOrder` uses a heap stack and separate discovered and finished visit maps. On each emitted vertex, another outgoing scan builds a hashbrown `HashMap<NodeId, HashSet<NodeId>>` of reachable predecessors, collapsing parallel edges. A second hash map translates node IDs to postorder indices. The solver uses `Vec<Vec<usize>>` predecessors, a dense `Vec<usize>` with an undefined sentinel, and iterative chain intersection. It includes a final no-change sweep. The returned `Dominators<N>` owns the root and a hash map from each reachable node to its idom, with a private root-to-root entry. Public `immediate_dominator` returns `None` for both root and unreachable nodes. `dominators` returns `None` for unreachable nodes and otherwise yields self, parent, …, root. The strict iterator omits self. The separate child iterator scans hash-table order and skips the root's self-entry. [Algorithm and queries](https://docs.rs/petgraph/0.8.3/src/petgraph/algo/dominators.rs.html) · [DFS implementation](https://docs.rs/petgraph/0.8.3/src/petgraph/visit/traversal.rs.html)
* **rustc**, at the commit of the benchmark compiler, uses **simple LT**. It special-cases entry 0 with one block or two blocks and an edge 0→1. The general path uses typed index vectors, explicit DFS frames, buckets, a shared parent/ancestor array, and iterative compression with an inline-eight stack. Unreachable predecessors are skipped. A second iterative traversal records dominator-tree intervals for constant-time dominance queries. [rustc 0ef1bc3, dominators module](https://github.com/rust-lang/rust/blob/0ef1bc386059596dada8fb65b50425aab2ea637a/compiler/rustc_data_structures/src/graph/dominators/mod.rs)
* **graphity-core 3.0.0** is a direct competitor for dense graph workloads. It implements iterative LT with packed ancestor/label lanes and buckets, accepts its own `BiAdjacentGraph`, and exposes idom and reachability queries. Its builder sorts and merges duplicate edges. Replacing `simple_fast(&graph, root)` requires graph conversion and adapting the result, including the inclusive ancestor iterator. [Graphity LT](https://docs.rs/graphity-core/3.0.0/src/graphity_core/dominators.rs.html) · [Builder](https://docs.rs/graphity-core/3.0.0/graphity_core/struct.GraphBuilder.html)
* **Cranelift** ships SEMI-NCA for Cranelift functions and blocks. **cognicode-graph-algos 0.105.0** ships simple LT over `&[Vec<usize>]`, returning triples including depth and `Some(root)` for the entry. Its petgraph-adapter feature contains a stub. **domtree 0.2.0** implements CHK. The inspected releases provide alternatives, but none offers a drop-in LT or SEMI-NCA with petgraph's input and query interface. [Cranelift source](https://docs.rs/crate/cranelift-codegen/0.136.2/source/src/dominator_tree.rs) · [CogniCode LT](https://docs.rs/cognicode-graph-algos/0.105.0/src/cognicode_graph_algos/algorithms/dominators.rs.html) · [domtree](https://docs.rs/domtree/0.2.0/domtree/)

Petgraph's rustdoc quotes O(V²) for CHK. On general graphs the cost of a sweep includes predecessor-chain walks as well as scanning edges. GTW's dense `itworst(k)` has Θ(k) productive sweeps and Θ(k³) work per sweep for the paper's iterative methods. The sparse `idfsquad` experiment below tests a different effect, delayed propagation, with the published crate itself. [GTW, §3, pp. 79–81](https://jgaa.info/index.php/jgaa/article/download/paper119/2847)

## Implementation and equality checks

`Csr::from_edges` stores both directions in 32-bit CSR. Two passes count edges and fill rows in insertion order, preserving loops, multiplicity and vertices absent from the edge list. The final row ends serve as offsets. Graph storage is exactly `8(n + 1 + m)` requested heap bytes. `from_edge_iter` also accepts a repeatable iterator over an existing graph's edge endpoints. A valid entry is required. Vertex and edge counts must each fit in a `u32` on this 64-bit target.

All three methods first number reachable vertices starting at 1. Zero denotes unreachable. A DFS frame saves the vertex and its outgoing cursor, so returning from a child resumes at the next edge. In decreasing preorder, the direct DFS parent is a semidominator candidate. Earlier reachable predecessors contribute their preorder numbers. For each later predecessor, link/eval supplies the label with the minimum semidominator on the processed ancestor path. The explicit compression stack updates labels and shortens ancestor links on the way back. Unreachable predecessors contribute nothing. Parallel edges repeat the same minimum and self-loops cannot improve on the proper DFS parent. This implements LT's semidominator recurrence on the rooted flowgraph. [LT, §2, Theorem 4, and §§3–4](https://www.cs.princeton.edu/courses/archive/spr03/cs423/download/dominators.pdf)

* **SEMI-NCA** overwrites DFS parents in ascending preorder. At vertex `w`, ascending from its DFS parent follows already final dominator links. The first vertex numbered at most `semi[w]` is its immediate dominator by GTW Lemma 3. [GTW, §2.3, p. 78](https://jgaa.info/index.php/jgaa/article/download/paper119/2847)
* **LT** uses the provisional idom slots as next links for its buckets. When the semidominator equals the DFS parent, the immediate dominator is already known. Otherwise the parent's bucket is drained after linking. Each entry gets either the semidominator or a relative dominator whose idom will be final earlier in the forward pass. Simple linking uses a single ancestor assignment. Balanced linking adds size and child arrays and accounts for the forest root's label during evaluation. Both use path compression. [LT, §§3–4, pp. 128–132 and Appendix B](https://www.cs.princeton.edu/courses/archive/spr03/cs423/download/dominators.pdf)

All variants map DFS numbers back to original IDs and reuse the dense lookup vector for the result. Zero marks an unreachable node and a nonzero entry encodes one plus the parent ID. The root is stored separately. The three public queries distinguish a singleton root chain from a missing chain exactly as petgraph does. Following identical idoms gives identical inclusive sequences by induction on dominator-tree depth. A query costs O(1) for the root or idom and O(1) per ancestor yielded.

For a graph with n vertex slots and r reachable vertices, each call initializes n lookup slots and uses O(r) additional scratch. The DFS scans outgoing rows of reachable vertices. The reverse pass visits incoming rows of reachable nonroots, including arcs from unreachable sources, which cost one lookup each. LT's link/eval bounds apply to the reachable arcs. SEMI-NCA adds up to O(r²) parent steps. The output occupies 4n heap bytes even when the root can reach only a few vertices.

For an existing dense `petgraph::graph::DiGraph` with default node indices, conversion and lookup look like this.

```rust
use algo::dominators::Csr;

let csr = Csr::from_edge_iter(
    graph.node_count().try_into().unwrap(),
    graph.raw_edges().iter().map(|e| (e.source().index() as u32, e.target().index() as u32)),
);
let tree = csr.semi_nca(entry);
assert_eq!(tree.root(), entry);
assert_eq!(tree.immediate_dominator(entry), None);
assert!(tree.dominators(entry).unwrap().eq([entry]));
```

The release suite enumerates all **66,066** directed graphs with 1 through 4 vertices, root 0, and independent presence of each ordered edge, including loops. On each, it compares every idom and the entire ordered chain for every vertex with petgraph 0.8.3. For small graphs it also deletes each possible dominator, searches from the root, and sorts the resulting dominator sets by decreasing depth. This oracle uses neither DFS numbering nor the tested idom links. Further checks cover 288 seeded sparse and dense multigraphs with varying roots, forced loops and duplicates, and unreachable-to-reachable edges. The suite includes deep nests, paths, ladders, irreducible graphs, structured CFGs, the LT paper's example with all 13 choices of root, and the optimized MIR graph below. On large deep graphs it checks every idom and selected full chains, avoiding quadratic enumeration of all paths to the root.

## Measurement

Windows 11 build 26200, Core Ultra 9 275HX, `rustc 1.100.0 (0ef1bc386)`, LLVM 23.1.5, `x86_64-pc-windows-gnu`, crate bench profile (fat LTO, one codegen unit). The harness pins only its own calling thread to logical CPU 12 and checks the current processor. Windows `GetSystemCpuSetInformation` reported efficiency class 1 there, one of eight P-cores. The other sixteen cores reported class 0. The stack probe pins its worker separately.

Each cell is the median of three fresh calls. Timing ends when the result is available, before validation and result destruction. Setup gets three samples per representation. The third constructed graph feeds the timed calls. The allocator counts the peak additional live requested heap bytes above each call's starting level, including all scratch, capacity slack and output. This excludes the input graph, the driver's reference vector, native stack, allocator overhead and committed pages. Elapsed times include the counter operations, which can matter for implementations with many small allocations. The denominator is the original input edge count, including duplicates and unreachable edges.

The driver runs SEMI-NCA, simple LT and balanced LT on the same CSR, followed by Graphity and petgraph on their respective graphs, with a fixed order and no discarded samples. It checks every node in every timed dominator result against a common dense relation, including all three calls to the published petgraph solver. Construction is measured from the same existing edge list (8m input bytes) with exact node and edge reservations in petgraph. A separate **petgraph → CSR** column charges the actual conversion from `DiGraph::raw_edges()` without an intermediate edge list. Graphity construction includes its builder, sorted/deduplicated graph and incoming adjacency. Algorithm and construction peaks belong to different phases.

* **CFG** chains 16-block regions containing inner and outer loops, conditional exits, and branch/rejoin diamonds. A partial final region is a path. The two-block row is a tiny-function control.
* **MIR** contains the 68 real basic blocks of this repository's `scc::Csr::visit`, including cleanup and unwind edges in the emitted MIR. Each fixture line is a basic block's successor list in textual order, indexed from zero. Generate the MIR with `rustc --edition 2024 --crate-type lib --emit=mir -C opt-level=3 src/scc/mod.rs -o target/scc.mir`. For each `bbN` in the `::visit(` body record the `bb` targets of its terminator. [Fixture](../../benches/dominators/scc-visit.cfg)
* **Random** uses the locked rand version's `StdRng`, seeded with `0x1979_2006` per graph. Every source has exactly 2, 4 or 8 arcs to independent uniform targets with replacement. Both representations retain isolates. The **isolates** control has a reachable 16-vertex path among one million vertices. The **clustered** and **scattered** controls both have 2²⁰ total slots and a single reachable path of 1,024 vertices. Path IDs are 0…1,023 or multiples of 1,024 respectively. These two additional three-run measurements used separate invocations after the main sweep.
* **Path** follows ascending IDs. **Ladder** has two forward rails and bidirectional rungs. **idfsquad(k)** is GTW's sparse irreducible family with 3k+1 vertices and 5k arcs. Insertion order makes petgraph's DFS descend the x rail first. An untimed CHK counter uses petgraph's actual DFS postorder to count sweeps including the final no-change check. The paper counts k+1 productive iterations. The sweeps alone visit 3k(k+2) nonroot vertices. Intersections add their own parent-chain steps. [GTW, Fig. 2 and §3, pp. 80–81](https://jgaa.info/index.php/jgaa/article/download/paper119/2847)

The ladder stresses the cost of an intersection. Its reverse postorder starts 0, 1, 3, 2, 5, 4, 7, 6. At the first visit to each odd vertex, the opposite even vertex still lacks an idom, so the previous odd vertex becomes its provisional parent. At each even vertex the two rails meet. Intersection climbs the growing odd chain back to 0, giving quadratic total parent steps on the first sweep. In the second sweep every odd vertex can use the other rail and takes final parent 0. The third sweep confirms convergence. This behavior depends on successor order.

## Results

Timing units are ns per original edge. Heap units are bytes. All cells are medians. The CSV gives all three individual measurements per cell. [Raw samples](dominators-samples.csv)

### Dominator construction, ns/edge

| Graph | Vertices | Edges | SEMI-NCA | LT simple | LT balanced | Graphity LT | petgraph CHK |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SCC visit (MIR) | 68 | 106 | 39.62 | 30.19 | 26.42 | 26.42 | 136.79 |
| CFG 2 | 2 | 1 | 500.00 | 500.00 | 600.00 | 500.00 | 1,000.00 |
| CFG 100 | 100 | 141 | 20.57 | 17.02 | 19.15 | 16.31 | 121.28 |
| CFG 1k | 1,000 | 1,433 | 14.38 | 18.56 | 10.12 | 9.28 | 158.55 |
| CFG 10k | 10,000 | 14,374 | 13.04 | 15.49 | 19.79 | 18.91 | 150.45 |
| CFG 100k | 100,000 | 143,749 | 14.92 | 16.62 | 21.13 | 18.49 | 185.20 |
| CFG 1M | 1,000,000 | 1,437,499 | 15.48 | 16.48 | 19.95 | 18.74 | 380.64 |
| Random 1k × 2 | 1,000 | 2,000 | 19.55 | 21.70 | 19.15 | 24.00 | 108.40 |
| Random 1k × 4 | 1,000 | 4,000 | 18.00 | 19.50 | 14.38 | 17.95 | 95.45 |
| Random 1k × 8 | 1,000 | 8,000 | 13.79 | 13.90 | 9.39 | 12.51 | 70.58 |
| Random 10k × 2 | 10,000 | 20,000 | 24.11 | 28.70 | 25.64 | 31.56 | 131.52 |
| Random 10k × 4 | 10,000 | 40,000 | 23.25 | 25.84 | 19.48 | 25.43 | 99.40 |
| Random 10k × 8 | 10,000 | 80,000 | 17.32 | 18.81 | 13.00 | 16.78 | 74.15 |
| Random 100k × 2 | 100,000 | 200,000 | 34.37 | 40.36 | 34.89 | 41.93 | 176.19 |
| Random 100k × 4 | 100,000 | 400,000 | 32.21 | 36.23 | 25.30 | 35.99 | 138.16 |
| Random 100k × 8 | 100,000 | 800,000 | 25.37 | 27.41 | 17.06 | 24.99 | 116.67 |
| Random 1M × 2 | 1,000,000 | 2,000,000 | 71.57 | 88.34 | 73.69 | 91.80 | 445.19 |
| Random 1M × 4 | 1,000,000 | 4,000,000 | 81.19 | 91.68 | 57.20 | 92.04 | 433.81 |
| Random 1M × 8 | 1,000,000 | 8,000,000 | 67.86 | 71.58 | 42.70 | 65.19 | 330.97 |
| Random 10M × 2 | 10,000,000 | 20,000,000 | 350.51 | 399.91 | 289.09 | 454.48 | 849.68 |
| Random 10M × 4 | 10,000,000 | 40,000,000 | 405.95 | 440.89 | 294.46 | 466.48 | 799.90 |
| Random 10M × 8 | 10,000,000 | 80,000,000 | 337.21 | 355.70 | 160.59 | 340.37 | 626.90 |
| Path 10k | 10,000 | 9,999 | 7.40 | 6.78 | 9.97 | 10.64 | 148.91 |
| Ladder 10k | 10,000 | 19,998 | 4.49 | 5.44 | 6.60 | 7.12 | 570.30 |
| Path 1M | 1,000,000 | 999,999 | 17.48 | 19.68 | 26.87 | 22.89 | 596.51 |
| Ladder 1M | 1,000,000 | 1,999,998 | 9.38 | 11.75 | 13.52 | 14.46 | 49,697.43 |
| idfsquad(16) | 49 | 80 | 22.50 | 25.00 | 23.75 | 21.25 | 176.25 |
| idfsquad(64) | 193 | 320 | 16.88 | 11.25 | 13.12 | 12.81 | 462.81 |
| idfsquad(256) | 769 | 1,280 | 31.72 | 7.81 | 10.08 | 9.22 | 4,255.16 |
| idfsquad(1024) | 3,073 | 5,120 | 106.56 | 6.15 | 7.70 | 7.95 | 58,575.06 |
| idfsquad(4096) | 12,289 | 20,480 | 404.74 | 7.22 | 7.62 | 8.05 | 923,172.76 |
| 16 reachable / 1M | 1,000,000 | 15 | 393.33 | 293.33 | 340.00 | 52,026.67 | 893.33 |
| 1,024 clustered / 2²⁰ | 1,048,576 | 1,023 | 18.77 | 18.67 | 18.96 | 789.93 | 328.64 |
| 1,024 scattered / 2²⁰ | 1,048,576 | 1,023 | 499.02 | 490.22 | 475.95 | 1,388.56 | 353.67 |

### Dominator construction, peak additional heap bytes

| Graph | SEMI-NCA | LT simple | LT balanced | Graphity LT | petgraph CHK |
|:--|--:|--:|--:|--:|--:|
| SCC visit (MIR) | 2,156 | 2,740 | 3,244 | 2,220 | 13,340 |
| CFG 2 | 76 | 100 | 124 | 168 | 428 |
| CFG 100 | 2,668 | 3,460 | 4,268 | 3,244 | 15,024 |
| CFG 1k | 24,236 | 32,228 | 40,236 | 32,156 | 199,328 |
| CFG 10k | 291,116 | 371,108 | 451,116 | 321,284 | 1,746,944 |
| CFG 100k | 2,648,620 | 3,448,612 | 4,248,620 | 3,212,532 | 15,175,104 |
| CFG 1M | 24,388,652 | 32,388,644 | 40,388,652 | 32,125,036 | 202,606,400 |
| Random 1k × 2 | 21,836 | 28,180 | 34,412 | 27,972 | 120,796 |
| Random 1k × 4 | 23,992 | 31,816 | 39,592 | 31,696 | 211,100 |
| Random 1k × 8 | 24,268 | 32,276 | 40,236 | 32,156 | 241,876 |
| Random 10k × 2 | 202,488 | 266,824 | 331,192 | 282,176 | 1,613,760 |
| Random 10k × 4 | 289,016 | 367,560 | 445,992 | 317,600 | 1,864,780 |
| Random 10k × 8 | 291,100 | 371,076 | 451,020 | 321,204 | 2,170,116 |
| Random 100k × 2 | 2,406,216 | 3,044,472 | 3,682,504 | 2,805,624 | 14,120,124 |
| Random 100k × 4 | 2,625,420 | 3,409,812 | 4,193,980 | 3,173,252 | 16,344,712 |
| Random 100k × 8 | 2,648,496 | 3,448,272 | 4,247,824 | 3,211,952 | 19,409,644 |
| Random 1M × 2 | 21,960,296 | 28,341,080 | 34,721,384 | 28,051,672 | 122,827,264 |
| Random 1M × 4 | 24,151,096 | 31,992,072 | 39,832,056 | 31,724,968 | 214,280,468 |
| Random 1M × 8 | 24,384,608 | 32,381,600 | 40,378,112 | 32,117,448 | 244,971,160 |
| Random 10M × 2 | 202,714,156 | 266,449,652 | 330,183,132 | 280,334,620 | 1,634,540,832 |
| Random 10M × 4 | 291,843,088 | 370,259,312 | 448,674,576 | 317,265,824 | 1,891,376,084 |
| Random 10M × 8 | 294,177,428 | 374,150,220 | 454,122,532 | 321,181,564 | 2,198,221,716 |
| Path 10k | 302,144 | 371,092 | 451,100 | 321,284 | 1,746,908 |
| Ladder 10k | 291,084 | 371,108 | 451,116 | 321,284 | 1,746,944 |
| Path 1M | 24,388,620 | 32,388,628 | 40,388,636 | 32,125,036 | 202,606,364 |
| Ladder 1M | 24,388,620 | 32,388,644 | 40,388,652 | 32,125,036 | 202,606,400 |
| idfsquad(16) | 1,308 | 1,772 | 2,124 | 1,604 | 7,448 |
| idfsquad(64) | 5,148 | 6,956 | 8,268 | 6,236 | 29,528 |
| idfsquad(256) | 20,508 | 27,692 | 32,844 | 24,740 | 117,848 |
| idfsquad(1024) | 81,948 | 110,636 | 131,148 | 98,756 | 471,128 |
| idfsquad(4096) | 327,708 | 442,412 | 524,364 | 394,820 | 1,884,248 |
| 16 reachable / 1M | 4,000,460 | 4,000,596 | 4,000,732 | 16,125,124 | 253,032 |
| 1,024 clustered / 2²⁰ | 4,222,988 | 4,231,188 | 4,239,388 | 16,912,572 | 453,152 |
| 1,024 scattered / 2²⁰ | 4,222,988 | 4,231,188 | 4,239,388 | 16,912,572 | 453,152 |

### Graph construction and conversion, ns/edge / peak additional heap bytes

| Graph | Edge list → CSR | Edge list → DiGraph | DiGraph → CSR | Graphity build |
|:--|--:|--:|--:|--:|
| SCC visit (MIR) | 6.60 / 1,400 | 1.89 / 2,240 | 4.72 / 1,400 | 15.09 / 2,376 |
| CFG 2 | 100.00 / 32 | 100.00 / 32 | 200.00 / 32 | 400.00 / 168 |
| CFG 100 | 4.26 / 1,936 | 2.13 / 3,056 | 3.55 / 1,936 | 9.93 / 3,192 |
| CFG 1k | 1.81 / 19,472 | 1.81 / 30,928 | 1.88 / 19,472 | 5.16 / 31,064 |
| CFG 10k | 6.78 / 195,000 | 6.43 / 309,984 | 6.62 / 195,000 | 11.75 / 310,120 |
| CFG 100k | 4.58 / 1,950,000 | 4.88 / 3,099,984 | 6.04 / 1,950,000 | 9.89 / 3,100,120 |
| CFG 1M | 5.28 / 19,500,000 | 5.03 / 30,999,984 | 6.41 / 19,500,000 | 11.50 / 31,000,120 |
| Random 1k × 2 | 1.75 / 24,008 | 1.70 / 40,000 | 2.10 / 24,008 | 6.00 / 40,136 |
| Random 1k × 4 | 1.70 / 40,008 | 5.53 / 72,000 | 2.62 / 40,008 | 10.72 / 72,096 |
| Random 1k × 8 | 1.91 / 72,008 | 5.56 / 136,000 | 2.66 / 72,008 | 13.43 / 135,880 |
| Random 10k × 2 | 7.21 / 240,008 | 4.72 / 400,000 | 6.73 / 240,008 | 13.19 / 400,136 |
| Random 10k × 4 | 5.95 / 400,008 | 3.83 / 720,000 | 5.79 / 400,008 | 16.34 / 720,112 |
| Random 10k × 8 | 5.44 / 720,008 | 3.85 / 1,360,000 | 4.16 / 720,008 | 15.15 / 1,359,976 |
| Random 100k × 2 | 6.28 / 2,400,008 | 4.93 / 4,000,000 | 7.73 / 2,400,008 | 12.94 / 4,000,128 |
| Random 100k × 4 | 5.46 / 4,000,008 | 4.38 / 7,200,000 | 5.72 / 4,000,008 | 13.89 / 7,200,088 |
| Random 100k × 8 | 5.99 / 7,200,008 | 4.09 / 13,600,000 | 6.31 / 7,200,008 | 15.68 / 13,599,888 |
| Random 1M × 2 | 8.91 / 24,000,008 | 5.63 / 40,000,000 | 9.49 / 24,000,008 | 15.15 / 40,000,112 |
| Random 1M × 4 | 8.39 / 40,000,008 | 5.20 / 72,000,000 | 8.91 / 40,000,008 | 16.30 / 72,000,088 |
| Random 1M × 8 | 8.90 / 72,000,008 | 5.13 / 136,000,000 | 9.82 / 72,000,008 | 17.72 / 135,999,920 |
| Random 10M × 2 | 32.17 / 240,000,008 | 21.36 / 400,000,000 | 35.16 / 240,000,008 | 37.96 / 400,000,128 |
| Random 10M × 4 | 37.17 / 400,000,008 | 22.28 / 720,000,000 | 38.01 / 400,000,008 | 52.53 / 720,000,096 |
| Random 10M × 8 | 39.29 / 720,000,008 | 21.85 / 1,360,000,000 | 41.84 / 720,000,008 | 57.42 / 1,359,999,920 |
| Path 10k | 2.10 / 160,000 | 1.97 / 239,984 | 2.23 / 160,000 | 4.87 / 240,120 |
| Ladder 10k | 2.25 / 239,992 | 1.72 / 399,968 | 2.20 / 239,992 | 5.46 / 400,104 |
| Path 1M | 5.42 / 16,000,000 | 5.37 / 23,999,984 | 5.96 / 16,000,000 | 10.78 / 24,000,120 |
| Ladder 1M | 4.68 / 23,999,992 | 4.46 / 39,999,968 | 5.24 / 23,999,992 | 10.13 / 40,000,104 |
| idfsquad(16) | 6.25 / 1,040 | 3.75 / 1,672 | 5.00 / 1,040 | 15.00 / 1,808 |
| idfsquad(64) | 2.19 / 4,112 | 1.88 / 6,664 | 2.81 / 4,112 | 6.56 / 6,800 |
| idfsquad(256) | 1.88 / 16,400 | 1.56 / 26,632 | 1.80 / 16,400 | 5.16 / 26,768 |
| idfsquad(1024) | 1.97 / 65,552 | 1.56 / 106,504 | 1.97 / 65,552 | 4.57 / 106,640 |
| idfsquad(4096) | 2.18 / 262,160 | 1.64 / 425,992 | 2.40 / 262,160 | 5.19 / 426,128 |
| 16 reachable / 1M | 163,560.00 / 8,000,128 | 116,593.33 / 8,000,240 | 174,366.67 / 8,000,128 | 359,306.67 / 8,000,376 |
| 1,024 clustered / 2²⁰ | 2,749.95 / 8,396,800 | 1,801.27 / 8,404,976 | 2,487.68 / 8,396,800 | 5,508.02 / 8,405,112 |
| 1,024 scattered / 2²⁰ | 2,752.79 / 8,396,800 | 1,813.00 / 8,404,976 | 2,737.54 / 8,396,800 | 3,641.35 / 8,405,112 |

## CHK work and stack depth

The untimed counter reproduced the final petgraph idom for every vertex on these graphs. It uses the crate's DFS iterator and the same in-place recurrence. Each node has at most two distinct predecessors, so reversing the two starting fingers leaves the number of parent hops unchanged. A hop is one assignment of a finger to its parent. The sweep count includes the final no-change pass.

| Graph | Vertices | Sweeps | Parent hops |
|:--|--:|--:|--:|
| idfsquad(16) | 49 | 18 | 2,598 |
| idfsquad(64) | 193 | 66 | 106,142 |
| idfsquad(256) | 769 | 258 | 5,888,638 |
| idfsquad(1024) | 3,073 | 1,026 | 362,637,822 |
| idfsquad(4096) | 12,289 | 4,098 | 22,982,010,878 |
| Ladder | 100 | 3 | 1,712 |
| Ladder | 1,000 | 3 | 129,737 |
| Ladder | 10,000 | 3 | 12,547,487 |

On idfsquad, increasing k from 1,024 to 4,096 multiplied the vertex visits by about 16 and the parent hops by 63.4. Petgraph recomputes intersections even after an idom stabilizes. Each settled y vertex still has its corresponding x predecessor on a long chain. The simple LT median at k=4,096 was 148 µs per graph and petgraph's was 18.91 s. SEMI-NCA also slows down here. For the chosen DFS, the parent of yᵢ is xᵢ, its semidominator is the root, and the x rail remains a chain in the final dominator tree. The literal SEMI-NCA ascent walks i links for yᵢ. This accounts for the growth from 106.56 to 404.74 ns/edge over the same two sizes.

Petgraph completed all three million-node path calls on the normal Windows main stack (PE reserve 2,097,152 bytes). A separate worker with a **64 KiB requested stack** also completed the million-node call and iterated the entire chain from leaf to root in the expected order. No stack overflow occurred anywhere in the grid. The source uses heap-backed DFS and iterative intersection, so DFS depth alone does not induce native recursion.

## Verdict

* **Structured CFGs.** SEMI-NCA took 15.48 ns/edge and 24,388,652 additional heap bytes at one million blocks. Petgraph took 380.64 ns/edge and 202,606,400 bytes. At 100 blocks simple LT took 17.02 ns/edge, Graphity 16.31, and petgraph 121.28. On the actual MIR graph, balanced LT and Graphity both took 2.8 µs versus petgraph's 14.5 µs. The benchmark found no small-CFG crossover in favor of petgraph. The two-block samples are near the timer's observed 100 ns granularity.
* **Large random graphs.** Balanced LT led at all three degrees at 10M vertices. At degree 8 it was 2.21× faster than simple LT and 3.90× faster than petgraph. It used 454,122,532 scratch-plus-output bytes against 294,177,428 for SEMI-NCA and 2,198,221,716 for petgraph. Including the resident graph puts balanced LT at 1.17 GB versus 3.56 GB for petgraph. Starting from an existing `DiGraph`, conversion plus balanced LT cost 202.43 ns/edge versus 626.90 for CHK, a 3.10× advantage using the sum of phase medians.
* **Sparse reachability.** For 1,024 reachable vertices spread over 2²⁰ slots, petgraph won the call at 353.67 ns/edge and 453,152 bytes. The fastest CSR call took 475.95 ns/edge and 4,239,388 bytes. With identical topology and contiguous reachable IDs, simple LT took 18.67 ns/edge. All three dense results allocate one `u32` per graph slot. The spatial distribution changes how many pages the lookup touches. For the graph with only 16 reachable vertices, petgraph solved the existing `DiGraph` in 13.4 µs. Conversion alone took 2.62 ms.
* **Existing crates.** Graphity is competitive when its representation fits. It had the lowest median at 100 and 1,000 structured vertices and tied balanced LT on the MIR fixture. On random 10M × 8 it took 340.37 ns/edge compared with balanced LT's 160.59. These are end-to-end solver calls on each library's native representation. A comparison between CHK and LT with identical predecessor storage would answer a different question.

The 34 cases produced 918 raw samples. Across 306 three-sample cells, 129 had a slowest/fastest ratio above 1.10. The largest was 30.5× for Graphity on idfsquad(256), with samples of 354.2, 11.8 and 11.6 µs. Treat small differences between medians accordingly. The compiler fixture is one function and the large structured CFGs are synthetic.

## Reproduce on Windows

Use the locked dependencies and the GNU toolchain identified above, with Zig on PATH. Run from the crate root. The benchmark's default grid prints every raw sample, the time and heap medians, and the sweep counts.

```powershell
$env:PATH = "$HOME\.cargo\bin;$env:PATH"
$t = [System.IO.Path]::GetTempPath()
$mingwBin = Join-Path (rustc --print sysroot) 'lib/rustlib/x86_64-pc-windows-gnu/bin/self-contained'
Set-Content (Join-Path $t 'sssp-dlltool.cmd') '@zig dlltool %*' -Encoding ascii
$env:Path = "$t;$mingwBin;$env:Path"
$env:RUSTFLAGS = '-C dlltool=sssp-dlltool.cmd'

cargo test --locked --release --lib -- dominators::
cargo clippy --locked --release --lib --tests --bench dominators
cargo bench --locked --bench dominators | Tee-Object target/dominators-results.log
```

Set `$env:DOM_CPU` to a P-core's logical processor number if the machine has a different mapping. Individual runs also pin themselves.

```powershell
cargo bench --locked --bench dominators -- counts
cargo bench --locked --bench dominators -- stack
cargo bench --locked --bench dominators -- mir 68
cargo bench --locked --bench dominators -- cfg 1000000
cargo bench --locked --bench dominators -- random 10000000 8
cargo bench --locked --bench dominators -- idfsquad 12289
```
