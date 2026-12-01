//! Three independent samples per graph, including graph construction. The
//! counting allocator is the same one used by the SCC benchmark.
#[path = "scc/counting.rs"]
mod counting;
#[path = "dominators/graphs.rs"]
mod graphs;

use algo::dominators::{Csr, Dominators};
use graphity_core::{BiAdjacentGraph, Dominators as Graphity, GraphBuilder};
use petgraph::algo::dominators::simple_fast;
use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::visit::DfsPostOrder;
use std::{hint::black_box, time::Instant};

#[cfg(windows)]
fn pin() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadAffinityMask(thread: *mut std::ffi::c_void, mask: usize) -> usize;
        fn GetCurrentProcessorNumber() -> u32;
    }
    let cpu: u32 = std::env::var("DOM_CPU")
        .ok()
        .map_or(12, |v| v.parse().unwrap());
    // SAFETY: the pseudo-handle refers only to this benchmark's calling thread.
    unsafe {
        assert_ne!(SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu), 0);
        assert_eq!(GetCurrentProcessorNumber(), cpu);
    }
}

#[cfg(not(windows))]
fn pin() {
    eprintln!("Set single-core affinity in the calling environment.");
}

struct Case<'a> {
    kind: &'a str,
    n: u32,
    degree: u32,
    m: usize,
}

impl Case<'_> {
    fn measure<T>(&self, phase: &str, mut f: impl FnMut() -> T, mut check: impl FnMut(&T)) -> T {
        let mut times = [0; 3];
        let mut peaks = [0; 3];
        for i in 0..3 {
            let base = counting::reset();
            let start = Instant::now();
            let value = black_box(f());
            times[i] = start.elapsed().as_nanos();
            peaks[i] = counting::peak(base);
            check(&value);
            println!(
                "raw,{},{},{},{},{phase},{},{},{}",
                self.kind,
                self.n,
                self.degree,
                self.m,
                i + 1,
                times[i],
                peaks[i]
            );
            if i == 2 {
                times.sort_unstable();
                peaks.sort_unstable();
                println!(
                    "median,{},{},{},{},{phase},{:.4},{}",
                    self.kind,
                    self.n,
                    self.degree,
                    self.m,
                    times[1] as f64 / self.m as f64,
                    peaks[1]
                );
                return value;
            }
        }
        unreachable!()
    }
}

// Both diagnostic families are fully reachable, with at most two distinct
// predecessors per vertex. Reversing the two fingers leaves the hop count
// unchanged, so the predecessor hash-set order does not affect either count.
fn chk_work(g: &DiGraph<(), ()>, expected: &[u32]) -> (usize, u64) {
    let mut dfs = DfsPostOrder::new(g, 0.into());
    let order: Vec<_> = std::iter::from_fn(|| dfs.next(g)).collect();
    let len = order.len();
    assert_eq!(len, g.node_count());
    let mut index = vec![0; len];
    for (i, v) in order.iter().enumerate() {
        index[v.index()] = i;
    }
    let pred: Vec<Vec<_>> = order
        .iter()
        .map(|&v| {
            g.neighbors_directed(v, petgraph::Incoming)
                .map(|u| index[u.index()])
                .collect()
        })
        .collect();
    let mut idom = vec![usize::MAX; len];
    idom[len - 1] = len - 1;
    let mut hops = 0;
    for pass in 1.. {
        let mut changed = false;
        for w in (0..len - 1).rev() {
            let mut known = pred[w].iter().copied().filter(|&v| idom[v] != usize::MAX);
            let mut a = known.next().unwrap();
            for mut b in known {
                while a != b {
                    hops += 1;
                    if a < b {
                        a = idom[a];
                    } else {
                        b = idom[b];
                    }
                }
            }
            changed |= idom[w] != a;
            idom[w] = a;
        }
        if !changed {
            for i in 0..len - 1 {
                assert_eq!(order[idom[i]].index() as u32, expected[order[i].index()]);
            }
            return (pass, hops);
        }
    }
    unreachable!()
}

fn run(kind: &str, n: u32, degree: u32) {
    let input = graphs::edges(kind, n, degree);
    let case = Case {
        kind,
        n,
        degree,
        m: input.len(),
    };
    println!("start,{kind},{n},{degree},{}", input.len());
    let csr = case.measure("csr_build", || Csr::from_edges(n, &input), |_| {});
    let mut expected = Vec::new();
    // Retain one dense reference for all phases. Converting it and checking
    // every returned idom happens outside the measurement interval.
    drop(case.measure(
        "nca",
        || csr.semi_nca(0),
        |tree| {
            assert_eq!(tree.root(), 0);
            let parents = (0..n).map(|v| tree.immediate_dominator(v).unwrap_or(u32::MAX));
            if expected.is_empty() {
                expected.extend(parents);
            } else {
                assert!(parents.eq(expected.iter().copied()));
            }
        },
    ));
    let verify = |tree: &Dominators| {
        assert_eq!(tree.root(), 0);
        for (v, &parent) in expected.iter().enumerate() {
            assert_eq!(
                tree.immediate_dominator(v as u32).unwrap_or(u32::MAX),
                parent
            );
        }
    };
    drop(case.measure("lt", || csr.lengauer_tarjan(0), verify));
    drop(case.measure("balanced", || csr.lengauer_tarjan_balanced(0), verify));
    drop(csr);
    let graphity = case.measure(
        "graphity_build",
        || {
            let mut b = GraphBuilder::new();
            b.add_nodes(n);
            b.ensure_edge_capacity(input.len() as u32);
            for &(u, v) in &input {
                b.add_edge(u, v);
            }
            BiAdjacentGraph::of(&b.build())
        },
        |_| {},
    );
    drop(case.measure(
        "graphity",
        || Graphity::of(&graphity, 0),
        |tree| {
            for (v, &p) in expected.iter().enumerate() {
                assert_eq!(tree.immediate_dominator_of(v as u32).unwrap_or(u32::MAX), p);
                assert_eq!(tree.is_reachable(v as u32), v == 0 || p != u32::MAX);
            }
        },
    ));
    drop(graphity);
    let pet = case.measure("pet_build", || graphs::petgraph(n, &input), |_| {});
    drop(input);
    drop(case.measure(
        "pet_to_csr",
        || {
            Csr::from_edge_iter(
                n,
                pet.raw_edges()
                    .iter()
                    .map(|e| (e.source().index() as u32, e.target().index() as u32)),
            )
        },
        |_| {},
    ));
    drop(case.measure(
        "chk",
        || simple_fast(&pet, 0.into()),
        |tree| {
            assert_eq!(tree.root(), NodeIndex::new(0));
            for (v, &p) in expected.iter().enumerate() {
                assert_eq!(
                    tree.immediate_dominator(NodeIndex::new(v))
                        .map_or(u32::MAX, |x| x.index() as u32),
                    p
                );
            }
        },
    ));
    if kind == "idfsquad" {
        let (sweeps, _) = chk_work(&pet, &expected);
        assert_eq!(sweeps, ((n - 1) / 3 + 2) as usize);
        println!("sweeps,{n},{sweeps}");
    }
}

fn stack_probe() {
    // Verify every position on the deepest path on a deliberately small stack.
    std::thread::Builder::new()
        .stack_size(64 * 1024)
        .spawn(|| {
            pin();
            let n = 1_000_000;
            let g = graphs::petgraph(n, &graphs::edges("path", n, 0));
            let d = simple_fast(&g, 0.into());
            assert!(
                d.dominators((n - 1).into())
                    .unwrap()
                    .map(|v| v.index() as u32)
                    .eq((0..n).rev())
            );
        })
        .unwrap()
        .join()
        .unwrap();
    println!("stack,65536,1000000,passed");
}

fn main() {
    pin();
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|a| a != "--bench")
        .collect();
    if args.first().is_some_and(|s| s == "stack") {
        stack_probe();
        return;
    }
    if args.first().is_some_and(|s| s == "counts") {
        let cases = [16, 64, 256, 1024, 4096].map(|k| ("idfsquad", 3 * k + 1));
        for (kind, n) in
            cases
                .into_iter()
                .chain([("ladder", 100), ("ladder", 1000), ("ladder", 10000)])
        {
            let graph = graphs::petgraph(n, &graphs::edges(kind, n, 0));
            let baseline = simple_fast(&graph, 0.into());
            let expected: Vec<_> = graph
                .node_indices()
                .map(|v| {
                    baseline
                        .immediate_dominator(v)
                        .map_or(u32::MAX, |p| p.index() as u32)
                })
                .collect();
            let (passes, hops) = chk_work(&graph, &expected);
            println!("counts,{kind},{n},{passes},{hops}");
        }
        return;
    }
    if !args.is_empty() {
        run(
            &args[0],
            args[1].parse().unwrap(),
            args.get(2).map_or(0, |s| s.parse().unwrap()),
        );
        return;
    }
    stack_probe();
    run("mir", 68, 0);
    for n in [2, 100, 1_000, 10_000, 100_000, 1_000_000] {
        run("cfg", n, 0);
    }
    for n in [1_000, 10_000, 100_000, 1_000_000, 10_000_000] {
        for d in [2, 4, 8] {
            run("random", n, d);
        }
    }
    for n in [10_000, 1_000_000] {
        for kind in ["path", "ladder"] {
            run(kind, n, 0);
        }
    }
    for k in [16, 64, 256, 1024, 4096] {
        run("idfsquad", 3 * k + 1, 0);
    }
    run("isolates", 1_000_000, 0);
    for kind in ["clustered", "scattered"] {
        run(kind, 1 << 20, 0);
    }
}
