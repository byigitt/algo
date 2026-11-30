//! SCC throughput, incremental heap peaks and isolated recursive stack probes.
#[path = "scc/counting.rs"]
mod counting;

use std::hint::black_box;
use std::time::Instant;

use algo::scc::{Components, Csr};
use petgraph::algo::{TarjanScc, kosaraju_scc, tarjan_scc};
use petgraph::graph::DiGraph;
use rand::{Rng, SeedableRng, rngs::StdRng};
use strongly_connected_components::Graph as OtherGraph;

type Edge = (u32, u32);

fn edges(kind: &str, n: u32, degree: u32) -> Vec<Edge> {
    let mut rng = StdRng::seed_from_u64(0x1972_2016);
    match kind {
        "path" => (1..n).map(|v| (v - 1, v)).collect(),
        "tree" => (1..n).map(|v| ((v - 1) / 2, v)).collect(),
        "cycle" => (0..n).map(|v| (v, (v + 1) % n)).collect(),
        "random" => {
            let mut edges = Vec::with_capacity(n as usize * degree as usize);
            for source in 0..n {
                edges.extend((0..degree).map(|_| (source, rng.random_range(0..n))));
            }
            edges
        }
        "rmat" => {
            assert!(n.is_power_of_two());
            (0..n as usize * degree as usize)
                .map(|_| {
                    let (mut s, mut t) = (0, 0);
                    for _ in 0..n.ilog2() {
                        let q = rng.random_range(0u32..100);
                        s = 2 * s + u32::from(q >= 76);
                        t = 2 * t + u32::from((57..76).contains(&q) || q >= 95);
                    }
                    (s, t)
                })
                .collect()
        }
        _ => panic!("unknown graph {kind}"),
    }
}

fn petgraph(n: u32, edges: &[Edge]) -> DiGraph<(), ()> {
    let mut g = DiGraph::with_capacity(n as usize, edges.len());
    for _ in 0..n {
        g.add_node(());
    }
    for &(s, t) in edges {
        g.add_edge(s.into(), t.into(), ());
    }
    g
}

fn other_graph(n: u32, edges: &[Edge]) -> OtherGraph {
    let mut g = OtherGraph::new();
    let nodes: Vec<_> = (0..n).map(|_| g.new_node()).collect();
    for &(s, t) in edges {
        g.new_edge(nodes[s as usize], nodes[t as usize]);
    }
    g
}

// Print raw samples. Report independent medians for elapsed time and heap peak.
// Return the final object so the SCC phase can reuse the last graph built.
fn measure<T>(name: &str, m: usize, mut f: impl FnMut() -> T, check: impl Fn(&T)) -> T {
    for rep in 1..=3 {
        let base = counting::reset();
        let start = Instant::now();
        let result = black_box(f());
        let elapsed = start.elapsed().as_nanos();
        let peak = counting::peak(base);
        check(&result);
        println!("sample,{name},{rep},{m},{elapsed},{peak}");
        if rep == 3 {
            return result;
        }
    }
    unreachable!()
}

fn check_ordered(reference: &Components, result: &[Vec<petgraph::graph::NodeIndex>]) {
    assert_eq!(reference.iter().len(), result.len());
    for (actual, expected) in reference.iter().zip(result) {
        assert!(
            actual
                .iter()
                .copied()
                .eq(expected.iter().map(|v| v.index() as u32))
        );
    }
}

fn benchmark(method: &str, kind: &str, n: u32, degree: u32) {
    let input = edges(kind, n, degree);
    let m = input.len();
    if method == "csr" {
        let g = measure("build_csr", m, || Csr::from_edges(n, &input), |_| {});
        drop(input);
        let ordered = measure("components", m, || g.components(), |_| {});
        measure(
            "ids",
            m,
            || g.component_ids(),
            |ids| {
                for v in 0..n {
                    assert_eq!(ids.component_id(v), ordered.component_id(v));
                }
            },
        );
        return;
    }

    let reference = Csr::from_edges(n, &input).components();
    match method {
        "pet" => {
            let g = measure("build_pet", m, || petgraph(n, &input), |_| {});
            drop(input);
            let sizes: Vec<_> = reference.iter().map(<[u32]>::len).collect();
            measure(
                "kosaraju",
                m,
                || kosaraju_scc(&g),
                |result| {
                    assert_eq!(sizes.len(), result.len());
                    for component in result {
                        let id = reference.component_id(component[0].index() as u32);
                        assert_eq!(component.len(), sizes[id as usize]);
                        assert!(
                            component
                                .iter()
                                .all(|v| reference.component_id(v.index() as u32) == id)
                        );
                    }
                },
            );
        }
        "other" => {
            let g = measure("build_other", m, || other_graph(n, &input), |_| {});
            drop(input);
            measure(
                "other",
                m,
                || g.find_sccs(),
                |result| {
                    assert_eq!(result.len(), reference.iter().len());
                    // Opaque Node handles: assert one common class per reference SCC.
                    // Equal class counts plus coverage establishes a bijection.
                    let mut classes = vec![None; result.len()];
                    for (v, node) in g.iter_nodes().enumerate() {
                        let class = result.scc_of_node(node);
                        let slot = &mut classes[reference.component_id(v as u32) as usize];
                        assert_eq!(*slot.get_or_insert(class), class);
                    }
                },
            );
        }
        "struct" => {
            let g = petgraph(n, &input);
            drop(input);
            on_stack("big", n, || {
                measure(
                    "struct",
                    m,
                    || {
                        let mut state = TarjanScc::new();
                        state.run(&g, |_| {});
                        state
                    },
                    |state| {
                        for v in 0..n {
                            assert_eq!(
                                state.node_component_index(&g, v.into()),
                                reference.component_id(v) as usize
                            );
                        }
                    },
                );
            });
        }
        "main" | "1m" | "8m" | "big" => {
            let g = petgraph(n, &input);
            drop(input);
            on_stack(method, n, || {
                measure(
                    method,
                    m,
                    || tarjan_scc(&g),
                    |result| check_ordered(&reference, result),
                );
            });
        }
        _ => panic!("unknown method {method}"),
    }
}

fn on_stack(mode: &str, n: u32, f: impl FnOnce() + Send) {
    let bytes = match mode {
        "main" | "1m" => {
            f();
            return;
        }
        "8m" => 8 << 20,
        "big" => (n as usize * 256).max(64 << 20),
        _ => panic!("unknown stack {mode}"),
    };
    std::thread::scope(|s| {
        std::thread::Builder::new()
            .stack_size(bytes)
            .spawn_scoped(s, f)
            .unwrap()
            .join()
            .unwrap();
    });
}

fn probe(mode: &str, lo: u32, hi: u32) {
    on_stack(mode, hi, || {
        for n in lo..=hi {
            let g = petgraph(n, &edges("path", n, 1));
            println!("try,{n}");
            assert_eq!(black_box(tarjan_scc(&g)).len(), n as usize);
            println!("pass,{n}");
        }
    });
}

fn main() {
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|s| s != "--bench")
        .collect();
    match args.as_slice() {
        [cmd, mode, lo, hi] if cmd == "probe" => {
            probe(mode, lo.parse().unwrap(), hi.parse().unwrap())
        }
        [method, kind, n, degree] => {
            benchmark(method, kind, n.parse().unwrap(), degree.parse().unwrap())
        }
        [] => {
            let status = std::process::Command::new("python")
                .args(["benches/scc/sweep.py"])
                .arg(std::env::current_exe().unwrap())
                .status()
                .unwrap();
            assert!(status.success());
        }
        _ => panic!("expected METHOD FAMILY VERTICES DEGREE or probe STACK LOW HIGH"),
    }
}
