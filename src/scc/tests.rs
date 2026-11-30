use super::*;
use petgraph::algo::{TarjanScc, kosaraju_scc, tarjan_scc};
use petgraph::graph::DiGraph;
use rand::{Rng, SeedableRng, rngs::StdRng};

fn graph(n: u32, edges: &[(u32, u32)]) -> DiGraph<(), ()> {
    let mut graph = DiGraph::with_capacity(n as usize, edges.len());
    for _ in 0..n {
        graph.add_node(());
    }
    for &(s, t) in edges {
        graph.add_edge(s.into(), t.into(), ());
    }
    graph
}

fn exact(n: u32, edges: &[(u32, u32)]) {
    let reference = tarjan_scc(&graph(n, edges));
    let csr = Csr::from_edges(n, edges);
    let components = csr.components();
    let ids = csr.component_ids();
    assert_eq!(components.iter().len(), reference.len());
    for (id, (actual, expected)) in components.iter().zip(reference).enumerate() {
        assert!(
            actual
                .iter()
                .copied()
                .eq(expected.iter().map(|v| v.index() as u32))
        );
        for &v in actual {
            assert_eq!(components.component_id(v), id as u32);
            assert_eq!(ids.component_id(v), id as u32);
        }
    }
}

#[test]
fn all_digraphs_through_four_vertices() {
    for n in 0..=4 {
        for mask in 0u32..1 << (n * n) {
            let edges: Vec<_> = (0..n * n)
                .filter(|i| mask & (1 << i) != 0)
                .map(|i| (i / n, i % n))
                .collect();
            exact(n, &edges);
        }
    }
}

#[test]
fn random_multigraphs_and_isolates() {
    let mut rng = StdRng::seed_from_u64(0x1972_2016);
    for n in [1, 2, 9, 32, 100, 257] {
        for m in [1, n / 2, 4 * n, n * n / 2] {
            for _ in 0..8 {
                let live = rng.random_range(1..=n);
                let edges: Vec<_> = (0..m)
                    .map(|_| (rng.random_range(0..live), rng.random_range(0..live)))
                    .collect();
                exact(n, &edges);
            }
        }
    }
}

#[test]
fn chains_cycles_and_branching_dags() {
    for n in [1, 2, 31, 512] {
        let mut edges: Vec<_> = (1..n).map(|v| (v - 1, v)).collect();
        exact(n, &edges);
        edges.push((n - 1, 0));
        exact(n, &edges);
        edges.pop();
        edges.extend((2..n).map(|v| (v / 2 - 1, v)));
        exact(n, &edges);
    }
}

#[test]
fn reusable_petgraph_state_continues_numbering() {
    let edges = [(0, 1), (0, 3), (0, 1), (1, 2), (2, 1), (3, 3)];
    let g = graph(5, &edges);
    let ours = Csr::from_edges(5, &edges).components();
    let mut state = TarjanScc::new();
    for pass in 0..2 {
        let mut lists = ours.iter();
        state.run(&g, |component| {
            let expected = lists.next().unwrap();
            assert!(
                component
                    .iter()
                    .map(|v| v.index() as u32)
                    .eq(expected.iter().copied())
            );
        });
        assert!(lists.next().is_none());
        for v in 0..5 {
            assert_eq!(
                state.node_component_index(&g, v.into()),
                pass * ours.iter().len() + ours.component_id(v) as usize
            );
        }
    }
}

#[test]
fn million_deep_against_kosaraju() {
    let n = 1_000_000;
    let mut edges: Vec<_> = (1..n).map(|v| (v - 1, v)).collect();
    for cycle in [false, true] {
        if cycle {
            edges.push((n - 1, 0));
        }
        let expected = kosaraju_scc(&graph(n, &edges));
        let actual = Csr::from_edges(n, &edges).components();
        assert_eq!(actual.iter().len(), expected.len());
        // Canonical per-vertex label = smallest vertex in its component.
        let minima: Vec<_> = actual.iter().map(|c| *c.iter().min().unwrap()).collect();
        for component in expected {
            let minimum = component.iter().min().unwrap().index() as u32;
            for v in component {
                assert_eq!(
                    minima[actual.component_id(v.index() as u32) as usize],
                    minimum
                );
            }
        }
    }
}
