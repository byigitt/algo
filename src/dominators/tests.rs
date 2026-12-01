use super::*;
#[path = "../../benches/dominators/graphs.rs"]
mod graphs;
use graphs::{edges, petgraph};
use petgraph::algo::dominators::simple_fast;
use rand::{Rng, SeedableRng, rngs::StdRng};

/// Reachability after deleting each potential dominator. For a reachable v,
/// sort its dominators by decreasing number of dominators, giving its chain.
fn brute(n: u32, edges: &[(u32, u32)], root: u32) -> Vec<Option<Vec<u32>>> {
    let reach = |removed| {
        let mut seen = vec![false; n as usize];
        let mut stack = vec![root];
        while let Some(u) = stack.pop() {
            if u == removed || std::mem::replace(&mut seen[u as usize], true) {
                continue;
            }
            stack.extend(
                edges
                    .iter()
                    .filter(|&&(from, _)| from == u)
                    .map(|&(_, v)| v),
            );
        }
        seen
    };
    let live = reach(n);
    let without: Vec<_> = (0..n).map(reach).collect();
    let mut chains: Vec<_> = (0..n as usize)
        .map(|v| {
            live[v].then(|| {
                (0..n)
                    .filter(|&d| !without[d as usize][v])
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    let depths: Vec<_> = chains
        .iter()
        .map(|c| c.as_ref().map_or(0, Vec::len))
        .collect();
    for chain in chains.iter_mut().flatten() {
        chain.sort_unstable_by_key(|&d| std::cmp::Reverse(depths[d as usize]));
    }
    chains
}

fn check(n: u32, input: &[(u32, u32)], root: u32, all_chains: bool) {
    let g = petgraph(n, input);
    let reference = simple_fast(&g, root.into());
    let small = (n <= 24).then(|| brute(n, input, root));
    let csr = Csr::from_edges(n, input);
    for dom in [
        csr.semi_nca(root),
        csr.lengauer_tarjan(root),
        csr.lengauer_tarjan_balanced(root),
    ] {
        assert_eq!(dom.root(), reference.root().index() as u32);
        for v in 0..n {
            let idom = reference
                .immediate_dominator(v.into())
                .map(|d| d.index() as u32);
            assert_eq!(dom.immediate_dominator(v), idom, "idom({v}), root {root}");
            if all_chains || v == root || v + 1 == n {
                let expected = reference
                    .dominators(v.into())
                    .map(|c| c.map(|d| d.index() as u32).collect::<Vec<_>>());
                assert_eq!(dom.dominators(v).map(|c| c.collect::<Vec<_>>()), expected);
                if let Some(chains) = &small {
                    assert_eq!(expected, chains[v as usize]);
                }
            }
        }
        assert_eq!(dom.immediate_dominator(n), None);
        assert!(dom.dominators(n).is_none());
    }
}

#[test]
fn all_rooted_digraphs_through_four_vertices() {
    for n in 1..=4 {
        for mask in 0..1u32 << (n * n) {
            let input: Vec<_> = (0..n * n)
                .filter(|i| mask & (1 << i) != 0)
                .map(|i| (i / n, i % n))
                .collect();
            check(n, &input, 0, true);
        }
    }
}

#[test]
fn convert_existing_petgraph_without_losing_edges() {
    let input = [(2, 1), (1, 1), (1, 3), (0, 1), (2, 1), (3, 2)];
    let g = petgraph(5, &input);
    let csr = Csr::from_edge_iter(
        5,
        g.raw_edges()
            .iter()
            .map(|e| (e.source().index() as u32, e.target().index() as u32)),
    );
    for v in 0..5 {
        let outgoing: Vec<_> = input
            .iter()
            .filter(|&&(s, _)| s == v)
            .map(|&(_, t)| t)
            .collect();
        let incoming: Vec<_> = input
            .iter()
            .filter(|&&(_, t)| t == v)
            .map(|&(s, _)| s)
            .collect();
        assert_eq!(csr.outgoing.row(v), outgoing);
        assert_eq!(csr.incoming.row(v), incoming);
    }
    let tree = csr.semi_nca(2);
    let reference = simple_fast(&g, 2.into());
    for v in 0..5 {
        let chain = reference
            .dominators(v.into())
            .map(|c| c.map(|x| x.index() as u32).collect::<Vec<_>>());
        assert_eq!(tree.dominators(v).map(|c| c.collect::<Vec<_>>()), chain);
    }
}

#[test]
fn sparse_dense_multigraphs_with_unreachable_predecessors() {
    let mut rng = StdRng::seed_from_u64(0x2001_1979);
    for n in [2, 7, 17, 24, 59, 128] {
        for degree in [1, 2, 8, n] {
            for _ in 0..12 {
                let live = rng.random_range(1..n);
                let root = rng.random_range(0..live);
                let mut input: Vec<_> = (0..n * degree)
                    .map(|_| {
                        let u = rng.random_range(0..n);
                        (u, rng.random_range(0..if u < live { live } else { n }))
                    })
                    .collect();
                input.extend([
                    (root, root),
                    (n - 1, root),
                    (n - 1, root),
                    (root, 0),
                    (root, 0),
                ]);
                check(n, &input, root, true);
            }
        }
    }
}

#[test]
fn structured_irreducible_and_deep() {
    for kind in ["path", "ladder", "cfg", "random", "idfsquad"] {
        for n in [16, 64, 256, 1024] {
            check(n, &edges(kind, n, 4), 0, n <= 256);
        }
    }
    check(100, &edges("isolates", 100, 0), 6, true);
    // Properly nested loops around the midpoint of a long path. Each header
    // can jump to its exit, and each latch can return to its own header.
    let n = 50_001;
    let mut nested = edges("path", n, 0);
    for h in 0..n / 2 {
        nested.extend([(h, n - 1 - h), (n - 2 - h, h)]);
    }
    check(n, &nested, 0, false);
    check(100_000, &edges("path", 100_000, 0), 0, false);
}

#[test]
fn optimized_mir_and_published_flowgraph() {
    check(68, &edges("mir", 68, 0), 0, true);
    // LT Figs. 1 and 3, numbered R,A,...,L.
    let input = [
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 4),
        (2, 1),
        (2, 4),
        (2, 5),
        (3, 6),
        (3, 7),
        (4, 12),
        (12, 8),
        (5, 8),
        (8, 5),
        (8, 11),
        (6, 9),
        (7, 9),
        (7, 10),
        (10, 9),
        (9, 11),
        (11, 9),
        (11, 0),
    ];
    for root in 0..13 {
        check(13, &input, root, true);
    }
}
