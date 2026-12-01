use petgraph::graph::DiGraph;
use rand::{Rng, SeedableRng, rngs::StdRng};

pub type Edge = (u32, u32);

pub fn petgraph(n: u32, edges: &[Edge]) -> DiGraph<(), ()> {
    let mut g = DiGraph::with_capacity(n as usize, edges.len());
    for _ in 0..n {
        g.add_node(());
    }
    for &(u, v) in edges {
        g.add_edge(u.into(), v.into(), ());
    }
    g
}

pub fn edges(kind: &str, n: u32, degree: u32) -> Vec<Edge> {
    match kind {
        "mir" => {
            // Successor lists of the optimized MIR for scc::Csr::visit.
            let rows = include_str!("scc-visit.cfg");
            assert_eq!(rows.lines().count(), n as usize);
            rows.lines()
                .enumerate()
                .flat_map(|(v, row)| {
                    row.split_whitespace()
                        .filter(|&w| w != "-")
                        .map(move |w| (v as u32, w.parse::<u32>().expect("invalid MIR successor")))
                })
                .collect()
        }
        "path" => (1..n).map(|i| (i - 1, i)).collect(),
        "ladder" => {
            // Parallel rails with bidirectional rungs.
            let mut edges = vec![(0, 1)];
            edges.extend((2..n).map(|i| (i - 2, i)));
            edges.push((1, 0));
            for i in (3..n).step_by(2) {
                edges.extend([(i - 1, i), (i, i - 1)]);
            }
            edges
        }
        "cfg" => {
            // Two nested natural loops per region, with diamonds in both bodies.
            let region = [
                (0, 1),
                (0, 15),
                (1, 2),
                (1, 3),
                (2, 4),
                (3, 4),
                (4, 5),
                (4, 11),
                (5, 6),
                (5, 7),
                (6, 8),
                (7, 8),
                (8, 9),
                (9, 4),
                (9, 10),
                (10, 11),
                (11, 12),
                (11, 13),
                (12, 14),
                (13, 14),
                (14, 0),
                (14, 15),
            ];
            let mut edges = Vec::new();
            for base in (0..n).step_by(16) {
                if n - base >= 16 {
                    edges.extend(region.map(|(u, v)| (base + u, base + v)));
                    if base + 16 < n {
                        edges.push((base + 15, base + 16));
                    }
                } else {
                    edges.extend((base + 1..n).map(|v| (v - 1, v)));
                }
            }
            edges
        }
        "random" => {
            let mut rng = StdRng::seed_from_u64(0x1979_2006);
            let mut edges = Vec::with_capacity(n as usize * degree as usize);
            for u in 0..n {
                edges.extend((0..degree).map(|_| (u, rng.random_range(0..n))));
            }
            edges
        }
        "idfsquad" => {
            assert!(n >= 4 && (n - 1).is_multiple_of(3));
            let k = (n - 1) / 3;
            // GTW p. 81. DFS must descend the x rail before taking x_i -> y_i.
            let mut edges = vec![(0, 1), (0, 3)];
            for i in 0..k {
                let x = 3 * i + 1;
                if i + 1 < k {
                    edges.push((x, x + 3));
                    edges.push((x + 1, x + 5));
                }
                edges.extend([(x, x + 1), (x + 1, x + 2), (x + 2, x + 1)]);
            }
            edges
        }
        "isolates" => (1..16).map(|i| (i - 1, i)).collect(),
        "clustered" | "scattered" => {
            assert!(n >= 1024);
            let stride = if kind == "clustered" { 1 } else { n / 1024 };
            (1..1024).map(|i| ((i - 1) * stride, i * stride)).collect()
        }
        _ => panic!("unknown graph {kind}"),
    }
}
