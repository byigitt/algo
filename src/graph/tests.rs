use super::bfs::*;
use super::generate::{self, Rng};
use super::relabel;
use super::{Csr, UNREACHED};

type Bfs = fn(&Csr, u32) -> Vec<u32>;

const VARIANTS: [(&str, Bfs); 3] = [
    ("queue", bfs_queue),
    ("bitset", bfs_bitset),
    ("direction_optimizing", bfs_direction_optimizing),
];

/// Extreme thresholds force every switching path: always bottom-up,
/// never bottom-up, and immediate switch-back.
const PARAMS: [DoParams; 6] = [
    DoParams { alpha: 14, gamma: 1, beta: 24 },
    DoParams { alpha: 14, gamma: 0, beta: 24 },
    DoParams { alpha: u64::MAX, gamma: 0, beta: u64::MAX },
    DoParams { alpha: u64::MAX, gamma: 0, beta: 1 },
    DoParams { alpha: 1, gamma: 0, beta: 1 },
    DoParams { alpha: 0, gamma: 0, beta: 0 },
];

fn check_all(g: &Csr, src: u32) {
    let want = bfs_vecdeque(g, src);
    for (name, f) in VARIANTS {
        assert_eq!(f(g, src), want, "{name} src={src}");
    }
    for p in PARAMS {
        assert_eq!(bfs_direction_optimizing_with(g, src, p), want, "{p:?} src={src}");
    }
    let h = relabel::hubs_first(g);
    assert_eq!(bfs_direction_optimizing(&h, src), want, "hubs_first src={src}");
    for r in [relabel::by_degree(g), relabel::by_bfs(g)] {
        let d = bfs_direction_optimizing(&r.graph, r.source(src));
        assert_eq!(r.to_original(&d), want, "relabeled src={src}");
        let d = bfs_queue(&r.graph, r.source(src));
        assert_eq!(r.to_original(&d), want, "relabeled queue src={src}");
    }
}

/// Random multigraph with self-loops, isolated vertices and several
/// components (vertices split into `k` blocks with edges only inside blocks).
fn random_graph(rng: &mut Rng, n: usize) -> Csr {
    let k = 1 + rng.below(4) as usize;
    let m = rng.below(4 * n as u64 + 1) as usize;
    let mut edges = Vec::with_capacity(m + 4);
    let block = n.div_ceil(k);
    for _ in 0..m {
        let b = rng.below(k as u64) as usize * block;
        let len = block.min(n - b.min(n));
        if len == 0 {
            continue;
        }
        let u = (b + rng.below(len as u64) as usize) as u32;
        let v = (b + rng.below(len as u64) as usize) as u32;
        edges.push((u, v));
    }
    if n > 0 {
        let v = rng.below(n as u64) as u32;
        edges.push((v, v));
        edges.push((v, v));
        if let Some(&e) = edges.first() {
            edges.push(e);
        }
    }
    Csr::from_undirected_edges(n, &edges)
}

#[test]
fn empty_graph() {
    let g = Csr::from_undirected_edges(0, &[]);
    for (_, f) in VARIANTS {
        assert!(f(&g, 0).is_empty());
    }
    assert!(bfs_vecdeque(&g, 0).is_empty());
}

#[test]
fn single_vertex() {
    let g = Csr::from_undirected_edges(1, &[]);
    check_all(&g, 0);
    assert_eq!(bfs_direction_optimizing(&g, 0), vec![0]);
    let g = Csr::from_undirected_edges(1, &[(0, 0), (0, 0)]);
    check_all(&g, 0);
}

#[test]
fn isolated_source_and_padding() {
    // n not a multiple of 64, source isolated, rest a path.
    let n = 131;
    let edges: Vec<_> = (1..n as u32 - 1).map(|v| (v, v + 1)).collect();
    let g = Csr::from_undirected_edges(n, &edges);
    check_all(&g, 0);
    check_all(&g, 1);
    check_all(&g, 130);
    let d = bfs_direction_optimizing(&g, 0);
    assert!(d[1..].iter().all(|&x| x == UNREACHED));
}

#[test]
fn star_and_path() {
    let n = 1000;
    let star: Vec<_> = (1..n as u32).map(|v| (0, v)).collect();
    let g = Csr::from_undirected_edges(n, &star);
    check_all(&g, 0);
    check_all(&g, 999);
    let path: Vec<_> = (0..n as u32 - 1).map(|v| (v, v + 1)).collect();
    let g = Csr::from_undirected_edges(n, &path);
    check_all(&g, 500);
}

#[test]
fn randomized() {
    let mut rng = Rng::new(7);
    for _ in 0..300 {
        let n = 1 + rng.below(400) as usize;
        let g = random_graph(&mut rng, n);
        for _ in 0..3 {
            check_all(&g, rng.below(n as u64) as u32);
        }
    }
}

#[test]
fn generated_graphs() {
    let g = generate::graph500(12, 16, 1);
    for s in [0, 17, 4095] {
        check_all(&g, s);
    }
    let g = generate::erdos_renyi(5000, 2000, 2); // sparse: many components
    check_all(&g, 3);
    let g = generate::erdos_renyi(5000, 40000, 3);
    check_all(&g, 3);
    let g = generate::grid(40, 70);
    check_all(&g, 0);
    check_all(&g, 1234);
    assert_eq!(bfs_direction_optimizing(&g, 0)[40 * 70 - 1], 39 + 69);
}

#[test]
fn csr_build() {
    let g = Csr::from_undirected_edges(3, &[(0, 1), (1, 1), (0, 1)]);
    assert_eq!(g.m(), 6);
    assert_eq!(g.neighbors(0), &[1, 1]);
    assert_eq!(g.neighbors(1), &[0, 1, 1, 0]);
    assert_eq!(g.degree(2), 0);
    assert_eq!(g.traversed_edges(&bfs_queue(&g, 0)), 3);
}

#[test]
fn heuristic_directions() {
    use Direction::*;
    // Grid: frontiers stay tiny, so every level must be top-down.
    let g = generate::grid(100, 100);
    let (d, trace) = bfs_direction_optimizing_traced(&g, 0, DoParams::default());
    assert_eq!(d, bfs_queue(&g, 0));
    assert!(trace.iter().all(|&t| t == TopDown), "{trace:?}");
    // Scale-free graph: starts top-down, goes bottom-up in the middle.
    let g = generate::graph500(14, 16, 5);
    let src = (0..).find(|&v| g.degree(v) > 0).unwrap();
    let (d, trace) = bfs_direction_optimizing_traced(&g, src, DoParams::default());
    assert_eq!(d, bfs_queue(&g, src));
    assert_eq!(trace[0], TopDown);
    assert!(trace.contains(&BottomUp), "{trace:?}");
    // Forced bottom-up from the first level, never switching back.
    let p = DoParams { alpha: u64::MAX, gamma: 0, beta: u64::MAX };
    let (_, trace) = bfs_direction_optimizing_traced(&g, src, p);
    assert!(trace.iter().all(|&t| t == BottomUp), "{trace:?}");
}
