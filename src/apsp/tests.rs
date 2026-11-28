use super::*;
use petgraph::algo::BoundedMeasure;
use petgraph::graph::{Graph, NodeIndex};
use petgraph::{Directed, EdgeType, Undirected};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

type Edges<W> = Vec<(u32, u32, W)>;

/// petgraph's result as a row-major `Vec`, or `Err`.
fn petgraph_fw<W: Weight + BoundedMeasure, Ty: EdgeType>(n: usize, edges: &[(u32, u32, W)]) -> Result<Vec<W>, NegativeCycle> {
    let mut g: Graph<(), W, Ty> = Graph::default();
    for _ in 0..n {
        g.add_node(());
    }
    for &(s, t, w) in edges {
        g.add_edge(NodeIndex::new(s as usize), NodeIndex::new(t as usize), w);
    }
    let m = petgraph::algo::floyd_warshall(&g, |e| *e.weight()).map_err(|_| NegativeCycle)?;
    assert_eq!(m.len(), n * n);
    Ok((0..n * n).map(|x| m[&(NodeIndex::new(x / n), NodeIndex::new(x % n))]).collect())
}

fn flat<W: Weight>(a: &Apsp<W>) -> Vec<W> {
    (0..a.n()).flat_map(|i| a.row(i).to_vec()).collect()
}

/// Weight types under test; only `i32` has the path variant.
trait TestWeight: Weight + BoundedMeasure + Into<i128> {
    fn paths(n: usize, edges: &[(u32, u32, Self)], directed: bool) -> Option<Result<Apsp<Self>, NegativeCycle>>;
}
impl TestWeight for i32 {
    fn paths(n: usize, edges: &[(u32, u32, i32)], directed: bool) -> Option<Result<Apsp<i32>, NegativeCycle>> {
        let p = floyd_warshall_paths(n, edges, directed);
        if let Ok(p) = &p {
            check_paths(n, edges, directed, p);
        }
        Some(p.map(|p| p.apsp))
    }
}
impl TestWeight for i64 {
    fn paths(_: usize, _: &[(u32, u32, i64)], _: bool) -> Option<Result<Apsp<i64>, NegativeCycle>> {
        None
    }
}

/// Every implementation (all block sizes, paths, naive, checked) equals petgraph exactly.
/// Returns whether petgraph reported a negative cycle.
fn check<W: TestWeight>(n: usize, edges: &[(u32, u32, W)], directed: bool) -> bool {
    let want = if directed { petgraph_fw::<W, Directed>(n, edges) } else { petgraph_fw::<W, Undirected>(n, edges) };
    let ctx = format!("n={n} m={} directed={directed}", edges.len());
    let same = |name: &str, got: Result<Apsp<W>, NegativeCycle>| match (&want, got) {
        (Ok(w), Ok(g)) => {
            let g = flat(&g);
            if let Some(x) = (0..n * n).find(|&x| w[x] != g[x]) {
                panic!("{name} {ctx}: d[{}][{}] = {:?}, petgraph {:?}", x / n, x % n, g[x], w[x]);
            }
        }
        (Err(_), Err(_)) => {}
        (w, g) => panic!("{name} {ctx}: petgraph ok={} ours ok={}", w.is_ok(), g.is_ok()),
    };
    for b in [16, 32, 48, 64, 128] {
        same(&format!("blocked b={b}"), floyd_warshall_with_block(n, edges, directed, b));
    }
    same("default", floyd_warshall(n, edges, directed));
    same("naive", naive_floyd_warshall(n, edges, directed));
    same("checked", checked_floyd_warshall(n, edges, directed));
    if let Some(p) = W::paths(n, edges, directed) {
        same("paths", p);
    }
    want.is_err()
}

/// Next-hop chains never cycle; every returned path uses real edges and sums
/// to the distance; under the precondition a path exists whenever
/// `d < MAX - 2 (N - 1) W`.
fn check_paths(n: usize, edges: &[(u32, u32, i32)], directed: bool, p: &ApspPaths) {
    let mut w = vec![None::<i128>; n * n];
    let mut most_neg = 0i32;
    for &(s, t, x) in edges {
        let (s, t) = (s as usize, t as usize);
        if s == t || x == i32::MAX {
            continue;
        }
        most_neg = most_neg.min(x);
        for (a, b) in [(s, t), (t, s)].into_iter().take(if directed { 1 } else { 2 }) {
            let e = &mut w[a * n + b];
            *e = Some(e.map_or(x.into(), |y| y.min(x.into())));
        }
    }
    let big_n = padded(n) as i128;
    let fast = i32::fast_ok(padded(n), most_neg);
    let threshold = i128::from(i32::MAX) - 2 * (big_n - 1) * -i128::from(most_neg);
    let d = p.distances();
    for i in 0..n {
        for j in 0..n {
            let mut u = i;
            for _ in 0..=n {
                match p.next_hop(u, j) {
                    Some(h) if u != j => u = h,
                    _ => break,
                }
            }
            assert!(u == j || p.next_hop(u, j).is_none(), "next-hop cycle {i}->{j}");
            let dij = i128::from(d.dist(i, j));
            match p.path(i, j) {
                Some(path) => {
                    assert_eq!((path[0], *path.last().unwrap()), (i, j));
                    let len: i128 = path.windows(2).map(|e| w[e[0] * n + e[1]].expect("path uses a non-edge")).sum();
                    assert_eq!(len, dij, "path {i}->{j} weight");
                }
                None => assert!(!fast || dij >= threshold, "{i}->{j}: no path but d = {dij} < {threshold}"),
            }
        }
    }
}

fn random_edges<W: Copy>(rng: &mut StdRng, n: usize, p: f64, mut w: impl FnMut(&mut StdRng, usize, usize) -> W) -> Edges<W> {
    let mut e = Vec::new();
    for s in 0..n {
        for t in 0..n {
            if rng.random_bool(p) {
                e.push((s as u32, t as u32, w(rng, s, t)));
            }
        }
    }
    e
}

const SIZES: [usize; 14] = [0, 1, 2, 3, 7, 15, 16, 17, 31, 33, 64, 65, 100, 150];

#[test]
fn dense_and_sparse_nonnegative() {
    let mut rng = StdRng::seed_from_u64(1);
    for &n in &SIZES {
        for p in [1.0, 0.3, 0.05, 2.0 / (n.max(1) as f64)] {
            let e = random_edges(&mut rng, n, p.min(1.0), |r, _, _| r.random_range(0..1000i32));
            assert!(!check(n, &e, true));
            let e = random_edges(&mut rng, n, p.min(1.0) / 2.0, |r, _, _| r.random_range(0..1000i32));
            assert!(!check(n, &e, false));
        }
    }
}

#[test]
fn disconnected_components_and_isolated() {
    let mut rng = StdRng::seed_from_u64(2);
    for &n in &[20usize, 47, 96, 130] {
        // Edges only inside 4 groups by residue; vertices >= n - 5 isolated.
        let e = random_edges(&mut rng, n, 0.2, |r, _, _| r.random_range(-3..50i32))
            .into_iter()
            .filter(|&(s, t, _)| s % 4 == t % 4 && (s as usize) < n - 5 && (t as usize) < n - 5)
            .collect::<Vec<_>>();
        check(n, &e, true);
    }
}

/// Johnson-style reweighting `w + p(s) - p(t)` of non-negative weights: many
/// negative edges, zero-weight edges, never a negative cycle.
fn potential_edges(rng: &mut StdRng, n: usize, p: f64, wmax: i64, pmax: i64) -> Edges<i64> {
    let pot: Vec<i64> = (0..n).map(|_| rng.random_range(0..=pmax)).collect();
    random_edges(rng, n, p, |r, s, t| r.random_range(0..=wmax) + pot[s] - pot[t])
}

#[test]
fn negative_edges_without_negative_cycles() {
    let mut rng = StdRng::seed_from_u64(3);
    for &n in &SIZES {
        for p in [1.0, 0.2, 0.03] {
            let e = potential_edges(&mut rng, n, p, 20, 1000);
            let e32: Edges<i32> = e.iter().map(|&(s, t, w)| (s, t, w as i32)).collect();
            assert!(!check(n, &e32, true), "no negative cycle expected");
            assert!(!check(n, &e, true));
            // Zero-weight cycles everywhere.
            let z: Edges<i32> = random_edges(&mut rng, n, p, |r, _, _| r.random_range(0..2i32));
            assert!(!check(n, &z, true));
        }
    }
}

#[test]
fn negative_cycles_detected_like_petgraph() {
    let mut rng = StdRng::seed_from_u64(4);
    let (mut errs, mut oks) = (0, 0);
    for round in 0..300 {
        let n = [2, 5, 16, 17, 40, 70][round % 6];
        let p = rng.random_range(0.02..0.5);
        let e = random_edges(&mut rng, n, p, |r, _, _| r.random_range(-10..60i32));
        if check(n, &e, true) { errs += 1 } else { oks += 1 }
    }
    assert!(errs > 30 && oks > 30, "errs={errs} oks={oks}");
    // Undirected: any negative edge is a 2-cycle.
    assert!(check(3, &[(0, 1, -1i32)], false));
    // Negative self-loops are ignored by petgraph (diagonal reset to 0).
    assert!(!check(3, &[(1, 1, -5i32), (0, 1, 2)], true));
}

#[test]
fn values_near_overflow() {
    let mut rng = StdRng::seed_from_u64(5);
    for &n in &[2usize, 9, 16, 33, 80] {
        for case in 0..6 {
            let e: Edges<i32> = random_edges(&mut rng, n, 0.3, |r, _, _| match case {
                0 => r.random_range(i32::MAX / 2 - 1000..=i32::MAX / 2 + 1000),
                1 => r.random_range(i32::MAX - 100..=i32::MAX),
                2 => [i32::MAX - 1, i32::MAX, 0, -1][r.random_range(0..4)],
                // big positives mixed with negatives: `MAX - x` values appear
                3 => if r.random_bool(0.3) { r.random_range(-1000..0) } else { r.random_range(i32::MAX / 3..i32::MAX) },
                4 => r.random_range(i32::MAX / 4..i32::MAX / 2),
                _ => r.random_range(-(1 << 22)..(1 << 24)),
            });
            check(n, &e, true);
            let e64: Edges<i64> =
                e.iter().map(|&(s, t, w)| (s, t, if w >= i32::MAX / 2 { i64::MAX - (i32::MAX - w) as i64 } else { w as i64 })).collect();
            check(n, &e64, true);
        }
    }
}

#[test]
fn unreachable_pairs_get_petgraph_max_minus_x_values() {
    // 0 -> 1 has no path, but 2 -> 1 costs -5, so petgraph stores MAX - 5.
    let e = [(2u32, 1u32, -5i32)];
    let a = floyd_warshall(3, &e, true).unwrap();
    assert_eq!(a.dist(0, 1), i32::MAX - 5);
    assert_eq!(petgraph_fw::<i32, Directed>(3, &e).unwrap()[1], i32::MAX - 5);
    let p = floyd_warshall_paths(3, &e, true).unwrap();
    assert_eq!(p.path(0, 1), None);
    assert_eq!(p.path(2, 1), Some(vec![2, 1]));
    check(3, &e, true);
}

#[test]
fn precondition_fallback_is_exact() {
    let mut rng = StdRng::seed_from_u64(6);
    // W = 2^29 with N = 16: 2 * 15 * 2^29 > 2^31 -> scalar checked fallback.
    assert!(!i32::fast_ok(16, -(1 << 29)));
    assert!(i32::fast_ok(16, -(1 << 26)));
    assert!(i32::fast_ok(1 << 20, -1024));
    assert!(!i64::fast_ok(1 << 20, i64::MIN / 4));
    let (mut errs, mut oks) = (0, 0);
    for round in 0..200 {
        let n = [3, 8, 16, 21][round % 4];
        let e = random_edges(&mut rng, n, 0.4, |r, _, _| match r.random_range(0..3) {
            0 => r.random_range(i32::MIN..-(1 << 28)),
            1 => r.random_range(i32::MAX / 2..i32::MAX),
            _ => r.random_range(-100..100),
        });
        if check(n, &e, true) { errs += 1 } else { oks += 1 }
        let e64: Edges<i64> = e.iter().map(|&(s, t, w)| (s, t, (w as i64) << 32)).collect();
        check(n, &e64, true);
    }
    assert!(errs > 10 && oks > 10, "errs={errs} oks={oks}");
    // Potential-reweighted graphs with huge negative edges but no negative cycle.
    for &n in &[5usize, 20, 40] {
        let e = potential_edges(&mut rng, n, 0.5, 10, (i32::MAX / 4) as i64);
        let e32: Edges<i32> = e.iter().map(|&(s, t, w)| (s, t, w as i32)).collect();
        assert!(!check(n, &e32, true));
    }
}

#[test]
fn parallel_edges_and_undirected() {
    let mut rng = StdRng::seed_from_u64(7);
    for &n in &[4usize, 17, 50] {
        let mut e = random_edges(&mut rng, n, 0.3, |r, _, _| r.random_range(0..100i32));
        let extra: Edges<i32> = e.iter().map(|&(s, t, w)| (s, t, w - rng.random_range(-5..5))).collect();
        e.extend(extra);
        check(n, &e, true);
        check(n, &e, false);
        let e64: Edges<i64> = e.iter().map(|&(s, t, w)| (s, t, w as i64 * 1_000_000_007)).collect();
        check(n, &e64, false);
    }
}

#[test]
fn larger_random_matrices() {
    let mut rng = StdRng::seed_from_u64(8);
    for &n in &[257usize, 300] {
        let e = potential_edges(&mut rng, n, 0.05, 1000, 5000);
        let e32: Edges<i32> = e.iter().map(|&(s, t, w)| (s, t, w as i32)).collect();
        assert!(!check(n, &e32, true));
    }
}

/// Zero-weight cycles across several blocks: plain next-hop blocked FW forms
/// pointer cycles here (n = 130, weights 0..3: 239 of 155,625 pairs before the
/// hop tie-break); the key variant must not.
#[test]
fn paths_with_zero_weight_cycles_multi_block() {
    let mut rng = StdRng::seed_from_u64(9);
    for &n in &[65usize, 100, 130, 200] {
        for p in [0.3, 0.05] {
            let e = random_edges(&mut rng, n, p, |r, _, _| r.random_range(0..3i32));
            assert!(!check(n, &e, true));
            let e = random_edges(&mut rng, n, p / 2.0, |r, _, _| r.random_range(0..2i32));
            assert!(!check(n, &e, false));
        }
        let e: Edges<i32> = potential_edges(&mut rng, n, 0.1, 1, 50).into_iter().map(|(s, t, w)| (s, t, w as i32)).collect();
        assert!(!check(n, &e, true));
    }
}
