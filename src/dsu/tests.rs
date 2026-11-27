use super::workload::{
    WeightedEdge, bucket_kruskal, count_components, filter_kruskal, kruskal, kruskal_sorted, with_random_weights,
};
use super::*;
use crate::graph::generate::{Rng, erdos_renyi_edges, grid_edges, rmat_edges};

/// petgraph's union-find (rank + path splitting) as the reference.
struct Petgraph(petgraph::unionfind::UnionFind<u32>);

impl UnionFind for Petgraph {
    const BYTES_PER_ELEMENT: usize = 5;
    fn new(n: usize) -> Self {
        Petgraph(petgraph::unionfind::UnionFind::new(n))
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn find(&mut self, x: u32) -> u32 {
        self.0.find_mut(x)
    }
    fn union(&mut self, a: u32, b: u32) -> bool {
        self.0.union(a, b)
    }
}

fn random_edges(rng: &mut Rng, n: usize, m: usize) -> Vec<(u32, u32)> {
    let mut e: Vec<(u32, u32)> = (0..m)
        .map(|_| (rng.below(n as u64) as u32, rng.below(n as u64) as u32))
        .collect();
    // Explicit self-loops and duplicates.
    if n > 0 {
        for _ in 0..m / 8 + 1 {
            let x = rng.below(n as u64) as u32;
            e.push((x, x));
            let i = rng.below(e.len() as u64) as usize;
            let (a, b) = e[i];
            e.push((b, a));
            e.push((a, b));
        }
    }
    let mut r = Rng::new(rng.next_u64());
    for i in (1..e.len()).rev() {
        e.swap(i, r.below(i as u64 + 1) as usize);
    }
    e
}

/// Replays `ops` on `D` and the petgraph reference, checking every
/// `union`/`same` answer and the final canonical partition.
fn check_variant<D: UnionFind>(name: &str, n: usize, edges: &[(u32, u32)], probes: &[(u32, u32)]) {
    let mut d = D::new(n);
    let mut r = Petgraph::new(n);
    assert_eq!(d.len(), n);
    for (i, &(a, b)) in edges.iter().enumerate() {
        assert_eq!(d.union(a, b), r.union(a, b), "{name}: union #{i} ({a},{b}) n={n}");
        if i % 3 == 0 {
            let (x, y) = probes[i % probes.len()];
            assert_eq!(d.same(x, y), r.same(x, y), "{name}: same({x},{y}) after #{i}");
        }
    }
    for &(x, y) in probes {
        assert_eq!(d.same(x, y), r.same(x, y), "{name}: final same({x},{y})");
        let (fx, fy) = (d.find(x), d.find(y));
        assert_eq!(d.find(fx), fx, "{name}: find result is a root");
        assert_eq!(fx == fy, r.same(x, y));
    }
    assert_eq!(canonical_labels(&mut d), canonical_labels(&mut r), "{name}: partition n={n}");
}

fn check_all(n: usize, edges: &[(u32, u32)], rng: &mut Rng) {
    if n == 0 {
        assert!(edges.is_empty());
        assert!(canonical_labels(&mut Rem::<false>::new(0)).is_empty());
    } else {
        let p: Vec<(u32, u32)> =
            (0..64).map(|_| (rng.below(n as u64) as u32, rng.below(n as u64) as u32)).collect();
        let p = &p[..];
        check_variant::<Textbook>("textbook", n, edges, p);
        check_variant::<SizeLinked<FULL>>("size_full", n, edges, p);
        check_variant::<SizeLinked<SPLIT>>("size_split", n, edges, p);
        check_variant::<SizeLinked<HALVE>>("size_halve", n, edges, p);
        check_variant::<IndexLinked<SPLIT>>("index_split", n, edges, p);
        check_variant::<IndexLinked<HALVE>>("index_halve", n, edges, p);
        check_variant::<Rem<false>>("rem", n, edges, p);
        check_variant::<Rem<true>>("rem_hash", n, edges, p);
    }
    let cc = count_components::<Petgraph, 0>(n, edges);
    assert_eq!(count_components::<Textbook, 0>(n, edges), cc);
    assert_eq!(count_components::<Textbook, 16>(n, edges), cc);
    assert_eq!(count_components::<SizeLinked<SPLIT>, 0>(n, edges), cc);
    assert_eq!(count_components::<SizeLinked<HALVE>, 8>(n, edges), cc);
    assert_eq!(count_components::<IndexLinked<SPLIT>, 16>(n, edges), cc);
    assert_eq!(count_components::<Rem<false>, 0>(n, edges), cc);
    assert_eq!(count_components::<Rem<false>, 1>(n, edges), cc);
    assert_eq!(count_components::<Rem<false>, 16>(n, edges), cc);
    assert_eq!(count_components::<Rem<true>, 32>(n, edges), cc);
}

fn check_mst(n: usize, edges: &[WeightedEdge]) {
    let want = kruskal::<Petgraph, 0>(n, edges);
    let mut sorted = edges.to_vec();
    sorted.sort_by_key(|e| e.w);
    assert_eq!(kruskal_sorted::<Textbook, 0>(n, &sorted), want, "n={n}");
    assert_eq!(kruskal_sorted::<SizeLinked<HALVE>, 0>(n, &sorted), want);
    assert_eq!(kruskal_sorted::<IndexLinked<SPLIT>, 16>(n, &sorted), want);
    assert_eq!(kruskal_sorted::<Rem<false>, 0>(n, &sorted), want);
    assert_eq!(kruskal_sorted::<Rem<false>, 16>(n, &sorted), want);
    assert_eq!(kruskal_sorted::<Rem<true>, 16>(n, &sorted), want);
    assert_eq!(kruskal::<Rem<false>, 16>(n, edges), want);
    assert_eq!(filter_kruskal::<Rem<false>>(n, edges), want, "filter n={n} m={}", edges.len());
    assert_eq!(filter_kruskal::<SizeLinked<SPLIT>>(n, edges), want);
    assert_eq!(filter_kruskal::<Textbook>(n, edges), want);
    assert_eq!(bucket_kruskal::<Rem<false>, 0>(n, edges), want, "bucket n={n}");
    assert_eq!(bucket_kruskal::<Rem<false>, 16>(n, edges), want);
    assert_eq!(bucket_kruskal::<Petgraph, 0>(n, edges), want);
}

/// Exhaustive-ish reference for tiny graphs: Prim-free brute force by
/// sorting and a naive label-relabel union.
fn naive_msf(n: usize, edges: &[WeightedEdge]) -> u64 {
    let mut label: Vec<usize> = (0..n).collect();
    let mut e = edges.to_vec();
    e.sort_by_key(|e| e.w);
    let mut total = 0;
    for x in e {
        let (a, b) = (label[x.u as usize], label[x.v as usize]);
        if a != b {
            total += x.w as u64;
            for l in &mut label {
                if *l == b {
                    *l = a;
                }
            }
        }
    }
    total
}

#[test]
fn edge_cases() {
    let mut rng = Rng::new(1);
    check_all(0, &[], &mut rng);
    check_all(1, &[], &mut rng);
    check_all(1, &[(0, 0), (0, 0)], &mut rng);
    check_all(2, &[(0, 1), (1, 0), (0, 0), (1, 1), (0, 1)], &mut rng);
    check_all(5, &[], &mut rng);
    // Path in both directions and a star.
    let path: Vec<(u32, u32)> = (0..99).map(|i| (i, i + 1)).collect();
    check_all(100, &path, &mut rng);
    let rpath: Vec<(u32, u32)> = (0..99).rev().map(|i| (i + 1, i)).collect();
    check_all(100, &rpath, &mut rng);
    let star: Vec<(u32, u32)> = (1..100).map(|i| (i, 0)).collect();
    check_all(100, &star, &mut rng);
    assert_eq!(count_components::<Rem<false>, 16>(100, &star), 1);
    assert_eq!(count_components::<Rem<false>, 16>(7, &[]), 7);

    for n in [0, 1, 2] {
        assert_eq!(kruskal::<Rem<false>, 0>(n, &[]), 0);
        assert_eq!(filter_kruskal::<Rem<false>>(n, &[]), 0);
    }
    let loops = [WeightedEdge { u: 0, v: 0, w: 5 }, WeightedEdge { u: 0, v: 0, w: 1 }];
    check_mst(1, &loops);
    let dup = [
        WeightedEdge { u: 0, v: 1, w: 7 },
        WeightedEdge { u: 1, v: 0, w: 3 },
        WeightedEdge { u: 0, v: 1, w: 3 },
        WeightedEdge { u: 2, v: 2, w: 0 },
    ];
    check_mst(3, &dup);
    assert_eq!(kruskal::<Textbook, 0>(3, &dup), 3);
}

#[test]
fn randomized_partitions() {
    let mut rng = Rng::new(42);
    for t in 0..400 {
        let n = match t % 4 {
            0 => rng.below(8) as usize,
            1 => rng.below(64) as usize + 1,
            2 => rng.below(500) as usize + 1,
            _ => rng.below(3000) as usize + 1,
        };
        let m = if n == 0 { 0 } else { rng.below(3 * n as u64 + 2) as usize };
        let e = if n == 0 { vec![] } else { random_edges(&mut rng, n, m) };
        check_all(n, &e, &mut rng);
    }
}

#[test]
fn structured_graphs() {
    let mut rng = Rng::new(7);
    check_all(1 << 12, &rmat_edges(12, 4, 0.57, 0.19, 0.19, 3), &mut rng);
    check_all(40 * 70, &grid_edges(40, 70), &mut rng);
    check_all(20_000, &erdos_renyi_edges(20_000, 15_000, 5), &mut rng);
    check_all(20_000, &erdos_renyi_edges(20_000, 80_000, 6), &mut rng);
}

#[test]
fn randomized_mst() {
    let mut rng = Rng::new(99);
    for t in 0..300 {
        let n = rng.below(if t % 3 == 0 { 12 } else { 400 }) as usize;
        let m = if n == 0 { 0 } else { rng.below(4 * n as u64 + 2) as usize };
        let raw = if n == 0 { vec![] } else { random_edges(&mut rng, n, m) };
        let range = [2u64, 50, 1 << 32][t % 3];
        let e: Vec<WeightedEdge> =
            raw.iter().map(|&(u, v)| WeightedEdge { u, v, w: rng.below(range) as u32 }).collect();
        check_mst(n, &e);
        if n <= 60 {
            assert_eq!(kruskal::<Rem<false>, 0>(n, &e), naive_msf(n, &e));
        }
    }
}

#[test]
fn large_mst_and_filter_paths() {
    // Large enough that Filter-Kruskal partitions several levels.
    let g = grid_edges(60, 90);
    check_mst(60 * 90, &with_random_weights(&g, 1));
    let er = erdos_renyi_edges(5000, 40_000, 2);
    check_mst(5000, &with_random_weights(&er, 3));
    // Many ties and all-equal weights (pivot = max / all equal paths).
    let mut rng = Rng::new(5);
    let tied: Vec<WeightedEdge> =
        er.iter().map(|&(u, v)| WeightedEdge { u, v, w: rng.below(3) as u32 }).collect();
    check_mst(5000, &tied);
    // Skewed weights (most tiny, a few huge) and a span near u32::MAX.
    let skew: Vec<WeightedEdge> = er
        .iter()
        .map(|&(u, v)| {
            let r = rng.next_u64();
            WeightedEdge { u, v, w: (r as u32) >> (r >> 59) }
        })
        .collect();
    check_mst(5000, &skew);
    let top: Vec<WeightedEdge> =
        er.iter().map(|&(u, v)| WeightedEdge { u, v, w: u32::MAX - rng.below(5000) as u32 }).collect();
    check_mst(5000, &top);
    let flat: Vec<WeightedEdge> = er.iter().map(|&(u, v)| WeightedEdge { u, v, w: 9 }).collect();
    check_mst(5000, &flat);
    // Disconnected forest: two separate blocks.
    let mut two: Vec<WeightedEdge> = with_random_weights(&erdos_renyi_edges(3000, 12_000, 8), 4);
    two.extend(with_random_weights(&erdos_renyi_edges(3000, 12_000, 9), 5).into_iter().map(
        |e| WeightedEdge { u: e.u + 3000, v: e.v + 3000, w: e.w },
    ));
    check_mst(6000, &two);
}
