use algo::dsu::workload::{
    WeightedEdge, bucket_kruskal, count_components, filter_kruskal, kruskal, kruskal_sorted, with_random_weights,
};
use algo::dsu::{FULL, HALVE, IndexLinked, Rem, SPLIT, SizeLinked, Textbook, UnionFind};
use algo::graph::generate::{erdos_renyi_edges, grid_edges, rmat_edges};
use criterion::{BenchmarkGroup, Criterion, Throughput, criterion_group, criterion_main, measurement::WallTime};
use std::hint::black_box;
use std::time::Duration;

/// petgraph 0.8 `UnionFind<u32>`: `u32` parents + `u8` ranks, union by rank,
/// path splitting in `find_mut`.
struct Petgraph(petgraph::unionfind::UnionFind<u32>);

impl UnionFind for Petgraph {
    const BYTES_PER_ELEMENT: usize = 5;
    fn new(n: usize) -> Self {
        Petgraph(petgraph::unionfind::UnionFind::new(n))
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    #[inline]
    fn find(&mut self, x: u32) -> u32 {
        self.0.find_mut(x)
    }
    #[inline]
    fn union(&mut self, a: u32, b: u32) -> bool {
        self.0.union(a, b)
    }
}

fn group<'a>(c: &'a mut Criterion, name: &str, elems: usize) -> BenchmarkGroup<'a, WallTime> {
    let mut g = c.benchmark_group(name);
    g.sample_size(10).throughput(Throughput::Elements(elems as u64));
    g.warm_up_time(Duration::from_secs(1));
    g
}

fn cc_group(c: &mut Criterion, name: &str, n: usize, e: &[(u32, u32)]) {
    let want = count_components::<Petgraph, 0>(n, e);
    eprintln!("{name}: n={n} m={} components={want}", e.len());
    let mut g = group(c, name, e.len());
    macro_rules! v {
        ($label:expr, $d:ty, $dist:expr) => {
            assert_eq!(count_components::<$d, $dist>(n, e), want, $label);
            g.bench_function($label, |b| b.iter(|| count_components::<$d, $dist>(n, black_box(e))));
        };
    }
    v!("petgraph", Petgraph, 0);
    v!("textbook", Textbook, 0);
    v!("size_full", SizeLinked<FULL>, 0);
    v!("size_split", SizeLinked<SPLIT>, 0);
    v!("size_halve", SizeLinked<HALVE>, 0);
    v!("index_split", IndexLinked<SPLIT>, 0);
    v!("index_halve", IndexLinked<HALVE>, 0);
    v!("rem", Rem<false>, 0);
    v!("rem_hash", Rem<true>, 0);
    v!("textbook_pf16", Textbook, 16);
    v!("petgraph_pf16", Petgraph, 16);
    v!("size_halve_pf16", SizeLinked<HALVE>, 16);
    v!("index_split_pf16", IndexLinked<SPLIT>, 16);
    v!("rem_pf1", Rem<false>, 1);
    v!("rem_pf8", Rem<false>, 8);
    v!("rem_pf16", Rem<false>, 16);
    v!("rem_pf32", Rem<false>, 32);
    v!("rem_pf64", Rem<false>, 64);
    v!("rem_pf128", Rem<false>, 128);
    v!("rem_hash_pf16", Rem<true>, 16);
    g.finish();
}

fn kruskal_group(c: &mut Criterion, name: &str, n: usize, e: &[WeightedEdge]) {
    let mut sorted = e.to_vec();
    sorted.sort_unstable_by_key(|e| e.w);
    let want = kruskal_sorted::<Petgraph, 0>(n, &sorted);
    eprintln!("{name}: n={n} m={} msf={want}", e.len());
    let mut g = group(c, &format!("{name}/presorted"), e.len());
    let s = &sorted[..];
    macro_rules! v {
        ($label:expr, $d:ty, $dist:expr) => {
            assert_eq!(kruskal_sorted::<$d, $dist>(n, s), want, $label);
            g.bench_function($label, |b| b.iter(|| kruskal_sorted::<$d, $dist>(n, black_box(s))));
        };
    }
    v!("petgraph", Petgraph, 0);
    v!("textbook", Textbook, 0);
    v!("size_split", SizeLinked<SPLIT>, 0);
    v!("size_halve", SizeLinked<HALVE>, 0);
    v!("index_split", IndexLinked<SPLIT>, 0);
    v!("rem", Rem<false>, 0);
    v!("rem_hash", Rem<true>, 0);
    v!("textbook_pf16", Textbook, 16);
    v!("size_halve_pf16", SizeLinked<HALVE>, 16);
    v!("rem_pf16", Rem<false>, 16);
    v!("rem_pf32", Rem<false>, 32);
    v!("rem_hash_pf16", Rem<true>, 16);
    g.finish();

    let mut g = group(c, &format!("{name}/with_sort"), e.len());
    macro_rules! w {
        ($label:expr, $f:expr) => {
            assert_eq!($f(n, e), want, $label);
            g.bench_function($label, |b| b.iter(|| $f(n, black_box(e))));
        };
    }
    w!("petgraph", kruskal::<Petgraph, 0>);
    w!("textbook", kruskal::<Textbook, 0>);
    w!("rem_pf16", kruskal::<Rem<false>, 16>);
    w!("filter_rem", filter_kruskal::<Rem<false>>);
    w!("bucket_petgraph", bucket_kruskal::<Petgraph, 0>);
    w!("bucket_rem", bucket_kruskal::<Rem<false>, 0>);
    w!("bucket_rem_pf16", bucket_kruskal::<Rem<false>, 16>);
    g.finish();
}

fn benches(c: &mut Criterion) {
    let n = 1_000_000;
    cc_group(c, "cc/er1e6", n, &erdos_renyi_edges(n, 4 * n, 11));
    let n = 1 << 20;
    cc_group(c, "cc/rmat20", n, &rmat_edges(20, 16, 0.57, 0.19, 0.19, 12));
    let n = 10_000_000;
    cc_group(c, "cc/er1e7", n, &erdos_renyi_edges(n, 4 * n, 13));

    let n = 1_000_000;
    kruskal_group(c, "kruskal/grid1000", n, &with_random_weights(&grid_edges(1000, 1000), 14));
    kruskal_group(c, "kruskal/er1e6", n, &with_random_weights(&erdos_renyi_edges(n, 4 * n, 15), 16));
}

criterion_group!(dsu, benches);
criterion_main!(dsu);
