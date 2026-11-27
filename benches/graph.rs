use std::hint::black_box;
use std::time::Instant;

use algo::graph::bfs::*;
use algo::graph::generate::{self, Rng};
use algo::graph::relabel::{self, Relabeled};
use algo::graph::{Csr, UNREACHED};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

const SOURCES: usize = 8;

struct Workload {
    name: &'static str,
    g: Csr,
    sources: Vec<u32>,
    /// Mean Graph500 traversed edges per BFS over `sources`.
    edges: u64,
    by_degree: Relabeled,
    by_bfs: Relabeled,
    hubs_first: Csr,
}

fn workload(name: &'static str, g: Csr, seed: u64) -> Workload {
    let mut rng = Rng::new(seed);
    let mut sources = Vec::with_capacity(SOURCES);
    while sources.len() < SOURCES {
        let s = rng.below(g.n() as u64) as u32;
        if g.degree(s) > 0 {
            sources.push(s);
        }
    }
    let edges = sources
        .iter()
        .map(|&s| g.traversed_edges(&bfs_queue(&g, s)))
        .sum::<u64>()
        / SOURCES as u64;
    let t = Instant::now();
    let by_degree = relabel::by_degree(&g);
    let t_deg = t.elapsed();
    let t = Instant::now();
    let by_bfs = relabel::by_bfs(&g);
    let t_bfs = t.elapsed();
    let t = Instant::now();
    let hubs_first = relabel::hubs_first(&g);
    let t_hubs = t.elapsed();
    let reached = bfs_queue(&g, sources[0]).iter().filter(|&&d| d != UNREACHED).count();
    let levels = bfs_queue(&g, sources[0]).iter().filter(|&&d| d != UNREACHED).max().copied();
    eprintln!(
        "{name}: n={} arcs={} traversed_edges={edges} reached={reached} depth={levels:?} \
         relabel_degree={t_deg:?} relabel_bfs={t_bfs:?} hubs_first={t_hubs:?}",
        g.n(),
        g.m()
    );
    let (_, trace) = bfs_direction_optimizing_traced(&g, sources[0], DoParams::default());
    let dirs: String = trace
        .iter()
        .map(|&d| if d == Direction::TopDown { 'T' } else { 'B' })
        .collect();
    let dirs = if dirs.len() > 40 { format!("{}… ({} levels)", &dirs[..40], dirs.len()) } else { dirs };
    eprintln!("{name}: dir_opt levels from source 0: {dirs}");
    Workload { name, g, sources, edges, by_degree, by_bfs, hubs_first }
}

fn workloads() -> Vec<Workload> {
    vec![
        workload("rmat20", generate::graph500(20, 16, 1), 11),
        workload("er1m_d16", generate::erdos_renyi(1_000_000, 8_000_000, 2), 12),
        workload("grid1000", generate::grid(1000, 1000), 13),
    ]
}

/// Runs `f` on the sources round-robin; reported time is the mean per BFS.
fn bench_one(
    c: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    id: BenchmarkId,
    g: &Csr,
    sources: &[u32],
    f: impl Fn(&Csr, u32) -> Vec<u32>,
) {
    let mut i = 0;
    c.bench_function(id, |b| {
        b.iter(|| {
            let s = sources[i % sources.len()];
            i += 1;
            f(black_box(g), s)
        })
    });
}

fn bench_bfs(c: &mut Criterion) {
    for w in workloads() {
        let mut grp = c.benchmark_group(format!("bfs/{}", w.name));
        grp.sample_size(20);
        grp.throughput(Throughput::Elements(w.edges));
        let name = w.name;
        let vs: [(&str, Bfs); 5] = [
            ("vecdeque", bfs_vecdeque),
            ("queue", bfs_queue),
            ("bitset", bfs_bitset),
            ("dir_opt_beamer", |g, s| {
                bfs_direction_optimizing_with(g, s, DoParams { alpha: 14, gamma: 0, beta: 24 })
            }),
            ("dir_opt", bfs_direction_optimizing),
        ];
        for (v, f) in vs {
            bench_one(&mut grp, BenchmarkId::new(v, name), &w.g, &w.sources, f);
        }
        bench_one(&mut grp, BenchmarkId::new("dir_opt+hubsfirst", name), &w.hubs_first, &w.sources, bfs_direction_optimizing);
        for (tag, r) in [("degree", &w.by_degree), ("bfsorder", &w.by_bfs)] {
            let src: Vec<u32> = w.sources.iter().map(|&s| r.source(s)).collect();
            bench_one(&mut grp, BenchmarkId::new(format!("queue+{tag}"), name), &r.graph, &src, bfs_queue);
            bench_one(
                &mut grp,
                BenchmarkId::new(format!("dir_opt+{tag}"), name),
                &r.graph,
                &src,
                bfs_direction_optimizing,
            );
        }
        // Mapping distances back to original ids after a relabeled BFS.
        let d = bfs_direction_optimizing(&w.by_degree.graph, w.by_degree.source(w.sources[0]));
        grp.bench_function(BenchmarkId::new("remap_to_original", name), |b| {
            b.iter(|| w.by_degree.to_original(black_box(&d)))
        });
        grp.finish();
    }
}

type Bfs = fn(&Csr, u32) -> Vec<u32>;

/// alpha/beta sweep for the direction-optimizing switch (`cargo bench --bench
/// graph -- tune`).
fn bench_tune(c: &mut Criterion) {
    for w in workloads() {
        let mut grp = c.benchmark_group(format!("tune/{}", w.name));
        grp.sample_size(20);
        grp.throughput(Throughput::Elements(w.edges));
        for alpha in [2u64, 4, 8, 14, 32, 128] {
            for beta in [4u64, 24, 96, 1 << 40] {
                let p = DoParams { alpha, gamma: 1, beta };
                bench_one(
                    &mut grp,
                    BenchmarkId::new(format!("a{alpha}_b{beta}"), w.name),
                    &w.g,
                    &w.sources,
                    move |g, s| bfs_direction_optimizing_with(g, s, p),
                );
            }
        }
        grp.finish();
    }
}

criterion_group!(benches, bench_bfs, bench_tune);
criterion_main!(benches);
