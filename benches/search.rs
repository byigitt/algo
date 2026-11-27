//! Static sorted-u32 lower bound: std `partition_point` vs Eytzinger vs S+ tree.
//!
//! Per size, three modes over 1e5 random queries:
//! - `single`: independent `lower_bound` calls (throughput; OoO may overlap).
//! - `batch`: one `lower_bound_batch` call.
//! - `latency`: each query depends on the previous answer (no overlap).

use algo::search::{Eytzinger, LowerBound, STree, Sorted};
use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::hint::black_box;

const QUERIES: usize = 100_000;

/// Generic (not `dyn`) so each variant's search inlines into the loop.
fn run<T: LowerBound>(g: &mut BenchmarkGroup<WallTime>, name: &str, n: usize, v: &T, qs: &[u32]) {
    let extra = v.heap_bytes() as f64 / (n * 4) as f64 - 1.0;
    eprintln!("mem n={n} {name}: {} B, extra {:.3}%", v.heap_bytes(), extra * 100.0);
    let mut out = vec![0usize; qs.len()];
    g.bench_function(BenchmarkId::new("single", name), |b| {
        b.iter(|| {
            let mut s = 0usize;
            for &q in qs {
                s = s.wrapping_add(v.lower_bound(black_box(q)));
            }
            s
        })
    });
    g.bench_function(BenchmarkId::new("batch", name), |b| {
        b.iter(|| {
            v.lower_bound_batch(black_box(qs), &mut out);
            black_box(&out);
        })
    });
    g.bench_function(BenchmarkId::new("latency", name), |b| {
        b.iter(|| {
            let mut prev = 0usize;
            for &q in qs {
                prev = v.lower_bound(q ^ (prev as u32 & 1));
            }
            prev
        })
    });
}

fn bench(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(42);
    let qs: Vec<u32> = (0..QUERIES).map(|_| rng.random()).collect();
    let filter: Option<Vec<u32>> = std::env::var("SEARCH_LOGS")
        .ok()
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect());
    for log in [10u32, 14, 18, 22, 25] {
        if filter.as_ref().is_some_and(|f| !f.contains(&log)) {
            continue;
        }
        let n = 1usize << log;
        let mut keys: Vec<u32> = (0..n).map(|_| rng.random()).collect();
        keys.sort_unstable();
        let mut g = c.benchmark_group(format!("search/2^{log}"));
        g.throughput(Throughput::Elements(QUERIES as u64));
        run(&mut g, "eytzinger", n, &Eytzinger::new(&keys), &qs);
        run(&mut g, "stree16", n, &STree::<16>::new(&keys), &qs);
        run(&mut g, "stree32", n, &STree::<32>::new(&keys), &qs);
        run(&mut g, "std", n, &Sorted(keys), &qs);
        g.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
