//! Subset-sum reachability: byte DP vs plain bitset shift-OR vs optimized.
//!
//! Per workload two groups: `full/<case>` builds the whole reachable set,
//! `max/<case>` asks only for the largest reachable sum <= C.
//! `DP_CASES=dense,dup` restricts workloads; `DP_SKIP_BYTES=1` skips the
//! slow byte baseline.

use algo::dp::{
    max_reachable, max_reachable_bytes, max_reachable_naive, reachable, reachable_bytes,
    reachable_naive,
};
use criterion::{Criterion, criterion_group, criterion_main};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::hint::black_box;

fn cases() -> Vec<(&'static str, Vec<u32>, u32)> {
    let mut rng = StdRng::seed_from_u64(7);
    let dense: Vec<u32> = (0..1000).map(|_| rng.random_range(1..=1000)).collect();
    let dup: Vec<u32> = (0..10_000).map(|_| rng.random_range(1..=100)).collect();
    let wide: Vec<u32> = (0..200).map(|_| rng.random_range(10_000..=100_000)).collect();
    // Residue adversary (algorithmica): sums are 0 or 1 mod 64, C is 2 mod 64,
    // so C is unreachable and no word ever saturates.
    let mut adv = vec![1u32];
    adv.extend((1..2000).map(|k| 64 * k));
    vec![
        ("dense", dense, 1_000_000),
        ("dup", dup, 1_000_000),
        ("wide", wide, 10_000_000),
        ("unreach", adv, 1_000_002),
    ]
}

fn bench(c: &mut Criterion) {
    let only: Option<Vec<String>> =
        std::env::var("DP_CASES").ok().map(|s| s.split(',').map(str::to_owned).collect());
    let skip_bytes = std::env::var("DP_SKIP_BYTES").is_ok();
    for (name, w, cap) in cases() {
        if only.as_ref().is_some_and(|o| !o.iter().any(|x| x == name)) {
            continue;
        }
        let opt = reachable(&w, cap);
        let best = max_reachable(&w, cap);
        let total: u64 = w.iter().map(|&x| u64::from(x)).sum();
        eprintln!(
            "case {name}: n={} C={cap} T={total} max={best} count={} bytes-state={} B bit-state={} B",
            w.len(),
            opt.count(),
            cap as usize + 1,
            opt.heap_bytes()
        );
        if !skip_bytes {
            assert_eq!(reachable_bytes(&w, cap).count(), opt.count());
            assert_eq!(max_reachable_bytes(&w, cap), best);
        }
        assert_eq!(reachable_naive(&w, cap), opt);
        assert_eq!(max_reachable_naive(&w, cap), best);

        let mut g = c.benchmark_group(format!("full/{name}"));
        g.sample_size(10);
        if !skip_bytes {
            g.bench_function("bytes", |b| b.iter(|| reachable_bytes(black_box(&w), cap)));
        }
        g.bench_function("naive", |b| b.iter(|| reachable_naive(black_box(&w), cap)));
        g.bench_function("opt", |b| b.iter(|| reachable(black_box(&w), cap)));
        g.finish();

        let mut g = c.benchmark_group(format!("max/{name}"));
        g.sample_size(10);
        if !skip_bytes {
            g.bench_function("bytes", |b| b.iter(|| max_reachable_bytes(black_box(&w), cap)));
        }
        g.bench_function("naive", |b| b.iter(|| max_reachable_naive(black_box(&w), cap)));
        g.bench_function("opt", |b| b.iter(|| max_reachable(black_box(&w), cap)));
        g.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
