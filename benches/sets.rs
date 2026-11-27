use std::hint::black_box;

use algo::sets::*;
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

type SetOp = fn(&[u32], &[u32], &mut [u32]) -> usize;
type CountOp = fn(&[u32], &[u32]) -> usize;
type DedupOp = fn(&mut [u32]) -> usize;

const SIZES: [usize; 3] = [1_000, 100_000, 10_000_000];
const SELS: [u32; 3] = [1, 10, 50];
const RATIOS: [usize; 3] = [10, 100, 1000];

/// Two strictly increasing sets: `large` of `n` values, `small` of
/// `n / ratio`, sharing `sel`% of `small` (random 32-bit universe).
fn gen_pair(n: usize, ratio: usize, sel: u32, seed: u64) -> (Vec<u32>, Vec<u32>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let ns = (n / ratio).max(1);
    let common = ns * sel as usize / 100;
    let need = ns + n - common;
    let mut pool: Vec<u32> = Vec::with_capacity(need + need / 64);
    while pool.len() < need {
        pool.extend((0..need - pool.len() + 16).map(|_| rng.random::<u32>()));
        pool.sort_unstable();
        pool.dedup();
    }
    pool.shuffle(&mut rng);
    pool.truncate(need);
    let mut small = pool[..ns].to_vec();
    let mut large = pool[..common].to_vec();
    large.extend_from_slice(&pool[ns..]);
    small.sort_unstable();
    large.sort_unstable();
    (small, large)
}

fn intersects() -> Vec<(&'static str, SetOp)> {
    let mut v: Vec<(&'static str, SetOp)> = vec![
        ("branchy", intersect_branchy),
        ("branchless", intersect_branchless),
        ("gallop", intersect_gallop),
    ];
    #[cfg(target_arch = "aarch64")]
    v.extend_from_slice(&[
        ("neon_4x4", neon::intersect_4x4::<true> as SetOp),
        ("neon_4x4_branchy", neon::intersect_4x4::<false>),
        ("neon_8x8", neon::intersect_8x8),
        ("neon_8x8x2", neon::intersect_8x8x2),
        ("neon_gallop16", neon::intersect_gallop_simd::<16>),
        ("neon_gallop32", neon::intersect_gallop_simd::<32>),
        ("neon_gallop8", neon::intersect_gallop_simd::<8>),
        ("neon_gallop64", neon::intersect_gallop_simd::<64>),
    ]);
    v.push(("dispatch", intersect));
    v
}

fn counts() -> Vec<(&'static str, CountOp)> {
    let mut v: Vec<(&'static str, CountOp)> = vec![
        ("scalar", intersect_count_scalar),
        ("gallop", intersect_count_gallop),
    ];
    #[cfg(target_arch = "aarch64")]
    v.extend_from_slice(&[
        ("neon_4x4", neon::intersect_count_4x4 as CountOp),
        ("neon_8x8", neon::intersect_count_8x8),
        ("neon_gallop16", neon::intersect_count_gallop_simd::<16>),
    ]);
    v.push(("dispatch", intersect_count));
    v
}

fn unions() -> Vec<(&'static str, SetOp)> {
    let mut v: Vec<(&'static str, SetOp)> = vec![
        ("branchy", union_branchy),
        ("branchless", union_branchless),
        ("gallop", union_gallop),
    ];
    #[cfg(target_arch = "aarch64")]
    v.push(("neon_bitonic", neon::union_bitonic::<1>));
    #[cfg(target_arch = "aarch64")]
    v.push(("neon_bitonic8", neon::union_bitonic::<2>));
    #[cfg(target_arch = "aarch64")]
    v.push(("neon_bitonic2", neon::union_bitonic2::<1>));
    #[cfg(target_arch = "aarch64")]
    v.push(("neon_bitonic8x2", neon::union_bitonic2::<2>));
    #[cfg(target_arch = "aarch64")]
    v.push(("neon_skip", neon::union_block_skip));
    v.push(("dispatch", union));
    v
}

fn differences() -> Vec<(&'static str, SetOp)> {
    let mut v: Vec<(&'static str, SetOp)> = vec![
        ("branchy", difference_branchy),
        ("branchless", difference_branchless),
        ("gallop", difference_gallop),
    ];
    #[cfg(target_arch = "aarch64")]
    v.push(("neon_4x4", neon::difference_4x4));
    #[cfg(target_arch = "aarch64")]
    v.push(("neon_8x8", neon::difference_8x8));
    #[cfg(target_arch = "aarch64")]
    v.push(("neon_gallop32", neon::difference_gallop_simd::<32>));
    #[cfg(target_arch = "aarch64")]
    v.push(("neon_skip", neon::difference_block_skip));
    v.push(("dispatch", difference));
    v
}

fn sample_size(total: usize) -> usize {
    if total >= 5_000_000 { 10 } else { 50 }
}

/// Benchmarks every op on one input pair under `group/<op>/<variant>/<tag>`.
/// Difference runs both ways (`a = small` and `a = large`).
fn bench_pair(c: &mut Criterion, group: &str, tag: &str, small: &[u32], large: &[u32], ops: &[&str]) {
    let total = small.len() + large.len();
    let mut out = vec![0u32; total];
    let mut g = c.benchmark_group(group);
    g.throughput(Throughput::Elements(total as u64));
    g.sample_size(sample_size(total));
    let mut run = |g: &mut criterion::BenchmarkGroup<_>, name: String, f: SetOp, a: &[u32], b: &[u32]| {
        g.bench_function(BenchmarkId::new(name, tag), |bch| {
            bch.iter(|| f(black_box(a), black_box(b), black_box(&mut out)))
        });
    };
    if ops.contains(&"intersect") {
        for (name, f) in intersects() {
            run(&mut g, format!("intersect/{name}"), f, small, large);
        }
    }
    if ops.contains(&"count") {
        for (name, f) in counts() {
            g.bench_function(BenchmarkId::new(format!("count/{name}"), tag), |bch| {
                bch.iter(|| f(black_box(small), black_box(large)))
            });
        }
    }
    if ops.contains(&"union") {
        for (name, f) in unions() {
            run(&mut g, format!("union/{name}"), f, small, large);
        }
    }
    if ops.contains(&"difference") {
        for (name, f) in differences() {
            run(&mut g, format!("diff_sl/{name}"), f, small, large);
            if small.len() != large.len() {
                run(&mut g, format!("diff_ls/{name}"), f, large, small);
            }
        }
    }
    g.finish();
}

const ALL_OPS: [&str; 4] = ["intersect", "count", "union", "difference"];

/// Equal sizes, varying selectivity.
fn bench_balanced(c: &mut Criterion) {
    for &n in &SIZES {
        for &sel in &SELS {
            let (a, b) = gen_pair(n, 1, sel, 42 + sel as u64);
            bench_pair(c, "sets_balanced", &format!("n{n}_s{sel}"), &a, &b, &ALL_OPS);
        }
    }
}

/// Skewed sizes at 10% selectivity.
fn bench_skew(c: &mut Criterion) {
    for &n in &[100_000, 10_000_000] {
        for &r in &RATIOS {
            let (s, l) = gen_pair(n, r, 10, 7 + r as u64);
            bench_pair(c, "sets_skew", &format!("n{n}_r{r}"), &s, &l, &ALL_OPS);
        }
    }
}

/// Size-ratio sweep for the dispatch crossover (large = 2^20, sel 10%).
fn bench_crossover(c: &mut Criterion) {
    for r in [1, 2, 3, 4, 6, 8, 16, 24, 32, 40, 48, 64, 96, 128, 256, 1024] {
        let (s, l) = gen_pair(1 << 20, r, 10, 99 + r as u64);
        bench_pair(c, "sets_crossover", &format!("r{r}"), &s, &l, &ALL_OPS);
    }
}

/// In-place dedup; `dup`% of the values repeat their predecessor. All
/// variants (including `Vec::dedup`) run on a fresh copy per iteration.
fn bench_dedup(c: &mut Criterion) {
    let mut g = c.benchmark_group("dedup");
    for &n in &SIZES {
        for &dup in &SELS {
            let mut rng = StdRng::seed_from_u64(5 + dup as u64);
            let mut x = 0u32;
            let input: Vec<u32> = (0..n)
                .map(|_| {
                    x = x.wrapping_add(u32::from(rng.random_range(0..100) >= dup));
                    x
                })
                .collect();
            g.throughput(Throughput::Elements(n as u64));
            g.sample_size(sample_size(n));
            let tag = format!("n{n}_d{dup}");
            g.bench_function(BenchmarkId::new("vec_dedup", &tag), |b| {
                b.iter_batched_ref(
                    || input.clone(),
                    |v| {
                        v.dedup();
                        v.len()
                    },
                    BatchSize::LargeInput,
                )
            });
            #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
            let mut variants: Vec<(&str, DedupOp)> =
                vec![("branchy", dedup_branchy), ("branchless", dedup_branchless)];
            #[cfg(target_arch = "aarch64")]
            variants.push(("neon", neon::dedup_neon));
            variants.push(("dispatch", dedup_sorted));
            for (name, f) in variants {
                g.bench_function(BenchmarkId::new(name, &tag), |b| {
                    b.iter_batched_ref(|| input.clone(), |v| f(black_box(v)), BatchSize::LargeInput)
                });
            }
        }
    }
    g.finish();
}

criterion_group!(benches, bench_balanced, bench_skew, bench_crossover, bench_dedup);
criterion_main!(benches);
