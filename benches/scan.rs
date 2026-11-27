use std::hint::black_box;

use algo::scan::compact::*;
use algo::scan::*;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const SIZES: [usize; 4] = [1 << 10, 1 << 16, 1 << 20, 1 << 24];

type Variant = (&'static str, fn(&mut [u32]));

fn scan_variants() -> Vec<Variant> {
    #[cfg_attr(
        not(any(target_arch = "aarch64", target_arch = "x86_64")),
        allow(unused_mut)
    )]
    let mut v: Vec<Variant> = vec![
        ("scalar", prefix_sum_scalar),
        ("blocked_1k", prefix_sum_blocked::<1024>),
        ("blocked_4k", prefix_sum_blocked::<4096>),
    ];
    #[cfg(target_arch = "aarch64")]
    v.extend_from_slice(&[
        ("neon_naive", neon::prefix_sum_naive as fn(&mut [u32])),
        ("neon_lemire", neon::prefix_sum_lemire),
        ("hybrid_k1", neon::prefix_sum_hybrid_tuned::<1, 8, 128>),
        ("hybrid_k2", neon::prefix_sum_hybrid_tuned::<2, 8, 32>),
        ("dispatch", prefix_sum),
    ]);
    #[cfg(target_arch = "x86_64")]
    v.push(("dispatch_avx2", prefix_sum));
    v
}

fn bench_scan(c: &mut Criterion) {
    let mut g = c.benchmark_group("scan");
    let mut rng = StdRng::seed_from_u64(42);
    for &n in &SIZES {
        let input: Vec<u32> = (0..n).map(|_| rng.random()).collect();
        g.throughput(Throughput::Elements(n as u64));
        // In-place kernels run repeatedly on the same buffer: their cost does
        // not depend on the values, so no per-iteration reset is needed.
        for (name, f) in scan_variants() {
            let mut data = input.clone();
            g.bench_function(BenchmarkId::new(name, n), |b| {
                b.iter(|| f(black_box(&mut data)))
            });
        }
        g.bench_function(BenchmarkId::new("iter_scan_collect", n), |b| {
            b.iter(|| prefix_sum_iter_scan(black_box(&input)))
        });
    }
    g.finish();
}

type Compactor = fn(&[u32], &[u8], &mut [u32], &mut [u32]) -> usize;

fn bench_compact(c: &mut Criterion) {
    let mut g = c.benchmark_group("compact");
    let mut rng = StdRng::seed_from_u64(7);
    for &n in &SIZES {
        let values: Vec<u32> = (0..n).map(|_| rng.random()).collect();
        let mask: Vec<u8> = (0..n).map(|_| rng.random_range(0..2)).collect();
        g.throughput(Throughput::Elements(n as u64));
        let mut offsets = vec![0u32; n];
        let mut out = vec![0u32; n];
        #[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(unused_mut))]
        let mut variants: Vec<(&str, Compactor)> = vec![
            ("two_pass_scalar", compact_two_pass),
            ("fused_scalar", compact_fused_scalar),
            ("two_pass_simd_scan", compact_two_pass_simd_scan),
        ];
        #[cfg(target_arch = "aarch64")]
        variants.push(("fused_neon", compact_fused_neon));
        // `compact` dispatches to the AVX2 kernel when the CPU has AVX2.
        #[cfg(target_arch = "x86_64")]
        variants.push(("fused_avx2", compact));
        for (name, f) in variants {
            g.bench_function(BenchmarkId::new(name, n), |b| {
                b.iter(|| f(black_box(&values), black_box(&mask), &mut offsets, &mut out))
            });
        }
        g.bench_function(BenchmarkId::new("filter_collect_no_offsets", n), |b| {
            b.iter(|| filter_collect(black_box(&values), black_box(&mask)))
        });
    }
    g.finish();
}

criterion_group!(benches, bench_scan, bench_compact);
criterion_main!(benches);
