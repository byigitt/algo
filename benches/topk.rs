use std::collections::BinaryHeap;
use std::hint::black_box;
use std::time::Duration;

use algo::topk::*;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use itertools::Itertools;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

type Variant = (&'static str, fn(&[u32], usize) -> Vec<u32>);

fn itertools_heap(d: &[u32], k: usize) -> Vec<u32> {
    d.iter().copied().k_smallest(k).collect()
}
fn itertools_relaxed(d: &[u32], k: usize) -> Vec<u32> {
    d.iter().copied().k_smallest_relaxed(k).collect()
}
fn pruned_no_interleave(d: &[u32], k: usize) -> Vec<u32> {
    k_smallest_with(d, k, Config { interleave: false, ..DEFAULT })
}
fn pruned_no_sample(d: &[u32], k: usize) -> Vec<u32> {
    k_smallest_with(d, k, Config { sample: false, ..DEFAULT })
}
fn pruned_plain(d: &[u32], k: usize) -> Vec<u32> {
    k_smallest_with(d, k, Config { sample: false, interleave: false, ..DEFAULT })
}
fn pruned_portable(d: &[u32], k: usize) -> Vec<u32> {
    k_smallest_with(d, k, Config { simd: false, ..DEFAULT })
}

fn variants() -> Vec<Variant> {
    vec![
        ("heap", k_smallest_heap::<u32>),
        ("itertools", itertools_heap),
        ("itertools_relaxed", itertools_relaxed),
        ("copy_select", k_smallest_copy_select),
        ("pruned", k_smallest),
        ("pruned_no_interleave", pruned_no_interleave),
        ("pruned_no_sample", pruned_no_sample),
        ("pruned_plain", pruned_plain),
        ("pruned_portable", pruned_portable),
    ]
}

const DISTS: [&str; 4] = ["uniform", "ascending", "descending", "dups"];
const KS: [usize; 4] = [10, 100, 10_000, 100_000];

fn make(dist: &str, n: usize, rng: &mut StdRng) -> Vec<u32> {
    match dist {
        "uniform" => (0..n).map(|_| rng.random()).collect(),
        // Spread over the full range so keys stay distinct-ish.
        "ascending" => (0..n as u64).map(|i| (i * u32::MAX as u64 / n as u64) as u32).collect(),
        "descending" => (0..n as u64).rev().map(|i| (i * u32::MAX as u64 / n as u64) as u32).collect(),
        "dups" => (0..n).map(|_| rng.random_range(0..64)).collect(),
        _ => unreachable!(),
    }
}

fn bench_slices(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(42);
    for n in [1_000_000, 10_000_000] {
        for dist in DISTS {
            let data = make(dist, n, &mut rng);
            for k in KS {
                let mut g = c.benchmark_group(format!("topk/{dist}/n{n}/k{k}"));
                g.throughput(Throughput::Elements(n as u64));
                g.sample_size(10);
                for (name, f) in variants() {
                    // The heap baselines degrade to n log k sifts on descending input.
                    g.bench_function(name, |b| b.iter(|| f(black_box(&data), k)));
                }
                g.finish();
            }
        }
    }
}

fn bench_tuning(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(43);
    let n = 1_000_000;
    for dist in ["uniform", "descending"] {
        let data = make(dist, n, &mut rng);
        for k in [10, 100, 10_000, 100_000] {
            let mut g = c.benchmark_group(format!("topk_tune/{dist}/n{n}/k{k}"));
            g.throughput(Throughput::Elements(n as u64));
            g.sample_size(10);
            for factor in [2, 4, 8, 16] {
                for min_slack in [64, 1024, 8192] {
                    let cfg = Config { factor, min_slack, ..DEFAULT };
                    g.bench_function(format!("c{factor}_s{min_slack}"), |b| {
                        b.iter(|| k_smallest_with(black_box(&data), k, cfg))
                    });
                }
            }
            g.finish();
        }
    }
}

fn bench_f32(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(44);
    let n = 1_000_000;
    let data: Vec<f32> = (0..n).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect();
    for k in KS {
        let mut g = c.benchmark_group(format!("topk_f32/uniform/n{n}/k{k}"));
        g.throughput(Throughput::Elements(n as u64));
        g.sample_size(10);
        g.bench_function("heap_total_cmp", |b| b.iter(|| k_smallest_heap_f32(black_box(&data), k)));
        g.bench_function("copy_select_total_cmp", |b| {
            b.iter(|| k_smallest_copy_select_f32(black_box(&data), k))
        });
        g.bench_function("pruned", |b| b.iter(|| k_smallest_f32(black_box(&data), k)));
        g.bench_function("pruned_portable", |b| {
            b.iter(|| k_smallest_with(black_box(&data), k, Config { simd: false, ..DEFAULT }))
        });
        g.finish();
    }
}

/// Values generated on the fly, 4096 at a time, so 1e8 keys need no array.
const CHUNK: usize = 4096;

#[inline]
fn fill(dist: &str, start: u64, total: u64, out: &mut [u32; CHUNK]) {
    match dist {
        "uniform" => {
            for (j, o) in out.iter_mut().enumerate() {
                // murmur3 finalizer of the index: cheap and vectorizable.
                let mut x = (start as u32).wrapping_add(j as u32);
                x ^= x >> 16;
                x = x.wrapping_mul(0x85EB_CA6B);
                x ^= x >> 13;
                x = x.wrapping_mul(0xC2B2_AE35);
                *o = x ^ (x >> 16);
            }
        }
        "ascending" => {
            for (j, o) in out.iter_mut().enumerate() {
                *o = ((start + j as u64) * 42) as u32;
            }
        }
        "descending" => {
            for (j, o) in out.iter_mut().enumerate() {
                *o = ((total - start - j as u64) * 42) as u32;
            }
        }
        _ => unreachable!(),
    }
}

fn stream(dist: &str, n: usize, mut sink: impl FnMut(&[u32])) {
    let mut buf = [0u32; CHUNK];
    let mut i = 0;
    while i < n {
        fill(dist, i as u64, n as u64, &mut buf);
        sink(black_box(&buf));
        i += CHUNK;
    }
}

fn bench_stream(c: &mut Criterion) {
    let n = 100_000_000 / CHUNK * CHUNK;
    for dist in ["uniform", "ascending", "descending"] {
        for k in KS {
            let mut g = c.benchmark_group(format!("topk_stream/{dist}/n1e8/k{k}"));
            g.throughput(Throughput::Elements(n as u64));
            g.sample_size(10);
            g.measurement_time(Duration::from_secs(5));
            if k == KS[0] {
                g.bench_function("generate_only", |b| {
                    b.iter(|| {
                        let mut s = 0u32;
                        stream(dist, n, |x| s = x.iter().fold(s, |a, &v| a ^ v));
                        s
                    })
                });
            }
            if dist != "descending" || k <= 100 {
                g.bench_function("heap", |b| {
                    b.iter(|| {
                        let mut h = BinaryHeap::with_capacity(k);
                        stream(dist, n, |xs| {
                            for &x in xs {
                                if h.len() < k {
                                    h.push(x);
                                } else if let Some(mut t) = h.peek_mut()
                                    && x < *t
                                {
                                    *t = x;
                                }
                            }
                        });
                        h.into_sorted_vec()
                    })
                });
            }
            g.bench_function("pruned", |b| {
                b.iter(|| {
                    let mut s = KSmallest::<u32>::new(k);
                    stream(dist, n, |xs| s.extend_from_slice(xs));
                    s.into_sorted_vec()
                })
            });
            g.finish();
        }
    }
}

criterion_group!(topk, bench_slices, bench_f32, bench_tuning, bench_stream);
criterion_main!(topk);
