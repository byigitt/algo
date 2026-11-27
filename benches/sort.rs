//! Radix sorts vs std / crates on u32 and u64 (see docs/results/sort.md).
//!
//! Groups:
//! - `sort_{u32,u64}/<dist>/<n>`: the two products against the baselines on
//!   every distribution and size (`SORT_BIG=1` adds u32 1e8);
//! - `sort_variants_{u32,u64}/<dist>/<n>`: ablations of the engines.
//!
//! Each iteration sorts a fresh copy of the input (copy not timed).

use std::hint::black_box;

use algo::sort::inplace::{self, Params, Perm};
use algo::sort::{RadixKey, lsd, sort_fast, sort_inplace};
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rdst::RadixSort as _;
use rdst::tuner::{Algorithm, Tuner, TuningParams};
use voracious_radix_sort::RadixSort as _;

const SIZES: [usize; 4] = [1_000, 100_000, 1_000_000, 10_000_000];
const DISTS: [&str; 7] = ["uniform", "small", "sorted", "reverse", "few16", "zipf", "lowbytes"];

/// Keys of distribution `dist` (`max`: key-type maximum).
fn keys(dist: &str, n: usize, max: u64, seed: u64) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let uniques: Vec<u64> = (0..16).map(|_| rng.random_range(0..=max)).collect();
    let mut uniform = || (0..n).map(|_| rng.random_range(0..=max)).collect::<Vec<u64>>();
    match dist {
        "uniform" => uniform(),
        "small" => (0..n).map(|_| rng.random_range(0..1 << 16)).collect(),
        "sorted" => {
            let mut v = uniform();
            v.sort_unstable();
            v
        }
        "reverse" => {
            let mut v = uniform();
            v.sort_unstable();
            v.reverse();
            v
        }
        "few16" => (0..n).map(|_| uniques[rng.random_range(0..16)]).collect(),
        // P(x >= k) ~ k^(-1/1.2): heavy head, long tail up to `max`.
        "zipf" => (0..n)
            .map(|_| {
                let u: f64 = rng.random_range(1e-9..1.0);
                ((1.0 / u).powf(1.2) as u64).min(max)
            })
            .collect(),
        "lowbytes" => (0..n).map(|_| rng.random_range(0..=max) | 0xff).collect(),
        _ => unreachable!(),
    }
}

/// rdst restricted to its in-place MSD (ska_sort) engine: the in-place
/// competitor for `sort_inplace` (its low-memory tuner needs threads).
struct SkaTuner;

impl Tuner for SkaTuner {
    fn pick_algorithm(&self, p: &TuningParams, _counts: &[usize]) -> Algorithm {
        if p.input_len <= 128 { Algorithm::Comparative } else { Algorithm::Ska }
    }
}

trait Key: RadixKey + Send + Sync + Copy + 'static {
    const NAME: &'static str;
    fn narrow(x: u64) -> Self;
    fn radsort(v: &mut [Self]);
    fn voracious(v: &mut [Self]);
    fn rdst(v: &mut [Self]);
    fn rdst_ska(v: &mut [Self]);
}

macro_rules! key {
    ($t:ty) => {
        impl Key for $t {
            const NAME: &'static str = stringify!($t);
            fn narrow(x: u64) -> Self {
                x as $t
            }
            fn radsort(v: &mut [Self]) {
                radsort::sort(v);
            }
            fn voracious(v: &mut [Self]) {
                v.voracious_sort();
            }
            fn rdst(v: &mut [Self]) {
                v.radix_sort_unstable();
            }
            fn rdst_ska(v: &mut [Self]) {
                v.radix_sort_builder().with_tuner(&SkaTuner).sort();
            }
        }
    };
}
key!(u32);
key!(u64);

type Sorter<T> = (&'static str, fn(&mut [T]));

fn products<T: Key>() -> Vec<Sorter<T>> {
    vec![
        ("sort_unstable", |v| v.sort_unstable()),
        ("sort", |v| v.sort()),
        ("radsort", T::radsort),
        ("voracious", T::voracious),
        ("rdst", T::rdst),
        ("rdst_ska", T::rdst_ska),
        ("sort_inplace", sort_inplace::<T>),
        ("sort_fast", sort_fast::<T>),
    ]
}

fn variants<T: Key>() -> Vec<Sorter<T>> {
    vec![
        ("sort_unstable", |v| v.sort_unstable()),
        ("voracious", T::voracious),
        // In place.
        ("afs8_cycle_c128", |v| inplace::afs(v, Perm::Cycle, 128)),
        ("afs8_ska_c128", |v| inplace::afs(v, Perm::Ska, 128)),
        ("afs8_ska_c512", |v| inplace::afs(v, Perm::Ska, 512)),
        ("dmsd_pure", |v| inplace::dmsd(v, Params { tail: 0, target: 64, cut: 128, ..Params::default() })),
        ("dmsd_pure_cycle", |v| {
            inplace::dmsd(v, Params { tail: 0, target: 64, cut: 128, perm: Perm::Cycle, ..Params::default() })
        }),
        ("dmsd_tail4096", |v| inplace::dmsd(v, Params::default())),
        ("dmsd_tail1024", |v| inplace::dmsd(v, Params { tail: 1024, target: 256, ..Params::default() })),
        // O(n) buffer.
        ("lsd8", lsd::lsd::<T, 8>),
        ("lsd11", lsd::lsd::<T, 11>),
        ("dlsd", lsd::dlsd::<T>),
        ("dlsd_w8m3", |v| lsd::dlsd_params(v, 8, 3, lsd::Kernel::Single)),
        ("dlsd_w11m3", |v| lsd::dlsd_params(v, 11, 3, lsd::Kernel::Single)),
        ("dlsd_w12m1", |v| lsd::dlsd_params(v, 12, 1, lsd::Kernel::Single)),
        ("dlsd_w12m3_bidi", |v| lsd::dlsd_params(v, 12, 3, lsd::Kernel::Bidi)),
        ("dlsd_w12m3_bidi_unrolled", |v| lsd::dlsd_params(v, 12, 3, lsd::Kernel::BidiUnrolled)),
        ("roller", lsd::roller::<T>),
    ]
}

fn run<T: Key>(c: &mut Criterion, group: &str, sorters: &[Sorter<T>], dists: &[&str], sizes: &[usize]) {
    let max = if T::NAME == "u32" { u32::MAX as u64 } else { u64::MAX };
    for &dist in dists {
        let mut g = c.benchmark_group(format!("{group}_{}/{dist}", T::NAME));
        for &n in sizes {
            let input: Vec<T> = keys(dist, n, max, 42).into_iter().map(T::narrow).collect();
            let mut want = input.clone();
            want.sort_unstable();
            g.throughput(Throughput::Elements(n as u64));
            if n >= 1_000_000 {
                g.sample_size(10);
            }
            for &(name, f) in sorters {
                let mut check = input.clone();
                f(&mut check);
                assert!(check == want, "{name} wrong on {dist} n={n}");
                g.bench_with_input(BenchmarkId::new(name, n), &input, |b, input| {
                    b.iter_batched_ref(|| input.clone(), |v| f(black_box(v)), BatchSize::LargeInput)
                });
            }
        }
        g.finish();
    }
}

fn products_bench(c: &mut Criterion) {
    run::<u32>(c, "sort", &products::<u32>(), &DISTS, &SIZES);
    run::<u64>(c, "sort", &products::<u64>(), &DISTS, &SIZES);
    if std::env::var_os("SORT_BIG").is_some() {
        run::<u32>(c, "sort_big", &products::<u32>(), &["uniform"], &[100_000_000]);
    }
}

fn variants_bench(c: &mut Criterion) {
    let sizes = [1_000, 100_000, 1_000_000, 10_000_000];
    run::<u32>(c, "sort_variants", &variants::<u32>(), &["uniform"], &sizes);
    run::<u64>(c, "sort_variants", &variants::<u64>(), &["uniform"], &sizes);
}

criterion_group!(benches, products_bench, variants_bench);
criterion_main!(benches);
