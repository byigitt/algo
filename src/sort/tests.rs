use super::inplace::{self, Perm};
use super::lsd;
use super::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

type Sorter<T> = (&'static str, fn(&mut [T]));

fn sorters<T: RadixKey>() -> Vec<Sorter<T>> {
    vec![
        ("sort_inplace", sort_inplace::<T>),
        ("sort_fast", sort_fast::<T>),
        ("afs_cycle", |v| inplace::afs(v, Perm::Cycle, 1)),
        ("afs_cycle_cut", |v| inplace::afs(v, Perm::Cycle, 128)),
        ("afs_ska", |v| inplace::afs(v, Perm::Ska, 1)),
        ("afs_ska_cut", |v| inplace::afs(v, Perm::Ska, 64)),
        ("afs", |v| inplace::afs(v, Perm::Ska, 64)),
        ("dmsd", |v| inplace::dmsd(v, inplace::Params::default())),
        ("dmsd_cycle", |v| {
            inplace::dmsd(v, inplace::Params { perm: Perm::Cycle, wmax: 11, target: 4, cut: 8, tail: 0 })
        }),
        ("dmsd_tail", |v| inplace::dmsd(v, inplace::Params { tail: 512, target: 128, ..Default::default() })),
        ("dmsd_w2_cut1", |v| inplace::dmsd(v, inplace::Params { wmax: 2, target: 1, cut: 1, perm: Perm::Ska, tail: 0 })),
        ("lsd8", lsd::lsd::<T, 8>),
        ("lsd11", lsd::lsd::<T, 11>),
        ("dlsd", lsd::dlsd::<T>),
        ("roller", lsd::roller::<T>),
        ("roller_bits11", |v| {
            let mut buf = vec![T::default(); v.len()];
            lsd::roller_with(v, &mut buf, 11, 12, 2)
        }),
    ]
}

fn check<T: RadixKey + std::fmt::Debug>(input: &[T], what: &str) {
    let mut want = input.to_vec();
    want.sort_unstable();
    for (name, f) in sorters::<T>() {
        let mut got = input.to_vec();
        f(&mut got);
        assert!(got == want, "{name} differs on {what} (len {})", input.len());
    }
}

/// Distributions shared with the bench, built from a `u64` generator.
fn cases(n: usize, seed: u64, max: u64) -> Vec<(&'static str, Vec<u64>)> {
    let mut rng = StdRng::seed_from_u64(seed);
    let uniform: Vec<u64> = (0..n).map(|_| rng.random_range(0..=max)).collect();
    let mut sorted = uniform.clone();
    sorted.sort_unstable();
    let reverse: Vec<u64> = sorted.iter().rev().copied().collect();
    let uniques: Vec<u64> = (0..16).map(|_| rng.random_range(0..=max)).collect();
    vec![
        ("uniform", uniform),
        ("small", (0..n).map(|_| rng.random_range(0..1 << 16)).collect()),
        ("sorted", sorted),
        ("reverse", reverse),
        ("few16", (0..n).map(|_| uniques[rng.random_range(0..16)]).collect()),
        ("zipf", (0..n).map(|_| zipf(&mut rng, max)).collect()),
        ("low_bytes_equal", (0..n).map(|_| rng.random_range(0..=max) | 0xff).collect()),
        ("high_bit_only", (0..n).map(|_| (rng.random_range(0..2u64)) << (max.ilog2())).collect()),
        ("all_equal", vec![max; n]),
        ("max_and_zero", (0..n).map(|i| if i % 3 == 0 { max } else { 0 }).collect()),
        ("sawtooth", (0..n).map(|i| (i % 300) as u64).collect()),
    ]
}

fn zipf(rng: &mut StdRng, max: u64) -> u64 {
    // Inverse-power sample: heavy head, long tail.
    let u: f64 = rng.random_range(1e-9..1.0);
    ((1.0 / u).powf(1.2) as u64).min(max)
}

#[test]
fn edge_lengths() {
    for n in 0..300 {
        for (what, v) in cases(n, n as u64, u32::MAX as u64) {
            let v32: Vec<u32> = v.iter().map(|&x| x as u32).collect();
            check(&v32, what);
        }
        for (what, v) in cases(n, n as u64 + 7, u64::MAX) {
            check(&v, what);
        }
    }
}

#[test]
fn randomized_distributions() {
    for (i, &n) in [1000usize, 4097, 65_536, 300_001].iter().enumerate() {
        for seed in 0..2 {
            for (what, v) in cases(n, seed * 100 + i as u64, u32::MAX as u64) {
                let v32: Vec<u32> = v.iter().map(|&x| x as u32).collect();
                check(&v32, what);
            }
            for (what, v) in cases(n, seed * 100 + i as u64 + 50, u64::MAX) {
                check(&v, what);
            }
        }
    }
}

#[test]
fn large_roller_path() {
    // Exercises the sort_fast dispatch at and above ROLLER_MIN.
    let n = lsd::ROLLER_MIN + 12_345;
    for (what, v) in cases(n, 9, u64::MAX).into_iter().take(6) {
        let mut want = v.clone();
        want.sort_unstable();
        let mut a = v.clone();
        sort_fast(&mut a);
        assert!(a == want, "sort_fast u64 {what}");
        let mut b = v;
        sort_inplace(&mut b);
        assert!(b == want, "sort_inplace u64 {what}");
    }
}

#[test]
fn random_bit_patterns() {
    // Random masks so arbitrary byte subsets are constant.
    let mut rng = StdRng::seed_from_u64(42);
    for _ in 0..200 {
        let n = rng.random_range(0..3000);
        let mask: u64 = rng.random();
        let set: u64 = rng.random::<u64>() & !mask;
        let v: Vec<u64> = (0..n).map(|_| (rng.random::<u64>() & mask) | set).collect();
        check(&v, "masked u64");
        let v32: Vec<u32> = v.iter().map(|&x| x as u32).collect();
        check(&v32, "masked u32");
    }
}
