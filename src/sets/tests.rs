use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;

type SetOp = (&'static str, fn(&[u32], &[u32], &mut [u32]) -> usize);
type CountOp = (&'static str, fn(&[u32], &[u32]) -> usize);
type DedupOp = (&'static str, fn(&mut [u32]) -> usize);

fn intersects() -> Vec<SetOp> {
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
    let mut v: Vec<SetOp> = vec![
        ("branchy", intersect_branchy),
        ("branchless", intersect_branchless),
        ("gallop", intersect_gallop),
        ("dispatch", intersect),
    ];
    #[cfg(target_arch = "aarch64")]
    v.extend_from_slice(&[
        ("4x4", neon::intersect_4x4::<true> as fn(&[u32], &[u32], &mut [u32]) -> usize),
        ("4x4_branchy", neon::intersect_4x4::<false>),
        ("8x8", neon::intersect_8x8),
        ("8x8x2", neon::intersect_8x8x2),
        ("gallop16", neon::intersect_gallop_simd::<16>),
        ("gallop32", neon::intersect_gallop_simd::<32>),
        ("gallop8", neon::intersect_gallop_simd::<8>),
        ("gallop64", neon::intersect_gallop_simd::<64>),
    ]);
    v
}

fn counts() -> Vec<CountOp> {
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
    let mut v: Vec<CountOp> = vec![
        ("scalar", intersect_count_scalar),
        ("gallop", intersect_count_gallop),
        ("dispatch", intersect_count),
    ];
    #[cfg(target_arch = "aarch64")]
    v.extend_from_slice(&[
        ("4x4", neon::intersect_count_4x4 as fn(&[u32], &[u32]) -> usize),
        ("8x8", neon::intersect_count_8x8),
        ("gallop16", neon::intersect_count_gallop_simd::<16>),
        ("gallop32", neon::intersect_count_gallop_simd::<32>),
    ]);
    v
}

fn unions() -> Vec<SetOp> {
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
    let mut v: Vec<SetOp> = vec![
        ("branchy", union_branchy),
        ("branchless", union_branchless),
        ("gallop", union_gallop),
        ("dispatch", union),
    ];
    #[cfg(target_arch = "aarch64")]
    v.push(("bitonic", neon::union_bitonic::<1>));
    #[cfg(target_arch = "aarch64")]
    v.push(("bitonic8", neon::union_bitonic::<2>));
    #[cfg(target_arch = "aarch64")]
    v.push(("bitonic2", neon::union_bitonic2::<1>));
    #[cfg(target_arch = "aarch64")]
    v.push(("bitonic8x2", neon::union_bitonic2::<2>));
    #[cfg(target_arch = "aarch64")]
    v.push(("block_skip", neon::union_block_skip));
    v
}

fn differences() -> Vec<SetOp> {
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
    let mut v: Vec<SetOp> = vec![
        ("branchy", difference_branchy),
        ("branchless", difference_branchless),
        ("gallop", difference_gallop),
        ("dispatch", difference),
    ];
    #[cfg(target_arch = "aarch64")]
    v.push(("4x4", neon::difference_4x4));
    #[cfg(target_arch = "aarch64")]
    v.push(("8x8", neon::difference_8x8));
    #[cfg(target_arch = "aarch64")]
    v.push(("gallop16", neon::difference_gallop_simd::<16>));
    #[cfg(target_arch = "aarch64")]
    v.push(("gallop32", neon::difference_gallop_simd::<32>));
    #[cfg(target_arch = "aarch64")]
    v.push(("gallop64", neon::difference_gallop_simd::<64>));
    #[cfg(target_arch = "aarch64")]
    v.push(("block_skip", neon::difference_block_skip));
    v
}

fn dedups() -> Vec<DedupOp> {
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
    let mut v: Vec<DedupOp> = vec![
        ("branchy", dedup_branchy),
        ("branchless", dedup_branchless),
        ("dispatch", dedup_sorted),
    ];
    #[cfg(target_arch = "aarch64")]
    v.push(("neon", neon::dedup_neon));
    v
}

fn ref_intersect(a: &[u32], b: &[u32]) -> Vec<u32> {
    a.iter().copied().filter(|x| b.binary_search(x).is_ok()).collect()
}

fn ref_union(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut v = [a, b].concat();
    v.sort_unstable();
    v.dedup();
    v
}

fn ref_difference(a: &[u32], b: &[u32]) -> Vec<u32> {
    a.iter().copied().filter(|x| b.binary_search(x).is_err()).collect()
}

/// Strictly increasing set of `n` values (or fewer if the universe is small).
fn random_set(rng: &mut StdRng, n: usize, mode: u32) -> Vec<u32> {
    let mut v: Vec<u32> = (0..n)
        .map(|_| match mode {
            0 => rng.random(),
            1 => rng.random_range(0..(2 * n as u32 + 8)),
            2 => u32::MAX - rng.random_range(0..(3 * n as u32 + 8)),
            _ => [0, 1, 2, 3, u32::MAX - 1, u32::MAX][rng.random_range(0..6)],
        })
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

fn check_pair(a: &[u32], b: &[u32]) {
    let ctx = || format!("a={a:?} b={b:?}");
    let want = ref_intersect(a, b);
    for (name, f) in intersects() {
        // Exact-capacity output: SIMD kernels must respect out.len().
        let mut out = vec![7u32; a.len().min(b.len())];
        let n = f(a, b, &mut out);
        assert_eq!(&out[..n], &want[..], "intersect {name} {}", ctx());
    }
    for (name, f) in counts() {
        assert_eq!(f(a, b), want.len(), "count {name} {}", ctx());
    }
    let want = ref_union(a, b);
    for (name, f) in unions() {
        let mut out = vec![7u32; a.len() + b.len()];
        let n = f(a, b, &mut out);
        assert_eq!(&out[..n], &want[..], "union {name} {}", ctx());
    }
    let want = ref_difference(a, b);
    for (name, f) in differences() {
        let mut out = vec![7u32; a.len()];
        let n = f(a, b, &mut out);
        assert_eq!(&out[..n], &want[..], "difference {name} {}", ctx());
    }
}

#[test]
fn sets_random_small() {
    let mut rng = StdRng::seed_from_u64(1);
    for _ in 0..3000 {
        let na = rng.random_range(0..70);
        let nb = rng.random_range(0..70);
        let (ma, mb) = (rng.random_range(0..4), rng.random_range(0..4));
        let a = random_set(&mut rng, na, ma);
        let b = random_set(&mut rng, nb, mb);
        check_pair(&a, &b);
        check_pair(&b, &a);
    }
}

#[test]
fn sets_random_skewed() {
    let mut rng = StdRng::seed_from_u64(2);
    for &(ns, nl) in &[(1, 1000), (3, 5000), (17, 2000), (100, 10_000), (250, 100_000), (1000, 1000), (999, 1001)] {
        for mode in 0..3 {
            let s = random_set(&mut rng, ns, mode);
            let mut l = random_set(&mut rng, nl, mode);
            // Plant part of `s` in `l` so matches exist in every mode.
            l.extend(s.iter().step_by(2));
            l.sort_unstable();
            l.dedup();
            check_pair(&s, &l);
            check_pair(&l, &s);
        }
    }
}

#[test]
fn sets_edge_cases() {
    let max = u32::MAX;
    let r = |lo: u32, hi: u32| (lo..hi).collect::<Vec<u32>>();
    let cases: Vec<(Vec<u32>, Vec<u32>)> = vec![
        (vec![], vec![]),
        (vec![], vec![1, 2, 3]),
        (vec![5], vec![5]),
        (vec![5], vec![6]),
        (vec![max], vec![max]),
        (vec![0, max], vec![max]),
        (r(max - 100, max), vec![max]),
        ((max - 100..=max).collect(), (max - 50..=max).collect()),
        (r(0, 1000), r(0, 1000)),
        (r(0, 1000), r(1000, 2000)),
        (r(1000, 2000), r(0, 1000)),
        (r(0, 1001), r(500, 1503)),
        ((0..1000).map(|x| 2 * x).collect(), (0..1000).map(|x| 2 * x + 1).collect()),
        ((0..997).map(|x| 3 * x).collect(), (0..1003).map(|x| 2 * x).collect()),
        (r(0, 7), r(3, 9)),
        (r(0, 4), r(0, 4)),
        (r(0, 8), r(0, 8)),
        (r(0, 9), r(0, 9)),
        (vec![0], r(0, 100_000)),
        (vec![99_999], r(0, 100_000)),
        (vec![100_000], r(0, 100_000)),
        (r(0, 100_000).into_iter().step_by(1000).collect(), r(0, 100_000)),
    ];
    for (a, b) in &cases {
        check_pair(a, b);
        check_pair(b, a);
    }
}

#[test]
fn sets_large_dense() {
    let mut rng = StdRng::seed_from_u64(3);
    for &n in &[4095, 4096, 4097, 65_537] {
        let a = random_set(&mut rng, n, 1);
        let b = random_set(&mut rng, n, 1);
        check_pair(&a, &b);
    }
}

#[test]
fn sets_dedup() {
    let mut rng = StdRng::seed_from_u64(4);
    let mut inputs: Vec<Vec<u32>> = vec![
        vec![],
        vec![0],
        vec![u32::MAX],
        vec![u32::MAX; 37],
        vec![0; 16],
        vec![0; 17],
        (0..100).collect(),
        (0..100).map(|x| x / 3).collect(),
        vec![0, 0, u32::MAX, u32::MAX],
    ];
    for _ in 0..2000 {
        let n = rng.random_range(0..80);
        let range = rng.random_range(1..200u32);
        let mut v: Vec<u32> = (0..n).map(|_| rng.random_range(0..range)).collect();
        if rng.random_bool(0.3) {
            v.iter_mut().for_each(|x| *x = u32::MAX - *x);
        }
        v.sort_unstable();
        inputs.push(v);
    }
    for n in [1000, 4099, 70_000] {
        let mut v: Vec<u32> = (0..n).map(|_| rng.random_range(0..n as u32)).collect();
        v.sort_unstable();
        inputs.push(v);
    }
    for input in &inputs {
        let mut want = input.clone();
        want.dedup();
        for (name, f) in dedups() {
            let mut d = input.clone();
            let n = f(&mut d);
            assert_eq!(&d[..n], &want[..], "dedup {name} {input:?}");
        }
    }
}

#[test]
#[should_panic(expected = "out shorter")]
fn sets_short_output_panics() {
    let a: Vec<u32> = (0..10).collect();
    union(&a, &a, &mut [0; 10]);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_masks_match_scalar() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    let a: Vec<_> = (0..16).map(|i| 0x8000_0000 + 2 * i).collect();
    for mask in 0..256 {
        // Exercise every eight-lane keep mask and its complement with exact
        // output capacities, including the join between the two vectors.
        let b: Vec<_> = a.iter().enumerate()
            .map(|(i, &x)| x + ((mask >> (i % 8)) & 1))
            .collect();
        check_pair(&a, &b);
        let mut dup = a.clone();
        for i in 1..dup.len() {
            if mask & (1 << (i % 8)) != 0 {
                dup[i] = dup[i - 1];
            }
        }
        let mut expected = dup.clone();
        let n = dedup_branchless(&mut expected);
        let m = dedup_sorted(&mut dup);
        assert_eq!(&dup[..m], &expected[..n]);
    }
}
