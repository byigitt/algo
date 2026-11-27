use super::*;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::num::Wrapping;

/// Sizes covering empty, single, block boundaries of every B, non-powers.
const SIZES: &[usize] = &[
    0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 256, 257, 511, 512, 513, 1000, 1023,
    1024, 1025, 4095, 4097, 16383, 16385, 70_000,
];

fn random_ops(rng: &mut StdRng, n: usize, count: usize, delta: impl Fn(&mut StdRng) -> i64) -> Vec<Op> {
    (0..count)
        .map(|_| {
            if n > 0 && rng.random_bool(0.5) {
                Op::Add(rng.random_range(0..n), delta(rng))
            } else {
                Op::Sum(rng.random_range(0..=n))
            }
        })
        .collect()
}

/// Run `ops` on `T` (single, batched, and built-from-values paths) and on the
/// textbook Fenwick; every query result must match.
fn agree<T: PrefixSum>(values: &[i64], ops: &[Op]) {
    let n = values.len();
    let mut want = Fenwick::from_values(values);
    let mut got = T::from_values(values);
    let mut batched = T::from_values(values);
    assert_eq!(got.len(), n);
    assert_eq!(got.is_empty(), n == 0);
    for k in 0..=n {
        assert_eq!(got.prefix_sum(k), want.prefix_sum(k), "initial n={n} k={k}");
    }
    let expect: Vec<i64> = ops.iter().map(|&op| want.apply(op)).collect();
    for (j, &op) in ops.iter().enumerate() {
        assert_eq!(got.apply(op), expect[j], "n={n} op #{j} {op:?}");
    }
    let mut out = vec![1i64; ops.len()];
    batched.apply_batch(ops, &mut out);
    assert_eq!(out, expect, "apply_batch n={n}");
    for k in 0..=n {
        assert_eq!(got.prefix_sum(k), want.prefix_sum(k), "final n={n} k={k}");
        assert_eq!(batched.prefix_sum(k), want.prefix_sum(k), "final batch n={n} k={k}");
    }
    // Rebuilding from the final values gives the same structure's answers.
    let finals: Vec<i64> = (0..n).map(|i| want.prefix_sum(i + 1).wrapping_sub(want.prefix_sum(i))).collect();
    let rebuilt = T::from_values(&finals);
    let ks: Vec<usize> = (0..=n).collect();
    let mut sums = vec![0i64; ks.len()];
    rebuilt.prefix_sum_batch(&ks, &mut sums);
    for (k, &s) in sums.iter().enumerate() {
        assert_eq!(s, want.prefix_sum(k), "rebuilt n={n} k={k}");
    }
}

/// Deltas over the whole `i64` range, so sums wrap constantly.
fn wrap_suite<T: PrefixSum>() {
    let mut rng = StdRng::seed_from_u64(7);
    for &n in SIZES {
        let values: Vec<i64> = (0..n).map(|_| rng.random()).collect();
        let ops = random_ops(&mut rng, n, 3 * n + 50, |r| r.random());
        agree::<T>(&values, &ops);
        // Small mixed-sign deltas, and extremes.
        let values: Vec<i64> = (0..n).map(|_| rng.random_range(-5..=5)).collect();
        let ops = random_ops(&mut rng, n, 2 * n + 50, |r| match r.random_range(0..4) {
            0 => i64::MIN,
            1 => i64::MAX,
            _ => r.random_range(-3..=3),
        });
        agree::<T>(&values, &ops);
    }
}

/// Values and deltas keeping every 32-element in-block sum inside `i32`, but
/// totals far outside it (NarrowTree precondition).
fn narrow_suite<T: PrefixSum>() {
    let mut rng = StdRng::seed_from_u64(11);
    for &n in SIZES {
        let lim = (i32::MAX as i64) / 128;
        let values: Vec<i64> = (0..n).map(|_| rng.random_range(-lim..=lim)).collect();
        // Each element moves by at most `count * 8` in total, < lim.
        let ops = random_ops(&mut rng, n, 2 * n + 50, |r| r.random_range(-8..=8));
        agree::<T>(&values, &ops);
    }
}

fn lower_bound_suite<T: PrefixSum>() {
    let mut rng = StdRng::seed_from_u64(13);
    for &n in SIZES {
        for max in [0i64, 1, 3, 1_000_000] {
            let values: Vec<i64> = (0..n)
                .map(|_| if rng.random_bool(0.3) { 0 } else { rng.random_range(0..=max) })
                .collect();
            let mut want = Fenwick::from_values(&values);
            let mut got = T::from_values(&values);
            for round in 0..3 {
                if round > 0 {
                    for _ in 0..n.min(500) {
                        let i = rng.random_range(0..n);
                        let d = rng.random_range(0..=max);
                        want.add(i, d);
                        got.add(i, d);
                    }
                }
                let total = want.prefix_sum(n);
                let mut targets = vec![i64::MIN, -1, 0, 1, 2, total - 1, total, total + 1, i64::MAX];
                targets.extend((0..200).map(|_| rng.random_range(-2..=total + 2)));
                for &t in &targets {
                    let w = want.lower_bound(t);
                    assert_eq!(got.lower_bound(t), w, "n={n} max={max} target={t}");
                    // Definition check on the baseline itself.
                    let expect = (0..n).find(|&i| want.prefix_sum(i + 1) >= t).unwrap_or(n);
                    assert_eq!(w, expect, "baseline n={n} target={t}");
                }
            }
        }
    }
}

#[test]
fn fenwick_matches_naive() {
    let mut rng = StdRng::seed_from_u64(3);
    for &n in SIZES.iter().filter(|&&n| n <= 4097) {
        let mut a: Vec<i64> = (0..n).map(|_| rng.random()).collect();
        let mut f = Fenwick::from_values(&a);
        for op in random_ops(&mut rng, n, 2 * n + 20, |r| r.random()) {
            match op {
                Op::Add(i, d) => {
                    a[i] = a[i].wrapping_add(d);
                    f.add(i, d);
                }
                Op::Sum(k) => assert_eq!(f.prefix_sum(k), a[..k].iter().fold(0i64, |s, &x| s.wrapping_add(x))),
            }
        }
    }
}

#[test]
fn fenwick_crate_matches() {
    let mut rng = StdRng::seed_from_u64(5);
    for &n in SIZES {
        let mut ours = Fenwick::from_values(&vec![0; n]);
        let mut theirs = vec![Wrapping(0i64); n];
        for op in random_ops(&mut rng, n, 2 * n + 20, |r| r.random()) {
            match op {
                Op::Add(i, d) => {
                    ours.add(i, d);
                    fenwick::array::update(&mut theirs, i, Wrapping(d));
                }
                Op::Sum(0) => assert_eq!(ours.prefix_sum(0), 0),
                Op::Sum(k) => assert_eq!(ours.prefix_sum(k), fenwick::array::prefix_sum(&theirs, k - 1).0),
            }
        }
    }
}

#[test]
fn plain_array() {
    wrap_suite::<PlainArray>();
    lower_bound_suite::<PlainArray>();
}

#[test]
fn hole_fenwick() {
    wrap_suite::<HoleFenwick<1>>();
    wrap_suite::<HoleFenwick<4>>();
    wrap_suite::<HoleFenwick<10>>();
    lower_bound_suite::<HoleFenwick<2>>();
    lower_bound_suite::<HoleFenwick<10>>();
}

#[test]
fn wide_tree() {
    wrap_suite::<WideTree<4>>();
    wrap_suite::<WideTree<8>>();
    wrap_suite::<WideTree<16>>();
    wrap_suite::<WideTree<32>>();
    wrap_suite::<WideTree<64>>();
    lower_bound_suite::<WideTree<4>>();
    lower_bound_suite::<WideTree<16>>();
    lower_bound_suite::<WideTree<32>>();
    wrap_suite::<WideTree<16, 8>>();
    wrap_suite::<WideTree<8, 16>>();
    wrap_suite::<WideTree<32, 4>>();
    lower_bound_suite::<WideTree<16, 8>>();
    lower_bound_suite::<WideTree<4, 32>>();
}

#[test]
fn narrow_tree() {
    narrow_suite::<NarrowTree>();
    lower_bound_suite::<NarrowTree>();
    narrow_suite::<NarrowTree<16, 8>>();
    narrow_suite::<NarrowTree<64, 16>>();
    narrow_suite::<NarrowTree<4, 4>>();
    lower_bound_suite::<NarrowTree<16, 8>>();
    lower_bound_suite::<NarrowTree<64, 4>>();
}

#[test]
fn narrow_tree_at_i32_limits() {
    // In-block sums exactly at i32::MIN / i32::MAX, totals beyond i32.
    let n = 32 * 70 + 5;
    let values: Vec<i64> = (0..n)
        .map(|i| match i % 32 {
            0 => i32::MAX as i64,
            1 => (i32::MIN as i64) - (i32::MAX as i64),
            _ => 0,
        })
        .collect();
    let ops: Vec<Op> = (0..n)
        .flat_map(|i| [Op::Add(i, if i % 32 == 2 { i32::MAX as i64 } else { 0 }), Op::Sum(i + 1)])
        .collect();
    agree::<NarrowTree>(&values, &ops);
    let v = i32::MAX as i64 / 32;
    let t = <NarrowTree>::from_values(&vec![v; 5000]);
    assert_eq!(t.prefix_sum(5000), 5000 * v);
}

#[test]
fn memory_is_reported() {
    let n = 1 << 16;
    let v = vec![0i64; n];
    assert!(Fenwick::from_values(&v).heap_bytes() >= 8 * (n + 1));
    assert!(WideTree::<16>::from_values(&v).heap_bytes() < 9 * n);
    assert!(<NarrowTree>::from_values(&v).heap_bytes() < 5 * n);
}

#[test]
#[should_panic]
fn wide_add_out_of_range_panics() {
    WideTree::<16>::from_values(&[1, 2, 3]).add(3, 1);
}

#[test]
#[should_panic]
fn wide_sum_out_of_range_panics() {
    WideTree::<16>::from_values(&[1, 2, 3]).prefix_sum(4);
}

#[test]
#[should_panic]
fn narrow_add_on_empty_panics() {
    <NarrowTree>::from_values(&[]).add(0, 1);
}
