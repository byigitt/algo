use super::model::RadixModel;
use super::search::{lower_bound, lower_bound_by};
use super::sort::{
    FingerTree, by_prediction, displacement_sort, displacement_sort_by, displacement_sort_tree_by,
    local_insertion_sort_by,
};
use crate::graph::generate::Rng;
use crate::interp::dist::{Dist, Sampler};

fn keys(rng: &mut Rng, n: usize, span: u64) -> Vec<u64> {
    (0..n).map(|_| rng.below(span)).collect()
}

#[test]
fn search_matches_partition_point_for_every_prediction() {
    let mut rng = Rng::new(1);
    for n in [0, 1, 2, 3, 7, 8, 9, 31, 64, 100, 257] {
        for span in [1, 3, 50, 1 << 40] {
            let mut k = keys(&mut rng, n, span);
            k.sort_unstable();
            let qs: Vec<u64> = (0..40).map(|_| rng.below(span + 2)).chain([0, u64::MAX]).collect();
            for &q in &qs {
                let want = k.partition_point(|&x| x < q);
                for p in (0..n + 3).chain([usize::MAX]) {
                    assert_eq!(lower_bound(&k, &q, p), want, "n={n} q={q} p={p}");
                }
            }
        }
    }
}

#[test]
fn search_comparisons_follow_log_eta() {
    let mut rng = Rng::new(2);
    let n = 1 << 14;
    let mut k = keys(&mut rng, n, 1 << 40);
    k.sort_unstable();
    for _ in 0..3000 {
        let q = rng.below(1 << 40);
        let r = k.partition_point(|&x| x < q);
        let p = rng.below(n as u64 + 1) as usize;
        let mut c = 0u32;
        let got = lower_bound_by(&k, p, |&x| {
            c += 1;
            x < q
        });
        assert_eq!(got, r);
        let eta = p.abs_diff(r) as u64;
        let bound = 2 + 2 * (64 - eta.leading_zeros());
        assert!(c <= bound, "eta={eta} cmps={c} bound={bound}");
        assert!(c <= 2 * 14 + 3);
    }
}

#[test]
fn models_predict_in_range_and_monotone() {
    for dist in Dist::ALL {
        let mut v = Sampler::new(dist, 64, 3).take::<u64>(20_000);
        let lin = RadixModel::<false>::from_sample(&v, 500, 1 << 10, 4);
        let log = RadixModel::<true>::from_sample(&v, 500, 1 << 10, 4);
        let all = RadixModel::<false>::from_sample(&v, usize::MAX, 1 << 12, 4);
        let mix = RadixModel::<true>::from_sample(&v, 50, 1 << 10, 4).mix_uniform(1, 2);
        v.sort_unstable();
        let sorted = RadixModel::<true>::from_sorted(&v, v.len() / 16 + 2);
        let mut qs: Vec<u64> = v.iter().step_by(7).copied().chain([0, 1, u64::MAX]).collect();
        qs.sort_unstable();
        let mut prev = [0usize; 5];
        for &q in &qs {
            let p = [lin.predict(q), log.predict(q), all.predict(q), sorted.predict(q), mix.predict(q)];
            for i in 0..5 {
                assert!(p[i] <= v.len());
                assert!(p[i] >= prev[i], "{dist:?} model {i} not monotone");
            }
            prev = p;
        }
    }
}

/// Stable true ranks of `v` (ties by index).
fn ranks(v: &[u64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by_key(|&i| (v[i], i));
    let mut r = vec![0; v.len()];
    for (rank, &i) in idx.iter().enumerate() {
        r[i] = rank;
    }
    r
}

fn predictions(kind: usize, r: &[usize], rng: &mut Rng) -> Vec<usize> {
    let n = r.len();
    r.iter()
        .map(|&x| match kind {
            0 => x,
            1 => (x + rng.below(9) as usize).saturating_sub(4),
            2 => (x + rng.below(201) as usize).saturating_sub(100),
            3 => 0,
            4 => n.saturating_sub(1),
            5 => n - 1 - x,
            6 => (x + n / 2) % n.max(1),
            7 => rng.below(n as u64) as usize,
            8 => usize::MAX,
            _ => x ^ 1,
        })
        .collect()
}

#[test]
fn sorts_match_sort_unstable_under_any_prediction() {
    let mut rng = Rng::new(5);
    for n in [0, 1, 2, 3, 10, 63, 64, 65, 200, 1000, 5000] {
        for span in [1, 4, 1000, u64::MAX] {
            let v = keys(&mut rng, n, span);
            let mut want = v.clone();
            want.sort_unstable();
            let r = ranks(&v);
            for kind in 0..10 {
                if n == 0 && kind >= 5 {
                    continue;
                }
                let p = predictions(kind, &r, &mut rng);
                let mut a = v.clone();
                displacement_sort(&mut a, &p);
                assert_eq!(a, want, "hybrid n={n} span={span} kind={kind}");
                let mut b = v.clone();
                displacement_sort_tree_by(&mut b, &p, |x, y| x < y);
                assert_eq!(b, want, "tree n={n} span={span} kind={kind}");
                if n <= 1000 {
                    let mut c = v.clone();
                    local_insertion_sort_by(&mut c, &p, |x, y| x < y);
                    assert_eq!(c, want, "array n={n} span={span} kind={kind}");
                }
            }
        }
    }
}

#[test]
fn hybrid_switches_to_tree_and_stays_correct() {
    // Reversed predictions: n^2/2 shifts, far over the budget.
    let mut rng = Rng::new(6);
    let n = 30_000;
    let v = keys(&mut rng, n, 1 << 30);
    let r = ranks(&v);
    let p: Vec<usize> = r.iter().map(|&x| n - 1 - x).collect();
    let mut a = v.clone();
    displacement_sort(&mut a, &p);
    let mut want = v;
    want.sort_unstable();
    assert_eq!(a, want);
}

#[test]
fn tree_bulk_load_then_insert() {
    let mut rng = Rng::new(7);
    for n in [1, 5, 48, 49, 100, 2000, 50_000] {
        let mut base = keys(&mut rng, n, 1 << 20);
        base.sort_unstable();
        for finger in [0, n / 2, n - 1] {
            let mut t = FingerTree::from_sorted(&base, finger, |a: &u64, b: &u64| a < b);
            let extra = keys(&mut rng, n / 2 + 3, 1 << 21);
            for &x in &extra {
                t.insert(x);
            }
            let mut want = base.clone();
            want.extend_from_slice(&extra);
            want.sort_unstable();
            let mut out = vec![0; t.len()];
            t.write_to(&mut out);
            assert_eq!(out, want, "n={n} finger={finger}");
        }
    }
}

#[test]
fn by_prediction_is_stable_counting_sort() {
    let v = [10u64, 11, 12, 13, 14];
    assert_eq!(by_prediction(&v, &[3, 0, 3, 99, 1]), vec![11, 14, 10, 12, 13]);
}

#[test]
fn tree_comparisons_follow_sum_log_eta() {
    let mut rng = Rng::new(8);
    let n = 100_000;
    let v = keys(&mut rng, n, u64::MAX);
    let r = ranks(&v);
    for e in [0usize, 3, 100, 10_000, n] {
        let p: Vec<usize> = r.iter().map(|&x| (x + rng.below(2 * e as u64 + 1) as usize).saturating_sub(e)).collect();
        let bound: f64 = p.iter().zip(&r).map(|(&a, &b)| ((a.min(n - 1).abs_diff(b) + 2) as f64).log2()).sum();
        for tree in [false, true] {
            let mut c = 0u64;
            let mut a = v.clone();
            let less = |x: &u64, y: &u64| {
                c += 1;
                x < y
            };
            if tree {
                displacement_sort_tree_by(&mut a, &p, less);
            } else {
                displacement_sort_by(&mut a, &p, less);
            }
            assert!((c as f64) < 6.0 * bound + 2.0 * n as f64, "e={e} tree={tree} cmps={c} sum log={bound}");
        }
    }
}
