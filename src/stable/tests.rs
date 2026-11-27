use super::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::panic::{AssertUnwindSafe, catch_unwind};

type Rec = (u32, u32);

fn tu(tag_cap: usize, min_run: usize, internal: Option<bool>, block_depth: u32) -> Tuning {
    Tuning { tag_cap, min_run, internal, block_depth, block_min: if block_depth == 0 { 1 } else { BLOCK_MIN }, keys: 0, chunk_max: if block_depth == 0 { 200 } else { leaf::CHUNK_MAX } }
}

fn tunings() -> Vec<Tuning> {
    let mut t = Vec::new();
    for tag_cap in [1, 2, 3, 8, TAG_CAP_MAX] {
        for min_run in [1, 4, MIN_RUN] {
            for internal in [None, Some(true), Some(false)] {
                for depth in [0, BLOCK_DEPTH] {
                    t.push(tu(tag_cap, min_run, internal, depth));
                }
            }
        }
    }
    t
}

fn check(input: &[Rec], scratch_len: usize, tune: Tuning) {
    let mut want = input.to_vec();
    want.sort_by_key(|r| r.0);
    let mut got = input.to_vec();
    let mut scratch = vec![MaybeUninit::<Rec>::uninit(); scratch_len];
    sort_tuned(&mut got, &mut scratch, &mut |a: &Rec, b: &Rec| a.0 < b.0, tune);
    assert_eq!(got, want, "n={} scratch={scratch_len} {tune:?}", input.len());
}

/// Keys drawn from `0..range`, payload = original index (stability visible).
fn make(rng: &mut StdRng, n: usize, range: u32) -> Vec<Rec> {
    (0..n as u32).map(|i| (rng.random_range(0..range), i)).collect()
}

fn shapes(rng: &mut StdRng, n: usize) -> Vec<Vec<Rec>> {
    let mut out = Vec::new();
    for range in [1, 2, 3, 16, 2047, u32::MAX] {
        out.push(make(rng, n, range));
    }
    let mut s = make(rng, n, 1000);
    s.sort_by_key(|r| r.0);
    out.push(s.clone());
    out.push(s.iter().rev().copied().collect());
    let mut noisy = s.clone();
    for _ in 0..n / 100 + 1 {
        if n > 0 {
            let i = rng.random_range(0..n);
            noisy[i].0 = rng.random_range(0..1000);
        }
    }
    out.push(noisy);
    // Sawtooth: several ascending and descending runs.
    out.push((0..n as u32).map(|i| ((i % 37) * if (i / 37) % 2 == 0 { 1 } else { u32::MAX / 64 }, i)).collect());
    out
}

#[test]
fn small_all_lengths() {
    let mut rng = StdRng::seed_from_u64(1);
    for n in 0..=64 {
        for input in shapes(&mut rng, n) {
            for scratch in [0, 1, 2, 3, 4, 7, 8, 16, n] {
                for &tune in &tunings() {
                    check(&input, scratch, tune);
                }
            }
        }
    }
}

#[test]
fn exhaustive_ternary() {
    // Every key sequence over {0,1,2} up to length 9.
    for n in 0..=9u32 {
        for code in 0..3u32.pow(n) {
            let mut c = code;
            let input: Vec<Rec> = (0..n)
                .map(|i| {
                    let k = c % 3;
                    c /= 3;
                    (k, i)
                })
                .collect();
            for scratch in [0, 1, 2] {
                for tune in [
                    tu(1, 1, Some(true), 0),
                    tu(2, 1, Some(false), 0),
                    tu(2, 1, Some(false), 1),
                ] {
                    check(&input, scratch, tune);
                }
            }
        }
    }
}

#[test]
fn randomized_medium() {
    let mut rng = StdRng::seed_from_u64(2);
    for &n in &[65usize, 100, 257, 1000, 4099, 20_000] {
        for input in shapes(&mut rng, n) {
            let r = sqrt_scratch_len(n);
            for scratch in [0, 1, 5, 17, r / 2, r, n / 8, n / 2, n] {
                for tune in [
                    Tuning::default(),
                    tu(2, 4, Some(true), 0),
                    tu(3, 1, Some(false), 0),
                    tu(16, MIN_RUN, Some(true), 0),
                    tu(64, 8, Some(false), 1),
                    tu(TAG_CAP_MAX, MIN_RUN, Some(true), 2),
                ] {
                    check(&input, scratch, tune);
                }
            }
        }
    }
}

#[test]
fn large_default() {
    let mut rng = StdRng::seed_from_u64(3);
    let n = 300_000;
    for input in shapes(&mut rng, n) {
        for scratch in [0, 512, sqrt_scratch_len(n), n / 8] {
            check(&input, scratch, Tuning::default());
        }
    }
}

#[test]
fn public_api() {
    let mut rng = StdRng::seed_from_u64(4);
    let v: Vec<u64> = (0..50_000).map(|_| rng.random_range(0..5000)).collect();
    let mut want = v.clone();
    want.sort();
    for scratch in [0, 100, 512, 10_000] {
        let mut got = v.clone();
        sort_stable_bounded(&mut got, &mut vec![MaybeUninit::uninit(); scratch]);
        assert_eq!(got, want);
    }
    let mut got = v.clone();
    sort_stable_sqrt(&mut got);
    assert_eq!(got, want);

    let recs = make(&mut rng, 50_000, 300);
    let mut want = recs.clone();
    want.sort_by_key(|r| std::cmp::Reverse(r.0));
    let mut got = recs.clone();
    sort_stable_bounded_by(&mut got, &mut [], |a, b| b.0.cmp(&a.0));
    assert_eq!(got, want);
    let mut got = recs.clone();
    sort_stable_bounded_by_key(&mut got, &mut [MaybeUninit::uninit(); 64], |r| r.0);
    want.sort_by_key(|r| r.0);
    assert_eq!(got, want);
    let mut got = recs;
    sort_stable_sqrt_by(&mut got, |a, b| a.0.cmp(&b.0));
    assert_eq!(got, want);

    // Zero-sized type.
    let mut z = [(); 100];
    sort_stable_bounded(&mut z, &mut []);
}

#[test]
fn panicking_comparator_keeps_permutation() {
    let mut rng = StdRng::seed_from_u64(5);
    for &n in &[30usize, 500, 5000] {
        for input in shapes(&mut rng, n) {
            let mut sorted_in = input.clone();
            sorted_in.sort();
            for scratch in [0, 3, sqrt_scratch_len(n), n] {
                for tune in [Tuning::default(), tu(2, 4, Some(true), 0), tu(64, 4, Some(false), 1)] {
                    for limit in [0usize, 1, 17, 100, 1000, 10_000, 50_000] {
                        let mut v = input.clone();
                        let mut calls = 0usize;
                        let mut scr = vec![MaybeUninit::<Rec>::uninit(); scratch];
                        let r = catch_unwind(AssertUnwindSafe(|| {
                            sort_tuned(
                                &mut v,
                                &mut scr,
                                &mut |a: &Rec, b: &Rec| {
                                    calls += 1;
                                    assert!(calls <= limit, "boom");
                                    a.0 < b.0
                                },
                                tune,
                            )
                        }));
                        v.sort();
                        assert_eq!(v, sorted_in, "n={n} scratch={scratch} limit={limit} panicked={}", r.is_err());
                    }
                }
            }
        }
    }
}

#[test]
fn every_kernel_is_exercised() {
    use super::merge::{HITS, K_BLOCK, K_COPY, K_SMALL, K_SPLIT, K_SWAP};
    use std::sync::atomic::Ordering::Relaxed;
    let mut rng = StdRng::seed_from_u64(6);
    let input = make(&mut rng, 20_000, u32::MAX);
    let before: Vec<usize> = HITS.iter().map(|h| h.load(Relaxed)).collect();
    for (scratch, tune) in [
        (64, tu(TAG_CAP_MAX, MIN_RUN, Some(false), 0)),
        (0, tu(TAG_CAP_MAX, MIN_RUN, Some(true), 0)),
        (64, tu(8, MIN_RUN, Some(false), 0)),
        (0, tu(8, MIN_RUN, Some(false), 0)),
    ] {
        check(&input, scratch, tune);
    }
    for k in [K_COPY, K_SWAP, K_SMALL, K_BLOCK, K_BLOCK + 1, K_SPLIT] {
        assert!(HITS[k].load(Relaxed) > before[k], "kernel {k} not exercised");
    }
}

#[test]
fn inconsistent_comparator_keeps_permutation() {
    // A comparator that is not an order at all: results are unspecified,
    // but the call must not crash and `v` must stay a permutation.
    let mut rng = StdRng::seed_from_u64(7);
    for &n in &[5usize, 33, 100, 1000, 5000, 40_000] {
        let input = make(&mut rng, n, 1 << 20);
        let mut sorted_in = input.clone();
        sorted_in.sort();
        for scratch in [0, 3, 40, sqrt_scratch_len(n), n] {
            for (tune, seed) in [Tuning::default(), tu(2, 4, Some(true), 0), tu(64, 4, Some(false), 1), tu(TAG_CAP_MAX, 4, Some(true), 0)]
                .into_iter()
                .flat_map(|t| (0..4u64).map(move |s| (t, s)))
            {
                let mut v = input.clone();
                let mut scr = vec![MaybeUninit::<Rec>::uninit(); scratch];
                let mut coin = StdRng::seed_from_u64(seed * 1_000_003 + n as u64 + scratch as u64);
                // Panicking (as core's sort may on a detected violation) is allowed.
                let _ = catch_unwind(AssertUnwindSafe(|| {
                    sort_tuned(&mut v, &mut scr, &mut |_: &Rec, _: &Rec| coin.random::<bool>(), tune)
                }));
                v.sort();
                assert_eq!(v, sorted_in, "n={n} scratch={scratch} seed={seed} {tune:?}");
            }
        }
    }
}
