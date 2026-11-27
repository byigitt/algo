use super::*;
use rand::{Rng, SeedableRng, rngs::StdRng};

/// Checks every variant against the byte DP (and, for tiny inputs, brute
/// force).
fn check(weights: &[u32], cap: u32) {
    let base = reachable_bytes(weights, cap);
    let naive = reachable_naive(weights, cap);
    let opt = reachable(weights, cap);
    for s in 0..=cap + 70 {
        let want = base.contains(s);
        assert_eq!(naive.contains(s), want, "naive s={s} cap={cap} w={weights:?}");
        assert_eq!(opt.contains(s), want, "opt s={s} cap={cap} w={weights:?}");
    }
    assert_eq!(naive, opt);
    assert_eq!(opt.count(), base.count());
    let best = base.max();
    assert_eq!(opt.max(), best);
    assert_eq!(max_reachable_bytes(weights, cap), best, "bytes max w={weights:?} cap={cap}");
    assert_eq!(max_reachable_naive(weights, cap), best, "naive max w={weights:?} cap={cap}");
    assert_eq!(max_reachable(weights, cap), best, "opt max w={weights:?} cap={cap}");
    if weights.len() <= 12 {
        let mut brute = 0u64;
        for mask in 0u32..1 << weights.len() {
            let s: u64 = (0..weights.len())
                .filter(|i| mask >> i & 1 != 0)
                .map(|i| u64::from(weights[i]))
                .sum();
            if s <= u64::from(cap) {
                brute = brute.max(s);
            }
        }
        assert_eq!(u64::from(best), brute);
    }
}

#[test]
fn edge_cases() {
    for cap in [0, 1, 2, 62, 63, 64, 65, 127, 128, 129, 2047, 2048, 2049, 4095, 4096, 4097] {
        check(&[], cap);
        check(&[0], cap);
        check(&[0, 0, 1], cap);
        check(&[cap], cap);
        check(&[cap + 1], cap);
        check(&[cap, cap], cap);
        check(&[1; 10], cap);
        check(&[64, 64, 128, 1], cap);
        check(&[u32::MAX, 3, u32::MAX], cap);
        check(&[cap / 2 + 1, cap / 2 + 1], cap);
        check(&(1..100).collect::<Vec<_>>(), cap);
        check(&(1..100).rev().collect::<Vec<_>>(), cap);
    }
    check(&[7; 300], 2000);
    check(&[64; 300], 20000);
    check(&[6, 10, 15], 1000);
    // Residue adversary: sums are 0 or 1 mod 64, target is 2 mod 64.
    let mut adv = vec![1u32];
    adv.extend((1..300).map(|k| 64 * k));
    check(&adv, 64 * 1000 + 2);
    // 65-item and >256-item probe boundaries.
    let mut probe = vec![1u32];
    probe.extend((1..=64).map(|k| 64 * k + 64));
    check(&probe, 64 * 500 + 2);
    check(&[3u32; 1000], 1000);
    check(&[100_000, 100_000], 150_000);
    // Interval mode entered, then left by a gap item, then re-entered.
    check(&[1, 1, 1, 100, 1, 2, 300, 5000, 1, 1], 10_000);
    check(&[1, 1, 1, 100, 1, 2, 300, 5000, 1, 1], 3000);
    let pow2: Vec<u32> = (0..20).map(|k| 1 << k).collect();
    check(&pow2, 1 << 19);
    check(&pow2, (1 << 20) - 1);
    let mut gap = vec![1u32; 5000];
    gap.push(200_000);
    gap.extend([3u32; 100]);
    check(&gap, 300_000);
    check(&gap, 205_200);
    // Mirror with saturated middle and sparse ends; odd and even totals.
    for extra in [0u32, 1] {
        let mut w: Vec<u32> = (0..300).map(|k| 1000 + 7 * k).collect();
        w.push(1001 + extra);
        let total: u32 = w.iter().sum();
        for cap in [total / 2, total / 2 + 1, total - 1, total, total + 100] {
            check(&w, cap);
        }
    }
}

#[test]
fn random_small() {
    let mut rng = StdRng::seed_from_u64(1);
    for _ in 0..3000 {
        let n = rng.random_range(0..12);
        let maxw = *[4u32, 70, 300, 3000].get(rng.random_range(0..4)).unwrap();
        let w: Vec<u32> = (0..n).map(|_| rng.random_range(0..=maxw)).collect();
        let cap = rng.random_range(0..5000);
        check(&w, cap);
    }
}

#[test]
fn random_medium() {
    let mut rng = StdRng::seed_from_u64(2);
    for _ in 0..300 {
        let n = rng.random_range(0..600);
        let maxw = rng.random_range(1..20_000);
        let g = *[1u32, 1, 2, 3, 64, 128].get(rng.random_range(0..6)).unwrap();
        let w: Vec<u32> = (0..n).map(|_| rng.random_range(1..=maxw) * g).collect();
        let total: u64 = w.iter().map(|&x| u64::from(x)).sum();
        // Caps around the total exercise the mirror and complement windows.
        let cap = match rng.random_range(0..4) {
            0 => rng.random_range(0..200_000),
            1 => (total / 2) as u32,
            2 => (total as f64 * rng.random_range(0.9..1.2)) as u32,
            _ => (total as f64 * rng.random_range(0.4..0.6)) as u32,
        }
        .min(400_000);
        check(&w, cap);
    }
}

#[test]
fn random_duplicates() {
    let mut rng = StdRng::seed_from_u64(3);
    for _ in 0..100 {
        let n = rng.random_range(0..3000);
        let maxw = rng.random_range(1..60);
        let w: Vec<u32> = (0..n).map(|_| rng.random_range(1..=maxw)).collect();
        let cap = rng.random_range(0..100_000);
        check(&w, cap);
    }
}
