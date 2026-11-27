use itertools::Itertools;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;

fn configs() -> Vec<Config> {
    let mut v = Vec::new();
    for simd in [false, true] {
        for interleave in [false, true] {
            for sample in [false, true] {
                for (factor, min_slack) in [(4, 1024), (2, 1), (3, 64)] {
                    v.push(Config { factor, min_slack, interleave, sample, simd });
                }
            }
        }
    }
    v
}

fn make(rng: &mut StdRng, n: usize, mode: u32) -> Vec<u32> {
    match mode {
        0 => (0..n).map(|_| rng.random()).collect(),
        1 => (0..n as u32).collect(),
        2 => (0..n as u32).rev().collect(),
        3 => (0..n).map(|_| rng.random_range(0..16)).collect(),
        4 => vec![7; n],
        5 => vec![0; n],
        6 => vec![u32::MAX; n],
        7 => (0..n).map(|_| [0, 1, u32::MAX, u32::MAX - 1][rng.random_range(0..4)]).collect(),
        _ => (0..n).map(|_| u32::MAX - rng.random_range(0..1000)).collect(),
    }
}

fn check_all(data: &[u32], k: usize, cfgs: &[Config]) {
    let want = k_smallest_copy_select(data, k);
    assert_eq!(k_smallest_heap(data, k), want, "heap n={} k={k}", data.len());
    assert_eq!(k_smallest(data, k), want, "default n={} k={k}", data.len());
    for &cfg in cfgs {
        assert_eq!(k_smallest_with(data, k, cfg), want, "{cfg:?} n={} k={k}", data.len());
    }
}

#[test]
fn matches_baseline_small() {
    let cfgs = configs();
    let mut rng = StdRng::seed_from_u64(1);
    for n in (0..=300).chain([511, 512, 513, 1000, 4097]) {
        for mode in 0..9 {
            let data = make(&mut rng, n, mode);
            let mut ks = vec![0, 1, 2, 3, 63, 64, 65, n / 2, n.saturating_sub(1), n, n + 1];
            ks.push(rng.random_range(0..=n + 2));
            ks.sort_unstable();
            ks.dedup();
            for k in ks {
                check_all(&data, k, &cfgs);
            }
        }
    }
}

#[test]
fn matches_baseline_large() {
    // Large enough for the warm start (n >= 8 * 2048) and many shrinks.
    let cfgs = configs();
    let mut rng = StdRng::seed_from_u64(2);
    for n in [16_384, 100_003, 300_000] {
        for mode in 0..9 {
            let data = make(&mut rng, n, mode);
            for k in [1, 10, 100, 1000, 10_000, n / 3, n - 1] {
                check_all(&data, k, &cfgs);
            }
        }
    }
}

#[test]
fn matches_itertools() {
    let mut rng = StdRng::seed_from_u64(3);
    for mode in [0, 3] {
        let data = make(&mut rng, 50_000, mode);
        for k in [0, 1, 10, 500, 49_999, 50_000, 60_000] {
            let want: Vec<u32> = data.iter().copied().k_smallest(k).collect();
            assert_eq!(k_smallest(&data, k), want);
            let relaxed: Vec<u32> = data.iter().copied().k_smallest_relaxed(k).collect();
            assert_eq!(relaxed, want);
        }
    }
}

#[test]
fn streaming_matches_baseline() {
    let mut rng = StdRng::seed_from_u64(4);
    for mode in 0..9 {
        let data = make(&mut rng, 200_000, mode);
        for k in [0, 1, 10, 1000, 70_000, 250_000] {
            let want = k_smallest_copy_select(&data, k);
            for cfg in [
                DEFAULT,
                Config { interleave: false, ..DEFAULT },
                Config { simd: false, factor: 2, min_slack: 1, ..DEFAULT },
            ] {
                let mut s = KSmallest::<u32>::with_config(k, cfg);
                let mut i = 0;
                while i < data.len() {
                    let len = rng.random_range(0..5000).min(data.len() - i);
                    if len % 7 == 0 {
                        for &x in &data[i..i + len] {
                            s.push(x);
                        }
                    } else {
                        s.extend_from_slice(&data[i..i + len]);
                    }
                    i += len;
                }
                assert_eq!(s.into_sorted_vec(), want, "mode={mode} k={k} {cfg:?}");
            }
        }
    }
}

#[test]
fn memory_is_bounded_by_k() {
    let mut rng = StdRng::seed_from_u64(5);
    let data: Vec<u32> = (0..1_000_000).rev().map(|_| rng.random()).collect();
    for k in [10, 1000, 100_000] {
        let mut s = KSmallest::<u32>::new(k);
        s.extend_from_slice(&data);
        let cap = (4 * k).max(k + 64);
        assert!(s.memory_bytes() <= 4 * (cap + 64), "k={k}: {}", s.memory_bytes());
        // Descending input: every key passes, so the buffer reaches its cap.
        let mut d = KSmallest::<u32>::new(k);
        d.extend_from_slice(&(0..1_000_000u32).rev().collect::<Vec<_>>());
        assert!(d.memory_bytes() <= 4 * (cap + 64), "k={k}: {}", d.memory_bytes());
        assert_eq!(d.into_sorted_vec(), (0..k as u32).collect::<Vec<_>>());
    }
}

#[test]
fn misleading_sample_falls_back() {
    // Sample runs hold the 2048 smallest distinct keys, the rest is huge:
    // the seed (a low order statistic of the sample) admits fewer than k keys.
    let n = 200_000;
    let stride = (n - GROUP) / (SAMPLE_GROUPS - 1);
    let mut data = vec![u32::MAX - 5; n];
    for g in 0..SAMPLE_GROUPS {
        for j in 0..GROUP {
            data[g * stride + j] = (g * GROUP + j) as u32;
        }
    }
    let k = 100;
    let mut s = KSmallest::<u32>::new(k);
    assert!(s.warm_start(&data, false), "seed must be an estimate");
    s.run(&data);
    assert!(!s.shrunk && s.n < k, "test must exercise the fallback");
    assert_eq!(k_smallest(&data, k), k_smallest_copy_select(&data, k));
    for cfg in configs() {
        assert_eq!(k_smallest_with(&data, k, cfg), k_smallest_copy_select(&data, k));
    }
}

#[test]
fn radix_sort_matches_sort_unstable() {
    let mut rng = StdRng::seed_from_u64(8);
    for n in [0, 1, 2047, 2048, 2049, 10_000, 100_001] {
        for mode in 0..9 {
            let mut v = make(&mut rng, n, mode);
            let mut want = v.clone();
            want.sort_unstable();
            let mut scratch = vec![0; n + 3];
            radix::sort(&mut v, &mut scratch);
            assert_eq!(v, want, "n={n} mode={mode}");
        }
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn random_f32(rng: &mut StdRng) -> f32 {
    match rng.random_range(0..12) {
        0 => f32::NAN,
        1 => -f32::NAN,
        2 => f32::from_bits(0x7FC0_0000 | rng.random_range(0..1 << 22)),
        3 => f32::INFINITY,
        4 => f32::NEG_INFINITY,
        5 => 0.0,
        6 => -0.0,
        7 => f32::from_bits(rng.random_range(0..0x0080_0000)) * if rng.random() { 1.0 } else { -1.0 },
        8 => rng.random_range(-3..3) as f32,
        _ => f32::from_bits(rng.random()),
    }
}

#[test]
fn f32_key_is_total_order() {
    let mut rng = StdRng::seed_from_u64(6);
    for _ in 0..200_000 {
        let (a, b) = (random_f32(&mut rng), random_f32(&mut rng));
        assert_eq!(f32_key(a).cmp(&f32_key(b)), a.total_cmp(&b), "{a:?} {b:?}");
        assert_eq!(f32_from_key(f32_key(a)).to_bits(), a.to_bits());
    }
}

#[test]
fn f32_matches_baseline() {
    let cfgs = configs();
    let mut rng = StdRng::seed_from_u64(7);
    for n in [0, 1, 5, 64, 129, 1000, 20_000, 100_000] {
        let data: Vec<f32> = (0..n).map(|_| random_f32(&mut rng)).collect();
        let uniform: Vec<f32> = (0..n).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect();
        for d in [&data, &uniform] {
            for k in [0, 1, 10, 100, n / 2, n, n + 3] {
                let want = bits(&k_smallest_copy_select_f32(d, k));
                assert_eq!(bits(&k_smallest_heap_f32(d, k)), want);
                assert_eq!(bits(&k_smallest_f32(d, k)), want, "n={n} k={k}");
                for &cfg in &cfgs {
                    assert_eq!(bits(&k_smallest_with(d, k, cfg)), want, "{cfg:?}");
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_block_kernels_match_scalar() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    fn check<T: Key>(data: &[T], lim: u32) {
        assert_eq!(kernel::min64::<T, true>(data), kernel::min64::<T, false>(data));
        let (mut output, mut expected) = ([0; BLOCK], [0; BLOCK]);
        let n = kernel::compact64::<T, true>(data, lim, &mut output);
        let m = kernel::compact64::<T, false>(data, lim, &mut expected);
        assert_eq!(&output[..n], &expected[..m]);
    }
    let mut rng = StdRng::seed_from_u64(29);
    for mode in [0, 3, 7] {
        let data = make(&mut rng, BLOCK + 7, mode);
        let floats: Vec<_> = data.iter().map(|&x| f32::from_bits(x)).collect();
        for start in 0..8 {
            for lim in [0, 7, 0x7fff_ffff, 0x8000_0000, u32::MAX] {
                check(&data[start..], lim);
                check(&floats[start..], lim);
            }
        }
    }
}
