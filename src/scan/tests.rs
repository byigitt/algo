use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::compact::*;
use super::*;

type Kernel = (&'static str, fn(&mut [u32]));

fn kernels() -> Vec<Kernel> {
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
    let mut k: Vec<Kernel> = vec![
        ("dispatch", prefix_sum),
        ("blocked64", prefix_sum_blocked::<64>),
        ("blocked4", prefix_sum_blocked::<4>),
        ("blocked4096", prefix_sum_blocked::<4096>),
        ("iter_scan", |d| {
            let v = prefix_sum_iter_scan(d);
            d.copy_from_slice(&v);
        }),
    ];
    #[cfg(target_arch = "aarch64")]
    k.extend_from_slice(&[
        ("naive", neon::prefix_sum_naive as fn(&mut [u32])),
        ("lemire", neon::prefix_sum_lemire),
        ("hybrid", neon::prefix_sum_hybrid),
        ("h1_8_32", neon::prefix_sum_hybrid_tuned::<1, 8, 32>),
        ("h1_8_128", neon::prefix_sum_hybrid_tuned::<1, 8, 128>),
        ("h3_16_4", neon::prefix_sum_hybrid_tuned::<3, 16, 4>),
        ("h2_8_2", neon::prefix_sum_hybrid_tuned::<2, 8, 2>),
    ]);
    k
}

fn make_input(rng: &mut StdRng, len: usize, mode: u32) -> Vec<u32> {
    (0..len)
        .map(|_| match mode {
            0 => rng.random(),
            1 => u32::MAX - rng.random_range(0..4), // wraps nearly every step
            2 => [0, 1, u32::MAX, u32::MAX / 2 + 1][rng.random_range(0..4)],
            _ => rng.random_range(0..8), // many duplicates
        })
        .collect()
}

fn check_all(input: &[u32]) {
    let mut want = input.to_vec();
    prefix_sum_scalar(&mut want);
    for (name, f) in kernels() {
        let mut got = input.to_vec();
        f(&mut got);
        assert_eq!(got, want, "{name} len={}", input.len());
    }
}

#[test]
fn scan_small_lengths_all_modes() {
    let mut rng = StdRng::seed_from_u64(1);
    for len in 0..=67 {
        for mode in 0..4 {
            for _ in 0..8 {
                check_all(&make_input(&mut rng, len, mode));
            }
        }
    }
}

#[test]
fn scan_large_and_odd_lengths() {
    let mut rng = StdRng::seed_from_u64(2);
    for len in [127, 128, 129, 1000, 4095, 4096, 4097, 8195, 1 << 16, (1 << 16) + 31] {
        for mode in 0..4 {
            check_all(&make_input(&mut rng, len, mode));
        }
    }
}

#[test]
fn scan_extreme_values() {
    check_all(&[u32::MAX; 67]);
    check_all(&[0; 67]);
    let alt: Vec<u32> = (0..67).map(|i| if i % 2 == 0 { u32::MAX } else { 1 }).collect();
    check_all(&alt);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn scan_avx2_matches() {
    if !(cfg!(target_feature = "avx2") || std::arch::is_x86_feature_detected!("avx2")) {
        eprintln!("scan_avx2_matches: AVX2 not available, skipped");
        return;
    }
    let mut rng = StdRng::seed_from_u64(3);
    for len in (0..=67).chain([1000, 4097]) {
        for mode in 0..4 {
            let input = make_input(&mut rng, len, mode);
            let mut want = input.clone();
            prefix_sum_scalar(&mut want);
            let mut got = input;
            // SAFETY: AVX2 detected above.
            unsafe { avx2::prefix_sum(&mut got) };
            assert_eq!(got, want, "len={len}");
        }
    }
}

type Compactor = (&'static str, fn(&[u32], &[u8], &mut [u32], &mut [u32]) -> usize);

fn compactors() -> Vec<Compactor> {
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
    let mut c: Vec<Compactor> = vec![
        ("dispatch", compact),
        ("two_pass", compact_two_pass),
        ("fused_scalar", compact_fused_scalar),
        ("two_pass_simd_scan", compact_two_pass_simd_scan),
    ];
    #[cfg(target_arch = "aarch64")]
    c.push(("fused_neon", compact_fused_neon));
    c
}

fn check_compact(values: &[u32], mask: &[u8]) {
    let want_out = filter_collect(values, mask);
    let mut want_off = Vec::with_capacity(values.len());
    let mut cnt = 0u32;
    for &m in mask {
        want_off.push(cnt);
        cnt += u32::from(m != 0);
    }
    for (name, f) in compactors() {
        let mut off = vec![0xDEAD_BEEF; values.len()];
        let mut out = vec![0xDEAD_BEEF; values.len()];
        let n = f(values, mask, &mut off, &mut out);
        assert_eq!(n, want_out.len(), "{name} count len={}", values.len());
        assert_eq!(&out[..n], &want_out[..], "{name} out len={}", values.len());
        assert_eq!(off, want_off, "{name} offsets len={}", values.len());
    }
}

#[test]
fn compact_randomized() {
    let mut rng = StdRng::seed_from_u64(4);
    let lens = (0..=67).chain([255, 256, 257, 1000, 4099]);
    for len in lens {
        for density in [0u32, 1, 50, 99, 100] {
            for _ in 0..4 {
                let values = make_input(&mut rng, len, 0);
                let mask: Vec<u8> = (0..len)
                    .map(|_| {
                        if rng.random_range(0..100) < density {
                            rng.random_range(1..=255) // any nonzero byte keeps
                        } else {
                            0
                        }
                    })
                    .collect();
                check_compact(&values, &mask);
            }
        }
    }
}

#[test]
#[should_panic(expected = "out shorter")]
fn compact_rejects_short_out() {
    let mut off = [0u32; 4];
    let mut out = [0u32; 3];
    compact(&[1, 2, 3, 4], &[1, 0, 1, 0], &mut off, &mut out);
}
