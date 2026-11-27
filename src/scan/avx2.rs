//! AVX2 inclusive scan with independent running totals for the two 128-bit lanes.

use core::arch::x86_64::*;

use super::scalar_from;

/// In-place inclusive wrapping prefix sum.
///
/// # Safety
/// The CPU must support AVX2 (check `is_x86_feature_detected!("avx2")`, as
/// [`super::prefix_sum`] does).
#[target_feature(enable = "avx2")]
pub fn prefix_sum(data: &mut [u32]) {
    let mut halves = _mm256_setzero_si256();
    let (groups, tail) = data.as_chunks_mut::<8>();
    for group in groups {
        // SAFETY: a full eight-element group, with no alignment requirement.
        unsafe {
            let ptr = group.as_mut_ptr().cast();
            let mut x = _mm256_loadu_si256(ptr);
            x = _mm256_add_epi32(x, _mm256_slli_si256::<4>(x));
            x = _mm256_add_epi32(x, _mm256_slli_si256::<8>(x));

            // Track sums of low and high halves independently. The low half
            // needs both old totals. The high half also needs this low half.
            let old = halves;
            halves = _mm256_add_epi32(old, _mm256_shuffle_epi32::<0xff>(x));
            let cross = _mm256_permute2x128_si256::<0x21>(old, halves);
            _mm256_storeu_si256(ptr, _mm256_add_epi32(_mm256_add_epi32(x, old), cross));
        }
    }
    let low = _mm256_castsi256_si128(halves);
    let high = _mm256_extracti128_si256::<1>(halves);
    let carry = _mm_cvtsi128_si32(_mm_add_epi32(low, high)) as u32;
    scalar_from(tail, carry);
}

#[test]
fn avx2_scan_matches_scalar_at_unaligned_starts() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    for start in 0..8 {
        for len in [7, 8, 9, 15, 16, 17, 31, 32, 33, 511, 512, 513] {
            let mut actual: Vec<_> = (0..len + 8)
                .map(|i| (i as u32).wrapping_mul(0x8000_0001))
                .collect();
            let mut expected = actual.clone();
            super::prefix_sum_scalar(&mut expected[start..start + len]);
            // SAFETY: AVX2 was detected above.
            unsafe { prefix_sum(&mut actual[start..start + len]) };
            assert_eq!(actual, expected);
        }
    }
}
