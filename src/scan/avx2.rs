//! x86_64 AVX2 prefix-sum kernel: 8-lane in-register scan (two in-lane byte
//! shifts + one cross-lane fix-up) with the carry-decoupled update used by the
//! NEON fast path (`carry += broadcast(local[7])`, one add per 8 values on the
//! loop-carried chain).

use core::arch::x86_64::*;

use super::scalar_from;

/// In-place inclusive wrapping prefix sum.
///
/// # Safety
/// The CPU must support AVX2 (check `is_x86_feature_detected!("avx2")`, as
/// [`super::prefix_sum`] does).
#[target_feature(enable = "avx2")]
pub fn prefix_sum(data: &mut [u32]) {
    let n = data.len() / 8;
    let p = data.as_mut_ptr();
    let last = _mm256_set1_epi32(7);
    let mut carry = _mm256_setzero_si256();
    for i in 0..n {
        // SAFETY: i < len/8, so p+8i..p+8i+8 lies within `data`; unaligned
        // load/store intrinsics have no alignment requirement.
        unsafe {
            let ptr = p.add(8 * i) as *mut __m256i;
            let mut x = _mm256_loadu_si256(ptr);
            x = _mm256_add_epi32(x, _mm256_slli_si256::<4>(x));
            x = _mm256_add_epi32(x, _mm256_slli_si256::<8>(x));
            // Broadcast the low 128-bit lane's total into the high lane only.
            let t = _mm256_shuffle_epi32::<0xFF>(x);
            x = _mm256_add_epi32(x, _mm256_permute2x128_si256::<0x08>(t, t));
            let total = _mm256_permutevar8x32_epi32(x, last);
            _mm256_storeu_si256(ptr, _mm256_add_epi32(x, carry));
            carry = _mm256_add_epi32(carry, total);
        }
    }
    let acc = _mm256_extract_epi32::<0>(carry) as u32;
    scalar_from(&mut data[n * 8..], acc);
}
