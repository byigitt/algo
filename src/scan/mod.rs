//! In-place inclusive prefix sum (scan) over `u32` with wrapping addition, plus
//! a fused stream-compaction kernel built on the same machinery.
//!
//! Semantics of every `prefix_sum*` function are exactly those of
//! [`prefix_sum_scalar`]: `acc = acc.wrapping_add(x); *x = acc`.
//!
//! Variants (see `docs/results/scan.md` for measurements):
//! - [`prefix_sum_scalar`]: the baseline loop (LLVM does not vectorize it: the
//!   loop-carried dependency is a true recurrence).
//! - [`prefix_sum_iter_scan`]: `iter().scan().collect()` (allocates).
//! - [`neon`]: naive 4-lane in-register scan, Lemire's `vld4` transposed scan,
//!   and the hybrid kernel that runs two scalar scans alongside the NEON one.
//! - [`prefix_sum_blocked`]: algorithmica-style two passes per cache-sized block.
//! - [`avx2`] (x86_64): 8-lane in-register scan.
//! - [`prefix_sum`]: the fastest variant available for the target.

pub mod compact;

#[cfg(target_arch = "aarch64")]
pub mod neon;

#[cfg(target_arch = "x86_64")]
pub mod avx2;

#[cfg(test)]
mod tests;

/// Scalar baseline: in-place inclusive wrapping prefix sum.
pub fn prefix_sum_scalar(data: &mut [u32]) {
    scalar_from(data, 0);
}

/// Continues a scalar scan from `acc`; returns the final accumulator.
/// Shared tail handler for the SIMD variants.
#[inline]
pub(crate) fn scalar_from(data: &mut [u32], mut acc: u32) -> u32 {
    for x in data {
        acc = acc.wrapping_add(*x);
        *x = acc;
    }
    acc
}

/// Idiomatic iterator baseline: `iter().scan(..).collect()` into a new `Vec`.
pub fn prefix_sum_iter_scan(data: &[u32]) -> Vec<u32> {
    data.iter()
        .scan(0u32, |acc, &x| {
            *acc = acc.wrapping_add(x);
            Some(*acc)
        })
        .collect()
}

/// Two-pass blocked scan (algorithmica.org/hpc/algorithms/prefix): for each
/// block of `BLOCK` elements, pass 1 computes independent 4-lane local scans,
/// pass 2 (while the block is still in L1) adds the running carry. Falls back
/// to the scalar loop on targets without a SIMD implementation.
pub fn prefix_sum_blocked<const BLOCK: usize>(data: &mut [u32]) {
    #[cfg(target_arch = "aarch64")]
    neon::prefix_sum_blocked::<BLOCK>(data);
    #[cfg(not(target_arch = "aarch64"))]
    prefix_sum_scalar(data);
}

/// Fastest in-place inclusive wrapping prefix sum for the current target.
pub fn prefix_sum(data: &mut [u32]) {
    #[cfg(target_arch = "aarch64")]
    {
        neon::prefix_sum_hybrid(data);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was just verified at runtime.
            unsafe { avx2::prefix_sum(data) };
        } else {
            prefix_sum_scalar(data);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        prefix_sum_scalar(data);
    }
}
