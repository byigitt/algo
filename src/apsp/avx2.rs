//! AVX2 min-plus lanes (x86_64, runtime dispatch).
//!
//! AVX2 has no 32- or 64-bit saturating add, so each broadcast `a` comes with
//! `lim = MAX - max(a, 0)` and the candidate is `a + min(b, lim)`:
//! - `a >= 0`: `a + min(b, lim) <= MAX` never wraps, and equals `MAX` exactly
//!   when `a + b` would overflow; `min(acc, MAX) = acc` because `acc <= MAX`,
//!   so it behaves like the saturating add.
//! - `a < 0`: `lim = MAX`, the add cannot overflow upward, and downward
//!   overflow is excluded by the module precondition.
//!
//! i32: `vpminsd` + `vpaddd` + `vpminsd` per 8 relaxations. i64 lacks
//! `vpminsq` (AVX-512 only): `min` is `vpcmpgtq` + `vpblendvb`.

use core::arch::x86_64::*;

use super::kernel::{Lanes, PathLanes, blocked, blocked_path};

pub(crate) struct I32x8;
pub(crate) struct I64x4;

#[inline(always)]
fn min64(x: __m256i, y: __m256i) -> __m256i {
    // SAFETY: only reached from `#[target_feature(enable = "avx2")]` entry points.
    unsafe { _mm256_blendv_epi8(x, y, _mm256_cmpgt_epi64(x, y)) }
}

impl Lanes for I32x8 {
    type W = i32;
    type V = __m256i;
    type A = (__m256i, __m256i);
    const L: usize = 8;

    #[inline(always)]
    unsafe fn load(p: *const i32) -> __m256i {
        // SAFETY: caller guarantees 8 readable lanes and AVX2.
        unsafe { _mm256_loadu_si256(p.cast()) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut i32, v: __m256i) {
        // SAFETY: caller guarantees 8 writable lanes and AVX2.
        unsafe { _mm256_storeu_si256(p.cast(), v) }
    }
    #[inline(always)]
    unsafe fn prep(p: *const i32) -> (__m256i, __m256i) {
        // SAFETY: caller guarantees `p` is readable and AVX2.
        unsafe {
            let a = *p;
            (_mm256_set1_epi32(a), _mm256_set1_epi32(i32::MAX - a.max(0)))
        }
    }
    #[inline(always)]
    unsafe fn relax(acc: __m256i, (a, lim): (__m256i, __m256i), b: __m256i) -> __m256i {
        // SAFETY: caller guarantees AVX2.
        unsafe { _mm256_min_epi32(acc, _mm256_add_epi32(a, _mm256_min_epi32(b, lim))) }
    }
}

impl Lanes for I64x4 {
    type W = i64;
    type V = __m256i;
    type A = (__m256i, __m256i);
    const L: usize = 4;

    #[inline(always)]
    unsafe fn load(p: *const i64) -> __m256i {
        // SAFETY: caller guarantees 4 readable lanes and AVX2.
        unsafe { _mm256_loadu_si256(p.cast()) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut i64, v: __m256i) {
        // SAFETY: caller guarantees 4 writable lanes and AVX2.
        unsafe { _mm256_storeu_si256(p.cast(), v) }
    }
    #[inline(always)]
    unsafe fn prep(p: *const i64) -> (__m256i, __m256i) {
        // SAFETY: caller guarantees `p` is readable and AVX2.
        unsafe {
            let a = *p;
            (_mm256_set1_epi64x(a), _mm256_set1_epi64x(i64::MAX - a.max(0)))
        }
    }
    #[inline(always)]
    unsafe fn relax(acc: __m256i, (a, lim): (__m256i, __m256i), b: __m256i) -> __m256i {
        // SAFETY: caller guarantees AVX2.
        unsafe { min64(acc, _mm256_add_epi64(a, min64(b, lim))) }
    }
}

impl PathLanes for I64x4 {
    type H = u64;
    type I = __m256i;
    #[inline(always)]
    unsafe fn load_i(p: *const u64) -> __m256i {
        // SAFETY: caller guarantees 4 readable lanes and AVX2.
        unsafe { _mm256_loadu_si256(p.cast()) }
    }
    #[inline(always)]
    unsafe fn store_i(p: *mut u64, v: __m256i) {
        // SAFETY: caller guarantees 4 writable lanes and AVX2.
        unsafe { _mm256_storeu_si256(p.cast(), v) }
    }
    #[inline(always)]
    unsafe fn splat_i(p: *const u64) -> __m256i {
        // SAFETY: caller guarantees `p` is readable and AVX2.
        unsafe { _mm256_set1_epi64x(*p as i64) }
    }
    #[inline(always)]
    unsafe fn relax_path(acc: &mut __m256i, nx: &mut __m256i, (a, lim): (__m256i, __m256i), na: __m256i, b: __m256i) {
        // SAFETY: caller guarantees AVX2.
        unsafe {
            let c = _mm256_add_epi64(a, min64(b, lim));
            let m = _mm256_cmpgt_epi64(*acc, c);
            *acc = _mm256_blendv_epi8(*acc, c, m);
            *nx = _mm256_blendv_epi8(*nx, na, m);
        }
    }
}

/// # Safety
/// AVX2 must be available; `d` valid for `n * n` elements.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn blocked_i32(d: *mut i32, n: usize, b: usize) {
    // SAFETY: forwarded caller contract; AVX2 is enabled for this function.
    unsafe { blocked::<I32x8, 4, 2>(d, n, b) }
}

/// # Safety
/// As [`blocked_i32`].
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn blocked_i64(d: *mut i64, n: usize, b: usize) {
    // SAFETY: as above.
    unsafe { blocked::<I64x4, 4, 2>(d, n, b) }
}

/// # Safety
/// As [`blocked_i32`], and `nx` valid for `n * n` elements.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn blocked_i64_path(d: *mut i64, nx: *mut u64, n: usize, b: usize) {
    // SAFETY: as above.
    unsafe { blocked_path::<I64x4, 2, 2>(d, nx, n, b) }
}
