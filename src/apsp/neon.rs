//! NEON min-plus lanes (aarch64, compile-time dispatch: NEON is mandatory).
//!
//! i32: `sqadd` + `smin`, 2 instructions per 4 relaxations. i64: NEON has no
//! 64-bit `smin`, so `sqadd` + `cmgt` + `bsl`, 3 per 2. Saturating addition is
//! exactly the semantics proved equal to petgraph's checked addition under the
//! module precondition (see `mod.rs`). The path variant runs on i64 keys
//! (`distance << 32 | hops`), so only the i64 lanes carry next hops.

use core::arch::aarch64::*;

use super::kernel::{Lanes, PathLanes, blocked, blocked_path};

pub(crate) struct I32x4;
pub(crate) struct I64x2;

impl Lanes for I32x4 {
    type W = i32;
    type V = int32x4_t;
    type A = int32x4_t;
    const L: usize = 4;

    #[inline(always)]
    unsafe fn load(p: *const i32) -> int32x4_t {
        // SAFETY: caller guarantees 4 readable lanes.
        unsafe { vld1q_s32(p) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut i32, v: int32x4_t) {
        // SAFETY: caller guarantees 4 writable lanes.
        unsafe { vst1q_s32(p, v) }
    }
    #[inline(always)]
    unsafe fn prep(p: *const i32) -> int32x4_t {
        // SAFETY: caller guarantees `p` is readable (`ld1r`).
        unsafe { vld1q_dup_s32(p) }
    }
    #[inline(always)]
    unsafe fn relax(acc: int32x4_t, a: int32x4_t, b: int32x4_t) -> int32x4_t {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { vminq_s32(acc, vqaddq_s32(a, b)) }
    }
}

impl Lanes for I64x2 {
    type W = i64;
    type V = int64x2_t;
    type A = int64x2_t;
    const L: usize = 2;

    #[inline(always)]
    unsafe fn load(p: *const i64) -> int64x2_t {
        // SAFETY: caller guarantees 2 readable lanes.
        unsafe { vld1q_s64(p) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut i64, v: int64x2_t) {
        // SAFETY: caller guarantees 2 writable lanes.
        unsafe { vst1q_s64(p, v) }
    }
    #[inline(always)]
    unsafe fn prep(p: *const i64) -> int64x2_t {
        // SAFETY: caller guarantees `p` is readable.
        unsafe { vld1q_dup_s64(p) }
    }
    #[inline(always)]
    unsafe fn relax(acc: int64x2_t, a: int64x2_t, b: int64x2_t) -> int64x2_t {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            let c = vqaddq_s64(a, b);
            vbslq_s64(vcltq_s64(c, acc), c, acc)
        }
    }
}

impl PathLanes for I64x2 {
    type H = u64;
    type I = uint64x2_t;
    #[inline(always)]
    unsafe fn load_i(p: *const u64) -> uint64x2_t {
        // SAFETY: caller guarantees 2 readable lanes.
        unsafe { vld1q_u64(p) }
    }
    #[inline(always)]
    unsafe fn store_i(p: *mut u64, v: uint64x2_t) {
        // SAFETY: caller guarantees 2 writable lanes.
        unsafe { vst1q_u64(p, v) }
    }
    #[inline(always)]
    unsafe fn splat_i(p: *const u64) -> uint64x2_t {
        // SAFETY: caller guarantees `p` is readable.
        unsafe { vld1q_dup_u64(p) }
    }
    #[inline(always)]
    unsafe fn relax_path(acc: &mut int64x2_t, nx: &mut uint64x2_t, a: int64x2_t, na: uint64x2_t, b: int64x2_t) {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            let c = vqaddq_s64(a, b);
            let m = vcltq_s64(c, *acc);
            *acc = vbslq_s64(m, c, *acc);
            *nx = vbslq_u64(m, na, *nx);
        }
    }
}

/// # Safety
/// `d` valid for `n * n` elements.
pub(crate) unsafe fn blocked_i32(d: *mut i32, n: usize, b: usize) {
    // SAFETY: forwarded caller contract; NEON is always available on aarch64.
    unsafe { blocked::<I32x4, 4, 4>(d, n, b) }
}

/// # Safety
/// `d` valid for `n * n` elements.
pub(crate) unsafe fn blocked_i64(d: *mut i64, n: usize, b: usize) {
    // SAFETY: as above.
    unsafe { blocked::<I64x2, 4, 4>(d, n, b) }
}

/// # Safety
/// `d` and `nx` valid for `n * n` elements.
pub(crate) unsafe fn blocked_i64_path(d: *mut i64, nx: *mut u64, n: usize, b: usize) {
    // SAFETY: as above.
    unsafe { blocked_path::<I64x2, 4, 2>(d, nx, n, b) }
}
