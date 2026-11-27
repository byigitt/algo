//! AArch64 NEON prefix-sum kernels. NEON is part of the aarch64 baseline, so
//! no runtime detection is needed. Kernels are `#[target_feature(enable =
//! "neon")]` (required for the intrinsics to be safe to call); the public
//! wrappers are safe because every aarch64 target has NEON.
//!
//! Cost model that explains every measurement in `docs/results/scan.md`: on
//! Apple M4 these kernels are bound by the 4 SIMD pipes, not by the carry
//! chain or by memory. `ld4`/`st4` each cost 8 SIMD de-interleave uops on top
//! of their 4 memory uops, so Lemire's kernel spends ~29 SIMD uops per 16
//! values; throughput ≈ 4 pipes × f / (uops per value).

use core::arch::aarch64::*;

use super::scalar_from;

macro_rules! neon_entry {
    ($(#[$m:meta])* $name:ident => $imp:ident) => {
        $(#[$m])*
        pub fn $name(data: &mut [u32]) {
            // SAFETY: NEON is mandatory on aarch64 (enabled by every aarch64
            // target spec), so the target-feature requirement always holds.
            unsafe { $imp(data) }
        }
    };
}

neon_entry!(
    /// Naive 4-lane in-register scan + broadcast carry.
    prefix_sum_naive => prefix_sum_naive_impl
);
neon_entry!(
    /// Lemire's `vld4` transposed scan (carry bug of the published code fixed).
    prefix_sum_lemire => prefix_sum_lemire_impl
);

/// Hybrid SIMD + scalar scan (fastest on Apple M4): scalar scans advanced in
/// the same loop as one NEON scan.
///
/// The NEON kernels saturate the SIMD pipes while the integer ALUs idle.
/// Each block is split into `K` scalar segments followed by one NEON segment
/// twice as long per stream-iteration (16 vs 8 values). A cheap NEON
/// reduction (one add per 4 values, done for block b+1 inside block b's loop)
/// gives every segment its exact starting offset, then one loop advances all
/// `K + 1` independent scans together so the out-of-order core overlaps the
/// scalar recurrences with the SIMD work. No fix-up pass is needed. Inputs
/// shorter than one block (and the tail) use [`prefix_sum_lemire`].
///
/// L1-resident inputs (<= 128 KiB) use two scalar streams and 1024-value
/// blocks (11.5 Gv/s); larger ones one stream and 3072-value blocks, which
/// puts fewer concurrent streams on the L2/DRAM path (10.3 vs 9.8 Gv/s).
pub fn prefix_sum_hybrid(data: &mut [u32]) {
    if data.len() <= HYBRID_L1_MAX {
        prefix_sum_hybrid_tuned::<2, 8, 32>(data);
    } else {
        prefix_sum_hybrid_tuned::<1, 8, 128>(data);
    }
}

/// Largest input (in values) treated as L1-resident: M4 P-core L1D is 128 KiB.
/// Measured crossover: two streams win up to 2^15 values, lose at 2^16.
const HYBRID_L1_MAX: usize = 1 << 15;

/// Generic hybrid kernel: `K` scalar streams, `Q` values per stream per
/// iteration (multiple of 8), `ITERS` iterations per block (`Q * ITERS` a
/// multiple of 16). Exposed for tuning; see [`prefix_sum_hybrid`].
pub fn prefix_sum_hybrid_tuned<const K: usize, const Q: usize, const ITERS: usize>(
    data: &mut [u32],
) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { hybrid_impl::<K, Q, ITERS>(data) }
}

/// Two-pass blocked scan with `BLOCK`-element blocks.
pub fn prefix_sum_blocked<const BLOCK: usize>(data: &mut [u32]) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { prefix_sum_blocked_impl::<BLOCK>(data) }
}

/// Inclusive scan of one 4-lane register: two shift+add steps.
#[inline]
#[target_feature(enable = "neon")]
fn scan4(v: uint32x4_t) -> uint32x4_t {
    let zero = vdupq_n_u32(0);
    let v = vaddq_u32(v, vextq_u32::<3>(zero, v)); // [a, a+b, b+c, c+d]
    vaddq_u32(v, vextq_u32::<2>(zero, v)) // [a, a+b, a+b+c, a+b+c+d]
}

#[inline]
#[target_feature(enable = "neon")]
fn add4(v: uint32x4x4_t, add: uint32x4_t) -> uint32x4x4_t {
    uint32x4x4_t(
        vaddq_u32(v.0, add),
        vaddq_u32(v.1, add),
        vaddq_u32(v.2, add),
        vaddq_u32(v.3, add),
    )
}

/// Naive SIMD: in-register 4-lane scan, add broadcast carry, broadcast the
/// last lane as the next carry. Loop-carried chain: add + dup per 4 values.
#[target_feature(enable = "neon")]
fn prefix_sum_naive_impl(data: &mut [u32]) {
    let n = data.len() / 4;
    let p = data.as_mut_ptr();
    let mut carry = vdupq_n_u32(0);
    for i in 0..n {
        // SAFETY: i < len/4, so p+4i..p+4i+4 lies within `data`.
        unsafe {
            let ptr = p.add(4 * i);
            let v = vaddq_u32(scan4(vld1q_u32(ptr)), carry);
            vst1q_u32(ptr, v);
            carry = vdupq_laneq_u32::<3>(v);
        }
    }
    let acc = vgetq_lane_u32::<0>(carry);
    scalar_from(&mut data[n * 4..], acc);
}

#[target_feature(enable = "neon")]
fn prefix_sum_lemire_impl(data: &mut [u32]) {
    lemire_from(data, 0);
}

/// Lemire (2026): `vld4` de-interleaves 16 values so the 4 "vertical" scans
/// run in parallel, then one 4-lane scan over the group totals. Continues
/// from `carry`; returns the final accumulator.
#[target_feature(enable = "neon")]
fn lemire_from(data: &mut [u32], carry: u32) -> u32 {
    let n = data.len() / 16;
    let p = data.as_mut_ptr();
    let mut prev = vdupq_n_u32(carry);
    for i in 0..n {
        // SAFETY: i < len/16, so p+16i..p+16i+16 lies within `data`.
        unsafe {
            let ptr = p.add(16 * i);
            prev = lemire_block(ptr, prev);
        }
    }
    let acc = vgetq_lane_u32::<0>(prev);
    scalar_from(&mut data[n * 16..], acc)
}

/// One 16-value step of Lemire's kernel at `ptr` with broadcast carry `prev`;
/// returns the next broadcast carry.
///
/// # Safety
/// `ptr..ptr+16` must be valid for reads and writes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn lemire_block(ptr: *mut u32, prev: uint32x4_t) -> uint32x4_t {
    // SAFETY: guaranteed by the caller.
    let uint32x4x4_t(a, mut b, mut c, mut d) = unsafe { vld4q_u32(ptr) };
    b = vaddq_u32(b, a);
    c = vaddq_u32(c, b);
    d = vaddq_u32(d, c);
    let ps = vaddq_u32(scan4(d), prev);
    // The blog post computes `add` from the *updated* `prev`, which puts the
    // block total (not the incoming carry) into lane 0 and corrupts the first
    // group of every 16 values. Use the incoming carry instead.
    let add = vextq_u32::<3>(prev, ps);
    // SAFETY: guaranteed by the caller.
    unsafe { vst4q_u32(ptr, add4(uint32x4x4_t(a, b, c, d), add)) };
    vdupq_laneq_u32::<3>(ps)
}

/// Wrapping sum of `len` values at `p` (`len` a multiple of 16).
///
/// # Safety
/// `p..p+len` must be valid for reads.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn sum16(p: *const u32, len: usize) -> u32 {
    let mut acc = [vdupq_n_u32(0); 4];
    for i in 0..len / 16 {
        // SAFETY: guaranteed by the caller.
        let v = unsafe { vld1q_u32_x4(p.add(16 * i)) };
        acc[0] = vaddq_u32(acc[0], v.0);
        acc[1] = vaddq_u32(acc[1], v.1);
        acc[2] = vaddq_u32(acc[2], v.2);
        acc[3] = vaddq_u32(acc[3], v.3);
    }
    vaddvq_u32(vaddq_u32(vaddq_u32(acc[0], acc[1]), vaddq_u32(acc[2], acc[3])))
}

#[target_feature(enable = "neon")]
fn hybrid_impl<const K: usize, const Q: usize, const ITERS: usize>(data: &mut [u32]) {
    const {
        assert!(K >= 1 && Q > 0 && ITERS > 0);
        assert!(Q.is_multiple_of(8) && (Q * ITERS).is_multiple_of(16));
    };
    let seg = Q * ITERS;
    let block = K * seg + 16 * ITERS;
    let nblocks = data.len() / block;
    let p = data.as_mut_ptr();
    let zero = vdupq_n_u32(0);
    let mut carry = 0u32;
    // sums[k]: wrapping sum of scalar segment k of the current block. For
    // block 0 it is computed up front; for block b+1 it is accumulated inside
    // block b's loop, off the critical path (computing it up front per block
    // put a reduction on every block's dependency chain: 8.9 vs 10.3 Gv/s).
    let mut sums = [0u32; K];
    if nblocks > 0 {
        for (k, s) in sums.iter_mut().enumerate() {
            // SAFETY: segment k of block 0 lies within `data`.
            *s = unsafe { sum16(p.add(k * seg), seg) };
        }
    }
    for blk in 0..nblocks {
        let has_next = blk + 1 < nblocks;
        // SAFETY: block `blk` covers base..base+block, inside `data`; every
        // access below stays within its own segment of that block, and the
        // next block (base+block..base+2*block) is only read if it exists.
        unsafe {
            let base = p.add(blk * block);
            let next = base.add(block);
            let mut acc = [0u32; K];
            let mut off = carry;
            for (a, s) in acc.iter_mut().zip(sums) {
                *a = off;
                off = off.wrapping_add(s);
            }
            let sp = base.add(K * seg);
            let mut prev = vdupq_n_u32(off);
            let mut nacc = [[zero; 2]; K];
            for it in 0..ITERS {
                for (k, a) in acc.iter_mut().enumerate() {
                    // Two values per 64-bit load/store halves the scalar
                    // stream's load/store uops (LLVM otherwise emitted
                    // unpaired ldr/str for the second stream).
                    let q = base.add(k * seg + it * Q).cast::<u64>();
                    for j in 0..Q / 2 {
                        let x = u64::from_le(q.add(j).read_unaligned());
                        let lo = a.wrapping_add(x as u32);
                        *a = lo.wrapping_add((x >> 32) as u32);
                        q.add(j).write_unaligned(u64::to_le(u64::from(lo) | u64::from(*a) << 32));
                    }
                }
                if has_next {
                    for (k, na) in nacc.iter_mut().enumerate() {
                        let q = next.add(k * seg + it * Q);
                        for j in 0..Q / 8 {
                            let v = vld1q_u32_x2(q.add(8 * j));
                            na[0] = vaddq_u32(na[0], v.0);
                            na[1] = vaddq_u32(na[1], v.1);
                        }
                    }
                }
                prev = lemire_block(sp.add(16 * it), prev);
            }
            carry = vgetq_lane_u32::<0>(prev);
            for (s, na) in sums.iter_mut().zip(nacc) {
                *s = vaddvq_u32(vaddq_u32(na[0], na[1]));
            }
        }
    }
    lemire_from(&mut data[nblocks * block..], carry);
}

/// Two-pass blocked scan (algorithmica): per `BLOCK`-element block, pass 1
/// writes independent 4-lane local scans, pass 2 adds the carry while the
/// block is hot in L1. Pass 2 uses `carry += dup(local[3])` so its chain is
/// one add per 4 values instead of add + dup.
#[target_feature(enable = "neon")]
fn prefix_sum_blocked_impl<const BLOCK: usize>(data: &mut [u32]) {
    const { assert!(BLOCK >= 4 && BLOCK.is_multiple_of(4)) };
    let n = data.len() / 4;
    let p = data.as_mut_ptr();
    let mut carry = vdupq_n_u32(0);
    let quads_per_block = BLOCK / 4;
    let mut start = 0;
    while start < n {
        let end = (start + quads_per_block).min(n);
        for i in start..end {
            // SAFETY: i < len/4, so p+4i..p+4i+4 lies within `data`.
            unsafe {
                let ptr = p.add(4 * i);
                vst1q_u32(ptr, scan4(vld1q_u32(ptr)));
            }
        }
        for i in start..end {
            // SAFETY: as above.
            unsafe {
                let ptr = p.add(4 * i);
                let v = vld1q_u32(ptr);
                vst1q_u32(ptr, vaddq_u32(v, carry));
                carry = vaddq_u32(carry, vdupq_laneq_u32::<3>(v));
            }
        }
        start = end;
    }
    let acc = vgetq_lane_u32::<0>(carry);
    scalar_from(&mut data[n * 4..], acc);
}
