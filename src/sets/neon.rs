//! NEON kernels for sorted-set operations (aarch64).
//!
//! - [`intersect_4x4`] / [`intersect_8x8`]: Schlegel et al. / Lemire all-pairs
//!   block compare: one block of `a` against the `vext` rotations of a block
//!   of `b`, a 4-bit match mask, and a 16-entry `tbl` shuffle table to
//!   compact the matches; then advance the block with the smaller maximum.
//!   [`intersect_8x8x2`] interleaves two independent 8x8 merges (split at a
//!   pivot value) in one loop.
//! - [`intersect_gallop_simd`] / [`difference_gallop_simd`]:
//!   Lemire–Boytsov–Kurz SIMD galloping: gallop over `B`-value blocks of the
//!   larger set, then one broadcast compare against a whole block.
//! - [`union_bitonic`] / [`union_bitonic2`]: Inoue-style bitonic merge
//!   network (4+4 or 8+8 values per step, one or two interleaved streams),
//!   emitting the low half each step with fused dedup (compare with the
//!   previous lane via `vext`, then table compaction).
//! - [`union_block_skip`] / [`difference_block_skip`]: for a much smaller
//!   second set, copy the large set 16 values at a time and insert (or drop)
//!   the small set's values at SIMD-counted positions.
//! - [`difference_4x4`] / [`difference_8x8`]: all-pairs compare that ORs match
//!   masks while the `a` block stays and emits its unmatched lanes when it
//!   advances.
//! - [`dedup_neon`]: Lemire's 2017 vector dedup (compare with the
//!   `vext`-shifted vector, compact), 16 values per iteration.

use core::arch::aarch64::*;

use super::*;

/// Size ratio (larger / smaller) from which SIMD galloping beats the 8x8
/// block merge for intersection, count and small-`a` difference (M4, 2^20
/// values; see `docs/results/sets.md`).
pub const SIMD_GALLOP_RATIO: usize = 4;
/// Ratio from which 64-value gallop blocks beat 32-value blocks.
pub const WIDE_BLOCK_RATIO: usize = 128;
/// Ratio from which the block-skip copy ([`union_block_skip`],
/// [`difference_block_skip`] for a small `b`) beats the merge kernels.
pub const BLOCK_SKIP_RATIO: usize = 32;
/// Ratio from which galloping with `copy_from_slice` runs
/// ([`union_gallop`], [`difference_gallop`]) beats the block-skip copy: the
/// runs are long enough for `memcpy` to win, notably for DRAM-sized outputs.
pub const RUN_COPY_RATIO: usize = 512;

/// `SHUF[nib]`: `vqtbl1q_u8` indices moving the u32 lanes selected by the
/// 4-bit `nib` to the front; unused bytes are 0xFF (table yields 0).
static SHUF: [[u8; 16]; 16] = {
    let mut t = [[0xFFu8; 16]; 16];
    let mut nib = 0;
    while nib < 16 {
        let mut q = 0;
        let mut j = 0;
        while j < 4 {
            if nib & (1 << j) != 0 {
                let mut b = 0;
                while b < 4 {
                    t[nib][4 * q + b] = (4 * j + b) as u8;
                    b += 1;
                }
                q += 1;
            }
            j += 1;
        }
        nib += 1;
    }
    t
};

/// Nibble popcounts packed 4 bits each: `(POP >> 4n) & 0xF == n.count_ones()`.
const POP: u64 = 0x4332_3221_3221_2110;

#[inline(always)]
fn pop4(nib: u32) -> usize {
    ((POP >> (4 * nib)) & 0xF) as usize
}

/// 4-bit lane mask of an all-ones/all-zeros comparison result.
#[inline]
#[target_feature(enable = "neon")]
fn movemask(m: uint32x4_t) -> u32 {
    vaddvq_u32(vandq_u32(m, vcombine_u32(vcreate_u32(0x2_0000_0001), vcreate_u32(0x8_0000_0004))))
}

/// Lanes of `va` present anywhere in `vb` (all-pairs via 3 rotations).
#[inline]
#[target_feature(enable = "neon")]
fn match4(va: uint32x4_t, vb: uint32x4_t) -> uint32x4_t {
    let r1 = vextq_u32::<1>(vb, vb);
    let r2 = vextq_u32::<2>(vb, vb);
    let r3 = vextq_u32::<3>(vb, vb);
    vorrq_u32(
        vorrq_u32(vceqq_u32(va, vb), vceqq_u32(va, r1)),
        vorrq_u32(vceqq_u32(va, r2), vceqq_u32(va, r3)),
    )
}

/// Stores the lanes of `v` selected by `nib` at `dst` (whole 16-byte store).
///
/// # Safety
/// `dst..dst + 4` must be writable.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_compact(dst: *mut u32, v: uint32x4_t, nib: u32) {
    // SAFETY: SHUF[nib] is 16 bytes (nib < 16); the caller guarantees dst.
    unsafe {
        let idx = vld1q_u8(SHUF.get_unchecked(nib as usize).as_ptr());
        vst1q_u8(dst.cast(), vqtbl1q_u8(vreinterpretq_u8_u32(v), idx));
    }
}
/// Scalar load kept in a general register. A plain read of a lane that was
/// just vector-loaded gets folded into `umov` from the vector, which puts the
/// SIMD load plus a cross-domain move on the loop-carried block advance; a
/// volatile read stays a plain `ldr`.
///
/// # Safety
/// `p` must be valid for reads.
#[inline(always)]
unsafe fn gpr_load(p: *const u32) -> u32 {
    // SAFETY: forwarded from the caller.
    unsafe { p.read_volatile() }
}


// ---------------------------------------------------------------- intersect

/// Block-merge intersection, 4x4 all-pairs; branchless (`BRANCHLESS`) or
/// branchy block advance.
pub fn intersect_4x4<const BRANCHLESS: bool>(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_intersect(a, b, out);
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { intersect_4x4_impl::<BRANCHLESS>(a, b, out) }
}

#[target_feature(enable = "neon")]
fn intersect_4x4_impl<const BRANCHLESS: bool>(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    let (na, nb, cap) = (a.len(), b.len(), out.len());
    let (ap, bp, op) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let (mut i, mut j, mut k) = (0, 0, 0);
    while i + 4 <= na && j + 4 <= nb && k + 4 <= cap {
        // SAFETY: i + 4 <= na, j + 4 <= nb and k + 4 <= cap bound every access.
        unsafe {
            let va = vld1q_u32(ap.add(i));
            let vb = vld1q_u32(bp.add(j));
            let nib = movemask(match4(va, vb));
            store_compact(op.add(k), va, nib);
            k += pop4(nib);
            let (amax, bmax) = (gpr_load(ap.add(i + 3)), gpr_load(bp.add(j + 3)));
            if BRANCHLESS {
                i += 4 * usize::from(amax <= bmax);
                j += 4 * usize::from(bmax <= amax);
            } else if amax == bmax {
                i += 4;
                j += 4;
            } else if amax < bmax {
                i += 4;
            } else {
                j += 4;
            }
        }
    }
    intersect_branchy_from(a, b, out, i, j, k)
}

/// Block-merge intersection, 8x8 all-pairs (16 compares per step), branchless.
pub fn intersect_8x8(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_intersect(a, b, out);
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { intersect_8x8_impl(a, b, out) }
}

#[target_feature(enable = "neon")]
fn intersect_8x8_impl(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    let mut s = Intersect8 { a, b, out, i: 0, j: 0, k: 0 };
    while s.can_step() {
        // SAFETY: can_step() holds.
        unsafe { s.step() };
    }
    s.finish()
}

/// One 8x8 block-merge intersection of `a` and `b` into `out`.
struct Intersect8<'a> {
    a: &'a [u32],
    b: &'a [u32],
    out: &'a mut [u32],
    i: usize,
    j: usize,
    k: usize,
}

impl Intersect8<'_> {
    #[inline]
    fn can_step(&self) -> bool {
        self.i + 8 <= self.a.len() && self.j + 8 <= self.b.len() && self.k + 8 <= self.out.len()
    }

    /// # Safety
    /// `self.can_step()` must hold.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn step(&mut self) {
        let (ap, bp, op) = (self.a.as_ptr(), self.b.as_ptr(), self.out.as_mut_ptr());
        let (i, j) = (self.i, self.j);
        // SAFETY: can_step: i + 8 <= na, j + 8 <= nb and k + 8 <= out.len()
        // bound every access.
        unsafe {
            let va0 = vld1q_u32(ap.add(i));
            let va1 = vld1q_u32(ap.add(i + 4));
            let vb0 = vld1q_u32(bp.add(j));
            let vb1 = vld1q_u32(bp.add(j + 4));
            let n0 = movemask(vorrq_u32(match4(va0, vb0), match4(va0, vb1)));
            let n1 = movemask(vorrq_u32(match4(va1, vb0), match4(va1, vb1)));
            store_compact(op.add(self.k), va0, n0);
            self.k += pop4(n0);
            store_compact(op.add(self.k), va1, n1);
            self.k += pop4(n1);
            let (amax, bmax) = (gpr_load(ap.add(i + 7)), gpr_load(bp.add(j + 7)));
            self.i += 8 * usize::from(amax <= bmax);
            self.j += 8 * usize::from(bmax <= amax);
        }
    }

    fn finish(self) -> usize {
        intersect_branchy_from(self.a, self.b, self.out, self.i, self.j, self.k)
    }
}

/// 8x8 block-merge intersection with two independent streams (split at a
/// pivot value) interleaved in one loop; the second stream's output is moved
/// down with one `copy_within`.
pub fn intersect_8x8x2(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_intersect(a, b, out);
    if a.len() < 16 || b.len() < 16 {
        return intersect_8x8(a, b, out);
    }
    let (ia, jb) = split_halves(a, b);
    // Stream 1 yields at most min(ia, jb) values; the rest of `out` still
    // holds min(na - ia, nb - jb) since min(x1 + x2, y1 + y2) >= the sum of
    // the two minima.
    let off = ia.min(jb);
    let (o1, o2) = out.split_at_mut(off);
    // SAFETY: NEON is mandatory on aarch64.
    let (k1, k2) = unsafe {
        intersect_8x8_two(
            Intersect8 { a: &a[..ia], b: &b[..jb], out: o1, i: 0, j: 0, k: 0 },
            Intersect8 { a: &a[ia..], b: &b[jb..], out: o2, i: 0, j: 0, k: 0 },
        )
    };
    out.copy_within(off..off + k2, k1);
    k1 + k2
}

#[target_feature(enable = "neon")]
fn intersect_8x8_two<'a>(mut s1: Intersect8<'a>, mut s2: Intersect8<'a>) -> (usize, usize) {
    while s1.can_step() && s2.can_step() {
        // SAFETY: both can_step() hold.
        unsafe {
            s1.step();
            s2.step();
        }
    }
    for s in [&mut s1, &mut s2] {
        while s.can_step() {
            // SAFETY: can_step() holds.
            unsafe { s.step() };
        }
    }
    (s1.finish(), s2.finish())
}

/// Whether `x` occurs in the `B` values at `p` (`B` a multiple of 8).
///
/// # Safety
/// `p..p + B` must be readable.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn block_contains<const B: usize>(p: *const u32, x: u32) -> bool {
    let vx = vdupq_n_u32(x);
    let mut acc = vdupq_n_u32(0);
    let mut t = 0;
    while t < B {
        // SAFETY: t + 8 <= B, so both loads lie in p..p + B.
        unsafe {
            let e0 = vceqq_u32(vld1q_u32(p.add(t)), vx);
            let e1 = vceqq_u32(vld1q_u32(p.add(t + 4)), vx);
            acc = vorrq_u32(acc, vorrq_u32(e0, e1));
        }
        t += 8;
    }
    vmaxvq_u32(acc) != 0
}

/// SIMD galloping intersection (Lemire–Boytsov–Kurz): for each element `x`
/// of the smaller set, gallop over `B`-element blocks of the larger set to the
/// first block whose last value is `>= x`, then test the whole block with
/// broadcast compares.
pub fn intersect_gallop_simd<const B: usize>(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    const { assert!(B >= 8 && B.is_multiple_of(8)) };
    check_intersect(a, b, out);
    let (s, l) = by_len(a, b);
    // SAFETY: NEON is mandatory on aarch64.
    let (idx, p, k) = unsafe { gallop_blocks::<B, STORE_MATCHES>(s, l, out) };
    intersect_gallop_from(s, l, out, idx, p, k)
}

/// [`gallop_blocks`] modes: what is stored, and what `count` counts.
const COUNT_MATCHES: u8 = 0;
const STORE_MATCHES: u8 = 1;
const STORE_MISSES: u8 = 2;

/// Shared SIMD-gallop loop over `s` probing `l`: returns `(next s index,
/// l position, count)`. `MODE` selects counting matches, storing matches, or
/// storing the elements of `s` absent from `l` (difference) into `out`.
#[inline]
#[target_feature(enable = "neon")]
fn gallop_blocks<const B: usize, const MODE: u8>(
    s: &[u32],
    l: &[u32],
    out: &mut [u32],
) -> (usize, usize, usize) {
    let nl = l.len();
    let lp = l.as_ptr();
    let (mut p, mut k) = (0, 0);
    // `last(m)`: last value of block m (relative to p).
    for (idx, &x) in s.iter().enumerate() {
        if p + B > nl {
            return (idx, p, k);
        }
        // SAFETY (all `lp` reads): blocks m <= maxm end at
        // p + m*B + B <= nl.
        let last = |p: usize, m: usize| unsafe { *lp.add(p + m * B + B - 1) };
        if last(p, 0) < x {
            let maxm = (nl - p) / B - 1;
            let (mut lo, mut hi) = (0, 1);
            loop {
                if hi >= maxm {
                    hi = maxm;
                    if last(p, hi) < x {
                        return (idx, p + (maxm + 1) * B, k);
                    }
                    break;
                }
                if last(p, hi) >= x {
                    break;
                }
                lo = hi;
                hi *= 2;
            }
            // last(lo) < x <= last(hi): find the first block reaching x.
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if last(p, mid) >= x {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            p += hi * B;
        }
        // SAFETY: p + B <= nl (checked above, and the gallop only moves p to
        // blocks that end within l).
        let found = unsafe { block_contains::<B>(lp.add(p), x) };
        if MODE != COUNT_MATCHES {
            // SAFETY: k <= idx < s.len() <= out.len() (checked by caller).
            unsafe { *out.as_mut_ptr().add(k) = x };
        }
        k += usize::from(found != (MODE == STORE_MISSES));
    }
    (s.len(), p, k)
}

/// SIMD galloping difference `a \ b`, iterating `a` (fast when `a` is the
/// much smaller set): each `a` element absent from its `b` block is kept.
pub fn difference_gallop_simd<const B: usize>(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    const { assert!(B >= 8 && B.is_multiple_of(8)) };
    check_difference(a, out);
    // SAFETY: NEON is mandatory on aarch64.
    let (idx, p, k) = unsafe { gallop_blocks::<B, STORE_MISSES>(a, b, out) };
    difference_gallop_small_from(a, b, out, idx, p, k)
}

/// Dispatching intersection: 2-stream 8x8 block merge for size ratio below
/// [`SIMD_GALLOP_RATIO`], then SIMD galloping with 32-value blocks, 64-value
/// blocks from [`WIDE_BLOCK_RATIO`].
pub fn intersect(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    let (s, l) = by_len(a, b);
    if skewed(s.len(), l.len(), WIDE_BLOCK_RATIO) {
        intersect_gallop_simd::<64>(a, b, out)
    } else if skewed(s.len(), l.len(), SIMD_GALLOP_RATIO) {
        intersect_gallop_simd::<32>(a, b, out)
    } else {
        intersect_8x8x2(a, b, out)
    }
}

/// Block-merge intersection count, 4x4 all-pairs: the match masks are
/// accumulated as per-lane counters (no stores, no movemask).
pub fn intersect_count_4x4(a: &[u32], b: &[u32]) -> usize {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { intersect_count_4x4_impl(a, b) }
}

#[target_feature(enable = "neon")]
fn intersect_count_4x4_impl(a: &[u32], b: &[u32]) -> usize {
    let (na, nb) = (a.len(), b.len());
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let (mut i, mut j) = (0, 0);
    let mut acc = vdupq_n_u32(0);
    while i + 4 <= na && j + 4 <= nb {
        // SAFETY: i + 4 <= na and j + 4 <= nb.
        unsafe {
            let va = vld1q_u32(ap.add(i));
            let vb = vld1q_u32(bp.add(j));
            // Each lane matches at most once (strict sets), so the OR of the
            // rotations is the count; subtracting all-ones adds 1.
            acc = vsubq_u32(acc, match4(va, vb));
            let (amax, bmax) = (gpr_load(ap.add(i + 3)), gpr_load(bp.add(j + 3)));
            i += 4 * usize::from(amax <= bmax);
            j += 4 * usize::from(bmax <= amax);
        }
    }
    // Lane counters hold match counts (<= min(na, nb)), so they would only
    // wrap beyond 2^32 matches.
    vaddvq_u32(acc) as usize + intersect_count_from(a, b, i, j)
}

/// Block-merge intersection count, 8x8 all-pairs.
pub fn intersect_count_8x8(a: &[u32], b: &[u32]) -> usize {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { intersect_count_8x8_impl(a, b) }
}

#[target_feature(enable = "neon")]
fn intersect_count_8x8_impl(a: &[u32], b: &[u32]) -> usize {
    let (na, nb) = (a.len(), b.len());
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let (mut i, mut j) = (0, 0);
    let mut acc = vdupq_n_u32(0);
    while i + 8 <= na && j + 8 <= nb {
        // SAFETY: i + 8 <= na and j + 8 <= nb.
        unsafe {
            let va0 = vld1q_u32(ap.add(i));
            let va1 = vld1q_u32(ap.add(i + 4));
            let vb0 = vld1q_u32(bp.add(j));
            let vb1 = vld1q_u32(bp.add(j + 4));
            let m0 = vorrq_u32(match4(va0, vb0), match4(va0, vb1));
            let m1 = vorrq_u32(match4(va1, vb0), match4(va1, vb1));
            acc = vsubq_u32(vsubq_u32(acc, m0), m1);
            let (amax, bmax) = (gpr_load(ap.add(i + 7)), gpr_load(bp.add(j + 7)));
            i += 8 * usize::from(amax <= bmax);
            j += 8 * usize::from(bmax <= amax);
        }
    }
    // Lane counters hold match counts, as in the 4x4 kernel.
    vaddvq_u32(acc) as usize + intersect_count_from(a, b, i, j)
}

/// SIMD galloping intersection count.
pub fn intersect_count_gallop_simd<const B: usize>(a: &[u32], b: &[u32]) -> usize {
    const { assert!(B >= 8 && B.is_multiple_of(8)) };
    let (s, l) = by_len(a, b);
    // SAFETY: NEON is mandatory on aarch64.
    let (idx, mut p, mut k) = unsafe { gallop_blocks::<B, COUNT_MATCHES>(s, l, &mut []) };
    for &x in &s[idx..] {
        p = gallop(l, p, x);
        if p == l.len() {
            break;
        }
        k += usize::from(l[p] == x);
    }
    k
}

/// Dispatching intersection count (thresholds as [`intersect`]).
pub fn intersect_count(a: &[u32], b: &[u32]) -> usize {
    let (s, l) = by_len(a, b);
    if skewed(s.len(), l.len(), WIDE_BLOCK_RATIO) {
        intersect_count_gallop_simd::<64>(a, b)
    } else if skewed(s.len(), l.len(), SIMD_GALLOP_RATIO) {
        intersect_count_gallop_simd::<32>(a, b)
    } else {
        intersect_count_8x8(a, b)
    }
}

// -------------------------------------------------------------------- union

/// Reverses the lanes of `v`.
#[inline]
#[target_feature(enable = "neon")]
fn rev4(v: uint32x4_t) -> uint32x4_t {
    let r = vrev64q_u32(v);
    vextq_u32::<2>(r, r)
}

/// Sorts two independent bitonic u32x4 sequences: the bitonic levels at lane
/// distance 2 and 1 (LLVM turns the last one into `uminp`/`umaxp`).
#[inline]
#[target_feature(enable = "neon")]
fn sort_bitonic4x2(l1: uint32x4_t, h1: uint32x4_t) -> (uint32x4_t, uint32x4_t) {
    // Lanes (0,2), (1,3) of each vector.
    let p = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(l1), vreinterpretq_u64_u32(h1)));
    let q = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(l1), vreinterpretq_u64_u32(h1)));
    let mn = vminq_u32(p, q);
    let mx = vmaxq_u32(p, q);
    let l2 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(mn), vreinterpretq_u64_u32(mx)));
    let h2 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(mn), vreinterpretq_u64_u32(mx)));
    // Lanes (0,1), (2,3).
    let u = vuzp1q_u32(l2, h2);
    let v = vuzp2q_u32(l2, h2);
    let mn = vminq_u32(u, v);
    let mx = vmaxq_u32(u, v);
    (vzip1q_u32(mn, mx), vzip2q_u32(mn, mx))
}

/// Bitonic merge of sorted `x` and sorted `y` (`V` vectors each, `V` = 1 or
/// 2) into sorted (low `4V`, high `4V`). `y` is reversed, so pass the freshly
/// loaded block as `y` to keep the reversal off the loop-carried path.
#[inline]
#[target_feature(enable = "neon")]
fn merge_blocks<const V: usize>(
    x: [uint32x4_t; V],
    y: [uint32x4_t; V],
) -> ([uint32x4_t; V], [uint32x4_t; V]) {
    const { assert!(V == 1 || V == 2) };
    if V == 1 {
        // x vs reversed y -> two bitonic halves, all lo <= all hi.
        let yr = rev4(y[0]);
        let (lo, hi) = sort_bitonic4x2(vminq_u32(x[0], yr), vmaxq_u32(x[0], yr));
        ([lo; V], [hi; V])
    } else {
        // Reversed y is (rev y1, rev y0). Level 1 gives two bitonic halves
        // of 8; each is sorted by a distance-4 level and two bitonic 4 sorts.
        let (r0, r1) = (rev4(y[V - 1]), rev4(y[0]));
        let (l0, l1) = (vminq_u32(x[0], r0), vminq_u32(x[V - 1], r1));
        let (h0, h1) = (vmaxq_u32(x[0], r0), vmaxq_u32(x[V - 1], r1));
        let (a0, a1) = sort_bitonic4x2(vminq_u32(l0, l1), vmaxq_u32(l0, l1));
        let (b0, b1) = sort_bitonic4x2(vminq_u32(h0, h1), vmaxq_u32(h0, h1));
        let (mut lo, mut hi) = ([a0; V], [b0; V]);
        lo[V - 1] = a1;
        hi[V - 1] = b1;
        (lo, hi)
    }
}

/// One bitonic-network union merge of `a` and `b` into `out`, `W = 4V`
/// values per block.
///
/// Each step loads the next block from the input with the smaller head,
/// merges it with the `W` retained high values, and emits the low `W` minus
/// lanes equal to their predecessor (fused dedup).
struct UnionStream<'a, const V: usize> {
    a: &'a [u32],
    b: &'a [u32],
    out: &'a mut [u32],
    i: usize,
    j: usize,
    k: usize,
    lo: [uint32x4_t; V],
    hi: [uint32x4_t; V],
    /// Last emitted (pre-dedup) vector; its lane 3 precedes `lo[0][0]`.
    prev: uint32x4_t,
}

impl<'a, const V: usize> UnionStream<'a, V> {
    const W: usize = 4 * V;

    /// Loads `V` vectors from `p`.
    ///
    /// # Safety
    /// `p..p + 4V` must be readable.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load(p: *const u32) -> [uint32x4_t; V] {
        let mut v = [vdupq_n_u32(0); V];
        for (t, v) in v.iter_mut().enumerate() {
            // SAFETY: 4t + 4 <= 4V.
            *v = unsafe { vld1q_u32(p.add(4 * t)) };
        }
        v
    }

    /// Merges the first block of each input. Panics unless both inputs hold
    /// at least `W` values and `out.len() >= a.len() + b.len()`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn new(a: &'a [u32], b: &'a [u32], out: &'a mut [u32]) -> Self {
        assert!(a.len() >= Self::W && b.len() >= Self::W && out.len() >= a.len() + b.len());
        // SAFETY: both inputs hold at least W values.
        let (va, vb) = unsafe { (Self::load(a.as_ptr()), Self::load(b.as_ptr())) };
        let (lo, hi) = merge_blocks::<V>(vb, va);
        // min(a0, b0) - 1 never equals lo[0][0] = min(a0, b0).
        let prev = vdupq_n_u32(a[0].min(b[0]).wrapping_sub(1));
        Self { a, b, out, i: Self::W, j: Self::W, k: 0, lo, hi, prev }
    }

    #[inline]
    fn can_step(&self) -> bool {
        self.i + Self::W <= self.a.len() && self.j + Self::W <= self.b.len()
    }

    /// Emits `lo` with lanes equal to their predecessor removed.
    #[inline]
    #[target_feature(enable = "neon")]
    fn emit(&mut self) {
        for t in 0..V {
            let v = self.lo[t];
            let nib = movemask(vceqq_u32(v, vextq_u32::<3>(self.prev, v))) ^ 0xF;
            // SAFETY: every emitted or retained block was consumed from the
            // inputs: W * (emits so far) + W (lo) + W (hi) <= i + j, and
            // k <= W * (emits so far) + 4t, so k + 4 <= i + j - W <= out.len().
            unsafe { store_compact(self.out.as_mut_ptr().add(self.k), v, nib) };
            self.k += pop4(nib);
            self.prev = v;
        }
    }

    /// Loads the next block and merges it with `hi`.
    ///
    /// # Safety
    /// `self.can_step()` must hold.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn step(&mut self) {
        let (ap, bp) = (self.a.as_ptr(), self.b.as_ptr());
        // SAFETY: can_step: i + W <= na and j + W <= nb.
        unsafe {
            let take_a = *ap.add(self.i) <= *bp.add(self.j);
            let src = if take_a { ap.add(self.i) } else { bp.add(self.j) };
            let v = Self::load(src);
            self.i += Self::W * usize::from(take_a);
            self.j += Self::W * usize::from(!take_a);
            (self.lo, self.hi) = merge_blocks::<V>(self.hi, v);
        }
    }

    /// Runs the stream to completion; returns its output length.
    #[inline]
    #[target_feature(enable = "neon")]
    fn run(mut self) -> usize {
        self.emit();
        self.resume()
    }

    /// Continues after an `emit` until an input runs short, then finishes.
    #[inline]
    #[target_feature(enable = "neon")]
    fn resume(mut self) -> usize {
        while self.can_step() {
            // SAFETY: can_step() holds.
            unsafe { self.step() };
            self.emit();
        }
        self.finish()
    }

    /// Scalar tail after the last `emit`: dedup `hi` against its
    /// predecessors, merge it with the short remainder (< W values) into a
    /// small buffer, then with the long remainder.
    #[target_feature(enable = "neon")]
    fn finish(self) -> usize {
        let (a, b, i, j) = (self.a, self.b, self.i, self.j);
        let last = u64::from(vgetq_lane_u32::<3>(self.prev));
        let mut buf = [0u32; 8];
        let (mut n, mut pred) = (0, self.prev);
        for &v in &self.hi {
            let nib = movemask(vceqq_u32(v, vextq_u32::<3>(pred, v))) ^ 0xF;
            // SAFETY: n <= 4t, so buf[n..n + 4] lies within the 8 slots.
            unsafe { store_compact(buf.as_mut_ptr().add(n), v, nib) };
            n += pop4(nib);
            pred = v;
        }
        let short_a = i + Self::W > a.len();
        let (short, long) = if short_a { (&a[i..], &b[j..]) } else { (&b[j..], &a[i..]) };
        let mut tmp = [0u32; 16];
        let t = union_tail(&buf[..n], short, &mut tmp, 0, u64::MAX);
        union_tail(&tmp[..t], long, self.out, self.k, last)
    }
}

/// Union by a bitonic merge network (`4V + 4V` values per step) with fused
/// dedup, one stream.
pub fn union_bitonic<const V: usize>(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_union(a, b, out);
    if a.len() < 4 * V || b.len() < 4 * V {
        return union_tail(a, b, out, 0, u64::MAX);
    }
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { UnionStream::<V>::new(a, b, out).run() }
}

/// Splits `(a, b)` at the value `a[a.len() / 2]` into two independent
/// subproblems: `(a[..ia], b[..jb])` holds every value below the pivot.
#[inline]
fn split_halves(a: &[u32], b: &[u32]) -> (usize, usize) {
    let ia = a.len() / 2;
    let pivot = a[ia];
    (ia, b.partition_point(|&v| v < pivot))
}

/// Bitonic union with two independent merge streams interleaved in one
/// loop (the split at a pivot value makes them disjoint), hiding the
/// network's loop-carried latency. The second stream writes at offset
/// `ia + jb` and is moved down with one `copy_within`.
pub fn union_bitonic2<const V: usize>(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_union(a, b, out);
    let w = 4 * V;
    if a.len() < 2 * w || b.len() < 2 * w {
        return union_bitonic::<V>(a, b, out);
    }
    let (ia, jb) = split_halves(a, b);
    if jb < w || b.len() - jb < w {
        return union_bitonic::<V>(a, b, out);
    }
    let (o1, o2) = out.split_at_mut(ia + jb);
    // SAFETY: NEON is mandatory on aarch64.
    let (k1, k2) = unsafe {
        union_two_streams(
            UnionStream::<V>::new(&a[..ia], &b[..jb], o1),
            UnionStream::<V>::new(&a[ia..], &b[jb..], o2),
        )
    };
    out.copy_within(ia + jb..ia + jb + k2, k1);
    k1 + k2
}

#[target_feature(enable = "neon")]
fn union_two_streams<const V: usize>(
    mut s1: UnionStream<'_, V>,
    mut s2: UnionStream<'_, V>,
) -> (usize, usize) {
    s1.emit();
    s2.emit();
    while s1.can_step() && s2.can_step() {
        // SAFETY: both can_step() hold.
        unsafe {
            s1.step();
            s2.step();
        }
        s1.emit();
        s2.emit();
    }
    // Each stream resumes exactly where `run` would after an emit.
    (s1.resume(), s2.resume())
}

/// Skewed union: `block_skip` merge of the smaller set into the larger.
pub fn union_block_skip(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_union(a, b, out);
    let (s, l) = by_len(a, b);
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { block_skip::<true>(s, l, out) }
}

/// `a \ b` for a small `b`: `block_skip` copy of `a` around `b`'s values.
pub fn difference_block_skip(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_difference(a, out);
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { block_skip::<false>(b, a, out) }
}

/// Block-copy merge of a small set `s` into a large set `l`: `l ∪ s` with
/// `UNION`, else `l \ s`. Each step copies 16 values of `l` with vector
/// stores; while the block's last value is below the next `x` of `s` that
/// is all (a well-predicted branch when `s` is sparse). Otherwise a SIMD
/// count of block values `< x` gives the insertion point, both cursors move
/// there (the surplus copied lanes are overwritten by the next store), then
/// `x` is inserted (union) and an equal `l` value is skipped.
#[target_feature(enable = "neon")]
fn block_skip<const UNION: bool>(s: &[u32], l: &[u32], out: &mut [u32]) -> usize {
    let (ns, nl) = (s.len(), l.len());
    let (lp, op) = (l.as_ptr(), out.as_mut_ptr());
    let (mut i, mut p, mut k) = (0, 0, 0);
    while i < ns && p + 16 <= nl {
        let x = s[i];
        // SAFETY: loads read l[p..p + 16] (p + 16 <= nl). Stores write
        // out[k..k + 16]: every output value so far came from s[..i] or
        // l[..p], so k <= i + p, and k + 16 <= (ns - 1) + nl < out.len()
        // for union (out.len() >= ns + nl); for difference k <= p and
        // k + 16 <= nl = out.len() bound (out.len() >= |l|). The insertion
        // point keeps p < nl (l[p + 15] >= x, so at most 15 values are < x),
        // and k stays within the 16 lanes just stored.
        unsafe {
            let v0 = vld1q_u32(lp.add(p));
            let v1 = vld1q_u32(lp.add(p + 4));
            let v2 = vld1q_u32(lp.add(p + 8));
            let v3 = vld1q_u32(lp.add(p + 12));
            vst1q_u32(op.add(k), v0);
            vst1q_u32(op.add(k + 4), v1);
            vst1q_u32(op.add(k + 8), v2);
            vst1q_u32(op.add(k + 12), v3);
            if gpr_load(lp.add(p + 15)) < x {
                p += 16;
                k += 16;
                continue;
            }
            let vx = vdupq_n_u32(x);
            // Each `<` lane is all-ones (-1); the wrapped sum is -count.
            let lt = vaddq_u32(
                vaddq_u32(vcltq_u32(v0, vx), vcltq_u32(v1, vx)),
                vaddq_u32(vcltq_u32(v2, vx), vcltq_u32(v3, vx)),
            );
            let c = vaddvq_u32(lt).wrapping_neg() as usize;
            p += c;
            k += c;
            let hit = *lp.add(p) == x;
            if UNION {
                *op.add(k) = x;
                k += 1;
            }
            p += usize::from(hit);
            i += 1;
        }
    }
    if UNION {
        union_tail(&s[i..], &l[p..], out, k, u64::MAX)
    } else {
        difference_tail(l, s, out, p, i, k, 0)
    }
}

/// Dispatching union: galloping run copy for size ratio >=
/// [`RUN_COPY_RATIO`], block-skip copy from [`BLOCK_SKIP_RATIO`], otherwise
/// the 2-stream 8+8 bitonic network.
pub fn union(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    let (s, l) = by_len(a, b);
    if skewed(s.len(), l.len(), RUN_COPY_RATIO) {
        union_gallop(a, b, out)
    } else if skewed(s.len(), l.len(), BLOCK_SKIP_RATIO) {
        union_block_skip(a, b, out)
    } else {
        union_bitonic2::<2>(a, b, out)
    }
}

// --------------------------------------------------------------- difference

/// `a \ b` by 4x4 all-pairs compare: the match mask of the current `a`
/// block is ORed over the `b` blocks it meets; when the `a` block advances,
/// its unmatched lanes are compacted out (branchless: the store always
/// happens, with an empty mask when `a` stays).
pub fn difference_4x4(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_difference(a, out);
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { difference_4x4_impl(a, b, out) }
}

#[target_feature(enable = "neon")]
fn difference_4x4_impl(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    let (na, nb) = (a.len(), b.len());
    let (ap, bp, op) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let (mut i, mut j, mut k) = (0, 0, 0);
    let mut acc = vdupq_n_u32(0);
    while i + 4 <= na && j + 4 <= nb {
        // SAFETY: i + 4 <= na, j + 4 <= nb; k only grows by the lanes of the
        // a block being retired, so k <= i and k + 4 <= i + 4 <= out.len().
        unsafe {
            let va = vld1q_u32(ap.add(i));
            let vb = vld1q_u32(bp.add(j));
            acc = vorrq_u32(acc, match4(va, vb));
            let (amax, bmax) = (gpr_load(ap.add(i + 3)), gpr_load(bp.add(j + 3)));
            let adv_a = amax <= bmax;
            let keep = !movemask(acc) & 0xF & 0u32.wrapping_sub(u32::from(adv_a));
            store_compact(op.add(k), va, keep);
            k += pop4(keep);
            acc = vandq_u32(acc, vdupq_n_u32(u32::from(adv_a).wrapping_sub(1)));
            i += 4 * usize::from(adv_a);
            j += 4 * usize::from(bmax <= amax);
        }
    }
    difference_tail(a, b, out, i, j, k, movemask(acc))
}

/// `a \ b` by 8x8 all-pairs compare (as [`difference_4x4`], two `a` vectors).
pub fn difference_8x8(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_difference(a, out);
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { difference_8x8_impl(a, b, out) }
}

#[target_feature(enable = "neon")]
fn difference_8x8_impl(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    let (na, nb) = (a.len(), b.len());
    let (ap, bp, op) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    let (mut i, mut j, mut k) = (0, 0, 0);
    let (mut acc0, mut acc1) = (vdupq_n_u32(0), vdupq_n_u32(0));
    while i + 8 <= na && j + 8 <= nb {
        // SAFETY: i + 8 <= na, j + 8 <= nb; k only grows by the lanes of the
        // a block being retired, so k <= i and k + 8 <= i + 8 <= out.len().
        unsafe {
            let va0 = vld1q_u32(ap.add(i));
            let va1 = vld1q_u32(ap.add(i + 4));
            let vb0 = vld1q_u32(bp.add(j));
            let vb1 = vld1q_u32(bp.add(j + 4));
            acc0 = vorrq_u32(acc0, vorrq_u32(match4(va0, vb0), match4(va0, vb1)));
            acc1 = vorrq_u32(acc1, vorrq_u32(match4(va1, vb0), match4(va1, vb1)));
            let (amax, bmax) = (gpr_load(ap.add(i + 7)), gpr_load(bp.add(j + 7)));
            let adv_a = amax <= bmax;
            let emit = 0u32.wrapping_sub(u32::from(adv_a));
            let keep0 = !movemask(acc0) & 0xF & emit;
            let keep1 = !movemask(acc1) & 0xF & emit;
            store_compact(op.add(k), va0, keep0);
            k += pop4(keep0);
            store_compact(op.add(k), va1, keep1);
            k += pop4(keep1);
            let stay = vdupq_n_u32(!emit);
            acc0 = vandq_u32(acc0, stay);
            acc1 = vandq_u32(acc1, stay);
            i += 8 * usize::from(adv_a);
            j += 8 * usize::from(bmax <= amax);
        }
    }
    difference_tail(a, b, out, i, j, k, movemask(acc0) | movemask(acc1) << 4)
}

/// Dispatching difference: SIMD galloping of `a` through `b` when `a` is
/// smaller by [`SIMD_GALLOP_RATIO`]; when `b` is smaller, block-skip copy of
/// `a` from [`BLOCK_SKIP_RATIO`] and galloping run copy from
/// [`RUN_COPY_RATIO`]; otherwise the 8x8 block merge.
pub fn difference(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    if skewed(a.len(), b.len(), WIDE_BLOCK_RATIO) {
        difference_gallop_simd::<64>(a, b, out)
    } else if skewed(a.len(), b.len(), SIMD_GALLOP_RATIO) {
        difference_gallop_simd::<32>(a, b, out)
    } else if skewed(b.len(), a.len(), RUN_COPY_RATIO) {
        difference_gallop(a, b, out)
    } else if skewed(b.len(), a.len(), BLOCK_SKIP_RATIO) {
        difference_block_skip(a, b, out)
    } else {
        difference_8x8(a, b, out)
    }
}

// -------------------------------------------------------------------- dedup

/// In-place dedup, 16 values per iteration: each vector is compared with
/// itself shifted by one lane (`vext` with the previous vector) and the
/// distinct lanes are compacted to the write cursor `w <= r`.
pub fn dedup_neon(d: &mut [u32]) -> usize {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { dedup_neon_impl(d) }
}

#[target_feature(enable = "neon")]
fn dedup_neon_impl(d: &mut [u32]) -> usize {
    let n = d.len();
    if n == 0 {
        return 0;
    }
    let p = d.as_mut_ptr();
    let mut prev = vdupq_n_u32(d[0].wrapping_sub(1));
    let (mut r, mut w) = (0, 0);
    while r + 16 <= n {
        // SAFETY: loads read p[r..r + 16] (r + 16 <= n) before any store of
        // this iteration; stores write 4 lanes at w + (kept so far) <= r + 4t
        // for vector t, so they stay within p[..r + 16] and never touch
        // unread input.
        unsafe {
            let v0 = vld1q_u32(p.add(r));
            let v1 = vld1q_u32(p.add(r + 4));
            let v2 = vld1q_u32(p.add(r + 8));
            let v3 = vld1q_u32(p.add(r + 12));
            let n0 = movemask(vceqq_u32(v0, vextq_u32::<3>(prev, v0))) ^ 0xF;
            let n1 = movemask(vceqq_u32(v1, vextq_u32::<3>(v0, v1))) ^ 0xF;
            let n2 = movemask(vceqq_u32(v2, vextq_u32::<3>(v1, v2))) ^ 0xF;
            let n3 = movemask(vceqq_u32(v3, vextq_u32::<3>(v2, v3))) ^ 0xF;
            store_compact(p.add(w), v0, n0);
            w += pop4(n0);
            store_compact(p.add(w), v1, n1);
            w += pop4(n1);
            store_compact(p.add(w), v2, n2);
            w += pop4(n2);
            store_compact(p.add(w), v3, n3);
            w += pop4(n3);
            prev = v3;
        }
        r += 16;
    }
    let last = if r == 0 { u64::MAX } else { u64::from(vgetq_lane_u32::<3>(prev)) };
    dedup_branchless_from(d, r, w, last)
}

/// Dispatching dedup.
pub fn dedup(d: &mut [u32]) -> usize {
    dedup_neon(d)
}
