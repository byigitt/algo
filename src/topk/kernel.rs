//! Block kernels over 64-element blocks: the minimum key of a block (the
//! skip test) and compaction of the keys `<= lim` into the candidate buffer.
//! Each kernel has a portable (auto-vectorized / branchless scalar) form and a
//! SIMD form; `SIMD = true` selects NEON on aarch64 or AVX2 when available.

use super::Key;

/// Elements per block.
pub const BLOCK: usize = 64;

/// Minimum key of `block[..64]`.
#[inline(always)]
pub fn min64<T: Key, const SIMD: bool>(block: &[T]) -> u32 {
    debug_assert!(block.len() >= BLOCK);
    #[cfg(target_arch = "aarch64")]
    if SIMD {
        // SAFETY: `block` holds at least 64 elements (all callers pass full
        // blocks); NEON is mandatory on aarch64.
        return unsafe { neon::min64(block.as_ptr()) };
    }
    #[cfg(target_arch = "x86_64")]
    if SIMD && is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected above.
        return unsafe { super::avx2::min64(block.first_chunk().unwrap()) };
    }
    block[..BLOCK].iter().fold(u32::MAX, |m, x| m.min(x.key()))
}

/// Offset (multiple of 64) of the first block of `xs[..len]` whose minimum key
/// is `<= lim`, or `len` if there is none. `len` must be a multiple of 64.
#[inline(always)]
pub fn find<T: Key, const SIMD: bool>(xs: &[T], mut i: usize, len: usize, lim: u32) -> usize {
    #[cfg(target_arch = "x86_64")]
    if SIMD && is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected once for the entire search.
        return i + unsafe { super::avx2::find::<T, false>(&xs[i..len], &[], lim) };
    }
    while i < len {
        if min64::<T, SIMD>(&xs[i..]) <= lim {
            return i;
        }
        i += BLOCK;
    }
    len
}

/// Two-stream form of [`find`]: advances `a` and `b` in lockstep over `d`
/// blocks of 64 and returns the first offset `d` at which block `a + d` or
/// block `b + d` has a key `<= lim` (or `span`). The two reductions are
/// independent, so their latency chains overlap.
#[inline(always)]
pub fn find2<T: Key, const SIMD: bool>(xs: &[T], a: usize, b: usize, span: usize, lim: u32) -> usize {
    let (sa, sb) = (&xs[a..a + span], &xs[b..b + span]);
    #[cfg(target_arch = "x86_64")]
    if SIMD && is_x86_feature_detected!("avx2") {
        // SAFETY: both spans have the same length and AVX2 was detected.
        return unsafe { super::avx2::find::<T, true>(sa, sb, lim) };
    }
    let mut d = 0;
    while d < span {
        let ma = min64::<T, SIMD>(&sa[d..]);
        let mb = min64::<T, SIMD>(&sb[d..]);
        if ma.min(mb) <= lim {
            return d;
        }
        d += BLOCK;
    }
    span
}

/// Appends the keys `<= lim` of `block[..64]` to `out` (in order) and returns
/// how many. `out` must hold 64 slots; slots past the returned count are
/// clobbered.
#[inline(always)]
pub fn compact64<T: Key, const SIMD: bool>(block: &[T], lim: u32, out: &mut [u32]) -> usize {
    assert!(block.len() >= BLOCK && out.len() >= BLOCK);
    #[cfg(target_arch = "aarch64")]
    if SIMD {
        // SAFETY: lengths asserted above; NEON is mandatory on aarch64.
        return unsafe { neon::compact64(block.as_ptr(), lim, out.as_mut_ptr()) };
    }
    #[cfg(target_arch = "x86_64")]
    if SIMD && is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected above.
        return unsafe { super::avx2::compact(block, lim, out) };
    }
    let mut n = 0;
    for x in &block[..BLOCK] {
        let k = x.key();
        // `n < 64` always: at most 63 keys were kept before this one.
        out[n] = k;
        n += usize::from(k <= lim);
    }
    n
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    use super::super::Key;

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

    /// # Safety
    /// `p` must be valid for reading 64 elements.
    #[inline(always)]
    pub unsafe fn min64<T: Key>(p: *const T) -> u32 {
        // SAFETY: every load stays within the 64 elements at `p`.
        unsafe {
            let m0 = vminq_u32(
                vminq_u32(T::load4(p), T::load4(p.add(4))),
                vminq_u32(T::load4(p.add(8)), T::load4(p.add(12))),
            );
            let m1 = vminq_u32(
                vminq_u32(T::load4(p.add(16)), T::load4(p.add(20))),
                vminq_u32(T::load4(p.add(24)), T::load4(p.add(28))),
            );
            let m2 = vminq_u32(
                vminq_u32(T::load4(p.add(32)), T::load4(p.add(36))),
                vminq_u32(T::load4(p.add(40)), T::load4(p.add(44))),
            );
            let m3 = vminq_u32(
                vminq_u32(T::load4(p.add(48)), T::load4(p.add(52))),
                vminq_u32(T::load4(p.add(56)), T::load4(p.add(60))),
            );
            vminvq_u32(vminq_u32(vminq_u32(m0, m1), vminq_u32(m2, m3)))
        }
    }

    /// # Safety
    /// `p` must be valid for reading 64 elements and `out` for writing 64 u32.
    #[inline(always)]
    pub unsafe fn compact64<T: Key>(p: *const T, lim: u32, out: *mut u32) -> usize {
        const W: [u32; 4] = [1, 2, 4, 8];
        // SAFETY: loads stay within the 64 input elements. Before vector `v`
        // at most `4v` keys were kept, so each 4-lane store ends at or before
        // `out + 4v + 4 <= out + 64`.
        unsafe {
            let l = vdupq_n_u32(lim);
            let w = vld1q_u32(W.as_ptr());
            let mut n = 0usize;
            for v in 0..16 {
                let x = T::load4(p.add(4 * v));
                let m = vcleq_u32(x, l);
                let nib = vaddvq_u32(vandq_u32(m, w));
                let idx = vld1q_u8(SHUF[nib as usize].as_ptr());
                let r = vqtbl1q_u8(vreinterpretq_u8_u32(x), idx);
                vst1q_u8(out.add(n).cast::<u8>(), r);
                n += nib.count_ones() as usize;
            }
            n
        }
    }
}
