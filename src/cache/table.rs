//! Bucketized two-choice cuckoo index: 16 `u32` slots per 64 B bucket, no keys.
//!
//! Slot layout: `[ tag : 31 - ib bits ][ alt : 1 ][ idx + 1 : ib bits ]`,
//! `0` = empty. `idx` is an owner-defined slot number (arena record or ghost
//! ring slot); the table only sees the 32-bit fingerprint `fp`. Bucket 1 is
//! `fp`'s top bits scaled to the bucket count; the tag is `fp`'s low bits;
//! bucket 2 is bucket 1 plus an offset derived from the tag alone (partial-key
//! cuckoo hashing, as in cuckoo filters, with an `alt` bit instead of the
//! power-of-two XOR trick), so a resident can be moved between its buckets
//! without looking at its key. Lookups compare `(tag, alt)` in one 16-lane
//! SIMD compare per bucket, so a slot only matches in the bucket it belongs
//! to there; delete clears one slot.
//!
//! Inserts go to the emptier bucket (two-choice balancing); when both are
//! full a random walk kicks residents to their other bucket. History, all
//! measured on the full-cache churn (one delete + one insert per miss):
//! Robin Hood linear probing at load 0.9 walked ~100 buckets per
//! delete+insert; first-fit cuckoo with kicks that re-hashed the victim's key
//! cost > 1 extra random record access per insert. A failed walk returns
//! `Err`; the owner rebuilds with more buckets (tested with a forced tiny
//! table).

pub(crate) const SLOTS: usize = 16;
const MAX_KICKS: u32 = 500;

/// Bits per slot in a lane mask (NEON nibble masks on aarch64).
#[cfg(target_arch = "aarch64")]
const STRIDE: usize = 4;
#[cfg(not(target_arch = "aarch64"))]
const STRIDE: usize = 1;

/// 16 bytes of `0x00`/`0xff` to a 64-bit mask with bit `4 s + 3` set for
/// each `0xff` byte `s` (the `shrn` nibble trick).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn nibbles(x: core::arch::aarch64::uint8x16_t) -> u64 {
    use core::arch::aarch64::*;
    // SAFETY: pure register ops; NEON is part of the aarch64 baseline.
    unsafe { vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(x)))) & 0x8888_8888_8888_8888 }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Bucket([u32; SLOTS]);

pub(crate) struct Table {
    b: Vec<Bucket>,
    nb: u64,
    ib: u32,
    tmask: u32,
    rng: u32,
}

impl Table {
    /// Table for up to `n` entries with slot numbers `< idx_space`, at load
    /// factor `alpha` once full.
    pub(crate) fn new(n: usize, idx_space: usize, alpha: f64) -> Self {
        let nb = ((n as f64 / (alpha * SLOTS as f64)).ceil() as u64).max(1);
        Self::with_buckets(nb, idx_space)
    }

    pub(crate) fn with_buckets(nb: u64, idx_space: usize) -> Self {
        let ib = usize::BITS - idx_space.leading_zeros(); // bits for idx + 1 <= idx_space
        assert!(ib < 31 && nb < 1 << 32, "cache: slot space {idx_space} too large");
        Table { b: vec![Bucket([0; SLOTS]); nb as usize], nb, ib, tmask: u32::MAX >> (ib + 1), rng: 0x9e37_79b9 }
    }

    pub(crate) fn buckets(&self) -> u64 {
        self.nb
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        self.b.capacity() * size_of::<Bucket>()
    }

    /// Offset from bucket 1 to bucket 2 for `tag`, in `1..nb` (1 if `nb == 1`).
    #[inline(always)]
    fn off(&self, tag: u32) -> usize {
        1 + ((tag.wrapping_mul(0x9e37_79b9) as u64 * (self.nb - 1)) >> 32) as usize
    }

    /// Bucket 1, bucket 2 and tag of `fp`.
    #[inline(always)]
    fn place(&self, fp: u32) -> (usize, usize, u32) {
        let b1 = ((fp as u64 * self.nb) >> 32) as usize;
        let tag = fp & self.tmask;
        let b2 = b1 + self.off(tag);
        let b2 = if b2 >= self.nb as usize { b2 - self.nb as usize } else { b2 };
        (b1, b2, tag)
    }

    /// Mask of the slots of bucket `b` with `v >> ib == want`: one bit per
    /// slot, at bit `s * STRIDE`. Empty slots match `want == 0`; callers
    /// skip them.
    #[inline(always)]
    fn match_mask(&self, b: usize, want: u32) -> u64 {
        let s = &self.b[b].0;
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `s` is 16 contiguous, 64 B-aligned `u32`s; NEON is part of
        // the aarch64 baseline.
        unsafe {
            use core::arch::aarch64::*;
            let p = s.as_ptr();
            let sh = vdupq_n_s32(-(self.ib as i32));
            let w = vdupq_n_u32(want);
            let c = |o: usize| vmovn_u32(vceqq_u32(vshlq_u32(vld1q_u32(p.add(o)), sh), w));
            nibbles(vcombine_u8(vmovn_u16(vcombine_u16(c(0), c(4))), vmovn_u16(vcombine_u16(c(8), c(12)))))
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `s` is 16 contiguous, 64 B-aligned `u32`s; SSE2 is part
        // of the x86_64 baseline.
        unsafe {
            use core::arch::x86_64::*;
            let p = s.as_ptr() as *const __m128i;
            let sh = _mm_cvtsi32_si128(self.ib as i32);
            let w = _mm_set1_epi32(want as i32);
            let c = |o: usize| _mm_cmpeq_epi32(_mm_srl_epi32(_mm_load_si128(p.add(o)), sh), w);
            let lo = _mm_packs_epi32(c(0), c(1));
            let hi = _mm_packs_epi32(c(2), c(3));
            _mm_movemask_epi8(_mm_packs_epi16(lo, hi)) as u64
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let mut m = 0;
            for (i, &v) in s.iter().enumerate() {
                m |= ((v >> self.ib == want) as u64) << i;
            }
            m
        }
    }

    /// Mask (as [`Self::match_mask`]) of the empty slots of bucket `b`.
    #[inline(always)]
    fn empty_mask(&self, b: usize) -> u64 {
        let s = &self.b[b].0;
        #[cfg(target_arch = "aarch64")]
        // SAFETY: as in `match_mask`.
        unsafe {
            use core::arch::aarch64::*;
            let p = s.as_ptr();
            let c = |o: usize| vmovn_u32(vceqzq_u32(vld1q_u32(p.add(o))));
            nibbles(vcombine_u8(vmovn_u16(vcombine_u16(c(0), c(4))), vmovn_u16(vcombine_u16(c(8), c(12)))))
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as in `match_mask`.
        unsafe {
            use core::arch::x86_64::*;
            let p = s.as_ptr() as *const __m128i;
            let z = _mm_setzero_si128();
            let c = |o: usize| _mm_cmpeq_epi32(_mm_load_si128(p.add(o)), z);
            let lo = _mm_packs_epi32(c(0), c(1));
            let hi = _mm_packs_epi32(c(2), c(3));
            _mm_movemask_epi8(_mm_packs_epi16(lo, hi)) as u64
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let mut m = 0;
            for (i, &v) in s.iter().enumerate() {
                m |= ((v == 0) as u64) << i;
            }
            m
        }
    }

    /// Visits every slot that may hold `fp` (same tag and bucket role) as
    /// `(pos, idx)` until `f` returns `true`; returns that pair. Bucket 2's
    /// load starts up front but is only scanned after bucket 1. (Choosing
    /// the first candidate of either bucket with a select instead avoids
    /// mispredicts at 1e5 entries but puts bucket 2's load on every hit's
    /// critical path: slower at 1e6 and for S3-FIFO.)
    #[inline(always)]
    pub(crate) fn find(&self, fp: u32, mut f: impl FnMut(usize, u32) -> bool) -> Option<(usize, u32)> {
        let (b1, b2, tag) = self.place(fp);
        super::prefetch_read(self.b.as_ptr().wrapping_add(b2));
        let imask = (1u32 << self.ib) - 1;
        for (b, want) in [(b1, tag << 1), (b2, tag << 1 | 1)] {
            let mut m = self.match_mask(b, want);
            while m != 0 {
                let s = m.trailing_zeros() as usize / STRIDE;
                m &= m - 1;
                let v = self.b[b].0[s];
                if v & imask != 0 {
                    let idx = (v & imask) - 1;
                    let pos = b * SLOTS + s;
                    if f(pos, idx) {
                        return Some((pos, idx));
                    }
                }
            }
        }
        None
    }

    /// Position of the slot holding `idx` (which must be present).
    #[inline]
    pub(crate) fn pos_of(&self, fp: u32, idx: u32) -> usize {
        match self.find(fp, |_, i| i == idx) {
            Some((p, _)) => p,
            None => unreachable!("cache table: slot {idx} missing"),
        }
    }

    /// Inserts `(fp, idx)`; the caller guarantees `idx` is absent. `Err`
    /// means the kick walk failed: one entry is then missing and the owner
    /// must rebuild from its records.
    #[inline]
    pub(crate) fn insert(&mut self, fp: u32, idx: u32) -> Result<(), ()> {
        let (b1, b2, tag) = self.place(fp);
        let v = (tag << 1) << self.ib | (idx + 1);
        // First fit: bucket 1 keeps most hits to one line (measured better
        // than two-choice balancing for both hits and misses).
        let e1 = self.empty_mask(b1);
        if e1 != 0 {
            self.b[b1].0[e1.trailing_zeros() as usize / STRIDE] = v;
            return Ok(());
        }
        let e2 = self.empty_mask(b2);
        if e2 != 0 {
            self.b[b2].0[e2.trailing_zeros() as usize / STRIDE] = v | 1 << self.ib;
            return Ok(());
        }
        self.kick(b1, v)
    }

    #[cold]
    fn kick(&mut self, mut b: usize, mut cur: u32) -> Result<(), ()> {
        let nb = self.nb as usize;
        for _ in 0..MAX_KICKS {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 17;
            self.rng ^= self.rng << 5;
            let s = (self.rng % SLOTS as u32) as usize;
            let victim = std::mem::replace(&mut self.b[b].0[s], cur);
            // Move the victim to its other bucket and flip its `alt` bit.
            let hi = victim >> self.ib;
            let off = self.off(hi >> 1);
            b = if hi & 1 == 0 {
                if b + off >= nb { b + off - nb } else { b + off }
            } else if b >= off {
                b - off
            } else {
                b + nb - off
            };
            cur = victim ^ 1 << self.ib;
            let e = self.empty_mask(b);
            if e != 0 {
                self.b[b].0[e.trailing_zeros() as usize / STRIDE] = cur;
                return Ok(());
            }
        }
        Err(())
    }

    /// Clears the slot at `pos`.
    #[inline]
    pub(crate) fn remove_at(&mut self, pos: usize) {
        self.b[pos / SLOTS].0[pos % SLOTS] = 0;
    }
}
