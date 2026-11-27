//! Implicit static B+ tree ("S+ tree", algorithmica.org/hpc/data-structures/
//! s-tree; curiouscoding.nl/posts/static-search-tree).
//!
//! Nodes hold `B` keys and have `B + 1` children: child `j` of node `k` is
//! node `k * (B + 1) + j` of the layer below. Internal key `j` is the smallest
//! key under child `j + 1` (`u32::MAX` if that child is absent), so the number
//! of keys `< q` picks the child to descend into. Layers are stored
//! leaves-first and the leaf layer is the sorted array padded with
//! `u32::MAX`, so the answer is `leaf * B + rank` — a rank of `B` lands on the
//! first key of the next leaf, which is exactly the lower bound.

use super::{AlignedU32, CACHE_LINE, LowerBound, prefetch};

/// Queries descended in lockstep by [`LowerBound::lower_bound_batch`]
/// (measured on M4: 64 beats 32 by ~1.5x at 2^25 keys; 128 is no better).
const BATCH: usize = 64;

/// Max layers: (B+1)^MAX_LAYERS * B far exceeds any addressable `u32` array.
const MAX_LAYERS: usize = 16;

pub struct STree<const B: usize> {
    data: AlignedU32,
    /// Internal layers above the leaves.
    height: usize,
    /// `offsets[h]`: first `u32` of layer `h` (layer 0 = leaves at 0).
    offsets: [usize; MAX_LAYERS],
    n: usize,
}

impl<const B: usize> STree<B> {
    const VALID: () = assert!(B == 16 || B == 32, "B must be 16 or 32");

    /// Build from keys sorted ascending.
    pub fn new(sorted: &[u32]) -> Self {
        let () = Self::VALID;
        debug_assert!(sorted.is_sorted());
        let n = sorted.len();
        let mut sizes = vec![n.div_ceil(B).max(1)];
        while *sizes.last().unwrap() > 1 {
            sizes.push(sizes.last().unwrap().div_ceil(B + 1));
        }
        let height = sizes.len() - 1;
        assert!(sizes.len() <= MAX_LAYERS);
        let mut offsets = [0; MAX_LAYERS];
        for h in 1..sizes.len() {
            offsets[h] = offsets[h - 1] + sizes[h - 1] * B;
        }
        let total = offsets[height] + B;
        let mut data = AlignedU32::filled(total, u32::MAX);
        let d = data.as_mut_slice();
        d[..n].copy_from_slice(sorted);
        let leaves = sizes[0];
        // `span`: leaves under one node of layer h-1.
        let mut span = 1usize;
        for h in 1..=height {
            for k in 0..sizes[h] {
                for j in 0..B {
                    let leaf = (k * (B + 1) + j + 1) * span;
                    if leaf < leaves {
                        d[offsets[h] + k * B + j] = d[leaf * B];
                    }
                }
            }
            span *= B + 1;
        }
        Self { data, height, offsets, n }
    }

    /// Number of keys `< q` in the `B`-key node at `p`.
    ///
    /// # Safety
    /// `p` must point to `B` readable `u32`s, aligned to `4 * B` bytes.
    #[inline(always)]
    unsafe fn rank(p: *const u32, q: u32) -> usize {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: caller guarantees `B` readable u32s at `p`; NEON is
        // baseline on aarch64.
        unsafe {
            use core::arch::aarch64::*;
            let qv = vdupq_n_u32(q);
            let mut m = [vdupq_n_u32(0); 8];
            for (c, mc) in m.iter_mut().enumerate().take(B / 4) {
                *mc = vcltq_u32(vld1q_u32(p.add(4 * c)), qv);
            }
            // Lanes are all-ones (= -1) where key < q; summing the masks
            // gives -count. Pairwise tree keeps the dependency chain short.
            let s = vaddq_u32(
                vaddq_u32(vaddq_u32(m[0], m[1]), vaddq_u32(m[2], m[3])),
                vaddq_u32(vaddq_u32(m[4], m[5]), vaddq_u32(m[6], m[7])),
            );
            vaddvq_u32(s).wrapping_neg() as usize
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        // SAFETY: caller guarantees `B` readable u32s at `p`, 32 B aligned
        // for B >= 8; AVX2 is enabled at compile time.
        unsafe {
            use core::arch::x86_64::*;
            // Unsigned `<` via signed compare after flipping the sign bit.
            let bias = _mm256_set1_epi32(i32::MIN);
            let qv = _mm256_xor_si256(_mm256_set1_epi32(q as i32), bias);
            let mut count = 0;
            for c in 0..B / 8 {
                let keys = _mm256_load_si256(p.add(8 * c).cast());
                let lt = _mm256_cmpgt_epi32(qv, _mm256_xor_si256(keys, bias));
                count += _mm256_movemask_ps(_mm256_castsi256_ps(lt)).count_ones();
            }
            count as usize
        }
        #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
        // SAFETY: caller guarantees `B` readable u32s at `p`.
        unsafe {
            core::slice::from_raw_parts(p, B).iter().map(|&x| (x < q) as usize).sum()
        }
    }

    #[inline(always)]
    fn prefetch_node(p: *const u32) {
        for off in (0..B).step_by(CACHE_LINE / 4) {
            prefetch(p.wrapping_add(off));
        }
    }
}

impl<const B: usize> LowerBound for STree<B> {
    #[inline]
    fn lower_bound(&self, q: u32) -> usize {
        let d = self.data.as_ptr();
        let mut k = 0;
        for h in (1..=self.height).rev() {
            // SAFETY: internal keys of absent children are u32::MAX (never
            // < q), so `k` always names an existing node of layer h.
            let r = unsafe { Self::rank(d.add(self.offsets[h] + k * B), q) };
            k = k * (B + 1) + r;
        }
        // SAFETY: `k` is an existing leaf, as above.
        k * B + unsafe { Self::rank(d.add(k * B), q) }
    }

    fn lower_bound_batch(&self, qs: &[u32], out: &mut [usize]) {
        assert_eq!(qs.len(), out.len());
        let d = self.data.as_ptr();
        let (qc, qr) = qs.as_chunks::<BATCH>();
        let (oc, or) = out.as_chunks_mut::<BATCH>();
        for (q, o) in qc.iter().zip(oc) {
            let mut k = [0usize; BATCH];
            for h in (1..=self.height).rev() {
                let base = self.offsets[h];
                let below = self.offsets[h - 1];
                for i in 0..BATCH {
                    // SAFETY: as in `lower_bound`.
                    let r = unsafe { Self::rank(d.add(base + k[i] * B), q[i]) };
                    k[i] = k[i] * (B + 1) + r;
                    Self::prefetch_node(d.wrapping_add(below + k[i] * B));
                }
            }
            for i in 0..BATCH {
                // SAFETY: as in `lower_bound`.
                o[i] = k[i] * B + unsafe { Self::rank(d.add(k[i] * B), q[i]) };
            }
        }
        for (o, &q) in or.iter_mut().zip(qr) {
            *o = self.lower_bound(q);
        }
    }

    fn heap_bytes(&self) -> usize {
        self.data.heap_bytes()
    }
}

impl<const B: usize> STree<B> {
    /// Keys stored, for callers comparing memory to the sorted array.
    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}
