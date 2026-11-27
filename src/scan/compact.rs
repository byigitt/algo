//! Stream compaction ("filter -> offsets"): given `values` and a predicate
//! mask (one byte per value, nonzero = keep), produce
//! - `offsets[i]` = number of kept values before `i` (exclusive scan), and
//! - `out[..count]` = kept values in order,
//!
//! returning `count`. `out` must be at least `values.len()` long; the SIMD
//! kernel writes whole vectors, so `out[count..]` is left unspecified.

/// Validates the shared contract of every compaction kernel.
#[inline]
fn check(values: &[u32], mask: &[u8], offsets: &[u32], out: &[u32]) {
    assert_eq!(values.len(), mask.len(), "mask length");
    assert_eq!(values.len(), offsets.len(), "offsets length");
    assert!(out.len() >= values.len(), "out shorter than values");
    assert!(u32::try_from(values.len()).is_ok(), "length exceeds u32");
}

/// Standard-library reference: compacted values only (no offsets), allocates.
pub fn filter_collect(values: &[u32], mask: &[u8]) -> Vec<u32> {
    values
        .iter()
        .zip(mask)
        .filter(|&(_, &m)| m != 0)
        .map(|(&v, _)| v)
        .collect()
}

/// Two-pass baseline: scalar exclusive scan of the mask into `offsets`, then a
/// branchless scatter `out[offsets[i]] = values[i]` (a dropped value is
/// overwritten by the next kept one, or lands at `out[count]`).
pub fn compact_two_pass(values: &[u32], mask: &[u8], offsets: &mut [u32], out: &mut [u32]) -> usize {
    check(values, mask, offsets, out);
    let mut cnt = 0u32;
    for (o, &m) in offsets.iter_mut().zip(mask) {
        *o = cnt;
        cnt += u32::from(m != 0);
    }
    for (&v, &o) in values.iter().zip(offsets.iter()) {
        out[o as usize] = v;
    }
    cnt as usize
}

/// Two-pass baseline built on the fast scan: write the 0/1 keep flags into
/// `offsets`, run [`prefix_sum`](super::prefix_sum) over them in place, then
/// one pass turns inclusive counts into exclusive offsets and scatters.
pub fn compact_two_pass_simd_scan(
    values: &[u32],
    mask: &[u8],
    offsets: &mut [u32],
    out: &mut [u32],
) -> usize {
    check(values, mask, offsets, out);
    for (o, &m) in offsets.iter_mut().zip(mask) {
        *o = u32::from(m != 0);
    }
    super::prefix_sum(offsets);
    let count = offsets.last().map_or(0, |&c| c as usize);
    for ((o, &m), &v) in offsets.iter_mut().zip(mask).zip(values) {
        *o -= u32::from(m != 0);
        out[*o as usize] = v;
    }
    count
}

/// Fused scalar: one pass writes the offset and the (branchless) output.
pub fn compact_fused_scalar(
    values: &[u32],
    mask: &[u8],
    offsets: &mut [u32],
    out: &mut [u32],
) -> usize {
    check(values, mask, offsets, out);
    fused_scalar_from(values, mask, offsets, out, 0)
}

#[inline]
fn fused_scalar_from(
    values: &[u32],
    mask: &[u8],
    offsets: &mut [u32],
    out: &mut [u32],
    mut cnt: usize,
) -> usize {
    for ((&v, &m), o) in values.iter().zip(mask).zip(offsets.iter_mut()) {
        *o = cnt as u32;
        out[cnt] = v;
        cnt += usize::from(m != 0);
    }
    cnt
}

/// Fastest fused compaction for the current target.
pub fn compact(values: &[u32], mask: &[u8], offsets: &mut [u32], out: &mut [u32]) -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        compact_fused_neon(values, mask, offsets, out)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            check(values, mask, offsets, out);
            // SAFETY: all slice lengths and the CPU feature have been checked.
            return unsafe { avx2_impl::compact(values, mask, offsets, out) };
        }
        compact_fused_scalar(values, mask, offsets, out)
    }
}

#[cfg(target_arch = "aarch64")]
pub use neon_impl::compact_fused_neon;

#[cfg(target_arch = "aarch64")]
mod neon_impl {
    use core::arch::aarch64::*;

    use super::{check, fused_scalar_from};

    /// `SHUF[nib]`: `vqtbl1q_u8` indices moving the u32 lanes selected by the
    /// 4-bit `nib` to the front; unused bytes are 0xFF (table yields 0).
    const SHUF: [[u8; 16]; 16] = {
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

    /// `WIDEN[k]`: zero-extends bytes `4k..4k+4` of a u8x16 into u32x4.
    const WIDEN: [[u8; 16]; 4] = {
        let mut t = [[0xFFu8; 16]; 4];
        let mut k = 0;
        while k < 4 {
            let mut l = 0;
            while l < 4 {
                t[k][4 * l] = (4 * k + l) as u8;
                l += 1;
            }
            k += 1;
        }
        t
    };

    /// Bit weight `1 << (j % 4)` per byte, for building per-group nibbles.
    const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8];
    /// Picks the inclusive count at the end of each 4-value group.
    const GROUP_ENDS: [u8; 16] = [
        3, 7, 11, 15, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    ];

    /// Fused NEON compaction, 16 values per iteration: a 16-lane byte scan of
    /// the 0/1 mask gives the offsets (widened by table lookup, plus the
    /// running count) and, via the group-end counts, independent write
    /// positions for four 4-lane table-shuffled stores. The only
    /// loop-carried dependency is `count += total`.
    pub fn compact_fused_neon(
        values: &[u32],
        mask: &[u8],
        offsets: &mut [u32],
        out: &mut [u32],
    ) -> usize {
        check(values, mask, offsets, out);
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { fused_neon_impl(values, mask, offsets, out) }
    }

    #[target_feature(enable = "neon")]
    fn fused_neon_impl(
        values: &[u32],
        mask: &[u8],
        offsets: &mut [u32],
        out: &mut [u32],
    ) -> usize {
        let len = values.len();
        let n = len / 16;
        let vp = values.as_ptr();
        let mp = mask.as_ptr();
        let op = offsets.as_mut_ptr();
        let outp = out.as_mut_ptr();
        let zero = vdupq_n_u8(0);
        let one = vdupq_n_u8(1);
        // SAFETY (table loads): each constant is exactly 16 bytes.
        let (weights, group_ends, widen) = unsafe {
            (
                vld1q_u8(WEIGHTS.as_ptr()),
                vld1q_u8(GROUP_ENDS.as_ptr()),
                [
                    vld1q_u8(WIDEN[0].as_ptr()),
                    vld1q_u8(WIDEN[1].as_ptr()),
                    vld1q_u8(WIDEN[2].as_ptr()),
                    vld1q_u8(WIDEN[3].as_ptr()),
                ],
            )
        };
        let mut count = 0usize;
        for i in 0..n {
            let base = 16 * i;
            // SAFETY: base+16 <= len, so all 16-element loads/stores into
            // values/mask/offsets are in bounds. Each compacted store writes
            // 4 u32 at out[count + pre], where count + pre <= base + 4k for
            // group k (at most one kept value per input before it), so the
            // store ends at or before base + 4k + 4 <= len <= out.len().
            unsafe {
                let m = vld1q_u8(mp.add(base));
                let t = vtstq_u8(m, m);
                let b = vandq_u8(t, one);
                let mut s = vaddq_u8(b, vextq_u8::<15>(zero, b));
                s = vaddq_u8(s, vextq_u8::<14>(zero, s));
                s = vaddq_u8(s, vextq_u8::<12>(zero, s));
                s = vaddq_u8(s, vextq_u8::<8>(zero, s));
                let excl = vextq_u8::<15>(zero, s);

                let cv = vdupq_n_u32(count as u32);
                for (k, w) in widen.iter().enumerate() {
                    let o = vreinterpretq_u32_u8(vqtbl1q_u8(excl, *w));
                    vst1q_u32(op.add(base + 4 * k), vaddq_u32(o, cv));
                }

                let mut nib = vandq_u8(t, weights);
                nib = vpaddq_u8(nib, nib);
                nib = vpaddq_u8(nib, nib);
                let nibs = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(nib));
                let ends =
                    vgetq_lane_u32::<0>(vreinterpretq_u32_u8(vqtbl1q_u8(s, group_ends)));

                let pre = [0, ends & 0xFF, (ends >> 8) & 0xFF, (ends >> 16) & 0xFF];
                for (k, &pre) in pre.iter().enumerate() {
                    let g = vld1q_u8(vp.add(base + 4 * k).cast::<u8>());
                    let idx = vld1q_u8(SHUF[((nibs >> (8 * k)) & 0xF) as usize].as_ptr());
                    let r = vqtbl1q_u8(g, idx);
                    vst1q_u8(outp.add(count + pre as usize).cast::<u8>(), r);
                }
                count += (ends >> 24) as usize;
            }
        }
        let done = n * 16;
        fused_scalar_from(
            &values[done..],
            &mask[done..],
            &mut offsets[done..],
            &mut out[..],
            count,
        )
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2_impl {
    use super::fused_scalar_from;
    use core::arch::x86_64::*;

    struct Entry {
        lanes: [u8; 8],
        offsets: [u8; 8],
    }

    // Each mask selects one 16-byte entry. Widen the byte indices only at use.
    static TABLE: [Entry; 256] = {
        let mut table = [const { Entry { lanes: [0; 8], offsets: [0; 8] } }; 256];
        let mut mask = 0;
        while mask < 256 {
            let mut lane = 0;
            let mut kept = 0;
            while lane < 8 {
                table[mask].offsets[lane] = kept as u8;
                if mask & (1 << lane) != 0 {
                    table[mask].lanes[kept] = lane as u8;
                    kept += 1;
                }
                lane += 1;
            }
            mask += 1;
        }
        table
    };

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn compact(
        values: &[u32],
        mask: &[u8],
        offsets: &mut [u32],
        out: &mut [u32],
    ) -> usize {
        let done = values.len() / 8 * 8;
        let mut count = 0;
        for i in (0..done).step_by(8) {
            // SAFETY: the caller checked the slice lengths. Each load/store
            // spans eight elements and count <= i, even when none are kept.
            unsafe {
                let flags = _mm_loadl_epi64(mask.as_ptr().add(i).cast());
                let zeros = _mm_cmpeq_epi8(flags, _mm_setzero_si128());
                let keep = (!_mm_movemask_epi8(zeros) & 255) as usize;
                let entry = &TABLE[keep];
                let lanes = _mm256_cvtepu8_epi32(_mm_loadl_epi64(entry.lanes.as_ptr().cast()));
                let local = _mm256_cvtepu8_epi32(_mm_loadl_epi64(entry.offsets.as_ptr().cast()));
                let global = _mm256_add_epi32(_mm256_set1_epi32(count as i32), local);
                _mm256_storeu_si256(offsets.as_mut_ptr().add(i).cast(), global);
                let input = _mm256_loadu_si256(values.as_ptr().add(i).cast());
                let packed = _mm256_permutevar8x32_epi32(input, lanes);
                _mm256_storeu_si256(out.as_mut_ptr().add(count).cast(), packed);
                // The exclusive offset of the last lane counts the first seven.
                count += usize::from(entry.offsets[7]) + (keep >> 7);
            }
        }
        fused_scalar_from(&values[done..], &mask[done..], &mut offsets[done..], out, count)
    }

    #[test]
    fn all_lane_masks_match_scalar_with_tail() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let input = core::array::from_fn::<_, 19, _>(|i| i as u32 * 7);
        for keep in 0..256 {
            let mask = input.map(|v| if keep & (1 << ((v / 7) % 8)) == 0 { 0 } else { 128 });
            let (mut offsets, mut out) = ([0; 19], [0; 19]);
            let (mut expected_offsets, mut expected_out) = ([0; 19], [0; 19]);
            let n = super::compact_fused_scalar(&input, &mask, &mut expected_offsets, &mut expected_out);
            // SAFETY: AVX2 was detected and the four arrays have equal length.
            let m = unsafe { compact(&input, &mask, &mut offsets, &mut out) };
            assert_eq!(m, n);
            assert_eq!(offsets, expected_offsets);
            assert_eq!(out[..m], expected_out[..n]);
        }
    }
}
