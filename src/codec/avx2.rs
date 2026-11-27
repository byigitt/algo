//! StreamVByte on AVX2 CPUs. A 128-bit pshufb expands one control byte's
//! four integers. Four independent data addresses share one offset update.

use super::{DECODE_SHUFFLE, LENGTHS, decode_groups_scalar};
use core::arch::x86_64::*;

/// Prefix sums of the byte lengths for four consecutive groups. Each length
/// is 4..=16, so the four byte sums cannot carry into an adjacent byte.
#[inline]
fn ends(codes: u32) -> u32 {
    let pairs = (codes & 0x3333_3333) + ((codes >> 2) & 0x3333_3333);
    let lengths = (pairs & 0x0f0f_0f0f) + ((pairs >> 4) & 0x0f0f_0f0f) + 0x0404_0404;
    lengths.wrapping_mul(0x0101_0101)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn group(code: u8, src: *const u8) -> __m128i {
    // SAFETY: the caller checked 16 readable bytes at src. Each mask row
    // is exactly 16 bytes; pshufb zeros lanes whose mask has bit 7 set.
    unsafe {
        let bytes = _mm_loadu_si128(src.cast());
        let shuffle = _mm_loadu_si128(DECODE_SHUFFLE[usize::from(code)].as_ptr().cast());
        _mm_shuffle_epi8(bytes, shuffle)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn scan4(v: __m128i) -> __m128i {
    let v = _mm_add_epi32(v, _mm_slli_si128::<4>(v));
    _mm_add_epi32(v, _mm_slli_si128::<8>(v))
}

#[target_feature(enable = "avx2")]
pub(super) fn decode_groups<const DELTA: bool>(
    ctrl: &[u8],
    body: &[u8],
    mut dp: usize,
    out: &mut [u32],
    prev: u32,
) -> (usize, u32) {
    let mut g = 0;
    let mut carry = _mm_set1_epi32(prev as i32);
    while g + 4 <= out.len() / 4 && body.len() - dp >= 64 {
        let codes: [u8; 4] = ctrl[g..g + 4].try_into().unwrap();
        let end = ends(u32::from_le_bytes(codes)).to_le_bytes();
        let offsets = [0, end[0], end[1], end[2]];
        // SAFETY: offset <= 48, so every 16-byte load is inside the 64
        // checked bytes. The four stores fill exactly 16 output slots.
        unsafe {
            let mut groups: [__m128i; 4] = core::array::from_fn(|i| {
                group(codes[i], body.as_ptr().add(dp + usize::from(offsets[i])))
            });
            if DELTA {
                let mut local = _mm_setzero_si128();
                for v in &mut groups {
                    let scan = scan4(*v);
                    *v = _mm_add_epi32(carry, _mm_add_epi32(local, scan));
                    local = _mm_add_epi32(local, _mm_shuffle_epi32::<0xff>(scan));
                }
                carry = _mm_add_epi32(carry, local);
            }
            for (i, v) in groups.into_iter().enumerate() {
                _mm_storeu_si128(out.as_mut_ptr().add(4 * (g + i)).cast(), v);
            }
        }
        dp += usize::from(end[3]);
        g += 4;
    }
    while g < out.len() / 4 && body.len() - dp >= 16 {
        let code = ctrl[g];
        // SAFETY: 16 readable bytes and a complete four-word destination.
        unsafe {
            let mut v = group(code, body.as_ptr().add(dp));
            if DELTA {
                v = _mm_add_epi32(carry, scan4(v));
                carry = _mm_shuffle_epi32::<0xff>(v);
            }
            _mm_storeu_si128(out.as_mut_ptr().add(4 * g).cast(), v);
        }
        g += 1;
        dp += usize::from(LENGTHS[usize::from(code)]);
    }
    let last = if g == 0 { prev } else { out[4 * g - 1] };
    decode_groups_scalar::<DELTA>(&ctrl[g..], body, dp, &mut out[4 * g..], last)
}
