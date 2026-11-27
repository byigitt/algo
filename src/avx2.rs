//! Lane compaction shared by the x86 sorted-set and top-k kernels.

use core::arch::x86_64::*;

static LANES: [[u8; 8]; 256] = {
    let mut table = [[0; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let mut dst = 0;
        let mut lane = 0;
        while lane < 8 {
            if mask & (1 << lane) != 0 {
                table[mask][dst] = lane as u8;
                dst += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
};

#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn mask(v: __m256i) -> u8 {
    _mm256_movemask_ps(_mm256_castsi256_ps(v)) as u8
}

/// Pack the lanes selected by `keep` into the low lanes of the result.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn pack(v: __m256i, keep: u8) -> __m256i {
    // SAFETY: each row has eight readable bytes.
    let indices = unsafe { _mm_loadl_epi64(LANES[usize::from(keep)].as_ptr().cast()) };
    _mm256_permutevar8x32_epi32(v, _mm256_cvtepu8_epi32(indices))
}
