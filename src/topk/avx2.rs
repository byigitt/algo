//! AVX2 skip test and stable survivor compaction on 64-key blocks.
use core::arch::x86_64::*;

use super::{Key, kernel::BLOCK};
use crate::avx2::{mask, pack};

#[inline]
#[target_feature(enable = "avx2")]
fn keys<T: Key>(chunk: &[T; 8]) -> __m256i {
    // The sealed key transform specializes to a load (u32) or a load and
    // sign-bit transform (f32). Preserve total_cmp ordering, including NaNs.
    let words = chunk.map(T::key);
    // SAFETY: the array holds exactly eight contiguous u32 keys.
    unsafe { _mm256_loadu_si256(words.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn minima<T: Key>(block: &[T; BLOCK]) -> __m256i {
    let (v, _) = block.as_chunks::<8>();
    let a = _mm256_min_epu32(keys(&v[0]), keys(&v[1]));
    let b = _mm256_min_epu32(keys(&v[2]), keys(&v[3]));
    let c = _mm256_min_epu32(keys(&v[4]), keys(&v[5]));
    let d = _mm256_min_epu32(keys(&v[6]), keys(&v[7]));
    _mm256_min_epu32(_mm256_min_epu32(a, b), _mm256_min_epu32(c, d))
}

#[target_feature(enable = "avx2")]
pub(super) fn min64<T: Key>(block: &[T; BLOCK]) -> u32 {
    let m = minima(block);
    let m = _mm_min_epu32(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
    let m = _mm_min_epu32(m, _mm_shuffle_epi32::<0x4e>(m));
    _mm_cvtsi128_si32(_mm_min_epu32(m, _mm_shuffle_epi32::<0xb1>(m))) as u32
}

#[inline]
#[target_feature(enable = "avx2")]
fn survivors(v: __m256i, limit: __m256i) -> u8 {
    mask(_mm256_cmpeq_epi32(v, _mm256_min_epu32(v, limit)))
}

#[target_feature(enable = "avx2")]
pub(super) fn find<T: Key, const TWO: bool>(a: &[T], b: &[T], lim: u32) -> usize {
    let (a_blocks, _) = a.as_chunks::<BLOCK>();
    let (b_blocks, _) = b.as_chunks::<BLOCK>();
    let limit = _mm256_set1_epi32(lim as i32);
    for (i, block) in a_blocks.iter().enumerate() {
        let mut m = minima(block);
        if TWO {
            m = _mm256_min_epu32(m, minima(&b_blocks[i]));
        }
        if survivors(m, limit) != 0 {
            return i * BLOCK;
        }
    }
    a.len()
}

#[target_feature(enable = "avx2")]
pub(super) fn compact<T: Key>(block: &[T], lim: u32, out: &mut [u32]) -> usize {
    let mut n = 0;
    let limit = _mm256_set1_epi32(lim as i32);
    for chunk in block[..BLOCK].as_chunks::<8>().0 {
        let v = keys(chunk);
        let keep = survivors(v, limit);
        let dst = out[n..].first_chunk_mut::<8>().unwrap();
        // SAFETY: the checked destination holds eight words.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), pack(v, keep)) };
        n += keep.count_ones() as usize;
    }
    n
}
