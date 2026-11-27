//! Eight-lane block merges for sorted u32 sets.
use core::arch::x86_64::*;

use super::*;
use crate::avx2::{mask, pack};

#[inline]
#[target_feature(enable = "avx2")]
fn load(words: &[u32]) -> __m256i {
    let block = words.first_chunk::<8>().unwrap();
    // SAFETY: the complete block is readable with any alignment.
    unsafe { _mm256_loadu_si256(block.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn emit(v: __m256i, keep: u8, dst: &mut [u32]) -> usize {
    let block = dst.first_chunk_mut::<8>().unwrap();
    // SAFETY: the full vector fits even when all eight lanes survive.
    unsafe { _mm256_storeu_si256(block.as_mut_ptr().cast(), pack(v, keep)) };
    keep.count_ones() as usize
}

// Rotate within the 128-bit halves, then exchange halves, to compare every
// lane in a with every lane in b.
#[inline]
#[target_feature(enable = "avx2")]
fn matches(a: __m256i, b: __m256i) -> u8 {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn within(a: __m256i, b: __m256i) -> __m256i {
        let m0 = _mm256_cmpeq_epi32(a, b);
        let m1 = _mm256_cmpeq_epi32(a, _mm256_shuffle_epi32::<0x39>(b));
        let m2 = _mm256_cmpeq_epi32(a, _mm256_shuffle_epi32::<0x4e>(b));
        let m3 = _mm256_cmpeq_epi32(a, _mm256_shuffle_epi32::<0x93>(b));
        _mm256_or_si256(_mm256_or_si256(m0, m1), _mm256_or_si256(m2, m3))
    }
    mask(_mm256_or_si256(
        within(a, b),
        within(a, _mm256_permute4x64_epi64::<0x4e>(b)),
    ))
}

#[target_feature(enable = "avx2")]
pub(super) fn intersection<const COUNT: bool>(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    if !COUNT {
        check_intersect(a, b, out);
    }
    let (mut i, mut j, mut k) = (0, 0, 0);
    while i + 8 <= a.len() && j + 8 <= b.len() && (COUNT || k + 8 <= out.len()) {
        let v = load(&a[i..]);
        let keep = matches(v, load(&b[j..]));
        k += if COUNT {
            keep.count_ones() as usize
        } else {
            emit(v, keep, &mut out[k..])
        };
        let (x, y) = (a[i + 7], b[j + 7]);
        i += 8 * usize::from(x <= y);
        j += 8 * usize::from(y <= x);
    }
    if COUNT {
        k + intersect_count_from(a, b, i, j)
    } else {
        intersect_branchy_from(a, b, out, i, j, k)
    }
}

#[target_feature(enable = "avx2")]
pub(super) fn difference(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_difference(a, out);
    let (mut i, mut j, mut k) = (0, 0, 0);
    let mut hit = 0;
    while i + 8 <= a.len() && j + 8 <= b.len() {
        let v = load(&a[i..]);
        hit |= matches(v, load(&b[j..]));
        let (x, y) = (a[i + 7], b[j + 7]);
        if x <= y {
            k += emit(v, !hit, &mut out[k..]);
            i += 8;
            hit = 0;
        }
        j += 8 * usize::from(y <= x);
    }
    difference_tail(a, b, out, i, j, k, u32::from(hit))
}

#[inline]
#[target_feature(enable = "avx2")]
fn distinct(v: __m256i, prev: __m256i) -> u8 {
    // prev[7], v[0..7], including the boundary between 128-bit halves.
    let halves = _mm256_permute2x128_si256::<0x21>(prev, v);
    !mask(_mm256_cmpeq_epi32(v, _mm256_alignr_epi8::<12>(v, halves)))
}

#[target_feature(enable = "avx2")]
pub(super) fn dedup(data: &mut [u32]) -> usize {
    let Some(&first) = data.first() else { return 0 };
    let mut prev = _mm256_set1_epi32(!first as i32);
    let (mut r, mut w) = (0, 0);
    while r + 8 <= data.len() {
        let v = load(&data[r..]);
        w += emit(v, distinct(v, prev), &mut data[w..]);
        prev = v;
        r += 8;
    }
    let last = if r == 0 {
        u64::MAX
    } else {
        u64::from(_mm256_extract_epi32::<7>(prev) as u32)
    };
    dedup_branchless_from(data, r, w, last)
}

/// Sort an eight-lane bitonic sequence using compare-exchange at distances
/// four, two and one. Both halves of the split merge have this shape.
#[inline]
#[target_feature(enable = "avx2")]
fn finish_bitonic(mut v: __m256i) -> __m256i {
    let p = _mm256_permute4x64_epi64::<0x4e>(v);
    v = _mm256_blend_epi32::<0xf0>(_mm256_min_epu32(v, p), _mm256_max_epu32(v, p));
    let p = _mm256_shuffle_epi32::<0x4e>(v);
    v = _mm256_blend_epi32::<0xcc>(_mm256_min_epu32(v, p), _mm256_max_epu32(v, p));
    let p = _mm256_shuffle_epi32::<0xb1>(v);
    _mm256_blend_epi32::<0xaa>(_mm256_min_epu32(v, p), _mm256_max_epu32(v, p))
}

#[target_feature(enable = "avx2")]
pub(super) fn union<'a>(mut a: &'a [u32], mut b: &'a [u32], out: &mut [u32]) -> usize {
    check_union(a, b, out);
    if a.len() < 8 || b.len() < 8 {
        return union_branchy(a, b, out);
    }
    let mut prev = _mm256_set1_epi32(!a[0].min(b[0]) as i32);
    let mut hi = load(a);
    let mut next = load(b);
    a = &a[8..];
    b = &b[8..];
    let mut k = 0;
    loop {
        let rev = _mm256_shuffle_epi32::<0x1b>(_mm256_permute4x64_epi64::<0x4e>(next));
        let lo = finish_bitonic(_mm256_min_epu32(hi, rev));
        hi = finish_bitonic(_mm256_max_epu32(hi, rev));
        k += emit(lo, distinct(lo, prev), &mut out[k..]);
        prev = lo;
        if a.len() < 8 || b.len() < 8 {
            break;
        }
        let src = if a[0] <= b[0] { &mut a } else { &mut b };
        next = load(src);
        *src = &src[8..];
    }
    // Merge the retained block with the short (<8) remainder on the stack.
    let mut held = [0; 8];
    let n = emit(hi, distinct(hi, prev), &mut held);
    let (short, long) = if a.len() < 8 { (a, b) } else { (b, a) };
    let mut tail = [0; 16];
    let n = union_branchy(&held[..n], short, &mut tail);
    let last = u64::from(_mm256_extract_epi32::<7>(prev) as u32);
    union_tail(&tail[..n], long, out, k, last)
}

// For skewed inputs, find the first 16-key block that can contain each probe.
// The exponential bracket keeps close probes cheap while allowing large skips.
#[target_feature(enable = "avx2")]
fn probe<const COUNT: bool, const DIFFERENCE: bool>(
    small: &[u32],
    large: &[u32],
    out: &mut [u32],
) -> usize {
    let (mut blocks, tail) = large.as_chunks::<16>();
    let mut k = 0;
    for (i, &x) in small.iter().enumerate() {
        if blocks.first().is_some_and(|b| b[15] < x) {
            let mut end = 1;
            while end < blocks.len() && blocks[end][15] < x {
                end *= 2;
            }
            let lo = end / 2 + 1;
            let hi = end.min(blocks.len());
            let skip = lo + blocks[lo..hi].partition_point(|b| b[15] < x);
            blocks = &blocks[skip..];
        }
        let Some(block) = blocks.first() else {
            return if COUNT {
                k + intersect_count_from(small, tail, i, 0)
            } else if DIFFERENCE {
                difference_gallop_small_from(small, tail, out, i, 0, k)
            } else {
                intersect_gallop_from(small, tail, out, i, 0, k)
            };
        };
        let v = _mm256_set1_epi32(x as i32);
        let lo = _mm256_cmpeq_epi32(v, load(block));
        let hi = _mm256_cmpeq_epi32(v, load(&block[8..]));
        if !COUNT {
            out[k] = x;
        }
        k += usize::from((mask(_mm256_or_si256(lo, hi)) != 0) != DIFFERENCE);
    }
    k
}

// P-core ratio sweep in docs/results/x86.md (large input = 2^20).
const INTERSECT_PROBE_RATIO: usize = 32;
const COUNT_PROBE_RATIO: usize = 48;
const DIFFERENCE_PROBE_RATIO: usize = 48;
const UNION_COPY_RATIO: usize = 64;
const DIFFERENCE_COPY_RATIO: usize = 128;

#[target_feature(enable = "avx2")]
pub(super) fn intersect(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_intersect(a, b, out);
    let (s, l) = by_len(a, b);
    if skewed(s.len(), l.len(), INTERSECT_PROBE_RATIO) {
        probe::<false, false>(s, l, out)
    } else {
        intersection::<false>(s, l, out)
    }
}

#[target_feature(enable = "avx2")]
pub(super) fn count(a: &[u32], b: &[u32]) -> usize {
    let (s, l) = by_len(a, b);
    if skewed(s.len(), l.len(), COUNT_PROBE_RATIO) {
        probe::<true, false>(s, l, &mut [])
    } else {
        intersection::<true>(s, l, &mut [])
    }
}

#[target_feature(enable = "avx2")]
pub(super) fn dispatch_difference(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_difference(a, out);
    if skewed(a.len(), b.len(), DIFFERENCE_PROBE_RATIO) {
        probe::<false, true>(a, b, out)
    } else if skewed(b.len(), a.len(), DIFFERENCE_COPY_RATIO) {
        difference_gallop(a, b, out)
    } else {
        difference(a, b, out)
    }
}

#[target_feature(enable = "avx2")]
pub(super) fn dispatch_union(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    let (s, l) = by_len(a, b);
    if skewed(s.len(), l.len(), UNION_COPY_RATIO) {
        union_gallop(a, b, out)
    } else {
        union(a, b, out)
    }
}
