//! Radix sorts for `u32` / `u64` slices (ascending).
//!
//! - [`sort_inplace`]: no O(n) buffer (auxiliary memory < 200 KiB for any n):
//!   presorted scan, heavy-key counting front end, then an MSD radix sort
//!   with adaptive digit width and an in-place ska_sort permutation; small
//!   buckets finish through a fixed 4096-key buffer. Beats `sort_unstable`.
//! - [`sort_fast`]: one n-key buffer; the same front end, then a diverting
//!   LSD radix sort (top log2(n) + 3 bits, fused histograms, constant-digit
//!   skipping, insertion finish). Competes with `radsort` / voracious.
//!
//! Variants and measured crossovers: `docs/results/sort.md`.

pub mod adapt;
pub mod inplace;
pub mod lsd;

#[cfg(test)]
mod tests;

mod private {
    pub trait Sealed {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
}

/// Unsigned integer key sortable by these radix sorts.
pub trait RadixKey: Copy + Ord + Default + private::Sealed {
    /// Key width in bits.
    const BITS: u32;
    /// Zero-extends to `u64`.
    fn wide(self) -> u64;
    /// Truncates from `u64`.
    fn from_wide(x: u64) -> Self;
}

impl RadixKey for u32 {
    const BITS: u32 = 32;
    #[inline(always)]
    fn wide(self) -> u64 {
        self as u64
    }
    #[inline(always)]
    fn from_wide(x: u64) -> Self {
        x as u32
    }
}

impl RadixKey for u64 {
    const BITS: u32 = 64;
    #[inline(always)]
    fn wide(self) -> u64 {
        self
    }
    #[inline(always)]
    fn from_wide(x: u64) -> Self {
        x
    }
}

/// Byte of `x` starting at bit `shift`.
#[inline(always)]
fn byte<T: RadixKey>(x: T, shift: u32) -> usize {
    ((x.wide() >> shift) & 0xff) as usize
}

/// Bits in which some key differs from `v[0]` (0 for empty or constant input).
#[inline]
fn diff_mask<T: RadixKey>(v: &[T]) -> u64 {
    let Some(&first) = v.first() else { return 0 };
    let f = first.wide();
    // Four independent OR accumulators so the loop is not latency-bound.
    let mut acc = [0u64; 4];
    let (chunks, chunks_rest) = v.as_chunks::<4>();
    for c in chunks {
        acc[0] |= c[0].wide() ^ f;
        acc[1] |= c[1].wide() ^ f;
        acc[2] |= c[2].wide() ^ f;
        acc[3] |= c[3].wide() ^ f;
    }
    for &x in chunks_rest {
        acc[0] |= x.wide() ^ f;
    }
    acc[0] | acc[1] | acc[2] | acc[3]
}

/// Shift of the highest byte below `limit` bits in which `diff` is non-zero.
#[inline]
fn top_byte_below(diff: u64, limit: u32) -> Option<u32> {
    let m = if limit >= 64 { diff } else { diff & ((1u64 << limit) - 1) };
    if m == 0 { None } else { Some((63 - m.leading_zeros()) & !7) }
}

/// Index of the first `i >= from` with `v[i] > v[i + 1]` (`v[i] < v[i + 1]`
/// if `DESC`), or `v.len() - 1` if none (`v` non-empty). Tests 32 pairs per
/// step with a branchless OR so the compare vectorizes.
#[inline]
fn first_descent<T: Ord + Copy, const DESC: bool>(v: &[T], from: usize) -> usize {
    let n = v.len();
    let bad = |a: T, b: T| if DESC { a < b } else { a > b };
    let mut i = from;
    while i + 32 < n {
        let w = &v[i..i + 33];
        let mut any = 0u8;
        for p in 0..32 {
            any |= bad(w[p], w[p + 1]) as u8;
        }
        if any != 0 {
            break;
        }
        i += 32;
    }
    while i + 1 < n && !bad(v[i], v[i + 1]) {
        i += 1;
    }
    i
}

/// If `v` is non-decreasing returns `true`; if non-increasing, reverses it
/// and returns `true`; otherwise `false`. Random input exits within a few
/// keys.
pub(crate) fn presorted<T: Ord + Copy>(v: &mut [T]) -> bool {
    let n = v.len();
    if n < 2 {
        return true;
    }
    let up = first_descent::<T, false>(v, 0);
    if up == n - 1 {
        return true;
    }
    // Ascending only through equal keys: try non-increasing.
    if v[0] == v[up] && first_descent::<T, true>(v, up) == n - 1 {
        v.reverse();
        return true;
    }
    false
}

/// Sorts `v` ascending in place: no O(n) buffer; auxiliary memory is bounded
/// independently of n (a 4096-key tail buffer plus counters, < 200 KiB).
pub fn sort_inplace<T: RadixKey>(v: &mut [T]) {
    inplace::sort(v);
}

/// Sorts `v` ascending using an O(n) scratch buffer.
pub fn sort_fast<T: RadixKey>(v: &mut [T]) {
    lsd::sort(v);
}
