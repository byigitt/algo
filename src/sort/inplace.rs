//! In-place MSD radix sorts.
//!
//! [`dmsd`] (the tuned engine) is an MSD radix sort on digits of
//! `key - min` (range-compacted) whose width adapts to the bucket length:
//! about log2(len / target) bits, at most `wmax`, so each level splits a
//! bucket into pieces of about `target` keys. Pieces of at most `tail` keys
//! are finished by the diverting LSD through one fixed `tail`-key buffer;
//! pieces of at most `cut` keys go to `sort_unstable`.
//!
//! Auxiliary memory, independent of n: three `u32` per bucket per live level
//! (3 KiB per level at 8-bit digits; a level above `tail` keys consumes at
//! least 3 bits of the range, so at most 21 levels), the tail buffer
//! (16 KiB for u32, 32 KiB for u64) with its DLSD counters (<= 8 KiB), and
//! counting sort of ranges below `COUNT_RANGE` (<= 80 KiB, four lanes).
//!
//! [`afs`] is the classic byte-wise American flag sort (baseline variant).
//! Per recursion level: one histogram pass (four interleaved count arrays so
//! repeated digits do not serialize on store-to-load forwarding), then an
//! in-place permutation, then recursion into each bucket. Bytes that are
//! constant across the whole input are skipped up front (`diff_mask`), and
//! bytes constant within a bucket are skipped when the histogram has a single
//! non-empty bucket. Buckets of at most `CUT` elements go to `sort_unstable`.
//!
//! Permutations:
//! - `Perm::Cycle`: classic cycle leader (one dependent chain of swaps).
//! - `Perm::Ska`: ska_sort rounds — walk every unfinished bucket, swapping
//!   each element straight to its target head, unrolled four at a time; the
//!   four swaps are independent, so the core overlaps their latencies.

use super::lsd::{Scratch, dlsd_rec};
use super::{RadixKey, adapt, byte, diff_mask, top_byte_below};

/// Permutation strategy (bench knob).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Perm {
    Cycle,
    Ska,
}

/// Default bucket size at or below which `sort_unstable` takes over.
pub const CUT: usize = 128;

/// Ranges below this many values are counting-sorted (<= 80 KiB of counters).
pub const COUNT_RANGE: usize = 1 << 12;

/// The tuned in-place sort: presorted scan, heavy-key path, then the
/// adaptive-width MSD radix sort [`dmsd`] with the fixed tail buffer.
pub fn sort<T: RadixKey>(v: &mut [T]) {
    if v.len() <= DCUT {
        v.sort_unstable();
        return;
    }
    if v.len() > u32::MAX as usize {
        // `dmsd` counts in u32; the byte-wise sort counts in usize.
        afs(v, Perm::Ska, CUT);
        return;
    }
    let p = Params::default();
    // Light keys left by the heavy path are mostly a skewed tail (Zipf),
    // where MSD digits peel only a few bits per pass: ipnsort sorts a
    // minority remainder faster.
    let n = v.len();
    let rest = |r: &mut [T]| if r.len() * REST_RADIX_DIV >= n { dmsd(r, p) } else { r.sort_unstable() };
    if super::presorted(v) || adapt::heavy(v, rest) {
        return;
    }
    dmsd(v, p);
}

/// Byte-wise American flag sort with dense-range counting (no presorted /
/// heavy checks): the 8-bit baseline variant.
pub fn afs<T: RadixKey>(v: &mut [T], perm: Perm, cut: usize) {
    if v.len() <= cut {
        v.sort_unstable();
        return;
    }
    let diff = diff_mask(v);
    let Some(shift) = top_byte_below(diff, 64) else { return };
    // Keys agree outside `diff`: they lie in [base, base + diff].
    let base = v[0].wide() & !diff;
    if adapt::counting(v, base, base + diff, COUNT_RANGE) {
        return;
    }
    msd(v, diff, shift, perm, cut);
}

/// Byte histogram with four interleaved count arrays.
#[inline]
pub(super) fn histogram<T: RadixKey>(v: &[T], shift: u32) -> [usize; 256] {
    let mut out = [0usize; 256];
    if v.len() > u32::MAX as usize {
        for &x in v {
            out[byte(x, shift)] += 1;
        }
        return out;
    }
    let mut c = [[0u32; 256]; 4];
    let (chunks, chunks_rest) = v.as_chunks::<4>();
    for q in chunks {
        c[0][byte(q[0], shift)] += 1;
        c[1][byte(q[1], shift)] += 1;
        c[2][byte(q[2], shift)] += 1;
        c[3][byte(q[3], shift)] += 1;
    }
    for &x in chunks_rest {
        c[0][byte(x, shift)] += 1;
    }
    for (b, o) in out.iter_mut().enumerate() {
        *o = (c[0][b] + c[1][b] + c[2][b] + c[3][b]) as usize;
    }
    out
}

fn msd<T: RadixKey>(v: &mut [T], diff: u64, mut shift: u32, perm: Perm, cut: usize) {
    let n = v.len();
    let counts = loop {
        let c = histogram(v, shift);
        if c[byte(v[0], shift)] != n {
            break c;
        }
        match top_byte_below(diff, shift) {
            Some(s) => shift = s,
            None => return,
        }
    };
    let mut heads = [0usize; 256];
    let mut ends = [0usize; 256];
    let mut sum = 0;
    for b in 0..256 {
        heads[b] = sum;
        sum += counts[b];
        ends[b] = sum;
    }
    match perm {
        Perm::Cycle => permute_cycle(v, &mut heads, &ends, shift),
        Perm::Ska => permute_ska(v, &mut heads, &ends, shift),
    }
    let Some(next) = top_byte_below(diff, shift) else { return };
    let mut start = 0;
    for &end in &ends {
        let s = &mut v[start..end];
        start = end;
        if s.len() <= cut {
            if s.len() > 1 {
                s.sort_unstable();
            }
        } else {
            msd(s, diff, next, perm, cut);
        }
    }
}

fn permute_cycle<T: RadixKey>(v: &mut [T], heads: &mut [usize; 256], ends: &[usize; 256], shift: u32) {
    // The last non-empty bucket is complete once all others are.
    for b in 0..255 {
        while heads[b] < ends[b] {
            let mut x = v[heads[b]];
            let mut d = byte(x, shift);
            while d != b {
                let h = heads[d];
                heads[d] = h + 1;
                std::mem::swap(&mut x, &mut v[h]);
                d = byte(x, shift);
            }
            v[heads[b]] = x;
            heads[b] += 1;
        }
    }
}

fn permute_ska<T: RadixKey>(v: &mut [T], heads: &mut [usize; 256], ends: &[usize; 256], shift: u32) {
    let mut rem = [0u8; 256];
    let mut r = 0;
    for b in 0..256 {
        if heads[b] < ends[b] {
            rem[r] = b as u8;
            r += 1;
        }
    }
    while r > 1 {
        for &b in &rem[..r] {
            let b = b as usize;
            let end = ends[b];
            let mut it = heads[b];
            // Digits of v[it..it + 4] can be read before the swaps: a swap
            // target is either another bucket's head (outside this bucket)
            // or heads[b] <= it + j, so v[it + k] for k > j is never touched.
            while it + 4 <= end {
                let d0 = byte(v[it], shift);
                let d1 = byte(v[it + 1], shift);
                let d2 = byte(v[it + 2], shift);
                let d3 = byte(v[it + 3], shift);
                let h0 = heads[d0];
                heads[d0] = h0 + 1;
                v.swap(it, h0);
                let h1 = heads[d1];
                heads[d1] = h1 + 1;
                v.swap(it + 1, h1);
                let h2 = heads[d2];
                heads[d2] = h2 + 1;
                v.swap(it + 2, h2);
                let h3 = heads[d3];
                heads[d3] = h3 + 1;
                v.swap(it + 3, h3);
                it += 4;
            }
            while it < end {
                let d = byte(v[it], shift);
                let h = heads[d];
                heads[d] = h + 1;
                v.swap(it, h);
                it += 1;
            }
        }
        let mut w = 0;
        for i in 0..r {
            let b = rem[i] as usize;
            if heads[b] < ends[b] {
                rem[w] = rem[i];
                w += 1;
            }
        }
        r = w;
    }
}

// ---------------------------------------------------------------------------
// Diverting MSD with adaptive digit width.

/// At or below this length `sort` calls `sort_unstable`.
pub const DCUT: usize = 32;
/// Light-key remainders of the heavy path shorter than n / REST_RADIX_DIV go
/// to `sort_unstable`.
pub const REST_RADIX_DIV: usize = 4;
/// Fixed tail buffer, in keys (16 KiB for u32, 32 KiB for u64).
pub const TAIL: usize = 4096;

/// Tuning knobs of [`dmsd`].
#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// Widest digit, in bits.
    pub wmax: u32,
    /// Bucket size each level aims for (digit width ~ log2(len / target)).
    pub target: usize,
    /// Length at or below which `sort_unstable` takes over.
    pub cut: usize,
    /// Permutation.
    pub perm: Perm,
    /// Buckets of at most this many keys are finished by the diverting LSD
    /// through a fixed buffer of `tail` keys (0: no buffer, pure in place).
    pub tail: usize,
}

impl Default for Params {
    fn default() -> Self {
        Self { wmax: 8, target: 1024, cut: 64, perm: Perm::Ska, tail: TAIL }
    }
}

/// In-place MSD radix sort with adaptive digit width (see the module docs).
pub fn dmsd<T: RadixKey>(v: &mut [T], p: Params) {
    let mut s = Vec::new();
    let mut tail = Tail { buf: vec![T::default(); p.tail.min(v.len())], scratch: Scratch::default() };
    dmsd_rec(v, &mut s, &p, &mut tail);
}

/// Fixed-size buffer for the LSD finish of small buckets.
struct Tail<T> {
    buf: Vec<T>,
    scratch: Scratch,
}

fn dmsd_rec<T: RadixKey>(v: &mut [T], s: &mut Vec<u32>, p: &Params, tail: &mut Tail<T>) {
    let n = v.len();
    if n <= p.cut {
        v.sort_unstable();
        return;
    }
    if n <= tail.buf.len() {
        dlsd_rec(v, &mut tail.buf[..n], false, &mut tail.scratch);
        return;
    }
    let (min, max, lo) = super::lsd::min_max(v);
    if min == max {
        return;
    }
    let range = max - min;
    if range < COUNT_RANGE as u64 && adapt::counting(v, min, max, COUNT_RANGE) {
        return;
    }
    // Keys agree on their `lo` low bits: digits stop there.
    let top = 64 - range.leading_zeros();
    let want = usize::BITS - (n / p.target.max(1)).leading_zeros();
    let w = want.clamp(1, p.wmax).min(top - lo);
    let shift = top - w;
    let r = 1usize << w;
    let mask = (r - 1) as u64;
    let base = s.len();
    s.resize(base + 3 * r, 0);
    {
        let (heads, rest) = s[base..].split_at_mut(r);
        let (ends, rem) = rest.split_at_mut(r);
        let dig = |x: T| ((x.wide().wrapping_sub(min) >> shift) & mask) as usize;
        // Two counter lanes (the second borrows `ends`).
        let (q, q_rest) = v.as_chunks::<2>();
        for c in q {
            heads[dig(c[0])] += 1;
            ends[dig(c[1])] += 1;
        }
        for &x in q_rest {
            heads[dig(x)] += 1;
        }
        let mut sum = 0u32;
        for (h, e) in heads.iter_mut().zip(ends.iter_mut()) {
            let c = *h + *e;
            *h = sum;
            sum += c;
            *e = sum;
        }
        match p.perm {
            Perm::Cycle => permute_cycle_w(v, heads, ends, dig),
            Perm::Ska => permute_ska_w(v, heads, ends, rem, dig),
        }
    }
    if shift > lo {
        let mut start = 0;
        for b in 0..r {
            let end = s[base + r + b] as usize;
            if end - start > 1 {
                dmsd_rec(&mut v[start..end], s, p, tail);
            }
            start = end;
        }
    }
    s.truncate(base);
}

/// Cycle-leader permutation over `heads.len()` buckets (`ends` inclusive).
fn permute_cycle_w<T: RadixKey>(v: &mut [T], heads: &mut [u32], ends: &[u32], dig: impl Fn(T) -> usize) {
    let r = heads.len();
    for b in 0..r - 1 {
        while heads[b] < ends[b] {
            let mut x = v[heads[b] as usize];
            let mut d = dig(x);
            while d != b {
                let h = heads[d] as usize;
                heads[d] += 1;
                std::mem::swap(&mut x, &mut v[h]);
                d = dig(x);
            }
            v[heads[b] as usize] = x;
            heads[b] += 1;
        }
    }
}

/// ska_sort rounds over `heads.len()` buckets; `rem` is scratch of the same
/// length for the list of unfinished buckets.
fn permute_ska_w<T: RadixKey>(
    v: &mut [T],
    heads: &mut [u32],
    ends: &[u32],
    rem: &mut [u32],
    dig: impl Fn(T) -> usize,
) {
    let mut k = 0;
    for b in 0..heads.len() {
        if heads[b] < ends[b] {
            rem[k] = b as u32;
            k += 1;
        }
    }
    while k > 1 {
        for &b in &rem[..k] {
            let b = b as usize;
            let end = ends[b] as usize;
            let mut it = heads[b] as usize;
            // As in `permute_ska`: the four digits can be read up front.
            while it + 4 <= end {
                let d0 = dig(v[it]);
                let d1 = dig(v[it + 1]);
                let d2 = dig(v[it + 2]);
                let d3 = dig(v[it + 3]);
                let h0 = heads[d0] as usize;
                heads[d0] += 1;
                v.swap(it, h0);
                let h1 = heads[d1] as usize;
                heads[d1] += 1;
                v.swap(it + 1, h1);
                let h2 = heads[d2] as usize;
                heads[d2] += 1;
                v.swap(it + 2, h2);
                let h3 = heads[d3] as usize;
                heads[d3] += 1;
                v.swap(it + 3, h3);
                it += 4;
            }
            while it < end {
                let d = dig(v[it]);
                let h = heads[d] as usize;
                heads[d] += 1;
                v.swap(it, h);
                it += 1;
            }
        }
        let mut w = 0;
        let mut i = 0;
        while i < k {
            let b = rem[i] as usize;
            if heads[b] < ends[b] {
                rem[w] = b as u32;
                w += 1;
            }
            i += 1;
        }
        k = w;
    }
}
