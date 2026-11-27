//! Set operations on strictly increasing `&[u32]` slices, writing into a
//! caller-provided output and returning the output length, plus in-place
//! deduplication of a non-strictly sorted slice.
//!
//! Preconditions: set inputs are strictly increasing; `dedup_sorted` input is
//! non-decreasing. Violating them gives unspecified (but memory-safe) output.
//!
//! Output capacity (asserted by every variant):
//! - `intersect*`: `out.len() >= min(a.len(), b.len())`,
//! - `union*`: `out.len() >= a.len() + b.len()`,
//! - `difference*`: `out.len() >= a.len()`.
//!
//! SIMD kernels write whole vectors, so `out[count..]` is unspecified.
//!
//! Variants (see `docs/results/sets.md` for measurements):
//! - scalar baselines: branchy merge, branchless merge, galloping
//!   (exponential search of each element of the smaller set in the larger);
//! - [`neon`] (aarch64): Schlegel/Lemire all-pairs block compare with
//!   table-shuffle compaction, SIMD galloping (Lemire–Boytsov–Kurz), a
//!   bitonic merge network with fused dedup for union, block-skip copy for
//!   skewed union/difference, two-stream interleaving, and vector dedup;
//! - AVX2 (x86_64): 8×8 block compares, 16-value probes, bitonic union and
//!   in-place vector dedup, with a common lane-permutation table;
//! - [`intersect`], [`intersect_count`], [`union`], [`difference`],
//!   [`dedup_sorted`]: the fastest variant for the target and size ratio.

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "aarch64")]
pub mod neon;

#[cfg(test)]
mod tests;

/// Size ratio (larger / smaller) from which scalar galloping beats the
/// branchless merge (portable dispatch). Measured on M4 with the scalar
/// kernels (crossovers at 4–8 for all three ops); see `docs/results/sets.md`.
pub const GALLOP_RATIO: usize = 8;

#[inline]
fn check_intersect(a: &[u32], b: &[u32], out: &[u32]) {
    assert!(out.len() >= a.len().min(b.len()), "out shorter than min(a, b)");
}

#[inline]
fn check_union(a: &[u32], b: &[u32], out: &[u32]) {
    assert!(out.len() >= a.len() + b.len(), "out shorter than a + b");
}

#[inline]
fn check_difference(a: &[u32], out: &[u32]) {
    assert!(out.len() >= a.len(), "out shorter than a");
}

/// Returns `(smaller, larger)`.
#[inline]
fn by_len<'a>(a: &'a [u32], b: &'a [u32]) -> (&'a [u32], &'a [u32]) {
    if a.len() <= b.len() { (a, b) } else { (b, a) }
}

/// Whether the size ratio is skewed enough for galloping.
#[inline]
fn skewed(small: usize, large: usize, ratio: usize) -> bool {
    small.saturating_mul(ratio) <= large
}

/// First index `q >= from` with `s[q] >= x` (or `s.len()`): exponential
/// probe from `from`, then binary search inside the bracket.
#[inline]
pub fn gallop(s: &[u32], from: usize, x: u32) -> usize {
    let n = s.len();
    if from >= n || s[from] >= x {
        return from;
    }
    // Invariant: s[lo] < x.
    let mut lo = from;
    let mut step = 1;
    loop {
        let hi = lo + step;
        if hi >= n {
            return lo + 1 + s[lo + 1..].partition_point(|&v| v < x);
        }
        if s[hi] >= x {
            return lo + 1 + s[lo + 1..hi].partition_point(|&v| v < x);
        }
        lo = hi;
        step *= 2;
    }
}

// ---------------------------------------------------------------- intersect

/// Baseline: textbook three-way branchy merge.
pub fn intersect_branchy(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_intersect(a, b, out);
    intersect_branchy_from(a, b, out, 0, 0, 0)
}

/// Branchy merge continuing from `(i, j)` with `k` values already in `out`.
/// Shared tail of the SIMD kernels (bounds-checked writes).
pub(crate) fn intersect_branchy_from(
    a: &[u32],
    b: &[u32],
    out: &mut [u32],
    mut i: usize,
    mut j: usize,
    mut k: usize,
) -> usize {
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        if x < y {
            i += 1;
        } else if y < x {
            j += 1;
        } else {
            out[k] = x;
            k += 1;
            i += 1;
            j += 1;
        }
    }
    k
}

/// Baseline: branchless merge (unconditional store, `k += x == y`).
pub fn intersect_branchless(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_intersect(a, b, out);
    let (na, nb) = (a.len(), b.len());
    let (mut i, mut j, mut k) = (0, 0, 0);
    while i < na && j < nb {
        // SAFETY: i < na, j < nb. Every increment of k also increments i and
        // j, so k <= min(i, j) < min(na, nb) <= out.len().
        unsafe {
            let x = *a.get_unchecked(i);
            let y = *b.get_unchecked(j);
            *out.get_unchecked_mut(k) = x;
            k += usize::from(x == y);
            i += usize::from(x <= y);
            j += usize::from(y <= x);
        }
    }
    k
}

/// Baseline: gallop each element of the smaller set through the larger one.
pub fn intersect_gallop(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_intersect(a, b, out);
    let (s, l) = by_len(a, b);
    intersect_gallop_from(s, l, out, 0, 0, 0)
}

/// Galloping from `s[idx..]` / `l[p..]` with `k` values already in `out`.
pub(crate) fn intersect_gallop_from(
    s: &[u32],
    l: &[u32],
    out: &mut [u32],
    idx: usize,
    mut p: usize,
    mut k: usize,
) -> usize {
    for &x in &s[idx..] {
        p = gallop(l, p, x);
        if p == l.len() {
            break;
        }
        out[k] = x;
        k += usize::from(l[p] == x);
    }
    k
}

/// Baseline: branchless merge counting matches.
pub fn intersect_count_scalar(a: &[u32], b: &[u32]) -> usize {
    intersect_count_from(a, b, 0, 0)
}

pub(crate) fn intersect_count_from(a: &[u32], b: &[u32], mut i: usize, mut j: usize) -> usize {
    let mut k = 0;
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        k += usize::from(x == y);
        i += usize::from(x <= y);
        j += usize::from(y <= x);
    }
    k
}

/// Baseline: galloping count.
pub fn intersect_count_gallop(a: &[u32], b: &[u32]) -> usize {
    let (s, l) = by_len(a, b);
    let (mut p, mut k) = (0, 0);
    for &x in s {
        p = gallop(l, p, x);
        if p == l.len() {
            break;
        }
        k += usize::from(l[p] == x);
    }
    k
}

// -------------------------------------------------------------------- union

/// Baseline: branchy merge.
pub fn union_branchy(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_union(a, b, out);
    let (mut i, mut j, mut k) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        if x < y {
            out[k] = x;
            i += 1;
        } else if y < x {
            out[k] = y;
            j += 1;
        } else {
            out[k] = x;
            i += 1;
            j += 1;
        }
        k += 1;
    }
    k = copy_rest(&a[i..], out, k);
    copy_rest(&b[j..], out, k)
}

#[inline]
fn copy_rest(src: &[u32], out: &mut [u32], k: usize) -> usize {
    out[k..k + src.len()].copy_from_slice(src);
    k + src.len()
}

/// Baseline: branchless merge (`out[k] = min`, advance both on ties).
pub fn union_branchless(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_union(a, b, out);
    let (na, nb) = (a.len(), b.len());
    let (mut i, mut j, mut k) = (0, 0, 0);
    while i < na && j < nb {
        // SAFETY: i < na, j < nb, and each step advances i or j, so
        // k <= i + j < na + nb <= out.len().
        unsafe {
            let x = *a.get_unchecked(i);
            let y = *b.get_unchecked(j);
            *out.get_unchecked_mut(k) = x.min(y);
            k += 1;
            i += usize::from(x <= y);
            j += usize::from(y <= x);
        }
    }
    k = copy_rest(&a[i..], out, k);
    copy_rest(&b[j..], out, k)
}

/// Baseline: gallop the smaller set through the larger, copying the runs of
/// the larger set between consecutive elements with `copy_from_slice`.
pub fn union_gallop(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_union(a, b, out);
    let (s, l) = by_len(a, b);
    let (mut p, mut k) = (0, 0);
    for &x in s {
        let q = gallop(l, p, x);
        k = copy_rest(&l[p..q], out, k);
        out[k] = x;
        k += 1;
        p = q + usize::from(q < l.len() && l[q] == x);
    }
    copy_rest(&l[p..], out, k)
}

/// Sorted merge with dedup of `x` and `y` into `out[k..]`, where `last` is
/// the last value already written (`u64::MAX` if none). Shared SIMD tail.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn union_tail(x: &[u32], y: &[u32], out: &mut [u32], mut k: usize, mut last: u64) -> usize {
    let (mut i, mut j) = (0, 0);
    while i < x.len() && j < y.len() {
        let (u, v) = (x[i], y[j]);
        let m = u.min(v);
        if u64::from(m) != last {
            out[k] = m;
            k += 1;
            last = u64::from(m);
        }
        i += usize::from(u <= v);
        j += usize::from(v <= u);
    }
    let rest = if i < x.len() { &x[i..] } else { &y[j..] };
    let skip = usize::from(rest.first().is_some_and(|&v| u64::from(v) == last));
    copy_rest(&rest[skip..], out, k)
}

// --------------------------------------------------------------- difference

/// Baseline: branchy merge emitting `a \ b`.
pub fn difference_branchy(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_difference(a, out);
    difference_tail(a, b, out, 0, 0, 0, 0)
}

/// Branchy `a[i..] \ b[j..]` into `out[k..]`, where bit `t` of `skip` marks
/// `a[i + t]` (t < 8) as already matched by an earlier `b` element.
pub(crate) fn difference_tail(
    a: &[u32],
    b: &[u32],
    out: &mut [u32],
    i0: usize,
    mut j: usize,
    mut k: usize,
    skip: u32,
) -> usize {
    let mut i = i0;
    let kept = |i: usize| i - i0 >= 8 || (skip >> (i - i0)) & 1 == 0;
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        if x < y {
            if kept(i) {
                out[k] = x;
                k += 1;
            }
            i += 1;
        } else if y < x {
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
    while i < a.len() && i - i0 < 8 {
        if kept(i) {
            out[k] = a[i];
            k += 1;
        }
        i += 1;
    }
    copy_rest(&a[i..], out, k)
}

/// Baseline: branchless merge (`out[k] = x; k += x < y`).
pub fn difference_branchless(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_difference(a, out);
    let (na, nb) = (a.len(), b.len());
    let (mut i, mut j, mut k) = (0, 0, 0);
    while i < na && j < nb {
        // SAFETY: i < na, j < nb; k only grows when i does, so k <= i < na
        // <= out.len().
        unsafe {
            let x = *a.get_unchecked(i);
            let y = *b.get_unchecked(j);
            *out.get_unchecked_mut(k) = x;
            k += usize::from(x < y);
            i += usize::from(x <= y);
            j += usize::from(y <= x);
        }
    }
    copy_rest(&a[i..], out, k)
}

/// Baseline: galloping difference. Small `a`: gallop each `a` element in
/// `b`. Small `b`: gallop each `b` element in `a` and copy the runs between.
pub fn difference_gallop(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    check_difference(a, out);
    if a.len() <= b.len() {
        difference_gallop_small_from(a, b, out, 0, 0, 0)
    } else {
        let (mut p, mut k) = (0, 0);
        for &y in b {
            let q = gallop(a, p, y);
            k = copy_rest(&a[p..q], out, k);
            p = q + usize::from(q < a.len() && a[q] == y);
        }
        copy_rest(&a[p..], out, k)
    }
}

/// Gallops `a[idx..]` through `b[p..]`, keeping absent elements, with `k`
/// values already in `out`.
pub(crate) fn difference_gallop_small_from(
    a: &[u32],
    b: &[u32],
    out: &mut [u32],
    idx: usize,
    mut p: usize,
    mut k: usize,
) -> usize {
    for (t, &x) in a[idx..].iter().enumerate() {
        p = gallop(b, p, x);
        if p == b.len() {
            return copy_rest(&a[idx + t..], out, k);
        }
        out[k] = x;
        k += usize::from(b[p] != x);
    }
    k
}

// -------------------------------------------------------------------- dedup

/// Baseline: branchy in-place dedup of a sorted slice; returns the new length.
pub fn dedup_branchy(d: &mut [u32]) -> usize {
    if d.is_empty() {
        return 0;
    }
    let mut w = 1;
    for r in 1..d.len() {
        if d[r] != d[w - 1] {
            d[w] = d[r];
            w += 1;
        }
    }
    w
}

/// Baseline: branchless in-place dedup (`d[w] = v; w += v != last`).
pub fn dedup_branchless(d: &mut [u32]) -> usize {
    match d.first() {
        None => 0,
        Some(&first) => dedup_branchless_from(d, 1, 1, u64::from(first)),
    }
}

/// Branchless dedup of `d[r..]` into `d[w..]` (`w <= r`), where `last` is the
/// value preceding `d[r]` in the input (`u64::MAX` if none).
pub(crate) fn dedup_branchless_from(d: &mut [u32], r: usize, mut w: usize, mut last: u64) -> usize {
    for r in r..d.len() {
        let v = d[r];
        d[w] = v;
        w += usize::from(u64::from(v) != last);
        last = u64::from(v);
    }
    w
}

// ----------------------------------------------------------------- dispatch

/// `a ∩ b` into `out`; returns the count.
pub fn intersect(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected above.
        return unsafe { avx2::intersect(a, b, out) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        neon::intersect(a, b, out)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let (s, l) = by_len(a, b);
        if skewed(s.len(), l.len(), GALLOP_RATIO) {
            intersect_gallop(a, b, out)
        } else {
            intersect_branchless(a, b, out)
        }
    }
}

/// `|a ∩ b|`.
pub fn intersect_count(a: &[u32], b: &[u32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected above.
        return unsafe { avx2::count(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        neon::intersect_count(a, b)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let (s, l) = by_len(a, b);
        if skewed(s.len(), l.len(), GALLOP_RATIO) {
            intersect_count_gallop(a, b)
        } else {
            intersect_count_scalar(a, b)
        }
    }
}

/// `a ∪ b` (deduplicated, sorted) into `out`; returns the count.
pub fn union(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected above.
        return unsafe { avx2::dispatch_union(a, b, out) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        neon::union(a, b, out)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let (s, l) = by_len(a, b);
        if skewed(s.len(), l.len(), GALLOP_RATIO) {
            union_gallop(a, b, out)
        } else {
            union_branchless(a, b, out)
        }
    }
}

/// `a \ b` into `out`; returns the count.
pub fn difference(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected above.
        return unsafe { avx2::dispatch_difference(a, b, out) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        neon::difference(a, b, out)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let (s, l) = by_len(a, b);
        if skewed(s.len(), l.len(), GALLOP_RATIO) {
            difference_gallop(a, b, out)
        } else {
            difference_branchless(a, b, out)
        }
    }
}

/// In-place dedup of a non-decreasing slice; returns the new length
/// (`d[..len]` holds the distinct values, `d[len..]` is unspecified).
pub fn dedup_sorted(d: &mut [u32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected above.
        return unsafe { avx2::dedup(d) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        neon::dedup(d)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dedup_branchless(d)
    }
}
