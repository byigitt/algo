//! Leaf sorting: chunks of up to the buffer size, sorted with the buffer.
//!
//! - [`quick_sort`]: stable quicksort (driftsort / glidesort style): each
//!   level partitions into the buffer, smaller-than-pivot elements from the
//!   front and the rest from the back, then moves both back in order. A
//!   pivot equal to an ancestor pivot partitions by `<=` instead, which
//!   strips all copies of a repeated value at once (few distinct keys).
//! - [`chunk_sort`]: ping-pong merges between the slice and the buffer,
//!   starting from stable 4-element networks. Every merge writes into a
//!   region disjoint from its inputs, so all of them use the four-chain
//!   [`merge_into`] kernel. Used for small partitions and as the fallback
//!   when quicksort recursion gets too deep.

use super::buf::{Hole, Mover};
use super::insertion_sort;
use super::merge::{half_split, merge_into};
use core::mem;

/// Default cap on leaf chunk length (elements).
pub const CHUNK_MAX: usize = 1 << 16;

/// Smallest buffer for which chunk sorting replaces insertion-sorted runs.
pub const CHUNK_MIN: usize = 32;

/// Partitions at or below this length use [`chunk_sort`].
const QUICK_SMALL: usize = 32;

/// Stable sort of `[v, v + n)` with the `n` buffer slots at `buf`.
///
/// # Safety
/// `v[..n]` and `buf[..n]` valid and disjoint.
pub(super) unsafe fn quick_sort<T: Copy, F: FnMut(&T, &T) -> bool, M: Mover>(v: *mut T, n: usize, buf: *mut T, is_less: &mut F) {
    let limit = 2 * (usize::BITS - n.leading_zeros());
    // SAFETY: forwarded.
    unsafe { quick::<T, F, M>(v, n, buf, None, limit, is_less) }
}

unsafe fn quick<T: Copy, F: FnMut(&T, &T) -> bool, M: Mover>(
    mut v: *mut T,
    mut n: usize,
    buf: *mut T,
    mut ancestor: Option<T>,
    mut limit: u32,
    is_less: &mut F,
) {
    // SAFETY: every partition and recursion stays inside `v[..n]`, using
    // `buf[..n]`.
    unsafe {
        loop {
            if n <= QUICK_SMALL || limit == 0 {
                return chunk_sort::<T, F, M>(v, n, buf, is_less);
            }
            limit -= 1;
            let pivot = *choose_pivot(v, n, is_less);
            if let Some(a) = ancestor
                && !is_less(&a, &pivot)
            {
                // pivot == ancestor <= everything here: drop all copies.
                let le = partition::<T, F, M, true>(v, n, buf, &pivot, is_less);
                v = v.add(le);
                n -= le;
                ancestor = None;
                continue;
            }
            let lt = partition::<T, F, M, false>(v, n, buf, &pivot, is_less);
            // Recurse into the smaller side; the right side keeps `pivot` as
            // its lower bound.
            if lt <= n - lt {
                quick::<T, F, M>(v, lt, buf, ancestor, limit, is_less);
                v = v.add(lt);
                n -= lt;
                ancestor = Some(pivot);
            } else {
                quick::<T, F, M>(v.add(lt), n - lt, buf, Some(pivot), limit, is_less);
                n = lt;
            }
        }
    }
}

/// Stable partition of `v[..n]` around `pivot` through `buf`: elements with
/// `x < pivot` (`x <= pivot` if `LE`) first. Returns their count. In copy
/// mode `v` is untouched until all comparisons are done, so an unwinding
/// comparator leaves it intact; in swap mode every step is a swap.
#[inline]
unsafe fn partition<T, F: FnMut(&T, &T) -> bool, M: Mover, const LE: bool>(
    v: *mut T,
    n: usize,
    buf: *mut T,
    pivot: &T,
    is_less: &mut F,
) -> usize {
    // SAFETY: left-goers fill buf[..lt] from the front, the others
    // buf[lt..n] from the back; `i - lt < n - lt` keeps them apart.
    unsafe {
        let end = buf.add(n);
        let mut lt = 0;
        for i in 0..n {
            let e = v.add(i);
            let left = if LE { !is_less(pivot, &*e) } else { is_less(&*e, pivot) };
            let dst = if left { buf.add(lt) } else { end.sub(1 + i - lt) };
            M::mv(e, dst, 1);
            lt += left as usize;
        }
        M::mv(buf, v, lt);
        for k in 0..n - lt {
            M::mv(end.sub(1 + k), v.add(lt + k), 1);
        }
        lt
    }
}

/// Median of three (pseudo-median of nine for long ranges) sample pointer.
#[inline]
unsafe fn choose_pivot<T, F: FnMut(&T, &T) -> bool>(v: *mut T, n: usize, is_less: &mut F) -> *mut T {
    // SAFETY: all sample offsets are < n.
    unsafe {
        let mut med3 = |a: *mut T, b: *mut T, c: *mut T| -> *mut T {
            let x = is_less(&*a, &*b);
            let y = is_less(&*a, &*c);
            if x == y {
                if is_less(&*b, &*c) == x { b } else { c }
            } else {
                a
            }
        };
        let q = n / 4;
        if n < 256 {
            med3(v.add(q), v.add(2 * q), v.add(3 * q))
        } else {
            let e = n / 8;
            let m1 = med3(v, v.add(e), v.add(2 * e));
            let m2 = med3(v.add(3 * e), v.add(4 * e), v.add(5 * e));
            let m3 = med3(v.add(6 * e), v.add(7 * e), v.add(n - 1));
            med3(m1, m2, m3)
        }
    }
}

/// Moves `src[..4]` into the holes `dst[..4]`, sorted and stable (the
/// network from Rust's driftsort `sort4_stable`). All comparisons happen
/// before the first move.
#[inline(always)]
unsafe fn sort4<T, F: FnMut(&T, &T) -> bool, M: Mover>(src: *mut T, dst: *mut T, is_less: &mut F) {
    // SAFETY: src[..4] and dst[..4] valid and disjoint (caller).
    unsafe {
        let c1 = is_less(&*src.add(1), &*src);
        let c2 = is_less(&*src.add(3), &*src.add(2));
        let a = src.add(c1 as usize);
        let b = src.add(!c1 as usize);
        let c = src.add(2 + c2 as usize);
        let d = src.add(2 + !c2 as usize);
        let c3 = is_less(&*c, &*a);
        let c4 = is_less(&*d, &*b);
        let min = if c3 { c } else { a };
        let max = if c4 { b } else { d };
        let ul = if c3 { a } else if c4 { c } else { b };
        let ur = if c4 { d } else if c3 { b } else { c };
        let c5 = is_less(&*ur, &*ul);
        let lo = if c5 { ur } else { ul };
        let hi = if c5 { ul } else { ur };
        M::mv(min, dst, 1);
        M::mv(lo, dst.add(1), 1);
        M::mv(hi, dst.add(2), 1);
        M::mv(max, dst.add(3), 1);
    }
}

/// Merges the sorted halves `src[..w]` and `src[w..2w]` into the holes
/// `dst[..2w]` from both ends at once (driftsort's bidirectional merge):
/// exactly `w` front and `w` back steps, no bounds checks. Whatever the
/// comparator returns, every read stays inside `src[..2w]`; the result is
/// only a correct merge if the cursors meet, which is returned. Copy mode
/// only: the last back step may compare against an element the front
/// already moved, which must still be readable (a swap leaves junk there).
#[inline(always)]
unsafe fn bidir_merge<T, F: FnMut(&T, &T) -> bool, M: Mover>(src: *mut T, w: usize, dst: *mut T, is_less: &mut F) -> bool {
    // SAFETY: after k < w steps `l <= src + k`, `r <= src + w + k`,
    // `lr >= src + w - 1 - k`, `rr >= src + 2w - 1 - k`; writes go to
    // dst[..w] (front) and dst[w..2w] (back).
    unsafe {
        let (mut l, mut r) = (src, src.add(w));
        let (mut lr, mut rr) = (src.add(w - 1), src.add(2 * w - 1));
        let (mut d, mut dr) = (dst, dst.add(2 * w - 1));
        for _ in 0..w {
            let take_r = is_less(&*r, &*l);
            M::mv(if take_r { r } else { l }, d, 1);
            r = r.add(take_r as usize);
            l = l.add(!take_r as usize);
            d = d.add(1);
            let take_l = is_less(&*rr, &*lr);
            M::mv(if take_l { lr } else { rr }, dr, 1);
            lr = lr.wrapping_sub(take_l as usize);
            rr = rr.wrapping_sub(!take_l as usize);
            dr = dr.wrapping_sub(1);
        }
        l == lr.wrapping_add(1) && r == rr.wrapping_add(1)
    }
}

/// Sorts `[v, v + n)` using the `n` buffer slots at `buf` (holes under `M`).
///
/// # Safety
/// `v[..n]` and `buf[..n]` valid and disjoint.
pub(super) unsafe fn chunk_sort<T, F: FnMut(&T, &T) -> bool, M: Mover>(v: *mut T, n: usize, buf: *mut T, is_less: &mut F) {
    // SAFETY: every move goes between `v[..n]` and `buf[..n]` within the
    // same aligned block; see the unwind argument at `g`.
    unsafe {
        // Base: sorted groups of 4 moved into buf.
        let full = n & !3;
        let mut p = 0;
        while p < full {
            sort4::<T, F, M>(v.add(p), buf.add(p), is_less);
            p += 4;
        }
        if p < n {
            M::mv(v.add(p), buf.add(p), n - p);
            insertion_sort(buf.add(p), n - p, 1, is_less);
        }
        // Unwind policy, set per level. Copy mode never destroys a level's
        // source, so: source `buf` -> refill `v` from it (it is a
        // permutation: levels only permute inside aligned blocks); source
        // `v` -> leave `v` alone. Swap mode only ever swaps, so either
        // choice leaves a permutation.
        let mut g = Hole::<T, M>::new(buf, v, 0);
        let (mut src, mut dst) = (buf, v);
        let mut w = 4;
        while w < n {
            g.len = if src == buf { n } else { 0 };
            let mut p = 0;
            while p < n {
                let l = w.min(n - p);
                let r = w.min(n - p - l);
                let (a, b) = (src.add(p), src.add(p + l));
                if r == 0 {
                    M::mv(a, dst.add(p), l);
                } else if r == w && w < 32 && !M::SWAP {
                    if !bidir_merge::<T, F, M>(a, w, dst.add(p), is_less) {
                        // Not a total order: redo from the intact source.
                        merge_into::<T, F, M>(a, l, b, r, dst.add(p), (l, r), is_less);
                    }
                } else {
                    let split = half_split(a, l, b, r, is_less);
                    merge_into::<T, F, M>(a, l, b, r, dst.add(p), split, is_less);
                }
                p += l + r;
            }
            mem::swap(&mut src, &mut dst);
            w *= 2;
        }
        if src == v {
            mem::forget(g);
        } else {
            // Dropping `g` moves the sorted chunk from `buf` to `v`.
            g.len = n;
        }
    }
}
