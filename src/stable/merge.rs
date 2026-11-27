//! Stable merging of two adjacent sorted runs with bounded workspace.
//!
//! [`merge`] picks, per call (after galloping trims of the already-placed
//! prefix of A and suffix of B):
//! 1. a buffered branchless merge if the shorter run fits a buffer;
//! 2. a rotation "insertion" merge if one run is tiny relative to the other;
//! 3. a block merge (blocks of the buffer size, ordered by their first
//!    element, then a sequence of local merges) if the block count fits the
//!    tag array;
//! 4. otherwise a rotation split (Hwang–Lin / SymMerge style) into two
//!    smaller merges.
//!
//! All functions take raw pointers: the internal buffer lives in the same
//! slice as the runs. Callers guarantee that `[v, v + len)` is valid, that
//! both runs are sorted by `is_less`, and that the buffers in [`Ctx`] are
//! disjoint from `[v, v + len)`.

use super::buf::{CopyMove, Ctx, Hole, Mover, SwapMove};
use core::{mem, ptr, slice};

/// Largest supported tag array (block count of one block merge).
pub const TAG_CAP_MAX: usize = 1024;
const PLACED: u16 = 1 << 15;

const _: () = assert!(TAG_CAP_MAX < PLACED as usize);

/// Kernel ids for the test-only call counters.
pub(super) const K_COPY: usize = 0;
pub(super) const K_SWAP: usize = 1;
pub(super) const K_SMALL: usize = 2;
pub(super) const K_BLOCK: usize = 3; // + 1 for the swap buffer
pub(super) const K_SPLIT: usize = 5;

/// Per-kernel call counters (tests check that every kernel is exercised).
#[cfg(test)]
pub(super) static HITS: [core::sync::atomic::AtomicUsize; 6] = [const { core::sync::atomic::AtomicUsize::new(0) }; 6];

#[inline(always)]
fn hit(_k: usize) {
    #[cfg(test)]
    HITS[_k].fetch_add(1, core::sync::atomic::Ordering::Relaxed);
}

/// First index in `[0, n)` where the monotone predicate (false… true…) holds,
/// galloping from the left. Returns `n` if it never holds.
#[inline]
unsafe fn gallop_left<T>(s: *const T, n: usize, mut pred: impl FnMut(&T) -> bool) -> usize {
    let mut lo = 0;
    let mut step = 1;
    let mut hi = n;
    // SAFETY: every probe index is < n.
    unsafe {
        while lo + step <= n {
            let probe = lo + step - 1;
            if pred(&*s.add(probe)) {
                hi = probe;
                break;
            }
            lo = probe + 1;
            step *= 2;
        }
        binary(s, lo, hi, pred)
    }
}

/// Like [`gallop_left`] but galloping from the right end.
#[inline]
unsafe fn gallop_right<T>(s: *const T, n: usize, mut pred: impl FnMut(&T) -> bool) -> usize {
    let mut hi = n;
    let mut lo = 0;
    let mut step = 1;
    // SAFETY: every probe index is < n.
    unsafe {
        while step <= hi {
            let probe = hi - step;
            if !pred(&*s.add(probe)) {
                lo = probe + 1;
                break;
            }
            hi = probe;
            step *= 2;
        }
        binary(s, lo, hi, pred)
    }
}

/// First index in `[lo, hi)` where `pred` holds (monotone), else `hi`.
#[inline]
unsafe fn binary<T>(s: *const T, mut lo: usize, mut hi: usize, mut pred: impl FnMut(&T) -> bool) -> usize {
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        // SAFETY: lo <= mid < hi, within the caller's range.
        if pred(unsafe { &*s.add(mid) }) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Swaps the adjacent ranges `[p, p + l)` and `[p + l, p + l + r)`.
/// Uses the external scratch when the shorter side fits, else `core`'s
/// rotation. Calls no user code, so it cannot unwind.
#[inline]
pub(super) unsafe fn rotate<T>(p: *mut T, l: usize, r: usize, ctx: &Ctx<T>) {
    if l == 0 || r == 0 {
        return;
    }
    // SAFETY: `[p, p + l + r)` is valid (caller); the scratch holds
    // `copy_cap` elements and is disjoint from it.
    unsafe {
        if l <= r && l <= ctx.copy_cap {
            ptr::copy_nonoverlapping(p, ctx.copy, l);
            ptr::copy(p.add(l), p, r);
            ptr::copy_nonoverlapping(ctx.copy, p.add(r), l);
        } else if r <= ctx.copy_cap {
            ptr::copy_nonoverlapping(p.add(l), ctx.copy, r);
            ptr::copy(p, p.add(r), l);
            ptr::copy_nonoverlapping(ctx.copy, p, r);
        } else {
            slice::from_raw_parts_mut(p, l + r).rotate_left(l);
        }
    }
}

/// Stable merge of `[v, v + mid)` and `[v + mid, v + len)`.
///
/// # Safety
/// See the module docs.
pub(super) unsafe fn merge<T, F: FnMut(&T, &T) -> bool>(
    mut v: *mut T,
    mut len: usize,
    mut mid: usize,
    ctx: &Ctx<T>,
    is_less: &mut F,
) {
    // SAFETY (whole body): every offset stays inside `[v, v + len)`, which
    // only shrinks; buffers are disjoint from it (caller contract).
    unsafe {
        loop {
            if mid == 0 || mid >= len || !is_less(&*v.add(mid), &*v.add(mid - 1)) {
                return;
            }
            // A elements <= B[0] are already in place.
            let b0 = v.add(mid);
            let start = gallop_left(v, mid, |x| is_less(&*b0, x));
            v = v.add(start);
            len -= start;
            mid -= start;
            // B elements >= A[last] are already in place.
            let alast = v.add(mid - 1);
            len = mid + gallop_right(v.add(mid), len - mid, |x| !is_less(x, &*alast));

            let (la, lb) = (mid, len - mid);
            if is_less(&*v.add(len - 1), &*v) {
                // All of B precedes all of A (descending runs with ties,
                // or runs fed in reverse order): the merge is a rotation.
                return rotate(v, la, lb, ctx);
            }
            let small = la.min(lb);
            if small <= ctx.copy_cap {
                hit(K_COPY);
                return merge_buf::<T, F, CopyMove>(v, len, mid, ctx.copy, is_less);
            }
            if small <= ctx.swap_cap {
                hit(K_SWAP);
                return merge_buf::<T, F, SwapMove>(v, len, mid, ctx.swap, is_less);
            }
            if len <= 16 {
                return super::insertion_sort(v, len, mid, is_less);
            }
            if small * small <= len {
                hit(K_SMALL);
                return if la <= lb {
                    merge_small_left(v, len, mid, ctx, is_less)
                } else {
                    merge_small_right(v, len, mid, ctx, is_less)
                };
            }
            // Block merge pays off once the swap-split recursion below would
            // need `block_depth` levels to reach buffer-sized pieces.
            let bmax = ctx.copy_cap.max(ctx.swap_cap).max(1);
            let depth = (small / bmax).ilog2();
            if depth >= ctx.block_depth {
                let fits = |s: usize| s >= ctx.block_min && la / s + lb / s <= ctx.tag_cap;
                if fits(ctx.copy_cap) && ctx.copy_cap >= ctx.swap_cap / 2 {
                    return block_merge::<T, F, CopyMove>(v, len, mid, ctx.copy, ctx.copy_cap, ctx, is_less);
                }
                if fits(ctx.swap_cap) {
                    return block_merge::<T, F, SwapMove>(v, len, mid, ctx.swap, ctx.swap_cap, ctx, is_less);
                }
                if fits(ctx.copy_cap) {
                    return block_merge::<T, F, CopyMove>(v, len, mid, ctx.copy, ctx.copy_cap, ctx, is_less);
                }
            }

            // Equal-length split (SymMerge / glidesort): with |A1| == |B0|
            // chosen at output position la, [A0 A1 B0 B1] -> [A0 B0 A1 B1] is
            // a block swap, leaving merges of total length la and lb.
            hit(K_SPLIT);
            let i = corank(v, la, v.add(la), lb, la, is_less);
            let k = la - i;
            ptr::swap_nonoverlapping(v.add(i), v.add(la), k);
            if la <= lb {
                merge(v, la, i, ctx, is_less);
                v = v.add(la);
                len = lb;
                mid = k;
            } else {
                merge(v.add(la), lb, k, ctx, is_less);
                len = la;
                mid = i;
            }
        }
    }
}

/// Below this many elements on either side, merges run the plain loop
/// instead of splitting into independent interleaved merges.
const SPLIT_MIN: usize = 32;

/// Front steps per run sampled before choosing galloping (see [`merge_into`]).
const PROBE: usize = 16;

/// Number of A elements among the first `p` outputs of the stable merge of
/// `a[..na]` and `b[..nb]` (merge-path co-rank, A first on ties).
#[inline]
unsafe fn corank<T, F: FnMut(&T, &T) -> bool>(a: *const T, na: usize, b: *const T, nb: usize, p: usize, is_less: &mut F) -> usize {
    // Branchless lower bound of "A[i] goes after B[p - i - 1]" over
    // i in [lo, lo + size].
    let mut lo = p.saturating_sub(nb);
    let mut size = p.min(na) - lo;
    while size > 0 {
        let half = size / 2;
        let i = lo + half;
        // SAFETY: i < lo + size <= min(p, na) and 1 <= p - i <= nb.
        let early = unsafe { !is_less(&*b.add(p - i - 1), &*a.add(i)) };
        lo = if early { i + 1 } else { lo };
        size = if early { size - half - 1 } else { half };
    }
    lo
}

/// One merge in progress: inputs `[a, ae)`, `[b, be)`, holes `[out, oute)`
/// (exactly as many as remaining inputs). It can advance from both ends.
/// Dropping it (also on unwind) moves the remaining inputs into the holes.
struct Run<T, M: Mover> {
    a: *mut T,
    ae: *mut T,
    b: *mut T,
    be: *mut T,
    out: *mut T,
    oute: *mut T,
    _m: core::marker::PhantomData<M>,
}

impl<T, M: Mover> Run<T, M> {
    #[inline(always)]
    fn rem(&self) -> usize {
        // SAFETY: both pairs bound one live range.
        unsafe { (self.ae.offset_from(self.a) as usize).min(self.be.offset_from(self.b) as usize) }
    }

    /// Emits the smallest remaining element; returns whether it came from B.
    ///
    /// # Safety
    /// Both inputs non-empty.
    #[inline(always)]
    unsafe fn front<F: FnMut(&T, &T) -> bool>(&mut self, is_less: &mut F) -> bool {
        // SAFETY: caller guarantees a < ae and b < be; out is a hole.
        unsafe {
            let take_b = is_less(&*self.b, &*self.a);
            let src = if take_b { self.b } else { self.a };
            M::mv(src, self.out, 1);
            self.out = self.out.add(1);
            self.b = self.b.add(take_b as usize);
            self.a = self.a.add(!take_b as usize);
            take_b
        }
    }

    /// Emits the largest remaining element (B's on ties).
    ///
    /// # Safety
    /// Both inputs non-empty.
    #[inline(always)]
    unsafe fn back<F: FnMut(&T, &T) -> bool>(&mut self, is_less: &mut F) {
        // SAFETY: caller guarantees a < ae and b < be; oute - 1 is a hole.
        unsafe {
            let (pa, pb) = (self.ae.sub(1), self.be.sub(1));
            let take_a = is_less(&*pb, &*pa);
            let src = if take_a { pa } else { pb };
            self.oute = self.oute.sub(1);
            M::mv(src, self.oute, 1);
            self.ae = self.ae.sub(take_a as usize);
            self.be = self.be.sub(!take_a as usize);
        }
    }

    /// Merges to completion from both ends (two chains), then the front.
    #[inline(always)]
    fn finish<F: FnMut(&T, &T) -> bool>(&mut self, is_less: &mut F) {
        // SAFETY: `rem / 2` rounds of a front and a back step consume at
        // most `rem` elements of each input (see `merge_into`).
        unsafe {
            loop {
                let safe = self.rem();
                if safe < 2 {
                    break;
                }
                for _ in 0..safe / 2 {
                    self.front(is_less);
                    self.back(is_less);
                }
            }
            while self.rem() > 0 {
                self.front(is_less);
            }
        }
    }

    /// Galloping merge to completion: bulk-moves the A prefix not above
    /// B's head, then the B prefix below A's head, and so on. Wins when the
    /// output alternates between the inputs rarely (few distinct values,
    /// presorted data).
    #[inline]
    fn gallop<F: FnMut(&T, &T) -> bool>(&mut self, is_less: &mut F) {
        // SAFETY: counts come from searches inside the remaining inputs;
        // `out` advances by exactly the number of moved elements.
        unsafe {
            while self.a < self.ae && self.b < self.be {
                let bh = self.b;
                let k = gallop_left(self.a, self.ae.offset_from(self.a) as usize, |x| is_less(&*bh, x));
                M::mv(self.a, self.out, k);
                self.out = self.out.add(k);
                self.a = self.a.add(k);
                if self.a == self.ae {
                    break;
                }
                let ah = self.a;
                let k = gallop_left(self.b, self.be.offset_from(self.b) as usize, |x| !is_less(x, &*ah));
                M::mv(self.b, self.out, k);
                self.out = self.out.add(k);
                self.b = self.b.add(k);
            }
        }
    }
}

impl<T, M: Mover> Drop for Run<T, M> {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: holes from `out` match the remaining inputs; A precedes B.
        unsafe {
            let na = self.ae.offset_from(self.a) as usize;
            M::mv(self.a, self.out, na);
            M::mv(self.b, self.out.add(na), self.be.offset_from(self.b) as usize);
        }
    }
}

/// Split point `(i, j)` of the stable merge of `a[..na]` and `b[..nb]` at
/// its output midpoint, or `(na, nb)` (no split) for short inputs.
#[inline]
pub(super) unsafe fn half_split<T, F: FnMut(&T, &T) -> bool>(a: *const T, na: usize, b: *const T, nb: usize, is_less: &mut F) -> (usize, usize) {
    if na.min(nb) >= SPLIT_MIN {
        let half = (na + nb) / 2;
        // SAFETY: forwarded from the caller.
        let i = unsafe { corank(a, na, b, nb, half, is_less) };
        (i, half - i)
    } else {
        (na, nb)
    }
}

/// Stable merge of `a[..na]` and `b[..nb]` into the `na + nb` holes at
/// `dst`, which are disjoint from both inputs. `split` (from
/// [`half_split`], computed by the caller before it re-labels its own panic
/// guard) divides it into two independent merges advanced in one loop, so
/// two compare-select dependency chains overlap. Every comparison happens
/// while both `Run` guards exist.
pub(super) unsafe fn merge_into<T, F: FnMut(&T, &T) -> bool, M: Mover>(
    a: *mut T,
    na: usize,
    b: *mut T,
    nb: usize,
    dst: *mut T,
    (i, j): (usize, usize),
    is_less: &mut F,
) {
    // SAFETY: the two halves partition inputs and holes; `Run` drops refill
    // the holes on unwind.
    unsafe {
        let mid = dst.add(i + j);
        let mut r2 = Run::<T, M> { a: a.add(i), ae: a.add(na), b: b.add(j), be: b.add(nb), out: mid, oute: dst.add(na + nb), _m: Default::default() };
        let mut r1 = Run::<T, M> { a, ae: a.add(i), b, be: b.add(j), out: dst, oute: mid, _m: Default::default() };
        // `safe / 2` rounds of one step at each end consume at most `safe`
        // elements per input, so no input runs dry, whatever the comparator
        // does: four independent dependency chains per round. The first 16
        // rounds also count how often the front outputs switch input; long
        // streaks switch to galloping.
        let mut probe = true;
        loop {
            let safe = r1.rem().min(r2.rem());
            if safe < 2 {
                break;
            }
            if probe {
                probe = false;
                if safe >= 2 * PROBE {
                    let (mut p1, mut p2, mut switches) = (false, false, 0usize);
                    for _ in 0..PROBE {
                        let t1 = r1.front(is_less);
                        let t2 = r2.front(is_less);
                        switches += (t1 != p1) as usize + (t2 != p2) as usize;
                        (p1, p2) = (t1, t2);
                        r1.back(is_less);
                        r2.back(is_less);
                    }
                    if switches <= PROBE / 4 {
                        r1.gallop(is_less);
                        drop(r1);
                        r2.gallop(is_less);
                        return;
                    }
                    continue;
                }
            }
            for _ in 0..safe / 2 {
                r1.front(is_less);
                r2.front(is_less);
                r1.back(is_less);
                r2.back(is_less);
            }
        }
        r1.finish(is_less);
        drop(r1);
        r2.finish(is_less);
    }
}

/// Forward merge of a buffered run X (`x[..nx]`) with an in-place run Y
/// (`y[..ny]`), where `y = g + gap` and `[g, y)` are holes, `gap >= nx`,
/// and the buffer holds `gap` live elements from `x` on (X followed by
/// `gap - nx` elements the caller keeps buffered). `X_LEFT`: X is the
/// earlier run (wins ties). Output goes to `[g, g + nx + ny)`.
///
/// Each round splits at output position `gap`: the first `gap` outputs
/// (X0 ∪ Y0) fill the holes from inputs disjoint from them
/// ([`merge_into`]), and Y0's old place becomes the next gap.
///
/// Afterwards `[g, g + nx + ny)` holds the merge whatever the comparator
/// did, the still-buffered elements start at `x + nx`, and the remaining
/// `gap - nx` holes start at `g + nx + ny`.
#[inline]
unsafe fn gap_merge<T, F: FnMut(&T, &T) -> bool, M: Mover, const X_LEFT: bool>(
    g: *mut T,
    gap: usize,
    x: *mut T,
    mut nx: usize,
    mut y: *mut T,
    mut ny: usize,
    is_less: &mut F,
) {
    // SAFETY: the `Hole` guard always covers the `gap` buffered elements
    // and the `gap` holes before `y`; rounds keep that invariant.
    unsafe {
        let mut h = Hole::<T, M>::new(x, g, gap);
        while nx.min(ny) >= SPLIT_MIN {
            let (l, nl, r, nr) = if X_LEFT { (h.src, nx, y, ny) } else { (y, ny, h.src, nx) };
            let hole = h.dst;
            if h.len >= nx + ny {
                // Everything left fits the gap: one disjoint merge; the
                // holes end up after the output.
                let split = half_split(l, nl, r, nr, is_less);
                h.src = h.src.add(nx);
                h.dst = hole.add(nx + ny);
                h.len -= nx;
                merge_into::<T, F, M>(l, nl, r, nr, hole, split, is_less);
                mem::forget(h);
                return;
            }
            let i = corank(l, nl, r, nr, h.len, is_less);
            let j = h.len - i;
            let split = half_split(l, i, r, j, is_less);
            let (x0, y0) = if X_LEFT { (i, j) } else { (j, i) };
            // After this merge, the buffered elements past X0 belong in
            // Y0's old place.
            h.src = h.src.add(x0);
            h.dst = y;
            h.len = y0;
            merge_into::<T, F, M>(l, i, r, j, hole, split, is_less);
            nx -= x0;
            y = y.add(y0);
            ny -= y0;
        }
        let ye = y.add(ny);
        while nx > 0 && y < ye {
            let take_y = if X_LEFT { is_less(&*y, &*h.src) } else { !is_less(&*h.src, &*y) };
            let src = if take_y { y } else { h.src };
            M::mv(src, h.dst, 1);
            h.dst = h.dst.add(1);
            y = y.add(take_y as usize);
            h.src = h.src.add(!take_y as usize);
            h.len -= !take_y as usize;
            nx -= !take_y as usize;
        }
        if nx > 0 {
            M::mv(h.src, h.dst, nx);
            h.src = h.src.add(nx);
            h.dst = h.dst.add(nx);
            h.len -= nx;
        } else {
            // Y's rest moves left over the remaining gap, in chunks that
            // never overlap their destination.
            let mut rest = ye.offset_from(y) as usize;
            while rest > 0 && h.len > 0 {
                let c = rest.min(h.len);
                M::mv(y, h.dst, c);
                y = y.add(c);
                h.dst = h.dst.add(c);
                rest -= c;
            }
        }
        mem::forget(h);
    }
}

/// Merge with the shorter run moved into `buf` (capacity >= that run).
///
/// Forward case (A shorter): [`gap_merge`] with A buffered and the gap at
/// A's old place. The backward case mirrors it: split A = A0 A1,
/// B = B0 B1 with |A1| = |B0| at output position |A|; (A1, B1) fill the
/// holes at the end, and A1's old place becomes the next gap for B0.
#[inline]
unsafe fn merge_buf<T, F: FnMut(&T, &T) -> bool, M: Mover>(
    v: *mut T,
    len: usize,
    mid: usize,
    buf: *mut T,
    is_less: &mut F,
) {
    // SAFETY: `buf` holds >= min(mid, len - mid) slots, disjoint from `v`.
    // The outer `Hole` always describes the buffered run and its holes.
    unsafe {
        if mid <= len - mid {
            M::mv(v, buf, mid);
            gap_merge::<T, F, M, true>(v, mid, buf, mid, v.add(mid), len - mid, is_less);
        } else {
            // B in buf[..h.len]; A remaining [v, v + ai); holes
            // [v + ai, v + ai + h.len).
            let lb = len - mid;
            M::mv(v.add(mid), buf, lb);
            let mut ai = mid;
            let mut h = Hole::<T, M>::new(buf, v.add(ai), lb);
            while ai.min(h.len) >= SPLIT_MIN {
                let i = corank(v, ai, h.src, h.len, ai, is_less);
                let k = ai - i;
                let (bb, g, nbb) = (h.src, h.dst, h.len);
                let split = half_split(v.add(i), k, bb.add(k), nbb - k, is_less);
                // The buffered B0 belongs in A1's place.
                h.dst = v.add(i);
                h.len = k;
                merge_into::<T, F, M>(v.add(i), k, bb.add(k), nbb - k, g, split, is_less);
                ai = i;
            }
            while ai > 0 && h.len > 0 {
                let pa = v.add(ai - 1);
                let pf = h.src.add(h.len - 1);
                let take_a = is_less(&*pf, &*pa);
                let src = if take_a { pa } else { pf };
                M::mv(src, v.add(ai + h.len - 1), 1);
                ai -= take_a as usize;
                h.len -= !take_a as usize;
                h.dst = v.add(ai);
            }
        }
    }
}

/// Merge where A (left) is short: repeatedly rotate A past the B elements
/// smaller than A's head, then emit A's prefix not above B's head.
/// Cost O(la² + lb) moves, O(la log lb) comparisons.
unsafe fn merge_small_left<T, F: FnMut(&T, &T) -> bool>(
    mut a: *mut T,
    mut rem: usize,
    mut la: usize,
    ctx: &Ctx<T>,
    is_less: &mut F,
) {
    // SAFETY: `[a, a + rem)` shrinks from the left inside the caller range.
    unsafe {
        while la > 0 && rem > la {
            let head = a;
            let p = gallop_left(a.add(la), rem - la, |x| !is_less(x, &*head));
            rotate(a, la, p, ctx);
            a = a.add(p);
            rem -= p;
            if rem == la {
                break;
            }
            let bh = a.add(la);
            let q = gallop_left(a, la, |x| is_less(&*bh, x));
            a = a.add(q);
            la -= q;
            rem -= q;
        }
    }
}

/// Mirror of [`merge_small_left`] for a short B (right).
unsafe fn merge_small_right<T, F: FnMut(&T, &T) -> bool>(
    v: *mut T,
    mut rem: usize,
    mid: usize,
    ctx: &Ctx<T>,
    is_less: &mut F,
) {
    let mut lb = rem - mid;
    // SAFETY: `[v, v + rem)` shrinks from the right inside the caller range.
    unsafe {
        while lb > 0 && rem > lb {
            let la = rem - lb;
            let blast = v.add(rem - 1);
            let i = gallop_right(v, la, |x| is_less(&*blast, x));
            rotate(v.add(i), la - i, lb, ctx);
            rem = i + lb;
            if i == 0 {
                break;
            }
            let alast = v.add(i - 1);
            let j = gallop_right(v.add(i), lb, |x| !is_less(x, &*alast));
            rem -= lb - j;
            lb = j;
        }
    }
}

/// Block merge with blocks of `s` elements (`s` <= buffer capacity) and a
/// stack tag array. A's leading `la % s` and B's trailing `lb % s` elements
/// are merged afterwards with ordinary (buffered) merges.
#[inline(never)]
unsafe fn block_merge<T, F: FnMut(&T, &T) -> bool, M: Mover>(
    v: *mut T,
    len: usize,
    mid: usize,
    buf: *mut T,
    s: usize,
    ctx: &Ctx<T>,
    is_less: &mut F,
) {
    hit(K_BLOCK + M::SWAP as usize);
    let (la, lb) = (mid, len - mid);
    let a0 = la % s;
    let na = la / s;
    let nb = na + lb / s;
    debug_assert!(na >= 1 && nb > na && nb <= TAG_CAP_MAX);
    let mut perm = [0u16; TAG_CAP_MAX];
    // SAFETY: blocks `[base + k*s, base + (k+1)*s)` for k < nb lie inside
    // `[v, v + len)`; `buf` holds >= s slots disjoint from it.
    unsafe {
        let base = v.add(a0);
        let blk = |k: usize| base.add(k * s);

        // Block order: merge of A blocks and B blocks by first element,
        // A first on ties (A blocks precede B blocks in the input).
        let (mut i, mut j) = (0, na);
        for slot in perm.iter_mut().take(nb) {
            let take_b = j < nb && (i == na || is_less(&*blk(j), &*blk(i)));
            *slot = if take_b { j } else { i } as u16;
            i += !take_b as usize;
            j += take_b as usize;
        }

        // Apply the permutation (slot k receives block perm[k]) by cycles,
        // with the buffer as the temporary block. No user code runs.
        for k in 0..nb {
            let p = perm[k];
            if p & PLACED != 0 {
                continue;
            }
            if p as usize == k {
                perm[k] |= PLACED;
                continue;
            }
            M::mv(blk(k), buf, s);
            let mut hole = k;
            loop {
                let src = perm[hole] as usize;
                perm[hole] |= PLACED;
                if src == k {
                    M::mv(buf, blk(hole), s);
                    break;
                }
                M::mv(blk(src), blk(hole), s);
                hole = src;
            }
        }
        let from_a = |k: usize| ((perm[k] & !PLACED) as usize) < na;

        // Local merges. The pending fragment F (all from one run) is either
        // in place at [out, out + flen), or buffered at fbuf with the hole
        // [out, out + flen). Either way out + flen == start of block k.
        let mut out = base;
        let mut flen = s;
        let mut f_a = from_a(0);
        let mut fbuf: *mut T = ptr::null_mut();
        let mut in_buf = false;
        for k in 1..nb {
            let bk = blk(k);
            if from_a(k) == f_a {
                // Same run: F precedes block k entirely.
                if in_buf {
                    M::mv(fbuf, out, flen);
                    in_buf = false;
                }
                out = out.add(flen);
                flen = s;
                continue;
            }
            if flen == 0 {
                // Empty F: block k (in place at out) becomes F.
                flen = s;
                in_buf = false;
                f_a = !f_a;
                continue;
            }
            if !in_buf {
                M::mv(out, buf, flen);
                fbuf = buf;
                in_buf = true;
            }
            // Which of F and block k runs out first decides how much of the
            // other takes part; then it is one gap merge with known sizes.
            let guard = Hole::<T, M>::new(fbuf, out, flen);
            let be = bk.add(s);
            let (fl, bl) = (fbuf.add(flen - 1), be.sub(1));
            let f_first = if f_a { !is_less(&*bl, &*fl) } else { is_less(&*fl, &*bl) };
            let part = if f_first {
                // Block elements that precede F's last.
                if f_a {
                    gallop_left(bk, s, |x| !is_less(x, &*fl))
                } else {
                    gallop_left(bk, s, |x| is_less(&*fl, x))
                }
            } else if f_a {
                // F elements that precede the block's last.
                gallop_left(fbuf, flen, |x| is_less(&*bl, x))
            } else {
                gallop_left(fbuf, flen, |x| !is_less(x, &*bl))
            };
            mem::forget(guard);
            let (nx, ny) = if f_first { (flen, part) } else { (part, s) };
            if f_a {
                gap_merge::<T, F, M, true>(out, flen, fbuf, nx, bk, ny, is_less);
            } else {
                gap_merge::<T, F, M, false>(out, flen, fbuf, nx, bk, ny, is_less);
            }
            out = out.add(nx + ny);
            if f_first {
                // F used up: the rest of block k (in place at out) is new F.
                flen = s - part;
                in_buf = false;
                f_a = !f_a;
            } else {
                fbuf = fbuf.add(part);
                flen -= part;
            }
        }
        if in_buf {
            M::mv(fbuf, out, flen);
        }

        let body = nb * s;
        if a0 + body < len {
            merge(base, len - a0, body, ctx, is_less);
        }
        if a0 > 0 {
            merge(v, len, a0, ctx, is_less);
        }
    }
}
