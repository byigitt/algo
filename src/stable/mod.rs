//! Stable sorting with caller-bounded workspace.
//!
//! [`sort_stable_bounded`] sorts with at most `scratch.len()` elements of
//! auxiliary storage (plus an O(1) stack frame: a 2 KiB block-tag array, a
//! 66-entry run stack and O(log n) recursion) and never allocates. Any budget
//! works, including 0.
//!
//! Structure (see `docs/results/stable.md` for measurements):
//! - natural runs (strictly descending runs reversed) merged in powersort
//!   order, so sorted and reversed input cost O(n). Short runs become leaf
//!   chunks of up to 2048 elements sorted by stable 4-element networks and
//!   ping-pong merges through the buffer, or (with less than 64 elements of
//!   buffer) insertion-sorted runs of [`MIN_RUN`];
//! - each merge first gallops past the already-placed prefix of A and suffix
//!   of B, then uses the cheapest applicable kernel: buffered merge (shorter
//!   run fits a buffer) split into independent pieces that run as four
//!   interleaved branchless chains, with a switch to galloping when the
//!   output rarely alternates; rotation-insertion merge (one run tiny);
//!   block merge (Kim–Kutzner/GrailSort: buffer-sized blocks ordered by
//!   first element, then local merges through the buffer) when the shorter
//!   run exceeds the buffer by 2^[`BLOCK_DEPTH`]; otherwise an equal-length
//!   block-swap split (SymMerge / glidesort) into two smaller merges;
//! - if the scratch is smaller than [`internal_keys`]`(n)` = 2√n, that many
//!   distinct elements are first extracted to the front of the slice
//!   (GrailSort / Huang–Langston buffer extraction) and used as a *swap*
//!   buffer (the slice stays a permutation at all times), then sorted and
//!   merged back. With few distinct values the extraction finds fewer keys
//!   (it stops scanning after 16× the wanted count) and the split kernels
//!   take over.
//!
//! Panic safety: if the comparator panics, `v` is a permutation of its input.

mod buf;
mod keys;
mod leaf;
mod merge;

#[cfg(test)]
mod tests;

use buf::{CopyMove, Ctx, SwapMove};
use core::cmp::Ordering;
use core::mem::{MaybeUninit, size_of};
use core::ptr;

pub use merge::TAG_CAP_MAX;

/// Natural runs shorter than this are extended with insertion sort.
pub const MIN_RUN: usize = 24;

/// Below this length the whole slice is insertion sorted.
const SMALL: usize = 20;

/// Knobs for experiments (benchmarks and tests). [`Tuning::default`] is what
/// the public functions use.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Tuning {
    /// Maximum blocks per block merge (<= [`TAG_CAP_MAX`]).
    pub tag_cap: usize,
    pub min_run: usize,
    /// `None`: automatic. `Some(true)`: always extract an internal buffer when
    /// it would be larger than the scratch; `Some(false)`: never.
    pub internal: Option<bool>,
    /// See [`BLOCK_DEPTH`].
    pub block_depth: u32,
    /// See [`BLOCK_MIN`].
    pub block_min: usize,
    /// Keys to extract in internal-buffer mode (0: [`internal_keys`]).
    pub keys: usize,
    /// Cap on leaf chunk length.
    pub chunk_max: usize,
}

/// A merge whose shorter run exceeds the buffer by 2^`BLOCK_DEPTH` or more
/// uses the block merge; smaller ones use the equal-length swap split.
pub const BLOCK_DEPTH: u32 = 8;

/// Smallest buffer (= block size) used for block merges; below it the
/// per-block overhead loses to splitting.
pub const BLOCK_MIN: usize = 64;

impl Default for Tuning {
    fn default() -> Self {
        Tuning {
            tag_cap: TAG_CAP_MAX,
            min_run: MIN_RUN,
            internal: None,
            block_depth: BLOCK_DEPTH,
            block_min: BLOCK_MIN,
            keys: 0,
            chunk_max: leaf::CHUNK_MAX,
        }
    }
}

/// Number of keys the internal-buffer mode tries to extract for `n`
/// elements: 2√n, so buffered merges reach 2√n-element runs and a block
/// merge of the whole slice needs about √n/2 blocks.
pub fn internal_keys(n: usize) -> usize {
    2 * n.isqrt()
}

/// Scratch length used by [`sort_stable_sqrt`]: `ceil(sqrt(n))`.
pub fn sqrt_scratch_len(n: usize) -> usize {
    let r = n.isqrt();
    if r * r < n { r + 1 } else { r }
}

/// Stable sort using at most `scratch.len()` elements of workspace.
pub fn sort_stable_bounded<T: Copy + Ord>(v: &mut [T], scratch: &mut [MaybeUninit<T>]) {
    sort_tuned(v, scratch, &mut |a: &T, b: &T| a.lt(b), Tuning::default());
}

/// [`sort_stable_bounded`] with a comparator.
pub fn sort_stable_bounded_by<T: Copy, F: FnMut(&T, &T) -> Ordering>(
    v: &mut [T],
    scratch: &mut [MaybeUninit<T>],
    mut compare: F,
) {
    sort_tuned(v, scratch, &mut |a: &T, b: &T| compare(a, b) == Ordering::Less, Tuning::default());
}

/// [`sort_stable_bounded`] by a key.
pub fn sort_stable_bounded_by_key<T: Copy, K: Ord, F: FnMut(&T) -> K>(
    v: &mut [T],
    scratch: &mut [MaybeUninit<T>],
    mut f: F,
) {
    sort_tuned(v, scratch, &mut |a: &T, b: &T| f(a).lt(&f(b)), Tuning::default());
}

/// Stable sort with a heap scratch of [`sqrt_scratch_len`]`(n)` elements.
pub fn sort_stable_sqrt<T: Copy + Ord>(v: &mut [T]) {
    sort_stable_sqrt_by(v, T::cmp);
}

/// [`sort_stable_sqrt`] with a comparator.
pub fn sort_stable_sqrt_by<T: Copy, F: FnMut(&T, &T) -> Ordering>(v: &mut [T], compare: F) {
    let mut scratch: Vec<MaybeUninit<T>> = Vec::with_capacity(sqrt_scratch_len(v.len()));
    // SAFETY: MaybeUninit needs no initialisation; length == capacity.
    unsafe { scratch.set_len(scratch.capacity()) };
    sort_stable_bounded_by(v, &mut scratch, compare);
}

/// Entry point with explicit tuning (`is_less` is the strict order).
#[doc(hidden)]
pub fn sort_tuned<T: Copy, F: FnMut(&T, &T) -> bool>(
    v: &mut [T],
    scratch: &mut [MaybeUninit<T>],
    is_less: &mut F,
    tune: Tuning,
) {
    let n = v.len();
    if n < 2 || size_of::<T>() == 0 {
        return;
    }
    if n <= SMALL {
        // SAFETY: whole slice.
        unsafe { insertion_sort(v.as_mut_ptr(), n, 1, is_less) };
        return;
    }
    let tag_cap = tune.tag_cap.clamp(1, TAG_CAP_MAX);
    let min_run = tune.min_run.max(1);
    // Already sorted or strictly descending: O(n).
    let first = run_end(v, is_less);
    if first == n {
        return;
    }
    let b = scratch.len().min(n / 2);
    let mut ctx = Ctx {
        copy: scratch.as_mut_ptr().cast::<T>(),
        copy_cap: b,
        swap: ptr::null_mut(),
        swap_cap: 0,
        tag_cap,
        block_depth: tune.block_depth,
        block_min: tune.block_min.max(1),
    };
    let want = if tune.keys > 0 { tune.keys } else { internal_keys(n) };
    let internal = match tune.internal {
        None => b < want,
        Some(x) => x && b < want,
    };
    let base = v.as_mut_ptr();
    if !internal {
        // SAFETY: `v` is valid; scratch disjoint from it.
        unsafe { run_sort(base, n, first, &ctx, is_less, min_run, tune.chunk_max) };
        return;
    }
    let k = keys::collect_keys(v, want, is_less);
    if k > b {
        ctx.swap = base;
        ctx.swap_cap = k;
    }
    // SAFETY: keys `[base, base + k)` are disjoint from `[base + k, base + n)`.
    unsafe { run_sort(base.add(k), n - k, 0, &ctx, is_less, min_run, tune.chunk_max) };
    // The keys are distinct, so any sort orders them identically.
    v[..k].sort_unstable_by(|a, b| {
        if is_less(a, b) {
            Ordering::Less
        } else if is_less(b, a) {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    });
    ctx.swap = ptr::null_mut();
    ctx.swap_cap = 0;
    // SAFETY: whole slice; only the external scratch is used.
    unsafe { merge::merge(base, n, k, &ctx, is_less) };
}

/// Length of the leading run, oriented ascending. A descending run may
/// contain equal neighbours: it is reversed, then each group of equal
/// elements is reversed back, which restores their input order (stable).
/// So reversed input with duplicates is one run, not one run per tie.
fn run_end<T, F: FnMut(&T, &T) -> bool>(v: &mut [T], is_less: &mut F) -> usize {
    let n = v.len();
    if n < 2 {
        return n;
    }
    let mut i = 2;
    if is_less(&v[1], &v[0]) {
        let mut ties = false;
        while i < n && !is_less(&v[i - 1], &v[i]) {
            ties |= !is_less(&v[i], &v[i - 1]);
            i += 1;
        }
        v[..i].reverse();
        if ties {
            let mut s = 0;
            for j in 1..=i {
                if j == i || is_less(&v[j - 1], &v[j]) {
                    v[s..j].reverse();
                    s = j;
                }
            }
        }
    } else {
        while i < n && !is_less(&v[i], &v[i - 1]) {
            i += 1;
        }
    }
    i
}

/// Inserts `v[i]` into the sorted prefix `v[..i]` for each `i` in
/// `sorted..n`.
///
/// # Safety
/// `[v, v + n)` valid, `1 <= sorted`.
unsafe fn insertion_sort<T, F: FnMut(&T, &T) -> bool>(v: *mut T, n: usize, sorted: usize, is_less: &mut F) {
    /// Writes `tmp` into `dst` on drop (also on unwind).
    struct Gap<T> {
        tmp: MaybeUninit<T>,
        dst: *mut T,
    }
    impl<T> Drop for Gap<T> {
        fn drop(&mut self) {
            // SAFETY: `dst` is the single vacated slot.
            unsafe { ptr::copy_nonoverlapping(self.tmp.as_ptr(), self.dst, 1) }
        }
    }
    // SAFETY: indices stay below n; exactly one slot is vacated at a time
    // and refilled by `Gap`.
    unsafe {
        for i in sorted..n {
            let cur = v.add(i);
            if !is_less(&*cur, &*cur.sub(1)) {
                continue;
            }
            let mut g = Gap { tmp: MaybeUninit::new(ptr::read(cur)), dst: cur.sub(1) };
            ptr::copy_nonoverlapping(cur.sub(1), cur, 1);
            let mut j = i - 1;
            while j > 0 && is_less(&*g.tmp.as_ptr(), &*v.add(j - 1)) {
                ptr::copy_nonoverlapping(v.add(j - 1), v.add(j), 1);
                j -= 1;
                g.dst = v.add(j);
            }
        }
    }
}

/// Natural-run merge sort with powersort merge order.
///
/// # Safety
/// `[v, v + n)` valid and disjoint from the buffers in `ctx`.
unsafe fn run_sort<T: Copy, F: FnMut(&T, &T) -> bool>(
    v: *mut T,
    n: usize,
    first: usize,
    ctx: &Ctx<T>,
    is_less: &mut F,
    min_run: usize,
    chunk_max: usize,
) {
    if n < 2 {
        return;
    }
    // SAFETY: runs and merges stay within `[v, v + n)`.
    unsafe {
        // Leaf chunks as large as the better buffer, capped.
        let (chunk, chunk_copy) = if ctx.copy_cap >= leaf::CHUNK_MIN {
            (ctx.copy_cap.min(chunk_max), true)
        } else if ctx.swap_cap >= leaf::CHUNK_MIN {
            (ctx.swap_cap.min(chunk_max), false)
        } else {
            (0, false)
        };
        // Natural runs at least this long are kept as they are.
        let natural = chunk.min(leaf::CHUNK_MIN);
        let next_run = |start: usize, is_less: &mut F| -> usize {
            let rest = core::slice::from_raw_parts_mut(v.add(start), n - start);
            let len = run_end(rest, is_less);
            if len < natural {
                let c = chunk.min(rest.len());
                if chunk_copy {
                    leaf::quick_sort::<T, F, CopyMove>(rest.as_mut_ptr(), c, ctx.copy, is_less);
                } else {
                    leaf::quick_sort::<T, F, SwapMove>(rest.as_mut_ptr(), c, ctx.swap, is_less);
                }
                c
            } else if len < min_run {
                let ext = min_run.min(rest.len());
                insertion_sort(rest.as_mut_ptr(), ext, len.max(1), is_less);
                ext
            } else {
                len
            }
        };
        // Powersort node depth (as in driftsort's merge tree).
        let scale = (1u64 << 62).div_ceil(n as u64);
        let depth = |l: usize, m: usize, r: usize| -> u8 {
            let x = (l + m) as u64 * scale;
            let y = (m + r) as u64 * scale;
            (x ^ y).leading_zeros() as u8
        };
        let mut stack = [(0usize, 0u8); 66];
        let mut top = 0;
        let mut start = 0;
        // `first`: length of an already detected (and oriented) leading run.
        let mut len = if first >= min_run.max(natural) { first } else { next_run(0, is_less) };
        loop {
            let next = start + len;
            let (next_len, d) = if next < n {
                let l = next_run(next, is_less);
                (l, depth(start, next, next + l))
            } else {
                (0, 0)
            };
            while top > 0 && stack[top - 1].1 >= d {
                let ps = stack[top - 1].0;
                merge::merge(v.add(ps), start + len - ps, start - ps, ctx, is_less);
                len += start - ps;
                start = ps;
                top -= 1;
            }
            if next >= n {
                break;
            }
            stack[top] = (start, d);
            top += 1;
            start = next;
            len = next_len;
        }
    }
}
