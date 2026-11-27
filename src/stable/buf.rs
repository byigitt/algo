//! Element-moving policies and the merge context.
//!
//! Every merge in this module moves elements *into holes*: a move takes the
//! element at `src`, puts it at the hole `dst`, and `src` becomes the hole.
//! Two policies implement that contract:
//!
//! - [`CopyMove`]: holes are uninitialised slots, a move is a bitwise copy
//!   (used with the caller's `MaybeUninit` scratch);
//! - [`SwapMove`]: holes hold "junk" elements of an internal buffer carved out
//!   of the slice itself, a move is a swap, so the slice is a permutation of
//!   its input at every instant (GrailSort's buffer discipline, but the buffer
//!   does not have to be adjacent to the merge).

use core::ptr;

/// How an element is moved into a hole. `src` and `dst` ranges never overlap.
pub(super) trait Mover {
    /// Moves `n` elements from `src` into the holes at `dst`.
    ///
    /// # Safety
    /// `src` and `dst` are valid for `n` elements and do not overlap; `dst`
    /// is a hole under this policy.
    unsafe fn mv<T>(src: *mut T, dst: *mut T, n: usize);
    /// Whether holes hold junk (swap policy).
    const SWAP: bool;
}

/// Bitwise copy into uninitialised holes (external scratch).
pub(super) struct CopyMove;

impl Mover for CopyMove {
    const SWAP: bool = false;
    #[inline(always)]
    unsafe fn mv<T>(src: *mut T, dst: *mut T, n: usize) {
        // SAFETY: forwarded from the caller. Short moves (merge remainders)
        // are frequent; an inline copy avoids a libc call for them.
        unsafe {
            if n <= 2 {
                if n > 0 {
                    ptr::copy_nonoverlapping(src, dst, 1);
                    if n > 1 {
                        ptr::copy_nonoverlapping(src.add(1), dst.add(1), 1);
                    }
                }
            } else {
                ptr::copy_nonoverlapping(src, dst, n)
            }
        }
    }
}

/// Swap with junk holes (internal buffer of extracted keys).
pub(super) struct SwapMove;

impl Mover for SwapMove {
    const SWAP: bool = true;
    #[inline(always)]
    unsafe fn mv<T>(src: *mut T, dst: *mut T, n: usize) {
        // SAFETY: forwarded from the caller.
        unsafe { ptr::swap_nonoverlapping(src, dst, n) }
    }
}

/// Buffers available to one merge.
pub(super) struct Ctx<T> {
    /// External scratch (`CopyMove`), `copy_cap` elements.
    pub copy: *mut T,
    pub copy_cap: usize,
    /// Internal junk buffer inside the slice (`SwapMove`), disjoint from
    /// every range being merged.
    pub swap: *mut T,
    pub swap_cap: usize,
    /// Maximum number of blocks in one block merge (stack tag array size).
    pub tag_cap: usize,
    /// Minimum log2(shorter run / buffer) for a block merge instead of the
    /// equal-length swap split.
    pub block_depth: u32,
    /// Smallest block size for a block merge.
    pub block_min: usize,
}

/// On drop, moves the `len` elements still at `src` into the holes at `dst`.
/// Used as the panic guard of every buffered merge: if the comparator
/// unwinds, the buffered elements return to the slice.
pub(super) struct Hole<T, M: Mover> {
    pub src: *mut T,
    pub dst: *mut T,
    pub len: usize,
    pub _m: core::marker::PhantomData<M>,
}

impl<T, M: Mover> Hole<T, M> {
    #[inline(always)]
    pub fn new(src: *mut T, dst: *mut T, len: usize) -> Self {
        Hole { src, dst, len, _m: core::marker::PhantomData }
    }
}

impl<T, M: Mover> Drop for Hole<T, M> {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: the merge loops keep `[dst, dst + len)` exactly the hole
        // left by the `len` live buffered elements at `src`.
        unsafe { M::mv(self.src, self.dst, self.len) }
    }
}
