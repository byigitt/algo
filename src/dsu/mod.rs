//! Disjoint-set union (union-find) over `u32` elements, plus two workload
//! drivers: connected-component counting over an edge stream and Kruskal's
//! minimum spanning forest.
//!
//! Variants (all implement [`UnionFind`]):
//! - [`Textbook`]: `Vec<usize>` parent + `Vec<u8>` rank, union by rank, full
//!   path compression (9 B/element on 64-bit). Baseline.
//! - [`SizeLinked`]: one `Vec<i32>`; a root stores `-size` (Tarjan / Patwary's
//!   "memory-smart" trick), union by size; full compression, splitting or
//!   halving selected by a const parameter (4 B/element).
//! - [`IndexLinked`]: one `Vec<u32>` of parents, roots point to themselves;
//!   linking by a fixed pseudo-random priority (Goel et al. SODA'14,
//!   Alistarh et al. 2019) with splitting or halving (4 B/element).
//! - [`Rem`]: Rem's interleaved union with splicing (Patwary, Blair, Manne,
//!   SEA'10), by index or by hashed index (4 B/element).
//!
//! The drivers in [`workload`] optionally software-pipeline the edge stream:
//! the slots of edges `DIST` ahead are prefetched, and the parent slots of
//! edges `DIST/2` ahead are prefetched in a second stage. Kruskal including
//! the sort has two alternatives to sort-then-scan: Filter-Kruskal and
//! [`workload::bucket_kruskal`] (bucket scatter + lazy per-bucket sort +
//! filtering). Results: `docs/results/dsu.md`.

mod compact;
mod index;
mod rem;
mod textbook;
pub mod workload;

#[cfg(test)]
mod tests;

pub use compact::SizeLinked;
pub use index::IndexLinked;
pub use rem::Rem;
pub use textbook::Textbook;

/// Path-compaction policy codes for the const parameter of [`SizeLinked`]
/// and [`IndexLinked`].
pub const FULL: u8 = 0;
pub const SPLIT: u8 = 1;
pub const HALVE: u8 = 2;

/// Disjoint sets over `0..n`.
pub trait UnionFind {
    /// Bytes of state per element.
    const BYTES_PER_ELEMENT: usize;

    /// `n` singleton sets.
    fn new(n: usize) -> Self;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Representative of `x`'s set (may compact the path).
    fn find(&mut self, x: u32) -> u32;
    /// Merges the sets of `a` and `b`; `true` iff they were different.
    fn union(&mut self, a: u32, b: u32) -> bool;
    /// Whether `a` and `b` are in the same set (may compact paths).
    fn same(&mut self, a: u32, b: u32) -> bool {
        self.find(a) == self.find(b)
    }
    /// Hint: `x`'s slot will be read soon.
    #[inline(always)]
    fn prefetch(&self, _x: u32) {}
    /// Hint: `x`'s parent slot will be read soon (reads `x`'s slot, which
    /// should already be cached).
    #[inline(always)]
    fn prefetch_parent(&self, _x: u32) {}
}

/// Canonical partition: `labels[x]` = smallest element of `x`'s set.
pub fn canonical_labels<D: UnionFind>(d: &mut D) -> Vec<u32> {
    let n = d.len();
    let mut min_of_root = vec![u32::MAX; n];
    let roots: Vec<u32> = (0..n as u32).map(|x| d.find(x)).collect();
    for (x, &r) in roots.iter().enumerate() {
        let m = &mut min_of_root[r as usize];
        *m = (*m).min(x as u32);
    }
    roots.iter().map(|&r| min_of_root[r as usize]).collect()
}

/// Software prefetch of the cache line holding `*p` into L1. Prefetching
/// never faults, so any address is fine.
#[inline(always)]
pub(crate) fn prefetch_read<T>(p: *const T) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm` is a hint: it has no architectural side effects and
    // cannot fault, whatever the address.
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `prefetcht0` is a hint: it cannot fault and has no
    // architectural side effects.
    unsafe {
        core::arch::asm!("prefetcht0 [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}
