//! In-place lower bound on a plain sorted `&[u32]` / `&[u64]` by
//! interpolation (Van Sandt, Chronis, Patel, "Efficiently Searching In-Memory
//! Sorted Arrays: Revenge of the Interpolation Search?", SIGMOD 2019).
//!
//! Every searcher answers `keys.partition_point(|&x| x < q)` and borrows the
//! sorted slice as-is: no rebuilt layout (unlike [`crate::search::STree`]).
//!
//! - [`Sip`]: the paper's SIP — global slope computed once, fixed-point
//!   multiply (`umulh`) instead of division, slope reused from every probe,
//!   guard that switches to a linear scan when a prediction lands within `G`
//!   of a bracket end. Faithful port: the scan is unbounded, so worst case is
//!   O(n).
//! - [`Tip`]: the paper's TIP — three-point (Jarratt–Nudds linear-fraction)
//!   interpolation in `f64`, same guard. Also O(n) worst case.
//! - [`GuardedSip`], [`GuardedTip`]: same predictors, but every probe reads a
//!   `W`-key block centred on the prediction (two scalar compares at its
//!   ends; one SIMD compare-count when the answer is inside, which ends the
//!   search), plus an introsort-style progress guard: once an interpolation
//!   probe fails to halve the bracket, the rest is a binary search. O(log n)
//!   worst case, O(1) memory.
//! - [`RadixSip`] / [`LogRadixSip`]: a radix table (RadixSpline / PGM first
//!   level) on the top bits — or the exponent and top mantissa bits, HDR
//!   histogram style — of `key - min` gives the bucket's bracket, then the
//!   same guarded loop with the bucket's own slope (division-free: every
//!   bucket is a power of two wide). 4 bytes per table entry.
//!
//! See `docs/results/interp.md` for measurements.

pub mod dist;
mod guard;
mod radix;
mod sip;
#[cfg(test)]
mod tests;
mod tip;

pub use radix::{LogRadixSip, RadixSip};
pub use sip::{GuardedSip, Sip};
pub use tip::{GuardedTip, Tip};

/// Unsigned key types searchable by interpolation.
pub trait Key: Copy + Ord + Default + core::fmt::Debug + Send + Sync + 'static {
    const BITS: u32;
    fn to_u64(self) -> u64;
    /// Truncating conversion.
    fn from_u64(x: u64) -> Self;
    /// Number of keys `< q` in `block`, accumulated at the key's own lane
    /// width (vectorises to compares + adds + one horizontal add).
    fn count_less<const W: usize>(block: &[Self; W], q: Self) -> usize;
}

macro_rules! impl_key {
    ($t:ty) => {
        impl Key for $t {
            const BITS: u32 = <$t>::BITS;
            #[inline(always)]
            fn to_u64(self) -> u64 {
                self as u64
            }
            #[inline(always)]
            fn from_u64(x: u64) -> Self {
                x as $t
            }
            #[inline(always)]
            fn count_less<const W: usize>(block: &[Self; W], q: Self) -> usize {
                block.iter().map(|&x| (x < q) as $t).sum::<$t>() as usize
            }
        }
    };
}

impl_key!(u32);
impl_key!(u64);

/// Common interface for benches and tests.
pub trait LowerBound<K: Key> {
    /// `keys.partition_point(|&x| x < q)`.
    fn lower_bound(&self, q: K) -> usize;
    /// Heap bytes owned beyond the borrowed sorted slice.
    fn extra_bytes(&self) -> usize {
        0
    }
}

/// Baseline: `slice::partition_point` (branchless binary search in std).
pub struct Std<'a, K>(pub &'a [K]);

impl<K: Key> LowerBound<K> for Std<'_, K> {
    #[inline]
    fn lower_bound(&self, q: K) -> usize {
        self.0.partition_point(|&x| x < q)
    }
}
