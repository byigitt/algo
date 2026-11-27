//! Dynamic prefix sums over `n` `i64` values with wrapping arithmetic.
//!
//! Every structure supports `add(i, delta)` (`a[i] += delta`, wrapping),
//! `prefix_sum(k)` (wrapping sum of `a[0..k]`, `0 <= k <= n`) and, when all
//! values are non-negative and the total does not overflow,
//! `lower_bound(target)`: the smallest `i` with `prefix_sum(i + 1) >= target`
//! (`0` if `target <= 0`, `n` if the total is below `target`).
//!
//! - [`Fenwick`]: baseline, textbook 1-indexed binary indexed tree.
//! - [`PlainArray`]: baseline for tiny `n`: the values, `O(n)` prefix sum.
//! - [`HoleFenwick`]: Fenwick with one padding slot every `2^S` entries so
//!   the hot power-of-two indices stop aliasing to the same cache sets.
//! - [`WideTree`]: B-ary prefix tree (algorithmica "wide segment tree"): each
//!   node stores the in-node prefix sums of its `B` children, so a query loads
//!   one value per layer and an update adds a masked vector per layer.
//! - [`NarrowTree`]: wide tree with `i32` leaves (32 per 128 B line) and `i64`
//!   upper layers: half the memory, under an in-block range precondition.
//!
//! Batched entry points (`prefix_sum_batch`, `add_batch`, `apply_batch`)
//! prefetch the cold lines of the operation `LOOKAHEAD` positions ahead.
//! See `docs/results/fenwick.md` for measurements.

mod bit;
mod wide;

pub use bit::{Fenwick, HoleFenwick};
pub use wide::{NarrowTree, WideTree};

/// Operations prefetched ahead of the current one by the batch drivers
/// (measured 8 / 16 / 32 / 64 at 2^24 on M4: 32 best, 8 loses 2x).
const LOOKAHEAD: usize = 32;

/// One operation of a mixed workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// `a[i] += delta`.
    Add(usize, i64),
    /// Query `prefix_sum(k)`.
    Sum(usize),
}

/// Common interface so benches and tests treat every variant alike.
pub trait PrefixSum {
    /// Structure over `values` (`a[i] = values[i]`).
    fn from_values(values: &[i64]) -> Self
    where
        Self: Sized;

    /// Number of elements `n`.
    fn len(&self) -> usize;

    /// `true` if `n == 0`.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `a[i] += delta` (wrapping).
    ///
    /// # Panics
    /// If `i >= n`.
    fn add(&mut self, i: usize, delta: i64);

    /// Wrapping sum of `a[0..k]`.
    ///
    /// # Panics
    /// If `k > n`.
    fn prefix_sum(&self, k: usize) -> i64;

    /// Smallest `i` with `prefix_sum(i + 1) >= target`; `0` if `target <= 0`,
    /// `n` if `prefix_sum(n) < target`. Requires non-negative values whose
    /// total fits in `i64` (otherwise the result is unspecified, never UB).
    fn lower_bound(&self, target: i64) -> usize;

    /// Heap bytes owned by the structure.
    fn heap_bytes(&self) -> usize;

    /// Hint the lines `prefix_sum(k)` will miss on. Must not fault for any `k`.
    #[inline(always)]
    fn prefetch_sum(&self, k: usize) {
        let _ = k;
    }

    /// Hint the lines `add(i, _)` will miss on. Must not fault for any `i`.
    #[inline(always)]
    fn prefetch_add(&self, i: usize) {
        let _ = i;
    }

    /// `out[j] = self.prefix_sum(ks[j])`, prefetching queries ahead.
    ///
    /// # Panics
    /// If `ks.len() != out.len()` or any `k > n`.
    fn prefix_sum_batch(&self, ks: &[usize], out: &mut [i64]) {
        assert_eq!(ks.len(), out.len());
        for (j, (o, &k)) in out.iter_mut().zip(ks).enumerate() {
            if let Some(&a) = ks.get(j + LOOKAHEAD) {
                self.prefetch_sum(a);
            }
            *o = self.prefix_sum(k);
        }
    }

    /// `self.add(i, d)` for every `(i, d)` in order, prefetching ahead.
    ///
    /// # Panics
    /// If any `i >= n`.
    fn add_batch(&mut self, ops: &[(usize, i64)]) {
        for (j, &(i, d)) in ops.iter().enumerate() {
            if let Some(&(a, _)) = ops.get(j + LOOKAHEAD) {
                self.prefetch_add(a);
            }
            self.add(i, d);
        }
    }

    /// Single operation; returns the query result, or `0` for an update.
    #[inline(always)]
    fn apply(&mut self, op: Op) -> i64 {
        match op {
            Op::Add(i, d) => {
                self.add(i, d);
                0
            }
            Op::Sum(k) => self.prefix_sum(k),
        }
    }

    /// `out[j] = self.apply(ops[j])` in order, prefetching ahead.
    ///
    /// # Panics
    /// If `ops.len() != out.len()` or any operation is out of range.
    fn apply_batch(&mut self, ops: &[Op], out: &mut [i64]) {
        assert_eq!(ops.len(), out.len());
        for (j, (o, &op)) in out.iter_mut().zip(ops).enumerate() {
            match ops.get(j + LOOKAHEAD) {
                Some(&Op::Add(a, _)) => self.prefetch_add(a),
                Some(&Op::Sum(a)) => self.prefetch_sum(a),
                None => {}
            }
            *o = self.apply(op);
        }
    }
}

/// Baseline for small `n`: the plain values; `prefix_sum` is an `O(k)` scan
/// (auto-vectorised), `add` is one store.
pub struct PlainArray(pub Vec<i64>);

impl PrefixSum for PlainArray {
    fn from_values(values: &[i64]) -> Self {
        Self(values.to_vec())
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn add(&mut self, i: usize, delta: i64) {
        self.0[i] = self.0[i].wrapping_add(delta);
    }

    #[inline]
    fn prefix_sum(&self, k: usize) -> i64 {
        self.0[..k].iter().fold(0i64, |s, &x| s.wrapping_add(x))
    }

    fn lower_bound(&self, target: i64) -> usize {
        let mut s = 0i64;
        for (i, &x) in self.0.iter().enumerate() {
            s = s.wrapping_add(x);
            if s >= target {
                return i;
            }
        }
        self.0.len()
    }

    fn heap_bytes(&self) -> usize {
        self.0.capacity() * 8
    }
}

/// Hint the line holding `p` into L1 for reading. Never faults.
#[inline(always)]
fn prefetch_read<T>(p: *const T) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm` is a hint; it never faults or writes memory, whatever
    // the address.
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `prefetcht0` is a hint; it never faults, whatever the address.
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(p.cast());
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}

/// Hint the line holding `p` into L1 for writing. Never faults.
#[inline(always)]
fn prefetch_write<T>(p: *const T) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm` is a hint; it never faults or writes memory, whatever
    // the address.
    unsafe {
        core::arch::asm!("prfm pstl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    prefetch_read(p);
}

#[cfg(test)]
mod tests;
