//! Static lower-bound search over sorted `u32` keys.
//!
//! Every structure answers `sorted.partition_point(|&x| x < q)`: the index, in
//! the original sorted array, of the first key `>= q` (or `len` if none).
//!
//! - [`Sorted`]: baseline, `slice::partition_point` (branchless in std).
//! - [`Eytzinger`]: BFS layout, branchless descent with descendant prefetch,
//!   index recovered arithmetically (no index array).
//! - [`STree`]: implicit static B+ tree (S+ tree), SIMD node rank, leaf layer
//!   is the sorted array itself.
//!
//! See `docs/results/search.md` for measurements.

mod eytzinger;
mod stree;

pub use eytzinger::Eytzinger;
pub use stree::STree;

/// Common interface so benches and tests can treat every variant alike.
pub trait LowerBound {
    /// Index of the first key `>= q` in the original sorted array.
    fn lower_bound(&self, q: u32) -> usize;

    /// `out[i] = self.lower_bound(qs[i])`; implementations interleave queries
    /// to overlap their cache misses.
    ///
    /// # Panics
    /// If `qs.len() != out.len()`.
    fn lower_bound_batch(&self, qs: &[u32], out: &mut [usize]) {
        assert_eq!(qs.len(), out.len());
        for (o, &q) in out.iter_mut().zip(qs) {
            *o = self.lower_bound(q);
        }
    }

    /// Heap bytes owned by the structure (including the keys themselves).
    fn heap_bytes(&self) -> usize;
}

/// Baseline: the sorted keys searched with `slice::partition_point`.
pub struct Sorted(pub Vec<u32>);

impl LowerBound for Sorted {
    #[inline]
    fn lower_bound(&self, q: u32) -> usize {
        self.0.partition_point(|&x| x < q)
    }

    fn heap_bytes(&self) -> usize {
        self.0.capacity() * 4
    }
}

/// Cache-line sized block; gives [`AlignedU32`] 128-byte alignment so
/// Eytzinger descendant groups and S+ tree nodes never straddle lines.
#[repr(C, align(128))]
#[derive(Clone, Copy)]
struct Line([u32; 32]);

/// Fixed-length `u32` buffer aligned to 128 bytes.
struct AlignedU32 {
    lines: Vec<Line>,
    len: usize,
}

impl AlignedU32 {
    fn filled(len: usize, value: u32) -> Self {
        Self {
            lines: vec![Line([value; 32]); len.div_ceil(32)],
            len,
        }
    }

    #[inline(always)]
    fn as_ptr(&self) -> *const u32 {
        self.lines.as_ptr().cast()
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u32] {
        // SAFETY: `Line` is `repr(C)` of `[u32; 32]` (no padding: 128 B,
        // align 128), so `lines` is `lines.len() * 32 >= len` initialized u32s.
        unsafe { core::slice::from_raw_parts(self.as_ptr(), self.len) }
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [u32] {
        // SAFETY: as in `as_slice`, and `&mut self` guarantees uniqueness.
        unsafe { core::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.len) }
    }

    fn heap_bytes(&self) -> usize {
        self.lines.capacity() * core::mem::size_of::<Line>()
    }
}

/// Bytes per cache line on the target (Apple M-series: 128; x86: 64).
#[cfg(target_arch = "aarch64")]
const CACHE_LINE: usize = 128;
#[cfg(not(target_arch = "aarch64"))]
const CACHE_LINE: usize = 64;

/// Hint the line holding `p` into L1. Never faults; `p` may be out of bounds.
#[inline(always)]
fn prefetch(p: *const u32) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    fn check_all(sorted: &[u32], queries: &[u32]) {
        let base = Sorted(sorted.to_vec());
        let ey = Eytzinger::new(sorted);
        let s16 = STree::<16>::new(sorted);
        let s32 = STree::<32>::new(sorted);
        let variants: [(&str, &dyn LowerBound); 4] =
            [("base", &base), ("eytzinger", &ey), ("stree16", &s16), ("stree32", &s32)];
        let expect: Vec<usize> = queries.iter().map(|&q| sorted.partition_point(|&x| x < q)).collect();
        for (name, v) in variants {
            for (&q, &e) in queries.iter().zip(&expect) {
                assert_eq!(v.lower_bound(q), e, "{name} single n={} q={q}", sorted.len());
            }
            let mut out = vec![usize::MAX; queries.len()];
            v.lower_bound_batch(queries, &mut out);
            assert_eq!(out, expect, "{name} batch n={}", sorted.len());
        }
    }

    /// Queries hitting every key, its neighbours and the u32 extremes.
    fn probe_queries(sorted: &[u32]) -> Vec<u32> {
        let mut qs = vec![0, 1, u32::MAX - 1, u32::MAX];
        for &x in sorted {
            qs.extend([x.wrapping_sub(1), x, x.wrapping_add(1)]);
        }
        qs
    }

    #[test]
    fn exhaustive_small_sizes() {
        let mut rng = StdRng::seed_from_u64(1);
        // Every n up to a few S+ tree levels (B=16: 16, 272, 4624 boundaries).
        for n in (0..=600).chain([4623, 4624, 4625, 4640, 4641, 4913, 5000]) {
            for range in [4u32, 1000, u32::MAX] {
                let mut v: Vec<u32> = (0..n).map(|_| rng.random_range(0..=range)).collect();
                v.sort_unstable();
                check_all(&v, &probe_queries(&v));
            }
        }
    }

    #[test]
    fn extremes_and_duplicates() {
        for n in [1, 2, 15, 16, 17, 31, 32, 33, 100, 1023, 1024, 1025] {
            check_all(&vec![0; n], &probe_queries(&[0]));
            check_all(&vec![u32::MAX; n], &probe_queries(&[u32::MAX]));
            let mut v = vec![0; n / 2];
            v.resize(n, u32::MAX);
            check_all(&v, &probe_queries(&[0, u32::MAX]));
            let v: Vec<u32> = (0..n as u32).map(|i| u32::MAX - n as u32 + i + 1).collect();
            check_all(&v, &probe_queries(&v));
        }
    }

    #[test]
    fn randomized_large() {
        let mut rng = StdRng::seed_from_u64(2);
        for n in [(1 << 14) + 3, 1 << 16, (1 << 18) - 1, 300_007] {
            let mut v: Vec<u32> = (0..n).map(|_| rng.random()).collect();
            v.sort_unstable();
            let mut qs: Vec<u32> = (0..20_000).map(|_| rng.random()).collect();
            qs.extend(v.iter().step_by(97).copied());
            qs.extend([0, u32::MAX, v[0], v[n - 1]]);
            check_all(&v, &qs);
        }
    }

    #[test]
    fn eytzinger_inorder_is_sorted() {
        for n in 0..300usize {
            let v: Vec<u32> = (0..n as u32).map(|i| i * 3).collect();
            let e = Eytzinger::new(&v);
            let mut seen = Vec::new();
            fn walk(e: &Eytzinger, k: usize, n: usize, out: &mut Vec<u32>) {
                if k <= n {
                    walk(e, 2 * k, n, out);
                    out.push(e.node(k));
                    walk(e, 2 * k + 1, n, out);
                }
            }
            walk(&e, 1, n, &mut seen);
            assert_eq!(seen, v);
        }
    }
}
