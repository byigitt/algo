//! Eytzinger (BFS) layout with branchless descent and descendant prefetch.
//!
//! Node `k` (1-indexed) has children `2k` and `2k+1`. Descending from the
//! root with `k = 2k + (b[k] < q)` and stripping the trailing ones of the
//! final `k` yields the node holding the lower bound (algorithmica.org,
//! "Eytzinger Binary Search"). Instead of an index array, the node's in-order
//! rank — its position in the sorted array — is computed arithmetically from
//! `k`, accounting for the partially filled last level.

use super::{AlignedU32, LowerBound, prefetch};

/// Prefetch the node this many levels below the current one: its `1 << 4`
/// consecutive descendants are one aligned 64 B block. Measured on M4 (128 B
/// lines), 4 levels beats 3, 5 (a full 128 B line, ~1.2x slower) and 6.
const PF_LEVELS: u32 = 4;

/// Queries descended in lockstep by [`LowerBound::lower_bound_batch`]
/// (measured on M4: 64 beats 16 by ~1.2x at 2^22..2^25 keys). Their 64
/// independent loads per level already saturate the memory system, so the
/// batched path does not prefetch (measured: equal at 2^25, slower below).
const BATCH: usize = 64;

/// Single queries prefetch only once the array outgrows L1 (measured on M4:
/// gain from 2^18 keys = 1 MB, loss at 2^14 keys = 64 KB).
const PF_MIN_BYTES: usize = 256 << 10;

pub struct Eytzinger {
    /// `b[1..=n]` in BFS order; `b[0]` is unused.
    b: AlignedU32,
    n: usize,
    /// Depth of the last (possibly partial) level: `floor(log2 n)`.
    depth: u32,
    /// Nodes present on the last level: `n - (2^depth - 1)`.
    last: usize,
    /// Leading levels of a single descent that prefetch.
    pf: u32,
}

impl Eytzinger {
    /// Build from keys sorted ascending.
    pub fn new(sorted: &[u32]) -> Self {
        debug_assert!(sorted.is_sorted());
        let n = sorted.len();
        let depth = if n == 0 { 0 } else { n.ilog2() };
        let last = if n == 0 { 0 } else { n - ((1 << depth) - 1) };
        let mut b = AlignedU32::filled(n + 1, 0);
        let bs = b.as_mut_slice();
        for k in 1..=n {
            bs[k] = sorted[rank(k, depth, last)];
        }
        let pf = if n * 4 >= PF_MIN_BYTES { depth.saturating_sub(PF_LEVELS) } else { 0 };
        Self { b, n, depth, last, pf }
    }

    /// Key stored at BFS node `k` (1-based).
    #[cfg(test)]
    pub(super) fn node(&self, k: usize) -> u32 {
        self.b.as_slice()[k]
    }

    #[inline(always)]
    fn rank(&self, k: usize) -> usize {
        rank(k, self.depth, self.last)
    }

    /// Final step shared by single and batched search: take the last (partial)
    /// level, then strip trailing ones to reach the answer node.
    #[inline(always)]
    fn finish(&self, k: usize, q: u32) -> usize {
        let b = self.b.as_slice();
        // An absent last-level node behaves as "key < q": `2k+1` then strips
        // back to the same ancestor the `while k <= n` loop would stop at.
        // SAFETY: `k.min(n) <= n < b.len()`.
        let key = unsafe { *b.get_unchecked(k.min(self.n)) };
        let k = 2 * k + ((k > self.n) | (key < q)) as usize;
        let node = k >> (k.trailing_ones() + 1);
        if node == 0 { self.n } else { self.rank(node) }
    }
}

/// In-order rank of node `k` (`1 <= k <= n`): its rank in a perfect tree of
/// `depth + 1` levels, minus the absent last-level nodes before it. Last-level
/// nodes sit at even perfect ranks, so `(rp + 1) / 2` of them precede `k`;
/// only the first `last` exist.
#[inline(always)]
fn rank(k: usize, depth: u32, last: usize) -> usize {
    let d = k.ilog2();
    let rp = (((k - (1 << d)) << 1 | 1) << (depth - d)) - 1;
    rp - rp.div_ceil(2).saturating_sub(last)
}

impl LowerBound for Eytzinger {
    #[inline]
    fn lower_bound(&self, q: u32) -> usize {
        if self.n == 0 {
            return 0;
        }
        let b = self.b.as_ptr();
        let mut k = 1usize;
        // Levels 0..depth are complete, so every `k` visited is `<= n`.
        // Prefetch only while the target level is complete too: prefetching
        // past the buffer (unmapped pages) costs a page walk on Apple cores.
        let pf = self.pf;
        for _ in 0..pf {
            prefetch(b.wrapping_add(k << PF_LEVELS));
            // SAFETY: `k <= 2^depth - 1 <= n`, inside the n+1 element buffer.
            let key = unsafe { *b.add(k) };
            k = 2 * k + (key < q) as usize;
        }
        for _ in pf..self.depth {
            // SAFETY: as above.
            let key = unsafe { *b.add(k) };
            k = 2 * k + (key < q) as usize;
        }
        self.finish(k, q)
    }

    fn lower_bound_batch(&self, qs: &[u32], out: &mut [usize]) {
        assert_eq!(qs.len(), out.len());
        if self.n == 0 {
            out.fill(0);
            return;
        }
        let b = self.b.as_ptr();
        let (qc, qr) = qs.as_chunks::<BATCH>();
        let (oc, or) = out.as_chunks_mut::<BATCH>();
        for (q, o) in qc.iter().zip(oc) {
            let mut k = [1usize; BATCH];
            // Levels 0..depth are complete, as in `lower_bound`.
            for _ in 0..self.depth {
                for i in 0..BATCH {
                    // SAFETY: `k[i] <= 2^depth - 1 <= n`, inside the buffer.
                    let key = unsafe { *b.add(k[i]) };
                    k[i] = 2 * k[i] + (key < q[i]) as usize;
                }
            }
            for i in 0..BATCH {
                o[i] = self.finish(k[i], q[i]);
            }
        }
        for (o, &q) in or.iter_mut().zip(qr) {
            *o = self.lower_bound(q);
        }
    }

    fn heap_bytes(&self) -> usize {
        self.b.heap_bytes()
    }
}
