//! SIP: slope-reuse interpolation search with fixed-point arithmetic.

use super::guard::{fixed_slope, guarded, mulhi, scan_backward, scan_forward, step, tiny};
use super::{Key, LowerBound};

/// Precomputed global line through `(0, keys[0])` and `(n-1, keys[n-1])`.
#[derive(Clone, Copy)]
struct Line<K> {
    first: K,
    last: K,
    /// `(n - 1) / (last - first)` as `slope / 2^64`.
    slope: u64,
}

impl<K: Key> Line<K> {
    fn new(keys: &[K]) -> Self {
        let (first, last) = match keys {
            [] => (K::default(), K::default()),
            [f, .., l] => (*f, *l),
            [x] => (*x, *x),
        };
        let slope = fixed_slope(keys.len().saturating_sub(1) as u64, last.to_u64() - first.to_u64());
        Line { first, last, slope }
    }

    #[inline(always)]
    fn predict(&self, q: K) -> usize {
        mulhi(q.to_u64() - self.first.to_u64(), self.slope) as usize
    }
}

/// The paper's SIP (Algorithm 2 / `sip.h`) ported to lower-bound semantics.
///
/// Probes one key per iteration; the next position is extrapolated from the
/// probe with the reused global slope. When a prediction lands within `G`
/// of a bracket end it scans linearly from that end (no bound on the scan
/// length, as in the paper). `G = 8` is the paper's best guard.
pub struct Sip<'a, K, const W: usize = 16, const G: usize = 8> {
    keys: &'a [K],
    line: Line<K>,
}

impl<'a, K: Key, const W: usize, const G: usize> Sip<'a, K, W, G> {
    /// `keys` must be sorted ascending. O(1) extra memory.
    pub fn new(keys: &'a [K]) -> Self {
        debug_assert!(keys.is_sorted());
        Sip { keys, line: Line::new(keys) }
    }
}

impl<K: Key, const W: usize, const G: usize> LowerBound<K> for Sip<'_, K, W, G> {
    #[inline]
    fn lower_bound(&self, q: K) -> usize {
        let keys = self.keys;
        let n = keys.len();
        if n <= W {
            return tiny(keys, q);
        }
        if q <= self.line.first {
            return 0;
        }
        if q > self.line.last {
            return n;
        }
        // Answer in [left, right]; keys[right] >= q.
        let (mut left, mut right) = (0, n - 1);
        let mut next = self.line.predict(q).min(n - 1);
        loop {
            let v = keys[next];
            if v < q {
                left = next + 1;
            } else {
                right = next;
            }
            if left >= right {
                return left;
            }
            next = step(next, v, q, self.line.slope);
            if next + G >= right {
                return scan_backward::<K, W>(keys, left, right, q);
            }
            if next <= left + G {
                return scan_forward::<K, W>(keys, left, right, q);
            }
        }
    }
}

/// SIP predictor (global slope, fixed point, reused) driven by the
/// progress-guarded block-probe loop: O(log n) worst case, O(1) memory.
pub struct GuardedSip<'a, K, const W: usize = 32> {
    keys: &'a [K],
    line: Line<K>,
}

impl<'a, K: Key, const W: usize> GuardedSip<'a, K, W> {
    /// `keys` must be sorted ascending. O(1) extra memory.
    pub fn new(keys: &'a [K]) -> Self {
        debug_assert!(keys.is_sorted());
        GuardedSip { keys, line: Line::new(keys) }
    }
}

impl<K: Key, const W: usize> LowerBound<K> for GuardedSip<'_, K, W> {
    #[inline]
    fn lower_bound(&self, q: K) -> usize {
        let keys = self.keys;
        let n = keys.len();
        if n <= W {
            return tiny(keys, q);
        }
        if q <= self.line.first {
            return 0;
        }
        if q > self.line.last {
            return n;
        }
        let m = self.line.slope;
        guarded::<K, W>(keys, q, 1, n - 1, self.line.predict(q), |pos, v| step(pos, v, q, m))
    }
}
