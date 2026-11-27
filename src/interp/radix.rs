//! Radix-table first level + guarded interpolation inside the bucket.

use super::guard::{guarded, mulhi, step, tiny};
use super::{Key, LowerBound};

/// Learned-index style search: `table[b]` is the first index whose key `x`
/// has bucket `bucket(x - min) >= b`, so a query's bucket brackets its
/// answer with two adjacent loads. Every bucket covers a power-of-two key
/// width `2^sh`, so the in-bucket predictor (the bucket's own line,
/// `count / 2^sh`) is a shift and a multiply, no division. It drives the
/// progress-guarded block-probe loop of [`super::GuardedSip`].
///
/// Bucketing (`LOG`):
/// - `false` (RadixSpline / PGM first level): top `k` bits of `x - min`,
///   `2^k + 1` entries.
/// - `true` (HDR-histogram / float-like): exponent of `x - min` plus its
///   next `k` bits, so every power-of-two range of `x - min` gets `2^k`
///   buckets. `(BITS + 1 - k) * 2^k + 2` entries at most. Follows skewed
///   (exponential, log-normal) data that the linear table lumps into bucket 0.
///
/// Memory: 4 bytes per entry, independent of `n`. Requires `n < 2^32`.
pub struct RadixSip<'a, K, const W: usize = 32, const LOG: bool = false> {
    keys: &'a [K],
    first: K,
    last: K,
    /// Linear: shift. Log: mantissa bits.
    param: u32,
    table: Box<[u32]>,
}

/// [`RadixSip`] with logarithmic (HDR) bucketing.
pub type LogRadixSip<'a, K, const W: usize = 32> = RadixSip<'a, K, W, true>;

impl<'a, K: Key, const W: usize, const LOG: bool> RadixSip<'a, K, W, LOG> {
    /// `(bucket, log2 of its key width)` of `d = x - min`.
    #[inline(always)]
    fn bucket(param: u32, d: u64) -> (usize, u32) {
        if LOG {
            // e = top bit of d, at least `param` so small d map to themselves.
            let e = u64::BITS - 1 - (d | (1 << param)).leading_zeros();
            let sh = e - param;
            ((((sh as u64 + 1) << param) + (d >> sh) - (1 << param)) as usize, sh)
        } else {
            ((d >> param) as usize, param)
        }
    }

    /// `keys` must be sorted ascending. Linear: `2^k` buckets, `1 <= k <= 30`.
    /// Log: `k` bits below the exponent, `0 <= k <= 24`. O(n + table) build.
    pub fn new(keys: &'a [K], k: u32) -> Self {
        debug_assert!(keys.is_sorted());
        let n = keys.len();
        assert!(n < u32::MAX as usize, "indices are stored as u32");
        let (first, last) = match keys {
            [] => (K::default(), K::default()),
            [f, .., l] => (*f, *l),
            [x] => (*x, *x),
        };
        let range = last.to_u64() - first.to_u64();
        let param = if LOG {
            assert!(k <= 24);
            k
        } else {
            assert!((1..=30).contains(&k));
            (u64::BITS - range.leading_zeros()).saturating_sub(k)
        };
        let buckets = Self::bucket(param, range).0 + 1;
        let mut table = vec![n as u32; buckets + 1].into_boxed_slice();
        let mut b = 0;
        for (i, &x) in keys.iter().enumerate() {
            let bx = Self::bucket(param, x.to_u64() - first.to_u64()).0;
            while b <= bx {
                table[b] = i as u32;
                b += 1;
            }
        }
        RadixSip { keys, first, last, param, table }
    }

    /// Largest `k` whose table has at most `max_entries` entries (at least
    /// the smallest table).
    pub fn with_max_entries(keys: &'a [K], max_entries: usize) -> Self {
        let range = match keys {
            [f, .., l] => l.to_u64() - f.to_u64(),
            _ => 0,
        };
        let entries = |k: u32| {
            let param = if LOG { k } else { (u64::BITS - range.leading_zeros()).saturating_sub(k) };
            Self::bucket(param, range).0 + 2
        };
        let ks = if LOG { 0..=24 } else { 1..=30 };
        let k = ks.clone().rev().find(|&k| entries(k) <= max_entries).unwrap_or(*ks.start());
        Self::new(keys, k)
    }
}

impl<K: Key, const W: usize, const LOG: bool> LowerBound<K> for RadixSip<'_, K, W, LOG> {
    #[inline]
    fn lower_bound(&self, q: K) -> usize {
        let keys = self.keys;
        let n = keys.len();
        if n <= W {
            return tiny(keys, q);
        }
        if q <= self.first {
            return 0;
        }
        if q > self.last {
            return n;
        }
        let d = q.to_u64() - self.first.to_u64();
        let (b, sh) = Self::bucket(self.param, d);
        // b + 1 < table.len() because d <= range; answer in [lo, hi].
        let (lo, hi) = (self.table[b] as usize, self.table[b + 1] as usize);
        let count = (hi - lo) as u64;
        // Bucket slope count / 2^sh as m / 2^64 (saturating when >= 1).
        let m = ((count as u128) << (64 - sh)).min(u64::MAX as u128) as u64;
        let off = d & ((1u64 << sh) - 1);
        let p = lo + mulhi(off, m) as usize;
        guarded::<K, W>(keys, q, lo, hi, p, |pos, v| step(pos, v, q, m))
    }

    fn extra_bytes(&self) -> usize {
        self.table.len() * 4
    }
}
