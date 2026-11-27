//! Rank predictors that use key arithmetic only (no key comparisons): a
//! radix table of predicted ranks at bucket boundaries plus linear
//! interpolation inside the bucket.
//!
//! The bucketing is the one of [`crate::interp::RadixSip`] /
//! [`crate::interp::LogRadixSip`] (re-implemented here because those types
//! do not expose their prediction): `LOG = false` uses the top `k` bits of
//! `x - min`; `LOG = true` uses the exponent of `x - min` plus its next `k`
//! bits (HDR histogram), which follows log-normal / exponential data.
//!
//! The table can come from
//! - [`RadixModel::from_sorted`]: the sorted array itself (search),
//! - [`RadixModel::from_sample`]: bucket counts of an `s`-key sample scaled
//!   by `n / s` (sample-only predictor, like the sample front end of
//!   [`crate::sort`]), or the counts of all keys when `s >= n` (one exact
//!   counting pass; error then bounded by the bucket's population).

use crate::graph::generate::Rng;

/// Predicted rank = `table[b] + (offset in bucket) * (table[b+1] - table[b]) / width(b)`.
pub struct RadixModel<const LOG: bool = false> {
    first: u64,
    range: u64,
    /// Linear: shift. Log: mantissa bits.
    param: u32,
    /// Predicted rank of each bucket's first key; `table[last] = n`.
    table: Box<[u32]>,
}

impl<const LOG: bool> RadixModel<LOG> {
    /// `(bucket, log2 of its key width)` of `d = x - min`.
    #[inline(always)]
    fn bucket(param: u32, d: u64) -> (usize, u32) {
        if LOG {
            let e = u64::BITS - 1 - (d | (1 << param)).leading_zeros();
            let sh = e - param;
            ((((sh as u64 + 1) << param) + (d >> sh) - (1 << param)) as usize, sh)
        } else {
            ((d >> param) as usize, param)
        }
    }

    fn param_for(k: u32, range: u64) -> u32 {
        if LOG {
            assert!(k <= 24);
            k
        } else {
            assert!((1..=30).contains(&k));
            (u64::BITS - range.leading_zeros()).saturating_sub(k)
        }
    }

    /// Largest `k` whose table has at most `max_entries` entries.
    pub fn k_for_entries(range: u64, max_entries: usize) -> u32 {
        let entries = |k: u32| Self::bucket(Self::param_for(k, range), range).0 + 2;
        let ks = if LOG { 0..=24 } else { 1..=30 };
        ks.clone().rev().find(|&k| entries(k) <= max_entries).unwrap_or(*ks.start())
    }

    /// Exact table from sorted `keys` (`n < 2^32`), at most `max_entries`
    /// entries. O(n + table) time, no comparisons.
    pub fn from_sorted(keys: &[u64], max_entries: usize) -> Self {
        let n = keys.len();
        assert!(n < u32::MAX as usize);
        let (first, last) = match keys {
            [] => (0, 0),
            [f, .., l] => (*f, *l),
            [x] => (*x, *x),
        };
        let range = last - first;
        let param = Self::param_for(Self::k_for_entries(range, max_entries), range);
        let buckets = Self::bucket(param, range).0 + 1;
        let mut table = vec![n as u32; buckets + 1].into_boxed_slice();
        let mut b = 0;
        for (i, &x) in keys.iter().enumerate() {
            let bx = Self::bucket(param, x - first).0;
            while b <= bx {
                table[b] = i as u32;
                b += 1;
            }
        }
        RadixModel { first, range, param, table }
    }

    /// Table from the bucket counts of `s` keys drawn uniformly (with
    /// replacement) from unsorted `keys`, scaled to `n = keys.len()`; all
    /// keys, in order, when `s >= n`. The key range is the sample's; keys
    /// outside it are clamped to the end buckets.
    pub fn from_sample(keys: &[u64], s: usize, max_entries: usize, seed: u64) -> Self {
        let n = keys.len();
        assert!(n < u32::MAX as usize);
        let sample: Vec<u64> = if s >= n {
            keys.to_vec()
        } else {
            let mut rng = Rng::new(seed);
            (0..s.max(1)).map(|_| keys[rng.below(n as u64) as usize]).collect()
        };
        let (mut first, mut last) = (u64::MAX, 0);
        for &x in &sample {
            first = first.min(x);
            last = last.max(x);
        }
        if sample.is_empty() {
            first = 0;
        }
        let range = last - first;
        let param = Self::param_for(Self::k_for_entries(range, max_entries), range);
        let buckets = Self::bucket(param, range).0 + 1;
        let mut count = vec![0u64; buckets];
        for &x in &sample {
            count[Self::bucket(param, x - first).0] += 1;
        }
        let m = sample.len().max(1) as u128;
        let mut table = vec![0u32; buckets + 1].into_boxed_slice();
        let mut acc = 0u64;
        for b in 0..buckets {
            table[b] = (acc as u128 * n as u128 / m) as u32;
            acc += count[b];
        }
        table[buckets] = n as u32;
        RadixModel { first, range, param, table }
    }

    /// Mixes the table with the uniform-over-buckets CDF:
    /// `table[b] = (1 - lam) * table[b] + lam * n * b / buckets`, `lam =
    /// num / den`. Every bucket then gets at least `lam * n / buckets`
    /// predicted ranks, so no bucket of the key range collapses onto one
    /// prediction because the sample missed it (see `docs/asymptotic/predict.md`,
    /// "Possible new bound").
    pub fn mix_uniform(mut self, num: u64, den: u64) -> Self {
        assert!(num <= den && den > 0);
        let last = self.table.len() - 1;
        let n = self.table[last] as u128;
        for (b, t) in self.table.iter_mut().enumerate() {
            let uni = n * b as u128 / last as u128;
            *t = (((den - num) as u128 * *t as u128 + num as u128 * uni) / den as u128) as u32;
        }
        self
    }

    /// Predicted lower-bound index of `q`, in `[0, n]`.
    #[inline]
    pub fn predict(&self, q: u64) -> usize {
        let d = q.saturating_sub(self.first).min(self.range);
        let (b, sh) = Self::bucket(self.param, d);
        let (lo, hi) = (self.table[b] as u64, self.table[b + 1] as u64);
        let off = d & ((1u64 << sh) - 1);
        (lo + ((off as u128 * (hi - lo) as u128) >> sh) as u64) as usize
    }

    pub fn extra_bytes(&self) -> usize {
        self.table.len() * 4
    }
}
