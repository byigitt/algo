//! Binary indexed trees: the textbook baseline and the padded ("holes")
//! variant that breaks power-of-two cache-set aliasing.

use super::{PrefixSum, prefetch_read, prefetch_write};

/// Leading path nodes [`HoleFenwick`] prefetches per batched operation (the
/// later nodes have many trailing zeros and are cache-hot). Measured at 2^24:
/// 2 → no gain, 4 → −10 %, 8 → −40 % (queries) / −40 % (updates).
const PATH_PREFETCH: usize = 8;

/// Below this size the whole tree stays in the M4's 16 MB L2 and batch
/// prefetching only costs instructions (2^20: query_batch 11 → 13 ns).
const PATH_PREFETCH_MIN_BYTES: usize = 16 << 20;

/// Textbook Fenwick tree: `t[k]` (1-indexed) holds `a[k - lowbit(k) .. k]`.
pub struct Fenwick {
    t: Vec<i64>,
}

impl PrefixSum for Fenwick {
    fn from_values(values: &[i64]) -> Self {
        let n = values.len();
        let mut t = vec![0i64; n + 1];
        t[1..].copy_from_slice(values);
        for k in 1..=n {
            let p = k + k.isolate_lowest_one();
            if p <= n {
                t[p] = t[p].wrapping_add(t[k]);
            }
        }
        Self { t }
    }

    fn len(&self) -> usize {
        self.t.len() - 1
    }

    #[inline]
    fn add(&mut self, i: usize, delta: i64) {
        let n = self.len();
        assert!(i < n, "index {i} out of range for {n} elements");
        let mut k = i + 1;
        while k <= n {
            self.t[k] = self.t[k].wrapping_add(delta);
            k += k.isolate_lowest_one();
        }
    }

    #[inline]
    fn prefix_sum(&self, mut k: usize) -> i64 {
        assert!(k <= self.len());
        let mut s = 0i64;
        while k != 0 {
            s = s.wrapping_add(self.t[k]);
            k &= k - 1;
        }
        s
    }

    fn lower_bound(&self, target: i64) -> usize {
        let n = self.len();
        let mut pos = 0;
        let mut rem = target;
        let mut step = if n == 0 { 0 } else { 1 << n.ilog2() };
        while step != 0 {
            if pos + step <= n && self.t[pos + step] < rem {
                pos += step;
                rem = rem.wrapping_sub(self.t[pos]);
            }
            step >>= 1;
        }
        pos
    }

    fn heap_bytes(&self) -> usize {
        self.t.capacity() * 8
    }
}

/// Fenwick tree stored at `hole(k) = k + (k >> S)`: one unused slot every
/// `2^S` entries, so entries `2^j` apart (the hot, high-lowbit nodes every
/// query and update funnels through) no longer map to the same cache set.
/// Extra memory `n / 2^S` slots. Logic identical to [`Fenwick`].
pub struct HoleFenwick<const S: u32> {
    t: Vec<i64>,
    n: usize,
    /// Path nodes to prefetch: `PATH_PREFETCH` or 0 for cache-sized trees.
    depth: usize,
}

impl<const S: u32> HoleFenwick<S> {
    #[inline(always)]
    const fn hole(k: usize) -> usize {
        k + (k >> S)
    }
}

impl<const S: u32> PrefixSum for HoleFenwick<S> {
    fn from_values(values: &[i64]) -> Self {
        let n = values.len();
        let mut t = vec![0i64; Self::hole(n) + 1];
        for (k, &v) in (1..).zip(values) {
            t[Self::hole(k)] = v;
        }
        for k in 1..=n {
            let p = k + k.isolate_lowest_one();
            if p <= n {
                t[Self::hole(p)] = t[Self::hole(p)].wrapping_add(t[Self::hole(k)]);
            }
        }
        let depth = if t.len() * 8 > PATH_PREFETCH_MIN_BYTES { PATH_PREFETCH } else { 0 };
        Self { t, n, depth }
    }

    fn len(&self) -> usize {
        self.n
    }

    #[inline]
    fn add(&mut self, i: usize, delta: i64) {
        let n = self.n;
        assert!(i < n, "index {i} out of range for {n} elements");
        let mut k = i + 1;
        while k <= n {
            let h = Self::hole(k);
            self.t[h] = self.t[h].wrapping_add(delta);
            k += k.isolate_lowest_one();
        }
    }

    #[inline]
    fn prefix_sum(&self, mut k: usize) -> i64 {
        assert!(k <= self.n);
        let mut s = 0i64;
        while k != 0 {
            // SAFETY: `0 < k <= n`, and `hole` is monotone, so
            // `hole(k) <= hole(n) < t.len()`.
            s = s.wrapping_add(unsafe { *self.t.get_unchecked(Self::hole(k)) });
            k &= k - 1;
        }
        s
    }

    fn lower_bound(&self, target: i64) -> usize {
        let n = self.n;
        let mut pos = 0;
        let mut rem = target;
        let mut step = if n == 0 { 0 } else { 1 << n.ilog2() };
        while step != 0 {
            if pos + step <= n && self.t[Self::hole(pos + step)] < rem {
                pos += step;
                rem = rem.wrapping_sub(self.t[Self::hole(pos)]);
            }
            step >>= 1;
        }
        pos
    }

    fn heap_bytes(&self) -> usize {
        self.t.capacity() * 8
    }

    #[inline(always)]
    fn prefetch_sum(&self, mut k: usize) {
        let t = self.t.as_ptr();
        for _ in 0..self.depth {
            if k == 0 || k > self.n {
                break;
            }
            prefetch_read(t.wrapping_add(Self::hole(k)));
            k &= k - 1;
        }
    }

    #[inline(always)]
    fn prefetch_add(&self, i: usize) {
        let t = self.t.as_ptr();
        let mut k = i.wrapping_add(1);
        for _ in 0..self.depth {
            if k == 0 || k > self.n {
                break;
            }
            prefetch_write(t.wrapping_add(Self::hole(k)));
            k += k.isolate_lowest_one();
        }
    }
}
