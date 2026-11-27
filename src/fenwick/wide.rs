//! Wide (B-ary) prefix trees, after algorithmica's "wide segment tree".
//!
//! Leaf layer: blocks of `B` lanes holding *inclusive* prefix sums inside the
//! block. Upper layers: nodes of `B` lanes holding *exclusive* prefix sums of
//! their children's totals (lane `c` = sum of children `0..c`). Hence
//! `sum(a[0..=q]) = leaf[q] + Σ_h upper_h[q >> (h + 1)·log2 B]`: one load per
//! layer, all addresses known up front. An update adds `x` to a lane suffix of
//! one node per layer, branch-free via a lane-index mask (auto-vectorised).

use super::{PrefixSum, prefetch_read, prefetch_write};

/// Layers at most this large stay cache-resident; batch drivers only
/// prefetch larger ones. Measured on M4 (2^20 and 2^24, batch modes):
/// 4 MiB beats 128 KiB by 5–25 %; 16 MiB loses 2× on wide8 at 2^24.
const PREFETCH_MIN_BYTES: usize = 4 << 20;

/// Upper layers, enough for 2^64 leaves at B = 4.
const MAX_LAYERS: usize = 32;

const LINE: usize = 128;

#[repr(C, align(128))]
#[derive(Clone, Copy)]
struct Line64([i64; 16]);

#[repr(C, align(128))]
#[derive(Clone, Copy)]
struct Line32([i32; 32]);

fn lines64(len: usize) -> Vec<Line64> {
    vec![Line64([0; 16]); len.div_ceil(16)]
}

/// `MASKS[64 - p..][..B]` has lanes `l >= p` set (`p <= 64`): a sliding
/// window instead of a `B x B` table (algorithmica) or per-lane compares.
static MASKS: [i64; 128] = {
    let mut m = [0i64; 128];
    let mut i = 64;
    while i < 128 {
        m[i] = -1;
        i += 1;
    }
    m
};

/// `node[l] += x` for every lane `l >= p` (none if `p >= B`), branch-free.
///
/// # Safety
/// `node` must be valid for `B` reads and writes of `i64`; `p <= B`.
#[inline(always)]
unsafe fn masked_add<const B: usize>(node: *mut i64, p: usize, x: i64) {
    // SAFETY: caller guarantees `B` valid lanes.
    let node = unsafe { &mut *node.cast::<[i64; B]>() };
    // SAFETY: `p <= B <= 64`, so `64 - p + B <= 128`.
    let mask: [i64; B] = unsafe { *MASKS.as_ptr().add(64 - p).cast::<[i64; B]>() };
    let mut v: [i64; B] = *node;
    for (v, m) in v.iter_mut().zip(mask) {
        *v = v.wrapping_add(x & m);
    }
    *node = v;
}

/// Number of lanes of the `B`-lane node at `node` holding a value `< t`.
///
/// # Safety
/// `node` must be valid for `B` reads of `i64`.
#[inline(always)]
unsafe fn count_less<const B: usize>(node: *const i64, t: i64) -> usize {
    // SAFETY: caller guarantees `B` valid lanes.
    let node = unsafe { &*node.cast::<[i64; B]>() };
    node.iter().map(|&v| (v < t) as usize).sum()
}

/// Upper layers over `m` children, `B` lanes per node, exclusive prefix sums.
struct Upper<const B: usize> {
    data: Vec<Line64>,
    /// Start of layer `h` (bottom = 0) in `i64` units, multiple of `B`.
    off: [usize; MAX_LAYERS],
    layers: usize,
    /// Bottom layers larger than [`PREFETCH_MIN_BYTES`].
    cold: usize,
}

impl<const B: usize> Upper<B> {
    const SHIFT: u32 = {
        assert!(B.is_power_of_two() && B >= 4 && B <= 64);
        B.trailing_zeros()
    };

    /// Build over the children's totals.
    fn new(mut totals: Vec<i64>) -> Self {
        let mut off = [0; MAX_LAYERS];
        let mut layers = 0;
        let mut cold = 0;
        let mut len = 0;
        let mut m = totals.len();
        while m > 1 {
            off[layers] = len;
            let size = m.div_ceil(B) * B;
            if size * 8 > PREFETCH_MIN_BYTES && cold == layers {
                cold += 1;
            }
            len += size;
            layers += 1;
            m = m.div_ceil(B);
        }
        let mut data = lines64(len);
        let t: &mut [i64] = {
            let p = data.as_mut_ptr().cast::<i64>();
            // SAFETY: `data` holds `16 * data.len() >= len` initialised i64s.
            unsafe { std::slice::from_raw_parts_mut(p, data.len() * 16) }
        };
        for &o in &off[..layers] {
            let mut next = Vec::with_capacity(totals.len().div_ceil(B));
            for (node, chunk) in totals.chunks(B).enumerate() {
                let base = o + node * B;
                let mut s = 0i64;
                for (lane, &c) in chunk.iter().enumerate() {
                    t[base + lane] = s;
                    s = s.wrapping_add(c);
                }
                // Lanes of absent children: the node total.
                t[base + chunk.len()..base + B].fill(s);
                next.push(s);
            }
            totals = next;
        }
        Self { data, off, layers, cold }
    }

    #[inline(always)]
    fn ptr(&self) -> *const i64 {
        self.data.as_ptr().cast()
    }

    /// Sum of the totals of children `0..j`. `j` must be `< m`.
    #[inline(always)]
    fn sum(&self, j: usize) -> i64 {
        let t = self.ptr();
        let mut s = 0i64;
        let mut c = j;
        for &o in &self.off[..self.layers] {
            // SAFETY: `j < m`, so `c = j >> h·SHIFT` is below the child count
            // of layer h, whose nodes are all allocated.
            s = s.wrapping_add(unsafe { *t.add(o + c) });
            c >>= Self::SHIFT;
        }
        s
    }

    /// Add `x` to child `j`'s total. `j` must be `< m`.
    #[inline(always)]
    fn add(&mut self, j: usize, x: i64) {
        let t = self.data.as_mut_ptr().cast::<i64>();
        let mut c = j;
        for &o in &self.off[..self.layers] {
            // SAFETY: as in `sum`; the node of child `c` has `B` lanes.
            unsafe { masked_add::<B>(t.add(o + (c & !(B - 1))), (c & (B - 1)) + 1, x) };
            c >>= Self::SHIFT;
        }
    }

    /// Descend for `rem` (`0 < rem <= total`, non-negative children): the
    /// child `j` with `sum(j) < rem <= sum(j + 1)` and `rem - sum(j)`.
    #[inline(always)]
    fn descend(&self, mut rem: i64) -> (usize, i64) {
        let t = self.ptr();
        let mut node = 0;
        for &o in self.off[..self.layers].iter().rev() {
            let base = o + node * B;
            // SAFETY: `node` names an existing node of layer h (lane 0 is 0 <
            // rem, and lanes past the last real child hold the node total,
            // which is >= rem by induction, so `c` is a real child).
            let c = unsafe { count_less::<B>(t.add(base), rem) } - 1;
            rem = rem.wrapping_sub(unsafe { *t.add(base + c) });
            node = node * B + c;
        }
        (node, rem)
    }

    #[inline(always)]
    fn prefetch_sum(&self, j: usize) {
        let t = self.ptr();
        let mut c = j;
        for &o in &self.off[..self.cold] {
            prefetch_read(t.wrapping_add(o + c));
            c >>= Self::SHIFT;
        }
    }

    #[inline(always)]
    fn prefetch_add(&self, j: usize) {
        let t = self.ptr();
        let mut c = j;
        for &o in &self.off[..self.cold] {
            let node = t.wrapping_add(o + (c & !(B - 1)));
            for l in (0..B).step_by(LINE / 8) {
                prefetch_write(node.wrapping_add(l));
            }
            c >>= Self::SHIFT;
        }
    }

    fn heap_bytes(&self) -> usize {
        self.data.capacity() * LINE
    }
}

/// Wide prefix tree over `i64`: leaf blocks of `L` lanes, upper nodes of `U`
/// lanes (default `U = L`; 16 lanes = one 128 B M4 line). Query: one load
/// per layer; update: one masked add per layer (`L` or `U` lanes). Memory
/// `≈ 8 · (1 + 1/L + 1/(L·U) + …)` bytes per element.
pub struct WideTree<const L: usize, const U: usize = L> {
    leaf: Vec<Line64>,
    upper: Upper<U>,
    n: usize,
    total: i64,
    cold_leaf: bool,
}

impl<const L: usize, const U: usize> WideTree<L, U> {
    const SHIFT: u32 = {
        assert!(L.is_power_of_two() && L >= 4 && L <= 64);
        L.trailing_zeros()
    };
}

impl<const L: usize, const U: usize> PrefixSum for WideTree<L, U> {
    fn from_values(values: &[i64]) -> Self {
        let n = values.len();
        let blocks = n.div_ceil(L).max(1);
        let mut leaf = lines64(blocks * L);
        let mut totals = Vec::with_capacity(blocks);
        {
            let p = leaf.as_mut_ptr().cast::<i64>();
            // SAFETY: `leaf` holds at least `blocks * L` initialised i64s.
            let t = unsafe { std::slice::from_raw_parts_mut(p, blocks * L) };
            for (block, out) in t.as_chunks_mut::<L>().0.iter_mut().enumerate() {
                let src = values.get(block * L..).unwrap_or(&[]);
                let mut s = 0i64;
                for (lane, o) in out.iter_mut().enumerate() {
                    s = s.wrapping_add(src.get(lane).copied().unwrap_or(0));
                    *o = s;
                }
                totals.push(s);
            }
        }
        let total = totals.iter().fold(0i64, |a, &b| a.wrapping_add(b));
        Self {
            cold_leaf: blocks * L * 8 > PREFETCH_MIN_BYTES,
            leaf,
            upper: Upper::new(totals),
            n,
            total,
        }
    }

    fn len(&self) -> usize {
        self.n
    }

    #[inline]
    fn add(&mut self, i: usize, delta: i64) {
        let n = self.n;
        assert!(i < n, "index {i} out of range for {n} elements");
        self.total = self.total.wrapping_add(delta);
        let t = self.leaf.as_mut_ptr().cast::<i64>();
        // SAFETY: `i < n <= blocks * L`, so the whole block of `i` exists.
        unsafe { masked_add::<L>(t.add(i & !(L - 1)), i & (L - 1), delta) };
        self.upper.add(i >> Self::SHIFT, delta);
    }

    #[inline]
    fn prefix_sum(&self, k: usize) -> i64 {
        assert!(k <= self.n);
        let q = k.saturating_sub(1);
        // SAFETY: `q < max(n, 1) <= blocks * L`.
        let s = unsafe { *self.leaf.as_ptr().cast::<i64>().add(q) }.wrapping_add(self.upper.sum(q >> Self::SHIFT));
        if k == 0 { 0 } else { s }
    }

    fn lower_bound(&self, target: i64) -> usize {
        if target <= 0 {
            return 0;
        }
        if self.total < target {
            return self.n;
        }
        let (j, rem) = self.upper.descend(target);
        // SAFETY: `j` is a real block (see `Upper::descend`).
        let c = unsafe { count_less::<L>(self.leaf.as_ptr().cast::<i64>().add(j * L), rem) };
        (j * L + c).min(self.n)
    }

    fn heap_bytes(&self) -> usize {
        self.leaf.capacity() * LINE + self.upper.heap_bytes()
    }

    #[inline(always)]
    fn prefetch_sum(&self, k: usize) {
        let q = k.saturating_sub(1);
        if self.cold_leaf {
            prefetch_read(self.leaf.as_ptr().cast::<i64>().wrapping_add(q));
        }
        self.upper.prefetch_sum(q >> Self::SHIFT);
    }

    #[inline(always)]
    fn prefetch_add(&self, i: usize) {
        if self.cold_leaf {
            let node = self.leaf.as_ptr().cast::<i64>().wrapping_add(i & !(L - 1));
            for l in (0..L).step_by(LINE / 8) {
                prefetch_write(node.wrapping_add(l));
            }
        }
        self.upper.prefetch_add(i >> Self::SHIFT);
    }
}

/// `MASKS32[64 - p..][..B]` has lanes `l >= p` set (`p <= 64`).
static MASKS32: [i32; 128] = {
    let mut m = [0i32; 128];
    let mut i = 64;
    while i < 128 {
        m[i] = -1;
        i += 1;
    }
    m
};

/// Wide prefix tree with `L`-lane `i32` leaf blocks and `i64` upper layers of
/// `U` lanes. Default `L = 32, U = 16` (one 128 B line per node everywhere):
/// `≈ 4.27` bytes per element instead of 8.
///
/// Leaves store in-block inclusive prefix sums modulo 2^32, so results equal
/// [`super::Fenwick`]'s exactly as long as every *in-block* partial sum
/// `a[L·b] + … + a[L·b + l]` (at most `L` consecutive elements starting at a
/// multiple of `L`) lies in `i32` when queried; upper layers and the result
/// are full wrapping `i64`. Typical fit: counters and frequency tables.
/// Violating the precondition gives wrong sums, never UB.
pub struct NarrowTree<const L: usize = 32, const U: usize = 16> {
    leaf: Vec<Line32>,
    upper: Upper<U>,
    n: usize,
    total: i64,
    cold_leaf: bool,
}

impl<const L: usize, const U: usize> NarrowTree<L, U> {
    const SHIFT: u32 = {
        assert!(L.is_power_of_two() && L >= 4 && L <= 64);
        L.trailing_zeros()
    };

    #[inline(always)]
    fn leaf_ptr(&self) -> *const i32 {
        self.leaf.as_ptr().cast()
    }
}

impl<const L: usize, const U: usize> PrefixSum for NarrowTree<L, U> {
    fn from_values(values: &[i64]) -> Self {
        let n = values.len();
        let blocks = n.div_ceil(L).max(1);
        let mut leaf = vec![Line32([0; 32]); (blocks * L).div_ceil(32)];
        let mut totals = Vec::with_capacity(blocks);
        {
            let p = leaf.as_mut_ptr().cast::<i32>();
            // SAFETY: `leaf` holds at least `blocks * L` initialised i32s.
            let t = unsafe { std::slice::from_raw_parts_mut(p, blocks * L) };
            for (block, out) in t.as_chunks_mut::<L>().0.iter_mut().enumerate() {
                let src = values.get(block * L..).unwrap_or(&[]);
                let mut s = 0i64;
                for (lane, o) in out.iter_mut().enumerate() {
                    s = s.wrapping_add(src.get(lane).copied().unwrap_or(0));
                    *o = s as i32;
                }
                totals.push(s);
            }
        }
        let total = totals.iter().fold(0i64, |a, &b| a.wrapping_add(b));
        Self {
            cold_leaf: blocks * L * 4 > PREFETCH_MIN_BYTES,
            leaf,
            upper: Upper::new(totals),
            n,
            total,
        }
    }

    fn len(&self) -> usize {
        self.n
    }

    #[inline]
    fn add(&mut self, i: usize, delta: i64) {
        let n = self.n;
        assert!(i < n, "index {i} out of range for {n} elements");
        self.total = self.total.wrapping_add(delta);
        let x = delta as i32;
        // SAFETY: `i < n <= blocks * L`, so the whole block of `i` exists;
        // `i % L < L <= 64` keeps the mask window inside `MASKS32`.
        unsafe {
            let node = &mut *self.leaf.as_mut_ptr().cast::<i32>().add(i & !(L - 1)).cast::<[i32; L]>();
            let mask: [i32; L] = *MASKS32.as_ptr().add(64 - (i & (L - 1))).cast::<[i32; L]>();
            let mut v = *node;
            for (v, m) in v.iter_mut().zip(mask) {
                *v = v.wrapping_add(x & m);
            }
            *node = v;
        }
        self.upper.add(i >> Self::SHIFT, delta);
    }

    #[inline]
    fn prefix_sum(&self, k: usize) -> i64 {
        assert!(k <= self.n);
        let q = k.saturating_sub(1);
        // SAFETY: `q < max(n, 1) <= blocks * L`.
        let s = (unsafe { *self.leaf_ptr().add(q) } as i64).wrapping_add(self.upper.sum(q >> Self::SHIFT));
        if k == 0 { 0 } else { s }
    }

    fn lower_bound(&self, target: i64) -> usize {
        if target <= 0 {
            return 0;
        }
        if self.total < target {
            return self.n;
        }
        let (j, rem) = self.upper.descend(target);
        // SAFETY: `j` is a real block (see `Upper::descend`).
        let node = unsafe { &*self.leaf_ptr().add(j * L).cast::<[i32; L]>() };
        let c: usize = node.iter().map(|&v| ((v as i64) < rem) as usize).sum();
        (j * L + c).min(self.n)
    }

    fn heap_bytes(&self) -> usize {
        self.leaf.capacity() * LINE + self.upper.heap_bytes()
    }

    #[inline(always)]
    fn prefetch_sum(&self, k: usize) {
        let q = k.saturating_sub(1);
        if self.cold_leaf {
            prefetch_read(self.leaf_ptr().wrapping_add(q));
        }
        self.upper.prefetch_sum(q >> Self::SHIFT);
    }

    #[inline(always)]
    fn prefetch_add(&self, i: usize) {
        if self.cold_leaf {
            prefetch_write(self.leaf_ptr().wrapping_add(i & !(L - 1)));
        }
        self.upper.prefetch_add(i >> Self::SHIFT);
    }
}
