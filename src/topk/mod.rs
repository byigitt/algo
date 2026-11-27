//! Exact k smallest of a `u32` / `f32` slice or stream, returned sorted
//! ascending, in O(k) extra memory and without mutating or copying the input.
//!
//! [`KSmallest`] keeps a candidate buffer of `c·k` keys (plus a 64-key
//! landing zone) and a bound `lim`: once `k` keys are held, `lim` is the
//! current k-th smallest minus one, and only keys `<= lim` (strictly smaller
//! than the k-th) can still change the answer. Equal keys are
//! indistinguishable, so dropping ties never changes the multiset.
//!
//! The input is consumed in blocks of 64. A block is skipped when its
//! minimum key exceeds `lim` (one NEON `umin` tree + `uminv`); otherwise its
//! survivors are compacted into the buffer (table-shuffle compaction ported
//! from [`crate::scan::compact`]). When the buffer fills,
//! `select_nth_unstable` keeps the k smallest and tightens `lim`.
//!
//! Two transplants on top:
//! - the two halves of each slice (or streamed chunk) are filtered in one
//!   loop, which overlaps the latency of the two reduction chains, and
//!   lets a descending input's small second half tighten the bound early;
//! - slice API only, a warm start: the j-th smallest of 128 evenly spaced
//!   16-key runs seeds `lim`. When `j < k` it is only an estimate; if fewer
//!   than `k` keys turn out to be `<= lim`, the slice is rescanned with the
//!   provably safe `j = k` seed, so the result is always exact.
//!
//! `f32` is ordered by [`f32::total_cmp`] through the usual monotone bit
//! transform ([`f32_key`]): `-NaN < -inf < … < -0.0 < +0.0 < … < +inf < +NaN`.
//! NaNs therefore take part like any other value: positive NaNs are the
//! largest keys (returned only when fewer than `k` other values exist),
//! negative NaNs (sign bit set) the smallest. Payloads are preserved.

#[cfg(target_arch = "x86_64")]
mod avx2;
mod kernel;
mod radix;
#[cfg(test)]
mod tests;

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::marker::PhantomData;

use kernel::BLOCK;

mod sealed {
    pub trait Sealed {}
    impl Sealed for u32 {}
    impl Sealed for f32 {}
}

/// Element types with an order-preserving `u32` key.
pub trait Key: Copy + sealed::Sealed {
    /// Monotone key: `a < b` in the element order iff `a.key() < b.key()`.
    fn key(self) -> u32;
    /// Inverse of [`Key::key`].
    fn from_key(k: u32) -> Self;
    /// Loads 4 elements as keys.
    ///
    /// # Safety
    /// `p` must be valid for reading 4 elements.
    #[cfg(target_arch = "aarch64")]
    #[doc(hidden)]
    unsafe fn load4(p: *const Self) -> core::arch::aarch64::uint32x4_t;
}

impl Key for u32 {
    #[inline(always)]
    fn key(self) -> u32 {
        self
    }
    #[inline(always)]
    fn from_key(k: u32) -> Self {
        k
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load4(p: *const Self) -> core::arch::aarch64::uint32x4_t {
        // SAFETY: forwarded from the caller.
        unsafe { core::arch::aarch64::vld1q_u32(p) }
    }
}

/// `f32` → `u32` key ordering like [`f32::total_cmp`]: negative values get
/// all bits flipped, non-negative ones only the sign bit.
#[inline(always)]
pub fn f32_key(x: f32) -> u32 {
    let b = x.to_bits();
    b ^ (((b as i32) >> 31) as u32 | 0x8000_0000)
}

/// Inverse of [`f32_key`].
#[inline(always)]
pub fn f32_from_key(k: u32) -> f32 {
    f32::from_bits(if k & 0x8000_0000 != 0 { k ^ 0x8000_0000 } else { !k })
}

impl Key for f32 {
    #[inline(always)]
    fn key(self) -> u32 {
        f32_key(self)
    }
    #[inline(always)]
    fn from_key(k: u32) -> Self {
        f32_from_key(k)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load4(p: *const Self) -> core::arch::aarch64::uint32x4_t {
        use core::arch::aarch64::*;
        // SAFETY: forwarded from the caller.
        unsafe {
            let x = vld1q_u32(p.cast::<u32>());
            let s = vreinterpretq_u32_s32(vshrq_n_s32::<31>(vreinterpretq_s32_u32(x)));
            veorq_u32(x, vorrq_u32(s, vdupq_n_u32(0x8000_0000)))
        }
    }
}

/// Tuning knobs of the pruned buffer (benchmarks sweep them).
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Buffer holds `max(factor·k, k + min_slack)` candidates before shrinking.
    pub factor: usize,
    /// Lower bound on `cap - k` so small `k` does not shrink every few keys.
    pub min_slack: usize,
    /// Filter the two halves of each slice (or streamed chunk) in one loop.
    pub interleave: bool,
    /// Slice API: seed the bound from a 2048-key block sample.
    pub sample: bool,
    /// Use NEON or runtime-detected AVX2 block kernels when available.
    pub simd: bool,
}

/// Tuned defaults (see `docs/results/topk.md`).
pub const DEFAULT: Config =
    Config { factor: 4, min_slack: 64, interleave: true, sample: true, simd: true };

/// Warm-start sample: `SAMPLE_GROUPS` evenly spaced runs of `GROUP` keys.
const GROUP: usize = 16;
const SAMPLE_GROUPS: usize = 128;
const SAMPLE: usize = SAMPLE_GROUPS * GROUP;

/// Streaming exact k smallest with a pruned `c·k` candidate buffer.
///
/// Memory: `4 · (cap + 64)` bytes at most, `cap = max(factor·k, k + min_slack)`
/// (`16·k + 256` bytes for `k >= 22` with [`DEFAULT`]); the slice entry
/// points also need 8 KiB for the warm-start sample (in the same buffer), and
/// the final radix sort a 24 KiB stack histogram. The buffer grows lazily, so
/// a huge `k` over a short stream only pays for what it holds.
pub struct KSmallest<T: Key = u32> {
    k: usize,
    cap: usize,
    buf: Vec<u32>,
    n: usize,
    /// Keys `<= lim` are accepted.
    lim: u32,
    /// `k` copies of key 0 are held: nothing can improve the answer.
    done: bool,
    shrunk: bool,
    simd: bool,
    interleave: bool,
    _t: PhantomData<T>,
}

impl<T: Key> KSmallest<T> {
    /// Empty accumulator for the `k` smallest, with [`DEFAULT`] tuning.
    pub fn new(k: usize) -> Self {
        Self::with_config(k, DEFAULT)
    }

    /// Empty accumulator with explicit tuning.
    pub fn with_config(k: usize, cfg: Config) -> Self {
        let cap = k.saturating_mul(cfg.factor.max(1)).max(k.saturating_add(cfg.min_slack.max(1)));
        Self {
            k,
            cap,
            buf: Vec::new(),
            n: 0,
            lim: u32::MAX,
            done: k == 0,
            shrunk: false,
            simd: cfg.simd,
            interleave: cfg.interleave,
            _t: PhantomData,
        }
    }

    /// Offers one element.
    #[inline]
    pub fn push(&mut self, x: T) {
        if !self.done {
            self.push_key(x.key());
        }
    }

    /// Offers every element of `xs`, in blocks of 64 with the skip test.
    pub fn extend_from_slice(&mut self, xs: &[T]) {
        self.run(xs);
    }

    /// Bytes currently allocated for candidates.
    pub fn memory_bytes(&self) -> usize {
        self.buf.capacity() * size_of::<u32>()
    }

    /// The k smallest offered so far (all of them if fewer), ascending.
    pub fn into_sorted_vec(self) -> Vec<T> {
        let (k, n) = (self.k, self.n);
        let mut b = self.buf;
        if n > k {
            b[..n].select_nth_unstable(k - 1);
        }
        let m = n.min(k);
        if m < radix::MIN_LEN {
            b[..m].sort_unstable();
        } else if b.len() >= 2 * m {
            let (keys, scratch) = b.split_at_mut(m);
            radix::sort(keys, scratch);
        } else {
            radix::sort(&mut b[..m], &mut vec![0; m]);
        }
        b.truncate(m);
        // Same size and alignment: collects in place.
        b.into_iter().map(T::from_key).collect()
    }

    #[inline]
    fn push_key(&mut self, key: u32) {
        if key <= self.lim {
            if self.buf.len() <= self.n {
                self.grow(self.n + 1);
            }
            self.buf[self.n] = key;
            self.n += 1;
            if self.n >= self.cap {
                self.shrink();
            }
        }
    }

    #[cold]
    fn grow(&mut self, need: usize) {
        // `n < cap` between calls, so `cap + 64` always covers a block.
        let len = (2 * self.buf.len()).max(256).min(self.cap + BLOCK).max(need);
        self.buf.reserve_exact(len - self.buf.len());
        self.buf.resize(len, 0);
    }

    /// Keeps the k smallest candidates and tightens the bound to "strictly
    /// below the k-th".
    fn shrink(&mut self) {
        let k = self.k;
        let (_, &mut kth, _) = self.buf[..self.n].select_nth_unstable(k - 1);
        self.n = k;
        self.shrunk = true;
        match kth.checked_sub(1) {
            Some(l) => self.lim = l,
            None => self.done = true,
        }
    }

    #[inline(always)]
    fn absorb<const SIMD: bool>(&mut self, block: &[T]) {
        if self.buf.len() < self.n + BLOCK {
            self.grow(self.n + BLOCK);
        }
        self.n += kernel::compact64::<T, SIMD>(block, self.lim, &mut self.buf[self.n..]);
        // With `lim == 0`, k held keys are all 0: done without waiting for `cap`.
        if self.n >= self.cap || (self.lim == 0 && self.n >= self.k) {
            self.shrink();
        }
    }

    fn feed<const SIMD: bool>(&mut self, xs: &[T]) {
        let full = xs.len() / BLOCK * BLOCK;
        let mut i = 0;
        while !self.done {
            i = kernel::find::<T, SIMD>(xs, i, full, self.lim);
            if i == full {
                break;
            }
            self.absorb::<SIMD>(&xs[i..i + BLOCK]);
            i += BLOCK;
        }
        for &x in &xs[full..] {
            if self.done {
                return;
            }
            self.push_key(x.key());
        }
    }

    /// [`Self::feed`] over the two halves of `xs` in one loop.
    fn feed2<const SIMD: bool>(&mut self, xs: &[T]) {
        let half = xs.len() / (2 * BLOCK) * BLOCK;
        let mut d = 0;
        while d < half && !self.done {
            d += kernel::find2::<T, SIMD>(xs, d, half + d, half - d, self.lim);
            if d == half {
                break;
            }
            // Only one of the two blocks needs to have a hit.
            if kernel::min64::<T, SIMD>(&xs[d..]) <= self.lim {
                self.absorb::<SIMD>(&xs[d..d + BLOCK]);
            }
            if !self.done && kernel::min64::<T, SIMD>(&xs[half + d..]) <= self.lim {
                self.absorb::<SIMD>(&xs[half + d..half + d + BLOCK]);
            }
            d += BLOCK;
        }
        self.feed::<SIMD>(&xs[2 * half..]);
    }

    fn run(&mut self, xs: &[T]) {
        match (self.simd, self.interleave) {
            (true, true) => self.feed2::<true>(xs),
            (true, false) => self.feed::<true>(xs),
            (false, true) => self.feed2::<false>(xs),
            (false, false) => self.feed::<false>(xs),
        }
    }

    /// Seeds `lim` with the j-th smallest key of a 2048-key sample (128
    /// evenly spaced runs of 16). With `safe`, `j = k` (needs `k <= 2048`):
    /// at least `k` input keys are then `<= lim`. Otherwise `j` is the
    /// expected sample rank of the k-th smallest plus a margin, but at least
    /// `GROUP + 1` so that a sorted input cannot place all `j` sample keys in
    /// one run. Returns `true` if the seed is only an estimate (`j < k`), i.e.
    /// the caller must check that at least `k` keys passed.
    fn warm_start(&mut self, xs: &[T], safe: bool) -> bool {
        let n = xs.len();
        if n < 8 * SAMPLE || (safe && self.k > SAMPLE) {
            return false;
        }
        if self.buf.len() < SAMPLE {
            self.buf.resize(SAMPLE, 0);
        }
        let stride = (n - GROUP) / (SAMPLE_GROUPS - 1);
        for (g, dst) in self.buf[..SAMPLE].as_chunks_mut::<GROUP>().0.iter_mut().enumerate() {
            for (d, s) in dst.iter_mut().zip(&xs[g * stride..g * stride + GROUP]) {
                *d = s.key();
            }
        }
        let j = if safe {
            self.k
        } else {
            // Expected sample rank of the k-th smallest, plus a ~3σ margin.
            let e = self.k as f64 * SAMPLE as f64 / n as f64;
            ((e + 3.0 * e.sqrt() + 2.0).ceil() as usize).max(GROUP + 1).min(self.k).min(SAMPLE)
        };
        let (_, &mut seed, _) = self.buf[..SAMPLE].select_nth_unstable(j - 1);
        self.lim = seed;
        j < self.k
    }
}

/// Exact k smallest of `data`, ascending, with [`DEFAULT`] tuning.
pub fn k_smallest(data: &[u32], k: usize) -> Vec<u32> {
    k_smallest_with(data, k, DEFAULT)
}

/// Exact k smallest of `data` under [`f32::total_cmp`], ascending.
pub fn k_smallest_f32(data: &[f32], k: usize) -> Vec<f32> {
    k_smallest_with(data, k, DEFAULT)
}

/// Exact k smallest of `data`, ascending, with explicit tuning.
pub fn k_smallest_with<T: Key>(data: &[T], k: usize, cfg: Config) -> Vec<T> {
    if k == 0 || data.is_empty() {
        return Vec::new();
    }
    if k >= data.len() {
        let mut v: Vec<u32> = data.iter().map(|x| x.key()).collect();
        v.sort_unstable();
        return v.into_iter().map(T::from_key).collect();
    }
    let mut s = KSmallest::<T>::with_config(k, cfg);
    let estimate = cfg.sample && s.warm_start(data, false);
    s.run(data);
    if estimate && !s.shrunk && s.n < k {
        // Fewer than k keys were <= the estimate: rescan with the safe seed.
        s = KSmallest::with_config(k, cfg);
        s.warm_start(data, true);
        s.run(data);
    }
    s.into_sorted_vec()
}

/// Baseline: `BinaryHeap` max-heap of the k smallest seen so far.
pub fn k_smallest_heap<T: Ord + Copy>(data: &[T], k: usize) -> Vec<T> {
    if k == 0 {
        return Vec::new();
    }
    let mut h = BinaryHeap::with_capacity(k.min(data.len()));
    let mut it = data.iter().copied();
    h.extend(it.by_ref().take(k));
    for x in it {
        if let Some(mut top) = h.peek_mut()
            && x < *top
        {
            *top = x;
        }
    }
    h.into_sorted_vec()
}

/// [`f32`] ordered by [`f32::total_cmp`], for the baselines.
#[derive(Clone, Copy, Debug)]
pub struct TotalF32(pub f32);

impl PartialEq for TotalF32 {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for TotalF32 {}
impl PartialOrd for TotalF32 {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for TotalF32 {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}

/// Baseline [`k_smallest_heap`] for `f32` under `total_cmp`.
pub fn k_smallest_heap_f32(data: &[f32], k: usize) -> Vec<f32> {
    if k == 0 {
        return Vec::new();
    }
    let mut h = BinaryHeap::with_capacity(k.min(data.len()));
    let mut it = data.iter().map(|&x| TotalF32(x));
    h.extend(it.by_ref().take(k));
    for x in it {
        if let Some(mut top) = h.peek_mut()
            && x < *top
        {
            *top = x;
        }
    }
    h.into_sorted_vec().into_iter().map(|x| x.0).collect()
}

/// Reference (O(n) memory): copy, `select_nth_unstable`, sort the prefix.
pub fn k_smallest_copy_select(data: &[u32], k: usize) -> Vec<u32> {
    let mut v = data.to_vec();
    if k < v.len() {
        if k == 0 {
            return Vec::new();
        }
        v.select_nth_unstable(k - 1);
        v.truncate(k);
    }
    v.sort_unstable();
    v
}

/// [`k_smallest_copy_select`] for `f32` under `total_cmp`.
pub fn k_smallest_copy_select_f32(data: &[f32], k: usize) -> Vec<f32> {
    let mut v = data.to_vec();
    if k < v.len() {
        if k == 0 {
            return Vec::new();
        }
        v.select_nth_unstable_by(k - 1, f32::total_cmp);
        v.truncate(k);
    }
    v.sort_unstable_by(f32::total_cmp);
    v
}
