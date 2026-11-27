//! 0/1 subset-sum reachability: which sums `<= cap` can a sub-multiset of
//! `weights` (each element used at most once) form, and what is the largest?
//!
//! - [`reachable_bytes`] / [`max_reachable_bytes`]: textbook byte DP
//!   (`dp[s] |= dp[s - w]`, descending), baseline A.
//! - [`reachable_naive`] / [`max_reachable_naive`]: one bit per sum, full-width
//!   word shift-OR per item, baseline B.
//! - [`reachable`] / [`max_reachable`]: bitset shift-OR with a live-prefix
//!   bound, ascending item order, binary-split duplicates, saturated-block
//!   skipping, O(1)-per-item interval mode once `0..=hi` is full, an 8-word
//!   load-then-store NEON kernel, and (full set) mirroring of the upper half
//!   via `s in R <=> T - s in R`; plus (max only) algorithmica's exact
//!   shortcuts: total shortcut, GCD scaling, complement window,
//!   original-order probe and target exit. Results: `docs/results/dp.md`.

/// log2 of the saturation-tracking block size in words (32 words = 2048 sums
/// = 256 B = two M4 cache lines).
const BLOCK_LOG: u32 = 5;
const BLOCK: usize = 1 << BLOCK_LOG;

/// Largest gap, in items, between saturation-detecting items.
const MAX_DETECT_GAP: u32 = 16;

/// Items probed in caller order before sorting (algorithmica's `p`).
const PROBE: usize = 64;

/// Set of reachable sums in `0..=cap`, one bit per sum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SumSet {
    words: Vec<u64>,
    cap: u32,
}

impl SumSet {
    /// Takes `cap / 64 + 1` words and clears the bits above `cap`.
    fn from_words(mut words: Vec<u64>, cap: u32) -> Self {
        debug_assert_eq!(words.len(), cap as usize / 64 + 1);
        if let Some(last) = words.last_mut() {
            *last &= low_mask(cap as usize % 64);
        }
        Self { words, cap }
    }

    /// Largest sum represented (the `cap` argument).
    pub fn capacity(&self) -> u32 {
        self.cap
    }

    /// Whether sum `s` is reachable (always false above the capacity).
    #[inline]
    pub fn contains(&self, s: u32) -> bool {
        s <= self.cap && (self.words[s as usize / 64] >> (s % 64)) & 1 != 0
    }

    /// Largest reachable sum (0 is always reachable).
    pub fn max(&self) -> u32 {
        highest_bit(&self.words).unwrap_or(0) as u32
    }

    /// Number of reachable sums.
    pub fn count(&self) -> u64 {
        self.words.iter().map(|w| u64::from(w.count_ones())).sum()
    }

    /// Raw bit words: bit `s % 64` of word `s / 64` is sum `s`.
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Heap bytes held.
    pub fn heap_bytes(&self) -> usize {
        self.words.capacity() * 8
    }
}

/// Byte-per-sum result of the textbook DP (baseline A).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteSums {
    dp: Vec<u8>,
}

impl ByteSums {
    /// Whether sum `s` is reachable (always false above the capacity).
    #[inline]
    pub fn contains(&self, s: u32) -> bool {
        self.dp.get(s as usize).is_some_and(|&b| b != 0)
    }

    /// Largest reachable sum.
    pub fn max(&self) -> u32 {
        self.dp.iter().rposition(|&b| b != 0).unwrap_or(0) as u32
    }

    /// Number of reachable sums.
    pub fn count(&self) -> u64 {
        self.dp.iter().filter(|&&b| b != 0).count() as u64
    }
}

// ---------------------------------------------------------------- baseline A

/// `dp[s] |= dp[s - w]` for `s` in `w..=cap`, high to low. Written in 32-byte
/// load-then-store chunks (same trick as [`shift_or_words`]) because rustc
/// does not vectorize the literal indexed loop.
fn byte_dp(dp: &mut [u8], w: usize) {
    let cap = dp.len() - 1;
    if w == 0 || w > cap {
        return;
    }
    let mut end = cap + 1;
    while end - w >= 32 {
        let base = end - 32;
        let s: [u8; 32] = dp[base - w..base - w + 32].try_into().unwrap();
        let d: &mut [u8; 32] = (&mut dp[base..end]).try_into().unwrap();
        for k in 0..32 {
            d[k] |= s[k];
        }
        end = base;
    }
    for s in (w..end).rev() {
        dp[s] |= dp[s - w];
    }
}

/// Textbook byte DP over all of `0..=cap` per item.
pub fn reachable_bytes(weights: &[u32], cap: u32) -> ByteSums {
    let mut dp = vec![0u8; cap as usize + 1];
    dp[0] = 1;
    for &w in weights {
        byte_dp(&mut dp, w as usize);
    }
    ByteSums { dp }
}

/// Byte DP that stops once `cap` itself is reachable.
pub fn max_reachable_bytes(weights: &[u32], cap: u32) -> u32 {
    let mut dp = vec![0u8; cap as usize + 1];
    dp[0] = 1;
    for &w in weights {
        byte_dp(&mut dp, w as usize);
        if dp[cap as usize] != 0 {
            return cap;
        }
    }
    dp.iter().rposition(|&b| b != 0).unwrap_or(0) as u32
}

// ---------------------------------------------------------------- baseline B

/// `bits |= bits << w` over the whole bitset, high words first, with the
/// same word kernel as the optimized solver.
fn shift_or_full(bits: &mut [u64], w: usize) {
    let (q, r) = (w / 64, (w % 64) as u32);
    let n = bits.len();
    if w == 0 || q >= n {
        return;
    }
    if n - 1 > q {
        shift_or_words::<false>(bits, q + 1, n - 1, q, r);
    }
    bits[q] |= bits[0] << r;
}

/// Plain bitset shift-OR: every item touches every word.
pub fn reachable_naive(weights: &[u32], cap: u32) -> SumSet {
    let mut bits = vec![0u64; cap as usize / 64 + 1];
    bits[0] = 1;
    for &w in weights {
        if w <= cap {
            shift_or_full(&mut bits, w as usize);
        }
    }
    SumSet::from_words(bits, cap)
}

/// Plain bitset shift-OR that stops once `cap` is reachable.
pub fn max_reachable_naive(weights: &[u32], cap: u32) -> u32 {
    let mut bits = vec![0u64; cap as usize / 64 + 1];
    bits[0] = 1;
    let (cw, cb) = (cap as usize / 64, cap % 64);
    for &w in weights {
        if w <= cap {
            shift_or_full(&mut bits, w as usize);
            if (bits[cw] >> cb) & 1 != 0 {
                return cap;
            }
        }
    }
    SumSet::from_words(bits, cap).max()
}

// ------------------------------------------------------------------ helpers

/// Bits `0..=b` set (`b < 64`).
#[inline]
fn low_mask(b: usize) -> u64 {
    u64::MAX >> (63 - b)
}

fn highest_bit(words: &[u64]) -> Option<usize> {
    let i = words.iter().rposition(|&w| w != 0)?;
    Some(i * 64 + 63 - words[i].leading_zeros() as usize)
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Replaces each run of `c` copies of `w` by `w, 2w, 4w, ..., rest*w` (every
/// multiplicity `0..=c` stays representable), drops pieces above `cap`, and
/// returns the pieces ascending. Weights 0 and above `max_w` (the largest
/// weight `<= cap`) are ignored.
fn bundle(weights: &[u32], max_w: u32, cap: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(weights.len().min(1024));
    let mut push_run = |w: u32, mut c: u32| {
        let mut k = 1u32;
        while c > 0 {
            let take = k.min(c);
            let piece = u64::from(take) * u64::from(w);
            if piece > u64::from(cap) {
                // Pieces so far are 1, 2, ..., k/2: they cover every
                // multiplicity m < k, and m >= take copies exceed `cap`.
                break;
            }
            out.push(piece as u32);
            c -= take;
            k = k.saturating_mul(2);
        }
    };
    let usable = weights.iter().copied().filter(|&w| w != 0 && w <= max_w);
    if (max_w as usize) <= 4 * weights.len() + 4096 {
        // Small weight range: counting sort, O(n + max_w), no copy.
        let mut hist = vec![0u32; max_w as usize + 1];
        for w in usable {
            hist[w as usize] += 1;
        }
        for (w, &c) in hist.iter().enumerate() {
            if c != 0 {
                push_run(w as u32, c);
            }
        }
    } else {
        let mut v: Vec<u32> = usable.collect();
        v.sort_unstable();
        let mut i = 0;
        while i < v.len() {
            let w = v[i];
            let j = i + v[i..].partition_point(|&x| x == w);
            push_run(w, (j - i) as u32);
            i = j;
        }
    }
    out.sort_unstable();
    out
}

// ------------------------------------------------------------------- kernel

/// `bits[d] |= bits[d - q] << r | bits[d - q - 1] >> (64 - r)` for `d` in
/// `lo..=hi`, high to low, `0 <= r < 64` (the second term is 0 for `r == 0`),
/// `lo > q`. Returns the AND of the written words if `ACC`, else 0 (the AND
/// is then dead code; it costs one vector op per two words, up to +50% on
/// the OR-only `r == 0` path).
///
/// Eight destination words at a time: all sources of a chunk are loaded
/// before any store, so each chunk reads pre-item values even when `q < 8`
/// makes sources and destinations overlap (lower chunks are written later).
#[inline(always)]
fn shift_or_words<const ACC: bool>(
    bits: &mut [u64],
    lo: usize,
    hi: usize,
    q: usize,
    r: u32,
) -> u64 {
    assert!(lo > q && hi < bits.len() && r < 64);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the assert bounds every access to `lo - q - 1..=hi`.
    let acc = unsafe {
        if r == 0 {
            shift_or_neon::<false>(bits.as_mut_ptr(), lo, hi, q, r)
        } else {
            shift_or_neon::<true>(bits.as_mut_ptr(), lo, hi, q, r)
        }
    };
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected and the bounds above cover both source windows.
        return unsafe {
            if r == 0 {
                shift_or_avx2::<false, ACC>(bits, lo, hi, q, r)
            } else {
                shift_or_avx2::<true, ACC>(bits, lo, hi, q, r)
            }
        };
    }
    #[cfg(not(target_arch = "aarch64"))]
    let acc = shift_or_portable(bits, lo, hi, q, r);
    if ACC { acc } else { 0 }
}

/// Fixed-size arrays; rustc keeps this scalar (two-word `ldp`/`stp`, no
/// vector shifts), see the asm note in `docs/results/dp.md`.
#[cfg(any(test, not(target_arch = "aarch64")))]
#[inline(always)]
fn shift_or_portable(bits: &mut [u64], lo: usize, hi: usize, q: usize, r: u32) -> u64 {
    let l = 63 - r; // `x >> 1 >> l` == `x >> (64 - r)`, and 0 for r == 0
    let mut acc = u64::MAX;
    let mut end = hi + 1;
    while end - lo >= 8 {
        let base = end - 8;
        let s: [u64; 9] = bits[base - q - 1..base - q + 8].try_into().unwrap();
        let dst: &mut [u64; 8] = (&mut bits[base..end]).try_into().unwrap();
        for k in 0..8 {
            let v = dst[k] | (s[k + 1] << r) | (s[k] >> 1 >> l);
            dst[k] = v;
            acc &= v;
        }
        end = base;
    }
    for d in (lo..end).rev() {
        let v = bits[d] | (bits[d - q] << r) | (bits[d - q - 1] >> 1 >> l);
        bits[d] = v;
        acc &= v;
    }
    acc
}

/// Update four words at a time, descending so overlapping source words still
/// contain the previous item's state. ACC controls the optional fullness test.
///
/// The caller guarantees AVX2, q < lo <= hi < bits.len(), and r < 64.
/// SHIFT must agree with whether r is nonzero.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn shift_or_avx2<const SHIFT: bool, const ACC: bool>(
    bits: &mut [u64],
    lo: usize,
    hi: usize,
    q: usize,
    r: u32,
) -> u64 {
    use core::arch::x86_64::*;
    debug_assert_eq!(SHIFT, r != 0);
    let left = _mm_cvtsi32_si128(r as i32);
    let right = _mm_cvtsi32_si128((64 - r) as i32);
    let mut full = _mm256_set1_epi64x(-1);
    let p = bits.as_mut_ptr();
    let mut end = hi + 1;
    while end - lo >= 4 {
        end -= 4;
        // SAFETY: lo > q, end + 4 <= hi + 1 <= len. Both source
        // vectors and the old destination are read before the single store.
        unsafe {
            let src = p.add(end - q);
            let dst = p.add(end).cast();
            let words = _mm256_loadu_si256(src.cast());
            let shifted = if SHIFT {
                let prev = _mm256_loadu_si256(src.sub(1).cast());
                _mm256_or_si256(_mm256_sll_epi64(words, left), _mm256_srl_epi64(prev, right))
            } else {
                words
            };
            let result = _mm256_or_si256(_mm256_loadu_si256(dst), shifted);
            _mm256_storeu_si256(dst, result);
            if ACC {
                full = _mm256_and_si256(full, result);
            }
        }
    }
    let mut acc = if ACC {
        let halves = _mm_and_si128(
            _mm256_castsi256_si128(full),
            _mm256_extracti128_si256::<1>(full),
        );
        (_mm_cvtsi128_si64(halves) & _mm_extract_epi64::<1>(halves)) as u64
    } else {
        0
    };
    for d in (lo..end).rev() {
        let mut src = bits[d - q];
        if SHIFT {
            src = (src << r) | (bits[d - q - 1] >> (64 - r));
        }
        bits[d] |= src;
        acc &= bits[d];
    }
    acc
}

/// NEON version of [`shift_or_portable`]: `ushl` by `r` and by `r - 64`
/// (negative = right shift). `SHIFT == false` is the word-aligned `r == 0`
/// case, a plain OR.
///
/// # Safety
/// `lo > q` and `p[lo - q - 1..=hi]` valid for reads and writes.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn shift_or_neon<const SHIFT: bool>(
    p: *mut u64,
    lo: usize,
    hi: usize,
    q: usize,
    r: u32,
) -> u64 {
    use core::arch::aarch64::*;
    debug_assert_eq!(SHIFT, r != 0);
    // SAFETY (whole body): every pointer offset lies in `lo - q - 1..=hi`;
    // NEON is baseline on aarch64.
    unsafe {
        let sl = vdupq_n_s64(i64::from(r));
        let sr = vdupq_n_s64(i64::from(r) - 64);
        let mut acc = vdupq_n_u64(u64::MAX);
        let mut end = hi + 1;
        while end - lo >= 8 {
            let base = end - 8;
            let a = p.add(base - q); // a[k] = bits[d - q] for d = base + k
            let b = a.sub(1); // b[k] = bits[d - q - 1]
            let d = p.add(base);
            let v: [uint64x2_t; 4] = core::array::from_fn(|k| {
                let src = if SHIFT {
                    let hi_part = vshlq_u64(vld1q_u64(a.add(2 * k)), sl);
                    let lo_part = vshlq_u64(vld1q_u64(b.add(2 * k)), sr);
                    vorrq_u64(hi_part, lo_part)
                } else {
                    vld1q_u64(a.add(2 * k))
                };
                vorrq_u64(vld1q_u64(d.add(2 * k)), src)
            });
            for (k, &vk) in v.iter().enumerate() {
                vst1q_u64(d.add(2 * k), vk);
                acc = vandq_u64(acc, vk);
            }
            end = base;
        }
        let mut acc = vgetq_lane_u64::<0>(acc) & vgetq_lane_u64::<1>(acc);
        let l = 63 - r;
        for d in (lo..end).rev() {
            let v = *p.add(d) | (*p.add(d - q) << r) | (*p.add(d - q - 1) >> 1 >> l);
            *p.add(d) = v;
            acc &= v;
        }
        acc
    }
}

/// Bitset over `0..=cap` with a live-prefix bound and a bitmap of blocks
/// that are not yet all ones. An all-ones word is a fixed point of OR, so a
/// full block is never visited again.
///
/// Fullness is detected by AND-reducing the words an item writes. That
/// costs a vector op per two words, so it backs off: an item that closes no
/// block doubles the gap to the next detecting item (up to
/// [`MAX_DETECT_GAP`]); one that closes a block resets the gap to 1.
///
/// Interval mode: once every sum in `0..=hi` is reachable, an item `w <=
/// hi + 1` just extends the interval to `0..=hi + w`, O(1) per item; the
/// bits are written only when an item leaves the interval or on output.
struct Engine {
    bits: Vec<u64>,
    cap: usize,
    /// Index of the word holding `cap`.
    last: usize,
    /// Upper bound on the largest reachable sum: `min(cap, sum of items)`.
    hi: usize,
    /// Bit `b` set while block `b` still has a zero below or at `cap`.
    open: Vec<u64>,
    open_blocks: usize,
    /// No block below this one is open.
    lowest_open: usize,
    detect_gap: u32,
    /// Items until the next detecting item.
    detect_in: u32,
    /// Reachable set is exactly `0..=hi`; bits are written up to `filled`.
    interval: bool,
    filled: usize,
}

impl Engine {
    /// `bits` must be zeroed with at least `cap / 64 + 1` words.
    fn new(bits: Vec<u64>, cap: usize) -> Self {
        let last = cap / 64;
        debug_assert!(bits.len() > last);
        let nblocks = (last >> BLOCK_LOG) + 1;
        let mut e = Self {
            bits,
            cap,
            last,
            hi: 0,
            open: vec![0; nblocks.div_ceil(64)],
            open_blocks: 0,
            lowest_open: 0,
            detect_gap: 1,
            detect_in: 0,
            interval: false,
            filled: 0,
        };
        e.init();
        e
    }

    fn init(&mut self) {
        let nblocks = (self.last >> BLOCK_LOG) + 1;
        self.open.fill(u64::MAX);
        if !nblocks.is_multiple_of(64) {
            *self.open.last_mut().unwrap() = low_mask(nblocks % 64 - 1);
        }
        self.open_blocks = nblocks;
        self.lowest_open = 0;
        self.hi = 0;
        self.detect_gap = 1;
        self.detect_in = 0;
        self.interval = false;
        // Sums above `cap` in the last word are pre-set: bits only move up,
        // so they never leak below `cap`, and the last block can saturate.
        self.bits[self.last] |= !low_mask(self.cap % 64);
        self.bits[0] |= 1;
    }

    /// Back to the empty item set.
    fn reset(&mut self) {
        self.bits[..=self.hi / 64].fill(0);
        self.bits[self.last] = 0;
        self.init();
    }

    #[inline]
    fn test(&self, s: usize) -> bool {
        if self.interval {
            s <= self.hi
        } else {
            (self.bits[s / 64] >> (s % 64)) & 1 != 0
        }
    }

    /// Every sum in `0..=cap` is reachable.
    #[inline]
    fn saturated(&self) -> bool {
        self.open_blocks == 0 || (self.interval && self.hi == self.cap)
    }

    #[inline]
    fn is_open(&self, b: usize) -> bool {
        (self.open[b / 64] >> (b % 64)) & 1 != 0
    }

    /// Adds one item of weight `w` (`1..=cap`).
    fn add(&mut self, w: usize) {
        if self.interval {
            if w <= self.hi + 1 {
                self.hi = self.cap.min(self.hi + w);
                return;
            }
            self.materialize();
        }
        if self.detect_in == 0 {
            let before = self.open_blocks;
            self.add_impl::<true>(w);
            self.detect_gap = if self.open_blocks < before {
                1
            } else {
                (self.detect_gap * 2).min(MAX_DETECT_GAP)
            };
            self.detect_in = self.detect_gap - 1;
            self.try_enter_interval();
        } else {
            self.detect_in -= 1;
            self.add_impl::<false>(w);
        }
    }

    /// Enters interval mode if all of `0..=hi` is reachable. Checks at most
    /// two blocks of words above the lowest open block.
    fn try_enter_interval(&mut self) {
        let nblocks = (self.last >> BLOCK_LOG) + 1;
        while self.lowest_open < nblocks && !self.is_open(self.lowest_open) {
            self.lowest_open += 1;
        }
        let (start, hw) = (self.lowest_open << BLOCK_LOG, self.hi / 64);
        let need = low_mask(self.hi % 64);
        let full = start > hw
            || (hw - start < 2 * BLOCK
                && self.bits[start..hw].iter().all(|&x| x == u64::MAX)
                && self.bits[hw] & need == need);
        if full {
            self.interval = true;
            self.filled = self.hi;
        }
    }

    /// Leaves interval mode: writes the ones in `filled + 1..=hi` and closes
    /// the blocks that became full.
    fn materialize(&mut self) {
        self.interval = false;
        let (a, b) = (self.filled + 1, self.hi);
        if a > b {
            return;
        }
        let (wa, wb) = (a / 64, b / 64);
        let from_a = !0u64 << (a % 64);
        if wa == wb {
            self.bits[wa] |= from_a & low_mask(b % 64);
        } else {
            self.bits[wa] |= from_a;
            self.bits[wa + 1..wb].fill(u64::MAX);
            self.bits[wb] |= low_mask(b % 64);
        }
        let nblocks = (self.last >> BLOCK_LOG) + 1;
        let mut k = self.lowest_open;
        while k < nblocks {
            let end_word = ((k << BLOCK_LOG) + BLOCK - 1).min(self.last);
            let end_bit = if end_word == self.last { self.cap } else { end_word * 64 + 63 };
            if end_bit > b {
                break;
            }
            if self.is_open(k) {
                self.open[k / 64] &= !(1 << (k % 64));
                self.open_blocks -= 1;
            }
            k += 1;
        }
        self.lowest_open = k;
    }

    /// One item. With `ACC`, each open block is updated separately and
    /// closed if it became all ones; without, adjacent open blocks are
    /// coalesced into one kernel call per run.
    #[inline(always)]
    fn add_impl<const ACC: bool>(&mut self, w: usize) {
        debug_assert!(w >= 1 && w <= self.cap);
        let (q, r) = (w / 64, (w % 64) as u32);
        let next_hi = self.cap.min(self.hi + w);
        let dmax = (next_hi / 64).min(self.hi / 64 + q + 1);
        let dmin = q;
        self.hi = next_hi;

        // Pending run of words `run.0..=run.1` (`!ACC` only; empty if
        // `run.0 > run.1`).
        let mut run = (1usize, 0usize);
        let (bmin, bmax) = (dmin >> BLOCK_LOG, dmax >> BLOCK_LOG);
        let mut wi = bmax / 64;
        loop {
            let mut m = self.open[wi];
            if wi == bmax / 64 {
                m &= low_mask(bmax % 64);
            }
            if wi == bmin / 64 {
                m &= !0 << (bmin % 64);
            }
            while m != 0 {
                let top = 63 - m.leading_zeros() as usize;
                if ACC {
                    m ^= 1 << top;
                    let bs = (wi * 64 + top) << BLOCK_LOG;
                    let be = (bs + BLOCK - 1).min(self.last);
                    let lo = bs.max(dmin);
                    let hi = be.min(dmax);
                    let acc = apply::<true>(&mut self.bits, lo, hi, q, r);
                    if acc == u64::MAX && lo == bs && hi == be {
                        self.open[wi] &= !(1 << top);
                        self.open_blocks -= 1;
                    }
                } else {
                    // Whole run of open blocks `low..=top` at once.
                    let low = top + 1 - (!(m << (63 - top))).leading_zeros() as usize;
                    m &= (1u64 << low) - 1;
                    let lo = ((wi * 64 + low) << BLOCK_LOG).max(dmin);
                    let hi = (((wi * 64 + top) << BLOCK_LOG) + BLOCK - 1).min(dmax);
                    if run.0 == hi + 1 {
                        run.0 = lo;
                    } else {
                        if run.0 <= run.1 {
                            apply::<false>(&mut self.bits, run.0, run.1, q, r);
                        }
                        run = (lo, hi);
                    }
                }
            }
            if wi == bmin / 64 {
                break;
            }
            wi -= 1;
        }
        if !ACC && run.0 <= run.1 {
            apply::<false>(&mut self.bits, run.0, run.1, q, r);
        }
    }

    /// Bits with the sums above `cap` cleared, and the open-block bitmap.
    fn into_parts(mut self) -> (Vec<u64>, Vec<u64>) {
        if self.interval {
            self.materialize();
        }
        self.bits[self.last] &= low_mask(self.cap % 64);
        (self.bits, self.open)
    }
}

/// Applies item `(q, r)` to destination words `lo..=hi` (`lo >= q`), high
/// to low; returns their AND if `ACC`.
#[inline(always)]
fn apply<const ACC: bool>(bits: &mut [u64], lo: usize, hi: usize, q: usize, r: u32) -> u64 {
    let mut acc = if hi > q {
        shift_or_words::<ACC>(bits, lo.max(q + 1), hi, q, r)
    } else {
        u64::MAX
    };
    if lo == q {
        // Word `q` has no lower source word: only the `<< r` part.
        let v = bits[q] | (bits[0] << r);
        bits[q] = v;
        acc &= v;
    }
    acc
}

// ---------------------------------------------------------------- optimized

/// Fills sums in `(h, top]` from `R = T - R`: the complement of a subset
/// summing to `s` sums to `T - s`. Requires `T <= 2h` (so every source
/// `T - s < h`) and every bit above `h` zero. The reads for word `d` lie at
/// or below `T - 64d`, which is below `h` from the second destination word
/// on, so filling ascending in place never reads a filled bit.
///
/// `open` is the engine's open-block bitmap: 32 destination words whose
/// sources all lie in closed (all-ones) blocks are filled with ones
/// directly, so mirroring a saturated half costs a `memset`.
fn mirror(bits: &mut [u64], open: &[u64], h: usize, total: usize, top: usize) {
    let (d0, d1) = ((h + 1) / 64, top / 64);
    // Source window of word `d` starts at bit `T - 64d - 63`: word index
    // `i0 - (d - d0)`, constant bit offset `o`.
    let p0 = total as isize - (64 * d0) as isize - 63;
    let (i0, o) = (p0.div_euclid(64), p0.rem_euclid(64) as u32);
    let n = bits.len();
    let hw = h / 64;
    let get = |bits: &[u64], k: isize| if k < 0 || k as usize >= n { 0 } else { bits[k as usize] };
    let closed = |lo: usize, hi: usize| {
        (lo >> BLOCK_LOG..=hi >> BLOCK_LOG).all(|b| (open[b / 64] >> (b % 64)) & 1 == 0)
    };
    let mut d = d0;
    while d <= d1 {
        let end = (d + BLOCK - 1).min(d1);
        let i = i0 - (d - d0) as isize;
        let i_lo = i - (end - d) as isize;
        if d != d0
            && end != d1
            && i_lo >= 0
            && (i + 1) as usize <= hw
            && closed(i_lo as usize, (i + 1) as usize)
        {
            bits[d..=end].fill(u64::MAX);
            d = end + 1;
            continue;
        }
        for d in d..=end {
            let i = i0 - (d - d0) as isize;
            let (a, b) = if i >= 0 && (i as usize) + 1 < n {
                (bits[i as usize], bits[i as usize + 1])
            } else {
                (get(bits, i), get(bits, i + 1))
            };
            // Reversed, bit k is source bit T - (64d + k).
            let rev = ((a >> o) | (b << 1 << (63 - o))).reverse_bits();
            let mut keep = u64::MAX; // destination bits to fill
            if d == d0 && d * 64 <= h {
                keep &= !low_mask(h % 64);
            }
            if d == d1 {
                keep &= low_mask(top % 64);
            }
            bits[d] = (bits[d] & !keep) | (rev & keep);
        }
        d = end + 1;
    }
}

/// All reachable sums `<= cap`.
pub fn reachable(weights: &[u32], cap: u32) -> SumSet {
    let (mut total, mut max_w) = (0u64, 0u32);
    for &w in weights {
        if w <= cap {
            total += u64::from(w);
            max_w = max_w.max(w);
        }
    }
    let cap_us = cap as usize;
    let mut bits = vec![0u64; cap_us / 64 + 1];
    if total == 0 {
        bits[0] = 1;
        return SumSet::from_words(bits, cap);
    }
    // Reachable sums are symmetric about T/2, so build only up to ceil(T/2)
    // and mirror when that is below the capacity.
    let half = total.div_ceil(2);
    let h = if half < u64::from(cap) { half as usize } else { cap_us };
    let items = bundle(weights, max_w, h as u32);
    let mut e = Engine::new(bits, h);
    for &w in &items {
        if e.saturated() {
            break;
        }
        e.add(w as usize);
    }
    let (mut bits, open) = e.into_parts();
    if h < cap_us {
        let top = (total.min(u64::from(cap))) as usize;
        mirror(&mut bits, &open, h, total as usize, top);
    }
    SumSet::from_words(bits, cap)
}

/// Largest reachable sum `<= cap`.
pub fn max_reachable(weights: &[u32], cap: u32) -> u32 {
    // One pass: filter, total, maximum, GCD (GCD work stops at 1).
    let mut usable: Vec<u32> = Vec::with_capacity(weights.len());
    let (mut total, mut max_w, mut g) = (0u64, 0u32, 0u32);
    for &w in weights {
        if w != 0 && w <= cap {
            usable.push(w);
            total += u64::from(w);
            max_w = max_w.max(w);
            if g != 1 {
                g = gcd(g, w);
            }
        }
    }
    if total <= u64::from(cap) {
        return total as u32;
    }
    // Every reachable sum is a multiple of g.
    let c = (cap / g) as usize;
    let t = (total / u64::from(g)) as usize;
    let m = (max_w / g) as usize;
    if g > 1 {
        for w in &mut usable {
            *w /= g;
        }
    }
    // Complement window: max{x <= c} = t - min{y >= t - c}, and that y is
    // below (t - c) + m.
    let lower = t - c;
    let complement = lower + m - 1 < c;
    let (cap_e, target) = if complement { (lower + m - 1, lower) } else { (c, c) };
    let answer = |y: usize| (if complement { t - y } else { y }) as u32 * g;

    let mut e = Engine::new(vec![0u64; cap_e / 64 + 1], cap_e);
    let n = usable.len();
    let p = n.min(PROBE);
    let tail = if n <= 4 * p { n } else { p };
    for &w in &usable[..tail] {
        if w as usize <= cap_e {
            e.add(w as usize);
            if e.test(target) {
                return answer(target);
            }
        }
    }
    if tail < n {
        e.reset();
        for &w in &bundle(&usable, max_w / g, cap_e as u32) {
            e.add(w as usize);
            if e.test(target) {
                return answer(target);
            }
        }
    }
    let (bits, _) = e.into_parts();
    if complement {
        // Smallest reachable y >= lower; exists because t >= lower is reachable
        // and the minimal one is <= cap_e.
        let (i0, o) = (lower / 64, lower % 64);
        let mut word = bits[i0] & (!0 << o);
        let mut i = i0;
        while word == 0 {
            i += 1;
            word = bits[i];
        }
        answer(i * 64 + word.trailing_zeros() as usize)
    } else {
        answer(highest_bit(&bits).unwrap_or(0))
    }
}

#[cfg(test)]
mod kernel_tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_word_boundaries_match_portable() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for q in [0, 1, 3, 4, 7, 8] {
            for r in [0, 1, 32, 63] {
                for len in 1..=17 {
                    let lo = q + 1;
                    let hi = lo + len - 1;
                    let init: Vec<_> = (0..hi + 3).map(|i| !(1u64 << (i % 64))).collect();
                    let mut expected = init.clone();
                    let full = shift_or_portable(&mut expected, lo, hi, q, r);
                    let mut detect = init.clone();
                    assert_eq!(shift_or_words::<true>(&mut detect, lo, hi, q, r), full);
                    assert_eq!(detect, expected);
                    let mut plain = init;
                    assert_eq!(shift_or_words::<false>(&mut plain, lo, hi, q, r), 0);
                    assert_eq!(plain, expected);
                }
            }
        }
    }

    #[test]
    fn kernel_matches_portable() {
        let mut rng = StdRng::seed_from_u64(9);
        for _ in 0..2000 {
            let n = rng.random_range(2..200);
            let q = rng.random_range(0..n - 1);
            let r = rng.random_range(0..64);
            let lo = rng.random_range(q + 1..n);
            let hi = rng.random_range(lo..n);
            let init: Vec<u64> = (0..n).map(|_| rng.random::<u64>() & rng.random::<u64>()).collect();
            let (mut a, mut b) = (init.clone(), init);
            let x = shift_or_words::<true>(&mut a, lo, hi, q, r);
            let y = shift_or_portable(&mut b, lo, hi, q, r);
            assert_eq!((x, &a), (y, &b), "n={n} q={q} r={r} lo={lo} hi={hi}");
        }
    }
}
