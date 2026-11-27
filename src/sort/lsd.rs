//! Out-of-place radix sorts using an O(n) scratch buffer.
//!
//! - [`lsd`]: classic LSD with `R`-bit digits, fused histograms (all passes
//!   counted in one read) and skipping of constant digits. Baseline variant.
//! - [`dlsd`]: diverting LSD on `key - min`: a stable LSD sorts only the top
//!   `log2(n) + MARGIN` bits of the key range (exact when the range is
//!   narrower) with a runtime digit width of up to `WMAX` bits (11 bits for
//!   DRAM-sized inputs), then one budgeted insertion pass finishes the groups
//!   sharing a prefix; groups it gives up on are sorted one by one.
//!   Dense ranges are counting-sorted.
//! - [`roller`]: one MSD scatter on the top digit into the buffer, then the
//!   DLSD on every (cache-resident) bucket back into place.
//!
//! Scatter kernels ([`Kernel`]): one stream with a four-equal-digits fast
//! path (default), or two interleaved streams (front half upward, back half
//! downward), which measured slower.

use super::{RadixKey, diff_mask};

// ---------------------------------------------------------------------------
// Classic LSD (baseline variant).

#[inline(always)]
fn digit<T: RadixKey, const R: u32>(x: T, shift: u32) -> usize {
    ((x.wide() >> shift) & ((1u64 << R) - 1)) as usize
}

/// Classic LSD radix sort with `R`-bit digits (`R` in 8..=16).
pub fn lsd<T: RadixKey, const R: u32>(v: &mut [T]) {
    let n = v.len();
    if n < 2 {
        return;
    }
    let diff = diff_mask(v);
    let nb = 1usize << R;
    let mut shifts = Vec::new();
    let mut s = 0;
    while s < T::BITS {
        if (diff >> s) & ((1u64 << R) - 1) != 0 {
            shifts.push(s);
        }
        s += R;
    }
    let mut counts = vec![0usize; shifts.len() * nb];
    for &x in v.iter() {
        for (i, &s) in shifts.iter().enumerate() {
            counts[i * nb + digit::<T, R>(x, s)] += 1;
        }
    }
    let mut buf = vec![T::default(); n];
    let mut in_buf = false;
    for (i, &s) in shifts.iter().enumerate() {
        let c = &mut counts[i * nb..(i + 1) * nb];
        let mut sum = 0;
        for o in c.iter_mut() {
            let k = *o;
            *o = sum;
            sum += k;
        }
        let (src, dst): (&[T], &mut [T]) = if in_buf { (&buf, v) } else { (v, &mut buf) };
        for &x in src {
            let d = digit::<T, R>(x, s);
            dst[c[d]] = x;
            c[d] += 1;
        }
        in_buf = !in_buf;
    }
    if in_buf {
        v.copy_from_slice(&buf);
    }
}

// ---------------------------------------------------------------------------
// Diverting LSD.

/// Widest runtime digit (2048 buckets: write streams stay L1/L2-resident).
pub const WMAX: u32 = 12;
/// Prefix bits beyond log2(n): expected group size about n / 2^(log2 n + M).
pub const MARGIN: u32 = 3;
/// At or below this length a (sub)array goes to `sort_unstable`.
pub const SMALL: usize = 64;
/// Ranges up to `n / DENSE_DIV` values are counting-sorted.
pub const DENSE_DIV: usize = 4;
/// Default scatter kernel.
pub const KERNEL: Kernel = Kernel::Single;
/// Insertion-finish budget: `n * per_key / INSERTION_BUDGET_DIV` moves.
const INSERTION_BUDGET_DIV: usize = 8;
/// Groups up to this size are insertion-sorted by the group finisher.
const GROUP_INSERTION: usize = 16;
/// Larger groups up to this size go to `sort_unstable`, beyond to the DLSD.
const GROUP_RADIX: usize = 1024;

/// Counter storage reused across the recursion, plus the tuning knobs.
pub struct Scratch {
    counts: Vec<u32>,
    /// Widest digit, in bits.
    pub wmax: u32,
    /// Prefix bits sorted beyond log2(n).
    pub margin: u32,
    /// Scatter kernel.
    pub kernel: Kernel,
    /// Adjust the digit count to land the result in place (no final copy).
    pub parity: bool,
}

impl Default for Scratch {
    fn default() -> Self {
        Self::new(WMAX, MARGIN)
    }
}

impl Scratch {
    pub fn new(wmax: u32, margin: u32) -> Self {
        Self { counts: Vec::new(), wmax, margin, kernel: KERNEL, parity: false }
    }
}

/// Digit layout over `key - min`: `digits` digits of `width` bits starting
/// at bit `base` (exact when `base == 0`).
#[derive(Clone, Copy, Debug)]
struct Layout {
    base: u32,
    width: u32,
    digits: u32,
}

#[inline]
fn layout(n: usize, top: u32, wmax: u32, margin: u32) -> Layout {
    let log_n = usize::BITS - n.leading_zeros();
    let want = (log_n + margin).min(top).max(1);
    // At most ~n buckets per digit: counter setup stays O(n).
    let wmax = wmax.min(log_n.max(4));
    let digits = want.div_ceil(wmax);
    let mut width = want.div_ceil(digits);
    if n >= WIDEN_MIN {
        // DRAM-sized: a pass costs the same at any width up to `WIDE`, so
        // sort more bits per pass and leave the insertion finish less to do.
        width = width.max(WIDE.min(wmax)).min(top.div_ceil(digits));
    }
    Layout { base: top.saturating_sub(digits * width), width, digits }
}

/// From this many keys digits are widened to `WIDE` bits.
pub const WIDEN_MIN: usize = 1 << 22;
/// Digit width of DRAM-sized inputs.
pub const WIDE: u32 = 11;

/// Minimum and maximum key (widened) and the lowest bit in which keys
/// differ (64 if all equal). Eight lanes in the key type so the loop
/// vectorizes.
#[inline]
pub(super) fn min_max<T: RadixKey>(v: &[T]) -> (u64, u64, u32) {
    let Some(&f) = v.first() else { return (0, 0, 64) };
    let mut lo = [f; 8];
    let mut hi = [f; 8];
    let mut or = [0u64; 8];
    let (chunks, chunks_rest) = v.as_chunks::<8>();
    for c in chunks {
        for k in 0..8 {
            lo[k] = lo[k].min(c[k]);
            hi[k] = hi[k].max(c[k]);
            or[k] |= c[k].wide() ^ f.wide();
        }
    }
    for &x in chunks_rest {
        lo[0] = lo[0].min(x);
        hi[0] = hi[0].max(x);
        or[0] |= x.wide() ^ f.wide();
    }
    let diff = or.iter().fold(0, |a, &b| a | b);
    (lo.into_iter().min().unwrap_or(f).wide(), hi.into_iter().max().unwrap_or(f).wide(), diff.trailing_zeros())
}

/// Histograms of all digits of `lay` in one read, two lanes (front and back
/// halves) so consecutive equal digits do not serialize on one counter.
/// `tables` holds `2 * digits << width` counters; the summed result is in
/// the first half.
fn histograms<T: RadixKey>(v: &[T], min: u64, lay: Layout, tables: &mut [u32]) {
    let r = 1usize << lay.width;
    let mask = (r - 1) as u64;
    let d = lay.digits as usize;
    let (t0, t1) = tables.split_at_mut(d * r);
    t0.fill(0);
    t1[..d * r].fill(0);
    let half = v.len() / 2;
    let (a, b) = v.split_at(half);
    macro_rules! count {
        ($k:expr) => {{
            for (&x, &y) in a.iter().zip(b) {
                let x = x.wide().wrapping_sub(min) >> lay.base;
                let y = y.wide().wrapping_sub(min) >> lay.base;
                for t in 0..$k {
                    let s = t as u32 * lay.width;
                    t0[t * r + ((x >> s) & mask) as usize] += 1;
                    t1[t * r + ((y >> s) & mask) as usize] += 1;
                }
            }
        }};
    }
    match d {
        1 => count!(1),
        2 => count!(2),
        3 => count!(3),
        4 => count!(4),
        _ => count!(d),
    }
    if let Some(&x) = b.get(half) {
        let x = x.wide().wrapping_sub(min) >> lay.base;
        for t in 0..d {
            t0[t * r + ((x >> (t as u32 * lay.width)) & mask) as usize] += 1;
        }
    }
    for (p, q) in t0.iter_mut().zip(t1.iter()) {
        *p += *q;
    }
}

/// One stable scatter pass of `src` into `dst` on digit
/// `((key - min) >> shift) & mask`, as two interleaved streams: the front
/// half writes each bucket upward from its head, the back half (walked
/// backward) writes downward from its tail. They meet exactly, so the pass is
/// stable. `heads[b]` must be the exclusive prefix sum of the digit counts
/// of `src`, `tails` the inclusive one.
fn scatter2<T: RadixKey, const UNROLL: bool>(
    src: &[T],
    dst: &mut [T],
    heads: &mut [u32],
    tails: &mut [u32],
    min: u64,
    shift: u32,
    mask: u64,
) {
    let n = src.len();
    let dig = |x: T| ((x.wide().wrapping_sub(min) >> shift) & mask) as usize;
    let half = n / 2;
    // Bounds checks stay: unchecked indexing measured < 2% (dev harness).
    let mut i = 0;
    if UNROLL {
        while i + 2 <= half {
            let (x0, x1, y0, y1) = (src[i], src[i + 1], src[n - 1 - i], src[n - 2 - i]);
            let (dx0, dx1, dy0, dy1) = (dig(x0), dig(x1), dig(y0), dig(y1));
            let p = heads[dx0];
            heads[dx0] = p + 1;
            dst[p as usize] = x0;
            let q = tails[dy0] - 1;
            tails[dy0] = q;
            dst[q as usize] = y0;
            let p = heads[dx1];
            heads[dx1] = p + 1;
            dst[p as usize] = x1;
            let q = tails[dy1] - 1;
            tails[dy1] = q;
            dst[q as usize] = y1;
            i += 2;
        }
    }
    while i < half {
        let (x, y) = (src[i], src[n - 1 - i]);
        let (dx, dy) = (dig(x), dig(y));
        let px = heads[dx];
        heads[dx] = px + 1;
        let py = tails[dy] - 1;
        tails[dy] = py;
        dst[px as usize] = x;
        dst[py as usize] = y;
        i += 1;
    }
    if n % 2 == 1 {
        let x = src[half];
        dst[heads[dig(x)] as usize] = x;
    }
}

/// Single-stream stable scatter, unrolled by 4; four keys with one digit
/// take a single head update and one 4-key store, so runs of equal digits
/// (skewed keys) do not serialize on store-to-load forwarding.
fn scatter1<T: RadixKey>(src: &[T], dst: &mut [T], heads: &mut [u32], min: u64, shift: u32, mask: u64) {
    let dig = |x: T| ((x.wide().wrapping_sub(min) >> shift) & mask) as usize;
    // Bounds checks stay: unchecked indexing measured < 2% (dev harness).
    let (q, q_rest) = src.as_chunks::<4>();
    for c in q {
        let d = c.map(dig);
        if d[0] == d[1] && d[0] == d[2] && d[0] == d[3] {
            let p = heads[d[0]] as usize;
            heads[d[0]] += 4;
            dst[p..p + 4].copy_from_slice(c);
            continue;
        }
        for k in 0..4 {
            let p = heads[d[k]];
            heads[d[k]] = p + 1;
            dst[p as usize] = c[k];
        }
    }
    for &x in q_rest {
        let d = dig(x);
        let p = heads[d];
        heads[d] = p + 1;
        dst[p as usize] = x;
    }
}

/// Scatter kernel choice (bench knob).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernel {
    /// One upward stream.
    Single,
    /// Front-upward and back-downward streams interleaved.
    Bidi,
    /// `Bidi`, two keys per stream per iteration.
    BidiUnrolled,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn scatter<T: RadixKey>(
    k: Kernel,
    src: &[T],
    dst: &mut [T],
    heads: &mut [u32],
    tails: &mut [u32],
    min: u64,
    shift: u32,
    mask: u64,
) {
    match k {
        Kernel::Single => scatter1(src, dst, heads, min, shift, mask),
        Kernel::Bidi => scatter2::<T, false>(src, dst, heads, tails, min, shift, mask),
        Kernel::BidiUnrolled => scatter2::<T, true>(src, dst, heads, tails, min, shift, mask),
    }
}

/// Insertion sort over the whole slice (sorted up to groups of equal
/// prefix). Returns `false` once moves exceed the budget (the slice is then
/// still sorted by prefix).
pub(super) fn finish_by_insertion<T: RadixKey>(v: &mut [T], per_key: usize) -> bool {
    let n = v.len();
    let budget = n * per_key / INSERTION_BUDGET_DIV;
    let mut moves = 0;
    let mut i = 1;
    while i < n {
        // Skip 16 in-order keys at once (vectorized test).
        if i + 16 <= n {
            let w = &v[i - 1..i + 16];
            let mut ok = true;
            for p in 0..16 {
                ok &= w[p] <= w[p + 1];
            }
            if ok {
                i += 16;
                continue;
            }
        }
        let end = (i + 16).min(n);
        while i < end {
            let x = v[i];
            if v[i - 1] > x {
                let mut j = i;
                while j > 0 && v[j - 1] > x {
                    v[j] = v[j - 1];
                    j -= 1;
                }
                v[j] = x;
                moves += i - j;
                if moves > budget {
                    return false;
                }
            }
            i += 1;
        }
    }
    true
}

pub(super) fn insertion<T: RadixKey>(v: &mut [T]) {
    for i in 1..v.len() {
        let x = v[i];
        let mut j = i;
        while j > 0 && v[j - 1] > x {
            v[j] = v[j - 1];
            j -= 1;
        }
        v[j] = x;
    }
}

/// Groups of equal `(key - min) >> low` finished one by one.
fn finish_groups<T: RadixKey>(v: &mut [T], other: &mut [T], min: u64, low: u32, s: &mut Scratch) {
    let n = v.len();
    let prefix = |x: T| x.wide().wrapping_sub(min) >> low;
    let mut i = 0;
    while i < n {
        let g = prefix(v[i]);
        let mut j = i + 1;
        while j < n && prefix(v[j]) == g {
            j += 1;
        }
        if j - i > GROUP_RADIX {
            dlsd_rec(&mut v[i..j], &mut other[i..j], false, s);
        } else if j - i > GROUP_INSERTION {
            // A group the prefix did not split is skewed: ipnsort's
            // equal-key partitioning handles it better than another radix.
            v[i..j].sort_unstable();
        } else if j - i > 1 {
            insertion(&mut v[i..j]);
        }
        i = j;
    }
}

/// Sorts the keys in `keys` with scratch `other` (same length). The result
/// ends in `other` if `into_other`, else in `keys`.
pub(super) fn dlsd_rec<T: RadixKey>(keys: &mut [T], other: &mut [T], into_other: bool, s: &mut Scratch) {
    let n = keys.len();
    if n <= SMALL {
        let out = if into_other {
            other.copy_from_slice(keys);
            other
        } else {
            keys
        };
        out.sort_unstable();
        return;
    }
    let (min, max, lo) = min_max(keys);
    if min == max {
        if into_other {
            other.copy_from_slice(keys);
        }
        return;
    }
    if (max - min) as usize <= n / DENSE_DIV && super::adapt::counting(keys, min, max, usize::MAX) {
        if into_other {
            other.copy_from_slice(keys);
        }
        return;
    }
    let top = 64 - (max - min).leading_zeros();
    dlsd_core(keys, other, into_other, s, min, top, lo);
}

/// [`dlsd_rec`] after the range check: keys lie in `[min, min + 2^top)` and
/// agree on their `lo` low bits (which no digit then covers).
#[allow(clippy::too_many_arguments)]
fn dlsd_core<T: RadixKey>(
    keys: &mut [T],
    other: &mut [T],
    into_other: bool,
    s: &mut Scratch,
    min: u64,
    top: u32,
    lo: u32,
) {
    let n = keys.len();
    let span = top - lo;
    let mut lay = layout(n, span, s.wmax, s.margin);
    // Pick a digit count whose parity lands the result where it is wanted
    // (saves the final copy) when that costs at most one narrower digit.
    if s.parity && (lay.digits % 2 == 1) != into_other {
        let want = span - lay.base;
        let digits = lay.digits + 1;
        let width = want.div_ceil(digits);
        lay = Layout { base: span.saturating_sub(digits * width), width, digits };
    }
    lay.base += lo;
    let r = 1usize << lay.width;
    let d = lay.digits as usize;
    let mut counts = std::mem::take(&mut s.counts);
    if counts.len() < 2 * d * r {
        counts.resize(2 * d * r, 0);
    }
    histograms(keys, min, lay, &mut counts);
    let mask = (r - 1) as u64;
    let first = keys[0].wide().wrapping_sub(min) >> lay.base;
    let (heads_all, tails_all) = counts.split_at_mut(d * r);
    let mut in_other = false;
    for t in 0..d {
        let heads = &mut heads_all[t * r..(t + 1) * r];
        let shift = t as u32 * lay.width;
        if heads[((first >> shift) & mask) as usize] as usize == n {
            continue; // constant digit
        }
        let tails = &mut tails_all[..r];
        let mut sum = 0u32;
        for (h, tl) in heads.iter_mut().zip(tails.iter_mut()) {
            let c = *h;
            *h = sum;
            sum += c;
            *tl = sum;
        }
        let shift = lay.base + shift;
        if in_other {
            scatter(s.kernel, other, keys, heads, tails, min, shift, mask);
        } else {
            scatter(s.kernel, keys, other, heads, tails, min, shift, mask);
        }
        in_other = !in_other;
    }
    s.counts = counts;
    let (out, scratch) = match (in_other, into_other) {
        (false, false) => (keys, other),
        (true, true) => (other, keys),
        (true, false) => {
            keys.copy_from_slice(other);
            (keys, other)
        }
        (false, true) => {
            other.copy_from_slice(keys);
            (other, keys)
        }
    };
    if lay.base > lo && !finish_by_insertion(out, 1) {
        finish_groups(out, scratch, min, lay.base, s);
    }
}

/// Diverting LSD sort (allocates an `n`-key buffer).
pub fn dlsd<T: RadixKey>(v: &mut [T]) {
    dlsd_params(v, WMAX, MARGIN, KERNEL);
}

/// [`dlsd`] with explicit digit width and margin (bench knob).
pub fn dlsd_params<T: RadixKey>(v: &mut [T], wmax: u32, margin: u32, kernel: Kernel) {
    let mut buf = vec![T::default(); v.len()];
    let mut s = Scratch::new(wmax, margin);
    s.kernel = kernel;
    dlsd_rec(v, &mut buf, false, &mut s);
}

/// MSD digit width of [`roller`].
pub const ROLLER_BITS: u32 = 8;

/// One MSD scatter on the top `ROLLER_BITS` of `key - min` into the buffer,
/// then [`dlsd_rec`] on each bucket back into `v`.
pub fn roller<T: RadixKey>(v: &mut [T]) {
    roller_params(v, ROLLER_BITS, WMAX, MARGIN);
}

/// [`roller`] with explicit MSD bits, digit width and margin (bench knob).
pub fn roller_params<T: RadixKey>(v: &mut [T], bits: u32, wmax: u32, margin: u32) {
    let mut buf = vec![T::default(); v.len()];
    roller_with(v, &mut buf, bits, wmax, margin);
}

pub(super) fn roller_with<T: RadixKey>(v: &mut [T], buf: &mut [T], bits: u32, wmax: u32, margin: u32) {
    let n = v.len();
    if n <= SMALL {
        v.sort_unstable();
        return;
    }
    let (min, max, lo) = min_max(v);
    if min == max {
        return;
    }
    let top = 64 - (max - min).leading_zeros();
    let w = bits.min(top);
    let shift = top - w;
    let r = 1usize << w;
    let mask = (r - 1) as u64;
    let mut counts = vec![0u32; 2 * r];
    let (heads, tails) = counts.split_at_mut(r);
    for &x in v.iter() {
        heads[((x.wide() - min) >> shift) as usize] += 1;
    }
    let sizes: Vec<u32> = heads.to_vec();
    let mut sum = 0u32;
    for (h, t) in heads.iter_mut().zip(tails.iter_mut()) {
        let c = *h;
        *h = sum;
        sum += c;
        *t = sum;
    }
    scatter(KERNEL, v, buf, heads, tails, min, shift, mask);
    let mut s = Scratch::new(wmax, margin);
    s.parity = true;
    let mut start = 0;
    for (b, &c) in sizes.iter().enumerate() {
        let end = start + c as usize;
        // Bucket b holds keys in [min + (b << shift), min + ((b + 1) << shift)):
        // no min/max pass needed.
        let (a, o) = (&mut buf[start..end], &mut v[start..end]);
        if shift <= lo || a.len() <= SMALL {
            // `shift <= lo`: the bucket's keys are all equal.
            o.copy_from_slice(a);
            if shift > lo {
                o.sort_unstable();
            }
        } else {
            dlsd_core(a, o, true, &mut s, min + ((b as u64) << shift), shift, lo);
        }
        start = end;
    }
}

/// From this many keys `sort_fast` uses [`roller`] instead of [`dlsd`].
pub const ROLLER_MIN: usize = 1 << 26;

/// The tuned O(n)-buffer sort.
pub fn sort<T: RadixKey>(v: &mut [T]) {
    let n = v.len();
    if n <= SMALL {
        v.sort_unstable();
        return;
    }
    if super::presorted(v) {
        return;
    }
    if n > u32::MAX as usize {
        // Counters are u32; such inputs take the in-place path.
        super::inplace::sort(v);
        return;
    }
    let run = |v: &mut [T]| {
        let mut buf = vec![T::default(); v.len()];
        if v.len() >= ROLLER_MIN {
            roller_with(v, &mut buf, ROLLER_BITS, WMAX, MARGIN);
        } else {
            dlsd_rec(v, &mut buf, false, &mut Scratch::default());
        }
    };
    // A minority light-key remainder of the heavy path is a skewed tail
    // (Zipf): ipnsort sorts it faster than a radix pass over stretched digits.
    let rest = |r: &mut [T]| {
        if r.len() * super::inplace::REST_RADIX_DIV >= n { run(r) } else { r.sort_unstable() }
    };
    if !super::adapt::heavy(v, rest) {
        run(v);
    }
}
