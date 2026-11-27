//! Shared pieces: fixed-point slope, block compare-count, linear scans and
//! the progress-guarded probe loop.

use super::Key;

/// `floor(a * b / 2^64)`: one `umulh` on aarch64, `mul` high half on x86_64.
#[inline(always)]
pub(crate) fn mulhi(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) >> 64) as u64
}

/// Fixed-point `num / den` as `m / 2^64` (the paper's `FixedPoint`), rounded
/// up. Slopes `>= 1` (more keys than distinct values in range) saturate to
/// `~1`: predictions then undershoot, which only costs probes.
pub(crate) fn fixed_slope(num: u64, den: u64) -> u64 {
    if num >= den {
        return u64::MAX;
    }
    // < 2^64 because num < den.
    (((num as u128) << 64).div_ceil(den as u128)) as u64
}

/// Linear extrapolation from probe `(pos, val)` with slope `m / 2^64`.
#[inline(always)]
pub(crate) fn step<K: Key>(pos: usize, val: K, q: K, m: u64) -> usize {
    let (q, v) = (q.to_u64(), val.to_u64());
    if v < q { pos.saturating_add(mulhi(q - v, m) as usize) } else { pos.saturating_sub(mulhi(v - q, m) as usize) }
}

/// Number of keys `< q` in `keys[s..s + W]` (fixed trip count).
#[inline(always)]
pub(crate) fn count_less<K: Key, const W: usize>(keys: &[K], s: usize, q: K) -> usize {
    K::count_less::<W>(keys[s..s + W].try_into().unwrap(), q)
}

/// Answer known to be in `[lo, hi]` with `hi - lo <= W`; needs `len >= W`.
#[inline(always)]
pub(crate) fn finish<K: Key, const W: usize>(keys: &[K], lo: usize, q: K) -> usize {
    let s = lo.min(keys.len() - W);
    s + count_less::<K, W>(keys, s, q)
}

/// Whole-slice scan for tiny arrays.
#[inline(always)]
pub(crate) fn tiny<K: Key>(keys: &[K], q: K) -> usize {
    keys.iter().map(|&x| (x < q) as usize).sum()
}

/// Paper's sequential search forwards from `lo`, answer in `[lo, hi]`: skips
/// whole `W` blocks with one compare each, then counts in the last block.
/// Unbounded: O(hi - lo).
#[inline(always)]
pub(crate) fn scan_forward<K: Key, const W: usize>(keys: &[K], mut lo: usize, hi: usize, q: K) -> usize {
    while hi - lo > W && keys[lo + W - 1] < q {
        lo += W;
    }
    finish::<K, W>(keys, lo, q)
}

/// Mirror of [`scan_forward`], walking down from `hi`.
#[inline(always)]
pub(crate) fn scan_backward<K: Key, const W: usize>(keys: &[K], lo: usize, mut hi: usize, q: K) -> usize {
    while hi - lo > W && keys[hi - W] >= q {
        hi -= W;
    }
    finish::<K, W>(keys, hi.saturating_sub(W).max(lo), q)
}

/// Bracketed search with `W`-key block probes and an introsort-style
/// progress guard.
///
/// Invariant: the answer is in `[lo, hi]` (`keys[..lo] < q <= keys[hi..]`).
/// Each round probes the block centred on prediction `p`; a block holding
/// the answer ends the search, otherwise its boundary key moves one bracket
/// end and `next(pos, key)` gives the next prediction.
///
/// Progress guard: every probe must either halve the bracket or move the
/// prediction by less than half the smallest step so far (the first probe
/// always passes). Bracket halving alone would reject good probes: a
/// converging interpolation approaching from one side leaves the far
/// bracket end stale. A probe failing both means the predictor is not
/// converging, and the search falls back to binary search ([`fallback`]),
/// like introsort's switch to heapsort. Each rule accepts at most ~log2(n)
/// probes, so any input costs O(log n): at most `2 log2(n) + 2` block
/// probes plus one binary search.
///
/// Needs `lo <= hi <= len` and `len >= W`.
#[inline(always)]
pub(crate) fn guarded<K: Key, const W: usize>(
    keys: &[K],
    q: K,
    mut lo: usize,
    mut hi: usize,
    mut p: usize,
    mut next: impl FnMut(usize, K) -> usize,
) -> usize {
    debug_assert!(keys.len() >= W && lo <= hi && hi <= keys.len());
    // Smallest prediction step accepted so far (none before the first probe).
    let mut min_step = usize::MAX;
    loop {
        let w = hi - lo;
        if w <= W {
            return finish::<K, W>(keys, lo, q);
        }
        let s = p.saturating_sub(W / 2).clamp(lo, hi - W);
        #[cfg(test)]
        stats::bump(0);
        let (a, b) = (keys[s], keys[s + W - 1]);
        let pos = if b < q {
            lo = s + W;
            p = next(s + W - 1, b);
            s + W - 1
        } else if a >= q {
            if s == lo {
                return s;
            }
            hi = s;
            p = next(s, a);
            s
        } else {
            // keys[s] < q <= keys[s + W - 1].
            return s + count_less::<K, W>(keys, s, q);
        };
        let step = p.abs_diff(pos);
        if hi - lo > w / 2 && step >= min_step / 2 {
            #[cfg(test)]
            stats::bump(1);
            return fallback(keys, lo, hi, q);
        }
        min_step = min_step.min(step);
    }
}

/// Brackets up to this many keys are binary-searched locally (<= 12 steps);
/// larger ones restart from the whole array.
const LOCAL_FALLBACK_MAX: usize = 4096;

/// Binary search once interpolation has stalled with the answer in
/// `[lo, hi]`. A large bracket is searched over the whole slice instead:
/// its top levels are the same few midpoints for every query, hence cached,
/// while a bracket-local search touches query-specific cold lines from its
/// first step (M4, 2^24 normal keys: 1.4x std instead of 2.6x).
#[inline(always)]
fn fallback<K: Key>(keys: &[K], lo: usize, hi: usize, q: K) -> usize {
    if hi - lo <= LOCAL_FALLBACK_MAX {
        lo + keys[lo..hi].partition_point(|&x| x < q)
    } else {
        keys.partition_point(|&x| x < q)
    }
}

/// Test-only counters: `[interpolation block probes, binary-search
/// fallbacks]`.
#[cfg(test)]
pub(crate) mod stats {
    use std::cell::Cell;
    thread_local!(static PROBES: Cell<[usize; 2]> = const { Cell::new([0; 2]) });
    pub(crate) fn bump(i: usize) {
        PROBES.with(|p| {
            let mut v = p.get();
            v[i] += 1;
            p.set(v);
        });
    }
    pub(crate) fn reset() {
        PROBES.with(|p| p.set([0; 2]));
    }
    pub(crate) fn get() -> [usize; 2] {
        PROBES.with(Cell::get)
    }
}
