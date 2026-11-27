//! Exact Levenshtein (unit-cost insert/delete/substitute) distance over
//! bytes and chars, one pair at a time or one query against many targets,
//! with an optional cutoff (`None` when the distance exceeds `max`).
//!
//! Kernels (see `docs/results/edit.md` for measurements):
//! - [`levenshtein_dp`]: one-row Wagner–Fischer reference.
//! - pairs: common prefix/suffix stripped, the shorter string becomes the
//!   bit-parallel pattern; Myers 1999 (Hyyrö's formulation) for up to 64
//!   symbols, with a diagonal lower bound for early exit under a cutoff;
//!   longer patterns use Hyyrö 2003 blocks inside an Ukkonen band whose
//!   width doubles from 31 (a band of at most 64 rows slides in one word)
//!   until it would cover half the pattern, then goes full width.
//! - batches ([`distance_many`]): for queries of at most 64 bytes the NEON
//!   kernel runs 16–64 targets in lockstep in 8/16/32/64-bit lanes
//!   (byte-plane `tbl` lookups) plus 0–8 scalar targets in the same loop;
//!   elsewhere 4 interleaved scalar targets. Targets are length-sorted only
//!   when a sample says lockstep groups would otherwise run 20 % more
//!   chunks. Longer queries pick, from a sample of exact distances, a
//!   lockstep small band, a doubling band per target, or lockstep full
//!   blocks (NEON `u64x2` lanes on aarch64).
//! - chars: the char batch remaps the query alphabet to bytes (`1..=d`,
//!   `0` for any char not in the query), which preserves distances, and
//!   reuses the byte kernels; pairs use a hashed match table.

mod batch;
mod myers;
#[cfg(target_arch = "aarch64")]
mod neon;
mod peq;
#[cfg(test)]
mod tests;

#[cfg(not(target_arch = "aarch64"))]
use batch::many_small_band;
use batch::{by_length, long_pair, many_scalar_blocks, many_scalar_word};
use myers::BlockScratch;
use peq::{Peq, PeqBytes, PeqChars, peq1};

pub use batch::by_length as order_by_length;

/// One-row Wagner–Fischer DP (`O(|a| |b|)` time, `O(|b|)` memory).
pub fn levenshtein_dp<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let sub = diag + (x != y) as usize;
            diag = row[j + 1];
            row[j + 1] = sub.min(row[j] + 1).min(diag + 1);
        }
    }
    row[b.len()]
}

/// Drops the common prefix and suffix (they never change the distance).
fn strip<'a, T: PartialEq>(mut a: &'a [T], mut b: &'a [T]) -> (&'a [T], &'a [T]) {
    let p = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    (a, b) = (&a[p..], &b[p..]);
    let s = a.iter().rev().zip(b.iter().rev()).take_while(|(x, y)| x == y).count();
    (&a[..a.len() - s], &b[..b.len() - s])
}

/// Shared pair driver once the pattern table exists.
fn pair_with<S: Copy, P: Peq<S> + ?Sized>(
    peq: &P,
    m: usize,
    t: &[S],
    max: Option<usize>,
    sc: &mut BlockScratch,
) -> Option<usize> {
    if m <= 64 {
        match max {
            None => Some(myers::single(peq, m, t)),
            Some(k) => myers::single_bounded(peq, m, t, k),
        }
    } else {
        long_pair(peq, m, t, max, 31, sc)
    }
}

/// Stripped pattern `p` and text `t` (`|p| <= |t|`): the trivial cases, or
/// `None` to go on with a bit-parallel kernel.
fn pair_trivial<T: PartialEq>(p: &[T], t: &[T], max: Option<usize>) -> Option<Option<usize>> {
    if p.is_empty() {
        return Some(max.is_none_or(|k| t.len() <= k).then_some(t.len()));
    }
    match max {
        Some(k) if t.len() - p.len() > k || k == 0 => Some(None),
        // Tiny cutoffs: enumerate the edit models instead.
        Some(k) if k <= 3 => Some(myers::mbleven(p, t, k)),
        _ => None,
    }
}

fn pair_bytes(a: &[u8], b: &[u8], max: Option<usize>) -> Option<usize> {
    let (a, b) = strip(a, b);
    let (p, t) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if let Some(r) = pair_trivial(p, t, max) {
        return r;
    }
    // A per-thread table kept all-zero between calls: setting and clearing
    // only the pattern's entries replaces a 2 KiB memset per word.
    thread_local!(static PAIR: core::cell::RefCell<(PeqBytes, BlockScratch)> =
        const { core::cell::RefCell::new((PeqBytes::empty(), BlockScratch::new())) });
    PAIR.with_borrow_mut(|(peq, sc)| {
        peq.load(p);
        let r = if p.len() <= 64 { pair_with(peq.row(0), p.len(), t, max, sc) } else { pair_with(peq, p.len(), t, max, sc) };
        peq.unload(p);
        r
    })
}

fn pair_chars(a: &[char], b: &[char], max: Option<usize>) -> Option<usize> {
    let (a, b) = strip(a, b);
    let (p, t) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if let Some(r) = pair_trivial(p, t, max) {
        return r;
    }
    pair_with(&PeqChars::new(p), p.len(), t, max, &mut BlockScratch::default())
}

/// Levenshtein distance between two byte strings.
pub fn levenshtein(a: &[u8], b: &[u8]) -> usize {
    pair_bytes(a, b, None).unwrap()
}

/// `Some(distance)` if it is at most `max`, else `None`.
pub fn levenshtein_bounded(a: &[u8], b: &[u8], max: usize) -> Option<usize> {
    pair_bytes(a, b, Some(max))
}

/// Levenshtein distance between two char sequences.
pub fn levenshtein_chars(a: &[char], b: &[char]) -> usize {
    pair_chars(a, b, None).unwrap()
}

/// `Some(distance)` between char sequences if it is at most `max`.
pub fn levenshtein_chars_bounded(a: &[char], b: &[char], max: usize) -> Option<usize> {
    pair_chars(a, b, Some(max))
}

/// Levenshtein distance between the chars of two strings (what
/// `strsim::levenshtein` computes); ASCII pairs take the byte path.
pub fn levenshtein_str(a: &str, b: &str) -> usize {
    if a.is_ascii() && b.is_ascii() {
        return levenshtein(a.as_bytes(), b.as_bytes());
    }
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    levenshtein_chars(&a, &b)
}

/// Batch strategy, exposed for benchmarks; [`distance_many`] uses `Auto`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    /// Dispatch on query length, platform and a sample of distances.
    Auto,
    /// One target at a time with the pair kernels (cached query table).
    Single,
    /// Scalar, 4 targets interleaved per loop.
    Scalar4,
    /// Scalar interleaving after a length sort.
    Scalar4Sorted,
    /// NEON lanes in input order (aarch64, `|query| <= 64`).
    Neon,
    /// NEON lanes after a length sort.
    NeonSorted,
}

/// Distances from `query` to every target.
pub fn distance_many(query: &[u8], targets: &[&[u8]]) -> Vec<usize> {
    distance_many_with(query, targets, None, Strategy::Auto)
}

/// Bounded distances: `None` where the distance exceeds `max`.
pub fn distance_many_bounded(query: &[u8], targets: &[&[u8]], max: usize) -> Vec<Option<usize>> {
    let v = distance_many_with(query, targets, Some(max), Strategy::Auto);
    v.into_iter().map(|d| (d != usize::MAX).then_some(d)).collect()
}

/// Distances from a char query to char targets.
pub fn distance_many_chars(query: &[char], targets: &[&[char]]) -> Vec<usize> {
    many_chars(query, targets, None)
}

/// Bounded char distances: `None` where the distance exceeds `max`.
pub fn distance_many_chars_bounded(query: &[char], targets: &[&[char]], max: usize) -> Vec<Option<usize>> {
    let v = many_chars(query, targets, Some(max));
    v.into_iter().map(|d| (d != usize::MAX).then_some(d)).collect()
}

/// Remaps the query alphabet to bytes `1..=d` (0 = absent from the query)
/// and runs the byte batch; the remap is injective on query chars, so every
/// match/mismatch, hence every distance, is preserved. Falls back to the
/// char pair kernel for queries with more than 255 distinct chars.
fn many_chars(query: &[char], targets: &[&[char]], max: Option<usize>) -> Vec<usize> {
    let mut alpha: Vec<char> = query.to_vec();
    alpha.sort_unstable();
    alpha.dedup();
    if alpha.len() > 255 {
        let peq = PeqChars::new(query);
        let mut sc = BlockScratch::default();
        return targets
            .iter()
            .map(|t| {
                let r = if query.len() <= 64 {
                    match max {
                        None => Some(myers::single(&peq, query.len(), t)),
                        Some(k) => myers::single_bounded(&peq, query.len(), t, k),
                    }
                } else {
                    long_pair(&peq, query.len(), t, max, 31, &mut sc)
                };
                r.unwrap_or(usize::MAX)
            })
            .collect();
    }
    let code = |c: char| alpha.binary_search(&c).map_or(0, |i| i as u8 + 1);
    let q: Vec<u8> = query.iter().map(|&c| code(c)).collect();
    // Small alphabets: a direct table for ASCII beats the binary search.
    let mut ascii = [0u8; 128];
    for (i, &c) in alpha.iter().enumerate() {
        if c.is_ascii() {
            ascii[c as usize] = i as u8 + 1;
        }
    }
    let total: usize = targets.iter().map(|t| t.len()).sum();
    let mut buf = Vec::with_capacity(total);
    for t in targets {
        buf.extend(t.iter().map(|&c| if c.is_ascii() { ascii[c as usize] } else { code(c) }));
    }
    let mut ts: Vec<&[u8]> = Vec::with_capacity(targets.len());
    let mut off = 0;
    for t in targets {
        ts.push(&buf[off..off + t.len()]);
        off += t.len();
    }
    distance_many_with(&q, &ts, max, Strategy::Auto)
}

/// Batch distances with an explicit strategy; `usize::MAX` marks "above
/// `max`". Strategies that do not apply (NEON off aarch64 or for long
/// queries) fall back to `Auto`.
pub fn distance_many_with(query: &[u8], targets: &[&[u8]], max: Option<usize>, strategy: Strategy) -> Vec<usize> {
    let m = query.len();
    let mut out = vec![usize::MAX; targets.len()];
    if m == 0 {
        for (o, t) in out.iter_mut().zip(targets) {
            *o = batch::cut(t.len(), max);
        }
        return out;
    }
    // Under a cutoff, targets whose length alone exceeds it are skipped.
    let keep = |t: &&[u8]| max.is_none_or(|k| t.len().abs_diff(m) <= k);
    let all = max.is_none() || targets.iter().all(keep);
    let ids_in_order = || -> Vec<u32> {
        if all {
            (0..targets.len() as u32).collect()
        } else {
            (0..targets.len() as u32).filter(|&i| keep(&targets[i as usize])).collect()
        }
    };
    let sorted_ids = || -> Vec<u32> {
        let o = by_length(targets);
        if all { o } else { o.into_iter().filter(|&i| keep(&targets[i as usize])).collect() }
    };
    if m > 64 {
        many_long(query, targets, &sorted_ids(), max, strategy, &mut out);
        return out;
    }
    let neon = cfg!(target_arch = "aarch64");
    let strategy = match strategy {
        Strategy::Auto => match (neon, sort_pays(targets, if !neon { 4 } else if m <= 8 { 64 } else { 24 })) {
            (true, true) => Strategy::NeonSorted,
            (true, false) => Strategy::Neon,
            (false, true) => Strategy::Scalar4Sorted,
            (false, false) => Strategy::Scalar4,
        },
        Strategy::Neon if !neon => Strategy::Scalar4,
        Strategy::NeonSorted if !neon => Strategy::Scalar4Sorted,
        s => s,
    };
    match strategy {
        Strategy::Single => {
            let peq = peq1(query);
            for (o, t) in out.iter_mut().zip(targets) {
                if keep(t) {
                    *o = match max {
                        None => myers::single(&*peq, m, t),
                        Some(k) => myers::single_bounded(&*peq, m, t, k).unwrap_or(usize::MAX),
                    };
                }
            }
        }
        Strategy::Scalar4 => many_scalar_word::<4>(&peq1(query), m, targets, Some(&ids_in_order()), max, &mut out),
        Strategy::Scalar4Sorted => {
            many_scalar_word::<4>(&peq1(query), m, targets, Some(&sorted_ids()), max, &mut out)
        }
        #[cfg(target_arch = "aarch64")]
        Strategy::Neon => neon::many_word(&neon::Planes::new(query), targets, &ids_in_order(), max, &mut out),
        #[cfg(target_arch = "aarch64")]
        Strategy::NeonSorted => neon::many_word(&neon::Planes::new(query), targets, &sorted_ids(), max, &mut out),
        _ => unreachable!(),
    }
    out
}

/// Sample-guided length sort: lockstep groups advance in 8-column chunks
/// until their longest member ends, so sort only if groups taken in input
/// order (sampled as contiguous runs of `group` targets) would run at least
/// 20 % more chunks than groups of equal lengths. The sort costs about
/// 1.5 ns per target; near-uniform lengths (within one chunk) never pay it.
fn sort_pays(targets: &[&[u8]], group: usize) -> bool {
    const RUNS: usize = 8;
    let n = targets.len();
    if n < 4 * RUNS * group {
        return false;
    }
    let (mut sorted, mut unsorted) = (0, 0);
    for r in 0..RUNS {
        let run = &targets[r * (n / RUNS)..][..group];
        sorted += run.iter().map(|t| t.len().div_ceil(8)).sum::<usize>();
        unsorted += group * run.iter().map(|t| t.len()).max().unwrap().div_ceil(8);
    }
    5 * unsorted > 6 * sorted
}

/// Number of targets whose exact distance seeds the long-query strategy.
const SAMPLE: usize = 32;

/// Queries longer than 64 bytes. `ids` are length-sorted and pre-filtered.
fn many_long(query: &[u8], targets: &[&[u8]], ids: &[u32], max: Option<usize>, strategy: Strategy, out: &mut [usize]) {
    let m = query.len();
    let peq = PeqBytes::new(query);
    let mut sc = BlockScratch::default();
    let full_blocks = |neon: bool, out: &mut [usize]| {
        #[cfg(target_arch = "aarch64")]
        if neon {
            neon::many_blocks(&peq, m, targets, ids, out);
        } else {
            many_scalar_blocks::<4>(&peq, m, targets, ids, out);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = neon;
            many_scalar_blocks::<4>(&peq, m, targets, ids, out);
        }
        for &i in ids {
            out[i as usize] = batch::cut(out[i as usize], max);
        }
    };
    match strategy {
        Strategy::Scalar4 | Strategy::Scalar4Sorted => return full_blocks(false, out),
        Strategy::Neon | Strategy::NeonSorted => return full_blocks(true, out),
        Strategy::Single | Strategy::Auto => {}
    }
    if strategy == Strategy::Single || ids.len() < 4 * SAMPLE {
        for &i in ids {
            let t = targets[i as usize];
            out[i as usize] = long_pair(&peq, m, t, max, 31, &mut sc).unwrap_or(usize::MAX);
        }
        return;
    }
    // Sample-guided dispatch: exact distances of evenly spaced targets.
    let step = ids.len() / SAMPLE;
    let mut ds: Vec<usize> = (0..SAMPLE)
        .map(|s| {
            let t = targets[ids[s * step] as usize];
            long_pair(&peq, m, t, None, 31, &mut sc).unwrap()
        })
        .collect();
    ds.sort_unstable();
    // Band that admits about 90 % of targets on the first try.
    let hint = ds[SAMPLE * 9 / 10];
    let k = max.map_or(hint, |x| x.min(hint));
    let cap = max.unwrap_or(usize::MAX);
    if 2 * k < 64 {
        // Lockstep small band; misses are redone per target with a wider band.
        let (fits, misses): (Vec<u32>, Vec<u32>) =
            ids.iter().partition(|&&i| targets[i as usize].len().abs_diff(m) <= k);
        #[cfg(target_arch = "aarch64")]
        neon::many_small_band(&peq, m, k, targets, &fits, out);
        #[cfg(not(target_arch = "aarch64"))]
        many_small_band::<4>(&peq, m, k, targets, &fits, out);
        for &i in fits.iter().chain(&misses) {
            if out[i as usize] == usize::MAX && k < cap {
                let t = targets[i as usize];
                out[i as usize] = long_pair(&peq, m, t, max, 2 * k + 1, &mut sc).unwrap_or(usize::MAX);
            }
        }
    } else if 4 * k < m {
        // Band well inside the pattern: per-target doubling band.
        for &i in ids {
            let t = targets[i as usize];
            out[i as usize] = long_pair(&peq, m, t, max, k, &mut sc).unwrap_or(usize::MAX);
        }
    } else {
        // Distances comparable to the length: lockstep full blocks.
        full_blocks(cfg!(target_arch = "aarch64"), out);
    }
}
