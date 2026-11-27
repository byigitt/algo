//! Output-sensitive exact Levenshtein distance over bytes (small distance `k`).
//!
//! - [`landau_vishkin`]: diagonal transition (Ukkonen 1985, Landau–Vishkin
//!   1989). Furthest-reaching row per diagonal and error count, extended by an
//!   LCE oracle; `O(k²)` oracle calls, so `O(n + k²)` with an `O(1)` oracle
//!   after an `O(n)` build ([`SaLce`]). It is incremental in `e`, so it needs
//!   no doubling on `k`: an unbounded run stops at `e = d` after `O(d²)` calls.
//! - Oracles ([`lce`]): [`DirectLce`] (bytes), [`WordLce`] (8 bytes/step),
//!   [`KarpRabinLce`] (hashes, `O(log ℓ)`, Monte Carlo), [`SaLce`]
//!   (suffix array + LCP + RMQ, deterministic `O(1)`).
//! - Baselines: [`band_dp`] / [`band_dp_doubling`] (Ukkonen band, `O(n k)`
//!   cells) and [`myers_full`] (Myers 1999 / Hyyrö 2003 blocks, `O(n ⌈m/64⌉)`
//!   words). `crate::edit::levenshtein` is the engineered banded Myers.
//!
//! Write-up with sweeps: `docs/asymptotic/lcedit.md`.

pub mod lce;
pub mod sa;
#[cfg(test)]
mod tests;

pub use lce::{DirectLce, HYBRID_WORDS_PER_CHAR, HybridLce, KarpRabinLce, Lce, WordLce};
pub use sa::SaLce;

/// Oracle calls and total characters slid (sum of returned LCE lengths).
#[derive(Clone, Copy, Debug, Default)]
pub struct LvStats {
    pub lce_calls: u64,
    pub slide: u64,
}

const NEG: isize = isize::MIN / 4;

/// Landau–Vishkin on strings of lengths `n`, `m` reachable through `lce`.
/// Returns the distance if it is `<= max` (any distance when `max` is `None`).
pub fn landau_vishkin<L: Lce>(n: usize, m: usize, lce: &mut L, max: Option<usize>, st: &mut LvStats) -> Option<usize> {
    let cap = max.unwrap_or(usize::MAX).min(n.max(m));
    if n.abs_diff(m) > cap {
        return None;
    }
    let (ni, mi) = (n as isize, m as isize);
    let target = mi - ni;
    // prev[d + k + 1]: furthest row i on diagonal d = j - i with e - 1 errors.
    let mut k = 8usize;
    let mut prev = vec![NEG; 2 * k + 3];
    let mut cur = vec![NEG; 2 * k + 3];
    let mut slide = |i: isize, d: isize, st: &mut LvStats| -> isize {
        let end = ni.min(mi - d);
        if i < end {
            let l = lce.lce(i as usize, (i + d) as usize);
            st.lce_calls += 1;
            st.slide += l as u64;
            i + l as isize
        } else {
            end
        }
    };
    prev[k + 1] = slide(0, 0, st);
    if target == 0 && prev[k + 1] == ni {
        return Some(0);
    }
    for e in 1..=cap {
        if e + 1 > k {
            let nk = 2 * k;
            let mut np = vec![NEG; 2 * nk + 3];
            np[nk - k..nk + k + 3].copy_from_slice(&prev);
            prev = np;
            cur = vec![NEG; 2 * nk + 3];
            k = nk;
        }
        let ei = e as isize;
        let (lo, hi) = ((-ei).max(-ni), ei.min(mi));
        let off = k as isize + 1;
        for d in lo..=hi {
            let x = (d + off) as usize;
            let i = (prev[x] + 1).max(prev[x + 1] + 1).max(prev[x - 1]);
            debug_assert!(i >= (-d).max(0));
            cur[x] = slide(i, d, st);
        }
        if (lo..=hi).contains(&target) && cur[(target + off) as usize] == ni {
            return Some(e);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    None
}

/// LV with byte-compare LCE.
pub fn lv_direct(a: &[u8], b: &[u8], st: &mut LvStats) -> usize {
    landau_vishkin(a.len(), b.len(), &mut DirectLce::new(a, b), None, st).unwrap()
}

/// LV with 8-byte word-compare LCE.
pub fn lv_word(a: &[u8], b: &[u8], st: &mut LvStats) -> usize {
    landau_vishkin(a.len(), b.len(), &mut WordLce::new(a, b), None, st).unwrap()
}

/// LV with Karp–Rabin LCE (Monte Carlo; see [`KarpRabinLce`]).
pub fn lv_karp_rabin(a: &[u8], b: &[u8], seed: u64, st: &mut LvStats) -> usize {
    landau_vishkin(a.len(), b.len(), &mut KarpRabinLce::new(a, b, seed), None, st).unwrap()
}

/// LV with suffix-array LCE: deterministic `O(n + m + d²)`.
pub fn lv_suffix_array(a: &[u8], b: &[u8], st: &mut LvStats) -> usize {
    landau_vishkin(a.len(), b.len(), &mut SaLce::new(a, b), None, st).unwrap()
}

/// LV with [`HybridLce`] (word LCE, suffix array once the word budget is
/// spent): deterministic `O(d² + min(S/8, n + m))`.
pub fn lv_hybrid(a: &[u8], b: &[u8], st: &mut LvStats) -> usize {
    landau_vishkin(a.len(), b.len(), &mut HybridLce::with_default_budget(a, b), None, st).unwrap()
}

/// Ukkonen band: DP restricted to diagonals `|j − i| <= k`; exact distance if
/// it is `<= k`, else `None`. Adds evaluated cells to `cells`.
pub fn band_dp(a: &[u8], b: &[u8], k: usize, cells: &mut u64) -> Option<usize> {
    let (n, m) = (a.len(), b.len());
    if n.abs_diff(m) > k {
        return None;
    }
    const INF: u32 = u32::MAX / 2;
    let (ki, mi) = (k as isize, m as isize);
    // band[d + k + 1] = D[i][i + d]; band[0] and band[2k + 2] stay INF.
    let mut band = vec![INF; 2 * k + 3];
    for j in 0..=k.min(m) {
        band[j + k + 1] = j as u32;
    }
    for i in 1..=n {
        let ii = i as isize;
        let (lo, hi) = ((-ki).max(-ii), ki.min(mi - ii));
        let x = a[i - 1];
        *cells += (hi - lo + 1) as u64;
        for d in lo..=hi {
            let p = (d + ki + 1) as usize;
            let j = (ii + d) as usize;
            band[p] = if j == 0 {
                i as u32
            } else {
                let sub = band[p] + (x != b[j - 1]) as u32;
                sub.min(band[p + 1] + 1).min(band[p - 1] + 1).min(INF)
            };
        }
    }
    let r = band[(mi - n as isize + ki + 1) as usize] as usize;
    (r <= k).then_some(r)
}

/// Band DP with `k` doubling from `max(|n − m|, 1)`: `O(n d)` cells.
pub fn band_dp_doubling(a: &[u8], b: &[u8], cells: &mut u64) -> usize {
    let mut k = a.len().abs_diff(b.len()).max(1);
    loop {
        if let Some(r) = band_dp(a, b, k, cells) {
            return r;
        }
        k *= 2;
    }
}

/// Myers 1999 bit-vector DP with Hyyrö 2003 blocks over the full column:
/// `⌈|a|/64⌉` words per character of `b`. Adds word steps to `words`.
pub fn myers_full(a: &[u8], b: &[u8], words: &mut u64) -> usize {
    if a.is_empty() || b.is_empty() {
        return a.len().max(b.len());
    }
    let m = a.len();
    let blocks = m.div_ceil(64);
    let mut peq = vec![0u64; 256 * blocks];
    for (i, &c) in a.iter().enumerate() {
        peq[c as usize * blocks + i / 64] |= 1 << (i % 64);
    }
    let mut pv = vec![!0u64; blocks];
    let mut mv = vec![0u64; blocks];
    let last = 1u64 << ((m - 1) % 64);
    let mut score = m as isize;
    for &c in b {
        let eqs = &peq[c as usize * blocks..][..blocks];
        let mut hin = 1isize;
        for (blk, ((p, mm), &eq)) in pv.iter_mut().zip(mv.iter_mut()).zip(eqs).enumerate() {
            let (pvb, mvb) = (*p, *mm);
            let xv = eq | mvb;
            let eq = eq | (hin < 0) as u64;
            let xh = ((eq & pvb).wrapping_add(pvb) ^ pvb) | eq;
            let mut ph = mvb | !(xh | pvb);
            let mut mh = pvb & xh;
            let hb = if blk + 1 == blocks { last } else { 1 << 63 };
            let hout = (ph & hb != 0) as isize - (mh & hb != 0) as isize;
            ph = (ph << 1) | (hin > 0) as u64;
            mh = (mh << 1) | (hin < 0) as u64;
            *p = mh | !(xv | ph);
            *mm = ph & xv;
            hin = hout;
        }
        score += hin;
    }
    *words += (blocks * b.len()) as u64;
    score as usize
}
