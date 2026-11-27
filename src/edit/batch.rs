//! One query against many targets: scalar kernels, length ordering, and the
//! dispatcher. `usize::MAX` in an output slot means "above the cutoff".

use super::myers::{self, BlockScratch, CHECK, cell, diag_bound, step};
use super::peq::{Peq, Peq1, PeqBytes};

/// Distance of a pair whose pattern is empty.
#[inline]
pub(crate) fn cut(d: usize, max: Option<usize>) -> usize {
    match max {
        Some(k) if d > k => usize::MAX,
        _ => d,
    }
}

/// Lengths below this are bucketed directly; longer ones fall back to a
/// comparison sort.
const BUCKETS: usize = 1 << 12;

/// Target indices ordered by length (not stable). Counting sort with 4
/// interleaved counters per length, so runs of equal lengths do not
/// serialize on one counter's store-to-load forwarding.
pub fn by_length<T>(targets: &[&[T]]) -> Vec<u32> {
    assert!(targets.len() <= u32::MAX as usize, "too many targets");
    let n = targets.len();
    let mut hist = vec![[0u32; 4]; BUCKETS];
    let mut hi = 0;
    for (i, t) in targets.iter().enumerate() {
        let l = t.len();
        if l >= BUCKETS {
            let mut keys: Vec<u64> =
                targets.iter().enumerate().map(|(i, t)| ((t.len() as u64) << 32) | i as u64).collect();
            keys.sort_unstable();
            return keys.into_iter().map(|k| k as u32).collect();
        }
        hi = hi.max(l);
        hist[l][i & 3] += 1;
    }
    let mut sum = 0;
    for h in &mut hist[..=hi.min(BUCKETS - 1)] {
        for c in h {
            (*c, sum) = (sum, sum + *c);
        }
    }
    let mut order = vec![0u32; n];
    for (i, t) in targets.iter().enumerate() {
        let p = &mut hist[t.len()][i & 3];
        order[*p as usize] = i as u32;
        *p += 1;
    }
    order
}

/// Continues a single-word column scan from column `j` of `t` (bounded by
/// `max` when given).
#[inline]
fn finish<P: Peq<u8> + ?Sized>(
    peq: &P,
    m: usize,
    (mut vp, mut vn): (u64, u64),
    t: &[u8],
    mut j: usize,
    max: Option<usize>,
) -> usize {
    let n = t.len();
    match max {
        None => {
            for &c in &t[j..] {
                (vp, vn) = step(vp, vn, peq.get(0, c));
            }
        }
        Some(k) => {
            while j < n {
                let end = (j + CHECK).min(n);
                for &c in &t[j..end] {
                    (vp, vn) = step(vp, vn, peq.get(0, c));
                }
                j = end;
                if diag_bound(vp, vn, m, n, j) > k {
                    return usize::MAX;
                }
            }
        }
    }
    cut(cell(vp, vn, m, n), max)
}

/// `S` targets in lockstep up to the shortest, then each finishes alone.
#[inline(always)]
fn group_scalar<const S: usize>(
    peq: &Peq1,
    m: usize,
    ts: [&[u8]; S],
    max: Option<usize>,
    out: &mut [usize; S],
) {
    let common = ts.iter().map(|t| t.len()).min().unwrap_or(0);
    let mut vp = [!0u64; S];
    let mut vn = [0u64; S];
    let mut j = 0;
    while j < common {
        let end = match max {
            Some(_) => (j + CHECK).min(common),
            None => common,
        };
        for jj in j..end {
            for s in 0..S {
                // SAFETY: jj < common <= ts[s].len().
                let c = unsafe { *ts[s].get_unchecked(jj) };
                (vp[s], vn[s]) = step(vp[s], vn[s], peq[c as usize]);
            }
        }
        j = end;
        if let Some(k) = max
            && (0..S).all(|s| diag_bound(vp[s], vn[s], m, ts[s].len(), j) > k)
        {
            *out = [usize::MAX; S];
            return;
        }
    }
    for s in 0..S {
        out[s] = finish(peq, m, (vp[s], vn[s]), ts[s], j, max);
    }
}

/// Single-word scalar batch with `S` interleaved targets per loop (`1 <=
/// m <= 64`), visiting targets in `order` (or input order when `None`).
pub(crate) fn many_scalar_word<const S: usize>(
    peq: &Peq1,
    m: usize,
    targets: &[&[u8]],
    order: Option<&[u32]>,
    max: Option<usize>,
    out: &mut [usize],
) {
    let idx = |i: usize| order.map_or(i, |o| o[i] as usize);
    let n = order.map_or(targets.len(), |o| o.len());
    let full = n / S * S;
    let mut i = 0;
    while i < full {
        let ids: [usize; S] = std::array::from_fn(|s| idx(i + s));
        let mut r = [0usize; S];
        group_scalar::<S>(peq, m, ids.map(|t| targets[t]), max, &mut r);
        for s in 0..S {
            out[ids[s]] = r[s];
        }
        i += S;
    }
    for i in full..n {
        let t = idx(i);
        out[t] = finish(peq, m, (!0, 0), targets[t], 0, max);
    }
}

/// Exact or bounded distance for a pattern of more than 64 symbols: the
/// band doubles from `hint` until the answer fits (`max` caps it). A band
/// covering half the pattern or more costs about as much as the full width,
/// so the doubling then jumps straight to the cap.
pub(crate) fn long_pair<S: Copy, P: Peq<S> + ?Sized>(
    peq: &P,
    m: usize,
    t: &[S],
    max: Option<usize>,
    hint: usize,
    sc: &mut BlockScratch,
) -> Option<usize> {
    let n = t.len();
    if n == 0 {
        return (max.is_none_or(|k| m <= k)).then_some(m);
    }
    let cap = max.unwrap_or(usize::MAX).min(m.max(n));
    let run = |k: usize, sc: &mut BlockScratch| {
        if 2 * k < 64 { myers::small_band(peq, m, t, k) } else { myers::block(peq, m, t, k, sc) }
    };
    let mut k = hint.max(1);
    while k < cap {
        if let Some(d) = run(k, sc) {
            return Some(d);
        }
        k = k.saturating_mul(2);
        if 4 * k >= m {
            break;
        }
    }
    run(cap, sc)
}

/// Lockstep multi-word Hyyrö block columns for `S` targets over the full
/// pattern (no band), then each finishes alone.
pub(crate) fn many_scalar_blocks<const S: usize>(
    peq: &PeqBytes,
    m: usize,
    targets: &[&[u8]],
    order: &[u32],
    out: &mut [usize],
) {
    let words = m.div_ceil(64);
    let last_bit = (m - 1) % 64;
    let mut vp = vec![[!0u64; S]; words];
    let mut vn = vec![[0u64; S]; words];
    let mut i = 0;
    while i < order.len() {
        let g = S.min(order.len() - i);
        let ids: [usize; S] = std::array::from_fn(|s| order[i + s.min(g - 1)] as usize);
        let ts = ids.map(|t| targets[t]);
        for w in 0..words {
            vp[w] = [!0; S];
            vn[w] = [0; S];
        }
        let mut sc = [m; S];
        let common = ts.iter().map(|t| t.len()).min().unwrap_or(0);
        for j in 0..common {
            // SAFETY: j < common <= ts[s].len().
            let cs: [u8; S] = std::array::from_fn(|s| unsafe { *ts[s].get_unchecked(j) });
            let mut hp_c = [1u64; S];
            let mut hn_c = [0u64; S];
            for w in 0..words {
                let ob = if w + 1 == words { last_bit } else { 63 };
                let row = peq.row(w);
                for s in 0..S {
                    block_step(&mut vp[w][s], &mut vn[w][s], row[cs[s] as usize], &mut hp_c[s], &mut hn_c[s], ob);
                }
            }
            for s in 0..S {
                sc[s] = sc[s] + hp_c[s] as usize - hn_c[s] as usize;
            }
        }
        for s in 0..g {
            let t = ts[s];
            let mut score = sc[s];
            for &c in &t[common..] {
                let mut hp_c = 1u64;
                let mut hn_c = 0u64;
                for w in 0..words {
                    let ob = if w + 1 == words { last_bit } else { 63 };
                    block_step(&mut vp[w][s], &mut vn[w][s], peq.get(w, c), &mut hp_c, &mut hn_c, ob);
                }
                score = score + hp_c as usize - hn_c as usize;
            }
            out[ids[s]] = score;
        }
        i += g;
    }
}

/// One Hyyrö block of one column (carry in/out through `hp_c`/`hn_c`).
#[inline(always)]
pub(crate) fn block_step(vp: &mut u64, vn: &mut u64, eq: u64, hp_c: &mut u64, hn_c: &mut u64, ob: usize) {
    let x = eq | *hn_c;
    let d0 = ((x & *vp).wrapping_add(*vp) ^ *vp) | x | *vn;
    let hp = *vn | !(d0 | *vp);
    let hn = d0 & *vp;
    let (hp_in, hn_in) = (*hp_c, *hn_c);
    *hp_c = (hp >> ob) & 1;
    *hn_c = (hn >> ob) & 1;
    let hp = (hp << 1) | hp_in;
    let hn = (hn << 1) | hn_in;
    *vp = hn | !(d0 | hp);
    *vn = hp & d0;
}

/// Small Ukkonen band (`2k + 1 <= 64`) for `S` targets in lockstep. All
/// lanes share the band offset at a given column, so only the symbols
/// differ. Lanes whose distance exceeds `k` get `usize::MAX`. On aarch64
/// the NEON version replaces it (kept for tests and other targets).
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn many_small_band<const S: usize>(
    peq: &PeqBytes,
    m: usize,
    k: usize,
    targets: &[&[u8]],
    ids: &[u32],
    out: &mut [usize],
) {
    debug_assert!(2 * k < 64 && m > 64);
    let words = m.div_ceil(64);
    let diag = m - k;
    let mut i = 0;
    while i < ids.len() {
        let g = S.min(ids.len() - i);
        let id: [usize; S] = std::array::from_fn(|s| ids[i + s.min(g - 1)] as usize);
        let ts = id.map(|t| targets[t]);
        let common = ts.iter().map(|t| t.len()).min().unwrap();
        // Callers drop targets with |m - n| > k, so n >= m - k = diag.
        debug_assert!(common >= diag);
        let mut vp = [!0u64 << (63 - k); S];
        let mut vn = [0u64; S];
        let mut dist = [k; S];
        let brk: [usize; S] = std::array::from_fn(|s| 2 * k + ts[s].len() - m);
        let mut start = k as isize + 1 - 64;
        let mut hmask = 1u64 << 62;
        let mut alive = true;
        // Shared window extraction: rows start .. start + 63.
        let window = |start: isize, c: u8| -> u64 {
            let c = c as usize;
            if start < 0 {
                peq.row(0)[c] << (-start)
            } else {
                let (w, b) = (start as usize / 64, start as usize % 64);
                let mut x = peq.row(w)[c] >> b;
                if w + 1 < words && b != 0 {
                    x |= peq.row(w + 1)[c] << (64 - b);
                }
                x
            }
        };
        let mut j = 0;
        while j < diag {
            for s in 0..S {
                // SAFETY: j < diag <= common <= ts[s].len().
                let x = window(start, unsafe { *ts[s].get_unchecked(j) });
                let d0 = ((x & vp[s]).wrapping_add(vp[s]) ^ vp[s]) | x | vn[s];
                let hp = vn[s] | !(d0 | vp[s]);
                let hn = d0 & vp[s];
                dist[s] += (d0 >> 63 == 0) as usize;
                vp[s] = hn | !((d0 >> 1) | hp);
                vn[s] = (d0 >> 1) & hp;
            }
            start += 1;
            j += 1;
            if j % CHECK == 0 && (0..S).all(|s| dist[s] > brk[s]) {
                alive = false;
                break;
            }
        }
        if alive {
            while j < common {
                for s in 0..S {
                    // SAFETY: j < common <= ts[s].len().
                    let x = window(start, unsafe { *ts[s].get_unchecked(j) });
                    let d0 = ((x & vp[s]).wrapping_add(vp[s]) ^ vp[s]) | x | vn[s];
                    let hp = vn[s] | !(d0 | vp[s]);
                    let hn = d0 & vp[s];
                    dist[s] += (hp & hmask != 0) as usize;
                    dist[s] -= (hn & hmask != 0) as usize;
                    vp[s] = hn | !((d0 >> 1) | hp);
                    vn[s] = (d0 >> 1) & hp;
                }
                hmask >>= 1;
                start += 1;
                j += 1;
                if j % CHECK == 0 && (0..S).all(|s| dist[s] > brk[s]) {
                    alive = false;
                    break;
                }
            }
        }
        for s in 0..g {
            let t = ts[s];
            let r = if !alive || dist[s] > brk[s] {
                usize::MAX
            } else {
                let (mut vp, mut vn, mut d, mut st, mut hm) = (vp[s], vn[s], dist[s], start, hmask);
                let mut ok = true;
                for &c in &t[common..] {
                    let x = window(st, c);
                    let d0 = ((x & vp).wrapping_add(vp) ^ vp) | x | vn;
                    let hp = vn | !(d0 | vp);
                    let hn = d0 & vp;
                    d += (hp & hm != 0) as usize;
                    d -= (hn & hm != 0) as usize;
                    hm >>= 1;
                    if d > brk[s] {
                        ok = false;
                        break;
                    }
                    vp = hn | !((d0 >> 1) | hp);
                    vn = (d0 >> 1) & hp;
                    st += 1;
                }
                if ok && d <= k { d } else { usize::MAX }
            };
            out[id[s]] = r;
        }
        i += g;
    }
}
