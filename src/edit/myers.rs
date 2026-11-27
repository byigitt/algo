//! Bit-parallel kernels for one pattern against one text (Myers 1999 in
//! Hyyrö's formulation; Hyyrö 2003 blocks with an Ukkonen band).
//!
//! Conventions: the pattern (vertical, `m` symbols) is encoded in a [`Peq`];
//! the text (horizontal, `n` symbols) is scanned once. Bit `r` of `vp`/`vn`
//! at column `j` is `+1`/`-1` for `D[r + 1][j] - D[r][j]`, and `D[0][j] = j`,
//! so any `D[i][j]` is `j + popcount(vp & low(i)) - popcount(vn & low(i))`:
//! the single-word kernels track no score, they read it off the last column.

use super::peq::Peq;

/// One column of the single-word recurrence (Myers' original form, global
/// distance). Returns the new `(vp, vn)`.
#[inline(always)]
pub(crate) fn step(vp: u64, vn: u64, eq: u64) -> (u64, u64) {
    let xv = eq | vn;
    let xh = ((eq & vp).wrapping_add(vp) ^ vp) | eq;
    let ph = vn | !(xh | vp);
    let mh = vp & xh;
    let phs = (ph << 1) | 1;
    ((mh << 1) | !(xv | phs), phs & xv)
}

/// `D[i][j]` from the column-`j` vectors.
#[inline(always)]
pub(crate) fn cell(vp: u64, vn: u64, i: usize, j: usize) -> usize {
    let mask = low(i);
    j + (vp & mask).count_ones() as usize - (vn & mask).count_ones() as usize
}

/// `D[m][n]` for `1 <= m <= 64`.
#[inline]
pub(crate) fn single<S: Copy, P: Peq<S> + ?Sized>(peq: &P, m: usize, t: &[S]) -> usize {
    debug_assert!((1..=64).contains(&m));
    let (mut vp, mut vn) = (!0u64, 0u64);
    for &c in t {
        (vp, vn) = step(vp, vn, peq.get(0, c));
    }
    cell(vp, vn, m, t.len())
}

/// Bits `0 .. m` set.
#[inline(always)]
pub(crate) fn low(m: usize) -> u64 {
    if m >= 64 { !0 } else { (1u64 << m) - 1 }
}

/// Lower bound on the final distance from column `j` of a single word:
/// distances never decrease along a diagonal, so `D[m][n] >= D[i][j]` with
/// `i = m - (n - j)` (and `D[m][n] >= n - m` when `i <= 0`).
#[inline(always)]
pub(crate) fn diag_bound(vp: u64, vn: u64, m: usize, n: usize, j: usize) -> usize {
    let rest = n - j;
    if rest >= m {
        return n - m;
    }
    cell(vp, vn, m - rest, j)
}

/// Columns between two band checks of the bounded single-word kernel.
pub(crate) const CHECK: usize = 16;

/// `Some(D[m][n])` if it is at most `max`. Stops as soon as the diagonal
/// bound exceeds `max` (checked every [`CHECK`] columns).
#[inline]
pub(crate) fn single_bounded<S: Copy, P: Peq<S> + ?Sized>(
    peq: &P,
    m: usize,
    t: &[S],
    max: usize,
) -> Option<usize> {
    debug_assert!((1..=64).contains(&m));
    let n = t.len();
    if m.abs_diff(n) > max {
        return None;
    }
    let (mut vp, mut vn) = (!0u64, 0u64);
    let mut j = 0;
    for chunk in t.chunks(CHECK) {
        for &c in chunk {
            (vp, vn) = step(vp, vn, peq.get(0, c));
        }
        j += chunk.len();
        if diag_bound(vp, vn, m, n, j) > max {
            return None;
        }
    }
    let d = cell(vp, vn, m, n);
    (d <= max).then_some(d)
}

/// mbleven edit models (as in rapidfuzz): one row per `(k, |a| - |b|)`,
/// each byte a sequence of `k` operations, 2 bits each: `01` = skip a
/// symbol of `a`, `10` = skip one of `b`, `11` = skip both (substitute).
static MBLEVEN: [[u8; 7]; 9] = [
    [0x03, 0, 0, 0, 0, 0, 0],
    [0x01, 0, 0, 0, 0, 0, 0],
    [0x0F, 0x09, 0x06, 0, 0, 0, 0],
    [0x0D, 0x07, 0, 0, 0, 0, 0],
    [0x05, 0, 0, 0, 0, 0, 0],
    [0x3F, 0x27, 0x2D, 0x39, 0x36, 0x1E, 0x1B],
    [0x3D, 0x37, 0x1F, 0x25, 0x19, 0x16, 0],
    [0x35, 0x1D, 0x17, 0, 0, 0, 0],
    [0x15, 0, 0, 0, 0, 0, 0],
];

/// Bounded distance for `1 <= k <= 3` by trying every edit model (mbleven,
/// 2018). `a` and `b` must be non-empty with their common prefix and
/// suffix stripped, and `||a| - |b|| <= k`.
pub(crate) fn mbleven<T: PartialEq>(a: &[T], b: &[T], k: usize) -> Option<usize> {
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let diff = a.len() - b.len();
    debug_assert!((1..=3).contains(&k) && diff <= k && !b.is_empty());
    if k == 1 {
        // Stripped and non-empty: only a lone substitution costs 1.
        return (a.len() == 1).then_some(1);
    }
    let mut best = k + 1;
    for &model in MBLEVEN[(k + k * k) / 2 + diff - 1].iter().take_while(|&&m| m != 0) {
        let (mut i, mut j, mut ops, mut d) = (0, 0, model, 0);
        while i < a.len() && j < b.len() {
            if a[i] == b[j] {
                i += 1;
                j += 1;
            } else {
                d += 1;
                if ops == 0 {
                    break;
                }
                i += (ops & 1) as usize;
                j += ((ops >> 1) & 1) as usize;
                ops >>= 2;
            }
        }
        best = best.min(d + (a.len() - i) + (b.len() - j));
    }
    (best <= k).then_some(best)
}

/// Reusable state for [`block`].
#[derive(Default)]
pub(crate) struct BlockScratch {
    vp: Vec<u64>,
    vn: Vec<u64>,
    scores: Vec<usize>,
}

impl BlockScratch {
    pub(crate) const fn new() -> Self {
        Self { vp: Vec::new(), vn: Vec::new(), scores: Vec::new() }
    }
}

/// Hyyrö 2003 multi-word kernel restricted to Ukkonen's band for cutoff
/// `k` (band logic follows rapidfuzz, which follows edlib). `m >= 1`,
/// `n >= 1`. Returns `Some(d)` iff `d <= k`.
pub(crate) fn block<S: Copy, P: Peq<S> + ?Sized>(
    peq: &P,
    m: usize,
    t: &[S],
    k: usize,
    sc: &mut BlockScratch,
) -> Option<usize> {
    let n = t.len();
    debug_assert!(m >= 1 && n >= 1);
    if k < m.abs_diff(n) {
        return None;
    }
    let mut k = k.min(m.max(n));
    let words = m.div_ceil(64);
    sc.vp.clear();
    sc.vp.resize(words, !0);
    sc.vn.clear();
    sc.vn.resize(words, 0);
    sc.scores.clear();
    sc.scores.extend((0..words).map(|w| (w + 1) * 64));
    sc.scores[words - 1] = m;
    let (vps, vns, scores) = (&mut sc.vp[..], &mut sc.vn[..], &mut sc.scores[..]);
    let last_bit = (m - 1) % 64;
    let row_of = |w: usize| if w + 1 == words { m - 1 } else { (w + 1) * 64 - 1 };
    let (mi, ni) = (m as isize, n as isize);
    let mut first = 0usize;
    // Rows reachable within `k` in the first column: min(k, (k + m - n) / 2) + 1.
    let mut last = words.min((k.min((k + m - n) / 2) + 1).div_ceil(64)) - 1;

    // One block of column `c`; updates the carries.
    #[inline(always)]
    fn advance(
        vp: &mut u64,
        vn: &mut u64,
        eq: u64,
        hp_c: &mut u64,
        hn_c: &mut u64,
        out_bit: usize,
    ) {
        let x = eq | *hn_c;
        let d0 = ((x & *vp).wrapping_add(*vp) ^ *vp) | x | *vn;
        let hp = *vn | !(d0 | *vp);
        let hn = d0 & *vp;
        let (hp_in, hn_in) = (*hp_c, *hn_c);
        *hp_c = (hp >> out_bit) & 1;
        *hn_c = (hn >> out_bit) & 1;
        let hp = (hp << 1) | hp_in;
        let hn = (hn << 1) | hn_in;
        *vp = hn | !(d0 | hp);
        *vn = hp & d0;
    }
    let bit_of = |w: usize| if w + 1 == words { last_bit } else { 63 };

    for (row, &c) in t.iter().enumerate() {
        let (mut hp_c, mut hn_c) = (1u64, 0u64);
        // Full-width blocks, then the pattern's last block if in the band.
        let inner = (last + 1).min(words - 1);
        if first < inner {
            let blocks = vps[first..inner].iter_mut().zip(&mut vns[first..inner]).zip(&mut scores[first..inner]);
            for (w, ((vp, vn), s)) in (first..).zip(blocks) {
                advance(vp, vn, peq.get(w, c), &mut hp_c, &mut hn_c, 63);
                *s = *s + hp_c as usize - hn_c as usize;
            }
        }
        if last == words - 1 {
            advance(&mut vps[last], &mut vns[last], peq.get(last, c), &mut hp_c, &mut hn_c, last_bit);
            scores[last] = scores[last] + hp_c as usize - hn_c as usize;
        }
        let ri = row as isize;
        k = k.min(
            (scores[last] as isize
                + (ni - ri - 1).max(mi - ((1 + last) * 64 - 1) as isize - 1))
                .max(0) as usize,
        );
        let ki = k as isize;

        if last + 1 < words
            && row_of(last) as isize <= ki + 128 + ri + mi - scores[last] as isize - 2 - ni
        {
            last += 1;
            vps[last] = !0;
            vns[last] = 0;
            let in_block = if last + 1 == words { (m - 1) % 64 + 1 } else { 64 };
            scores[last] = scores[last - 1] + in_block - hp_c as usize + hn_c as usize;
            advance(&mut vps[last], &mut vns[last], peq.get(last, c), &mut hp_c, &mut hn_c, bit_of(last));
            scores[last] = scores[last] + hp_c as usize - hn_c as usize;
        }

        loop {
            let s = scores[last] as isize;
            let c1 = scores[last] < k + 64;
            let c2 = row_of(last) as isize <= ki + 128 + ri + mi + 1 - s - 2 - ni;
            if c1 && c2 {
                break;
            }
            if last == first {
                return None;
            }
            last -= 1;
        }
        loop {
            let s = scores[first] as isize;
            let c1 = scores[first] < k + 64;
            let c2 = row_of(first) as isize >= s + mi + ri - ki - ni;
            if c1 && c2 {
                break;
            }
            if first == last {
                return None;
            }
            first += 1;
        }
    }
    let d = scores[words - 1];
    (d <= k).then_some(d)
}

/// Hyyrö 2003 band of width `2k + 1 <= 64` slid along the diagonal, for any
/// `m` (ported from rapidfuzz). Returns `Some(d)` iff `d <= k`.
pub(crate) fn small_band<S: Copy, P: Peq<S> + ?Sized>(
    peq: &P,
    m: usize,
    t: &[S],
    k: usize,
) -> Option<usize> {
    let n = t.len();
    debug_assert!(2 * k < 64 && m >= 1);
    if k < m.abs_diff(n) {
        return None;
    }
    let words = m.div_ceil(64);
    let mut vp: u64 = !0u64 << (63 - k);
    let mut vn: u64 = 0;
    let mut dist = k;
    let mut hmask = 1u64 << 62;
    let mut start = k as isize + 1 - 64;
    // k >= m - n, so 2k + n >= m.
    let brk = 2 * k + n - m;
    // Band window of the pattern starting at row `start`.
    let window = |start: isize, c: S| -> u64 {
        if start < 0 {
            peq.get(0, c) << (-start)
        } else {
            let (w, b) = (start as usize / 64, start as usize % 64);
            let mut x = peq.get(w, c) >> b;
            if w + 1 < words && b != 0 {
                x |= peq.get(w + 1, c) << (64 - b);
            }
            x
        }
    };
    let diag = m.saturating_sub(k).min(n);
    for &c in &t[..diag] {
        let x = window(start, c);
        let d0 = ((x & vp).wrapping_add(vp) ^ vp) | x | vn;
        let hp = vn | !(d0 | vp);
        let hn = d0 & vp;
        dist += (d0 >> 63 == 0) as usize;
        if dist > brk {
            return None;
        }
        vp = hn | !((d0 >> 1) | hp);
        vn = (d0 >> 1) & hp;
        start += 1;
    }
    for &c in &t[diag..] {
        let x = window(start, c);
        let d0 = ((x & vp).wrapping_add(vp) ^ vp) | x | vn;
        let hp = vn | !(d0 | vp);
        let hn = d0 & vp;
        dist += (hp & hmask != 0) as usize;
        dist -= (hn & hmask != 0) as usize;
        hmask >>= 1;
        if dist > brk {
            return None;
        }
        vp = hn | !((d0 >> 1) | hp);
        vn = (d0 >> 1) & hp;
        start += 1;
    }
    (dist <= k).then_some(dist)
}
