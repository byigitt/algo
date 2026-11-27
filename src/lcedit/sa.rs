//! Deterministic `O(1)` LCE: suffix array (SA-IS, `O(N)`) of `a · # · b`,
//! Kasai LCP (`O(N)`), and an `O(N)`-space RMQ (sparse table over 32-wide
//! block minima plus per-position in-block min-stack masks; every query is a
//! constant number of loads and one `ctz`).

use super::lce::Lce;

const NONE: u32 = u32::MAX;

/// Suffix array of `s` (values in `0..=upper`), SA-IS (Nong–Zhang–Chan 2009),
/// following the AtCoder Library formulation. `|s| < 2^32 − 1`.
pub fn suffix_array(s: &[u32], upper: u32) -> Vec<u32> {
    let n = s.len();
    match n {
        0 => return Vec::new(),
        1 => return vec![0],
        2 => return if s[0] < s[1] { vec![0, 1] } else { vec![1, 0] },
        _ => {}
    }
    let upper = upper as usize;
    let mut sa = vec![NONE; n];
    let mut ls = vec![false; n];
    for i in (0..n - 1).rev() {
        ls[i] = if s[i] == s[i + 1] { ls[i + 1] } else { s[i] < s[i + 1] };
    }
    let mut sum_l = vec![0u32; upper + 1];
    let mut sum_s = vec![0u32; upper + 1];
    for i in 0..n {
        if ls[i] {
            sum_l[s[i] as usize + 1] += 1;
        } else {
            sum_s[s[i] as usize] += 1;
        }
    }
    for i in 0..=upper {
        sum_s[i] += sum_l[i];
        if i < upper {
            sum_l[i + 1] += sum_s[i];
        }
    }
    let induce = |lms: &[u32], sa: &mut [u32]| {
        sa.fill(NONE);
        let mut buf = sum_s.clone();
        for &d in lms {
            let d = d as usize;
            if d == n {
                continue;
            }
            let c = s[d] as usize;
            sa[buf[c] as usize] = d as u32;
            buf[c] += 1;
        }
        buf.copy_from_slice(&sum_l);
        let c = s[n - 1] as usize;
        sa[buf[c] as usize] = (n - 1) as u32;
        buf[c] += 1;
        for i in 0..n {
            let v = sa[i];
            if v != NONE && v >= 1 && !ls[v as usize - 1] {
                let c = s[v as usize - 1] as usize;
                sa[buf[c] as usize] = v - 1;
                buf[c] += 1;
            }
        }
        buf.copy_from_slice(&sum_l);
        for i in (0..n).rev() {
            let v = sa[i];
            if v != NONE && v >= 1 && ls[v as usize - 1] {
                let c = s[v as usize - 1] as usize + 1;
                buf[c] -= 1;
                sa[buf[c] as usize] = v - 1;
            }
        }
    };
    let mut lms_map = vec![NONE; n + 1];
    let mut lms = Vec::new();
    for i in 1..n {
        if !ls[i - 1] && ls[i] {
            lms_map[i] = lms.len() as u32;
            lms.push(i as u32);
        }
    }
    let m = lms.len();
    induce(&lms, &mut sa);
    if m > 0 {
        let mut sorted: Vec<u32> = sa.iter().copied().filter(|&v| lms_map[v as usize] != NONE).collect();
        let mut rec = vec![0u32; m];
        let mut rec_upper = 0u32;
        rec[lms_map[sorted[0] as usize] as usize] = 0;
        for i in 1..m {
            let (mut l, mut r) = (sorted[i - 1] as usize, sorted[i] as usize);
            let next = |x: usize| {
                let t = lms_map[x] as usize + 1;
                if t < m { lms[t] as usize } else { n }
            };
            let (end_l, end_r) = (next(l), next(r));
            let mut same = end_l - l == end_r - r;
            if same {
                while l < end_l && s[l] == s[r] {
                    l += 1;
                    r += 1;
                }
                if l == n || s[l] != s[r] {
                    same = false;
                }
            }
            if !same {
                rec_upper += 1;
            }
            rec[lms_map[sorted[i] as usize] as usize] = rec_upper;
        }
        let rec_sa = suffix_array(&rec, rec_upper);
        for (dst, &r) in sorted.iter_mut().zip(&rec_sa) {
            *dst = lms[r as usize];
        }
        induce(&sorted, &mut sa);
    }
    sa
}

/// Kasai et al. 2001: `lcp[r]` = LCP of suffixes `sa[r-1]` and `sa[r]`
/// (`lcp[0] = 0`). Also returns the inverse permutation (rank).
pub fn lcp_array(s: &[u32], sa: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let n = s.len();
    let mut rank = vec![0u32; n];
    for (r, &p) in sa.iter().enumerate() {
        rank[p as usize] = r as u32;
    }
    let mut lcp = vec![0u32; n];
    let mut h = 0usize;
    for i in 0..n {
        let r = rank[i] as usize;
        if r == 0 {
            h = 0;
            continue;
        }
        let j = sa[r - 1] as usize;
        while i + h < n && j + h < n && s[i + h] == s[j + h] {
            h += 1;
        }
        lcp[r] = h as u32;
        h = h.saturating_sub(1);
    }
    (lcp, rank)
}

/// Range-minimum over a fixed `u32` array, `O(1)` query, `≈ 2N` words.
pub struct Rmq {
    v: Vec<u32>,
    mask: Vec<u32>,
    table: Vec<Vec<u32>>,
}

impl Rmq {
    pub fn new(v: Vec<u32>) -> Self {
        let n = v.len();
        let mut mask = vec![0u32; n];
        let mut mins = Vec::with_capacity(n.div_ceil(32));
        for (bi, blk) in v.chunks(32).enumerate() {
            let base = bi * 32;
            let mut stack = [0u8; 32];
            let mut top = 0;
            let mut cm = 0u32;
            for (o, &x) in blk.iter().enumerate() {
                while top > 0 && blk[stack[top - 1] as usize] >= x {
                    top -= 1;
                    cm &= !(1 << stack[top]);
                }
                stack[top] = o as u8;
                top += 1;
                cm |= 1 << o;
                mask[base + o] = cm;
            }
            mins.push(blk[stack[0] as usize]);
        }
        let mut table = vec![mins];
        let mut w = 1;
        while 2 * w <= table[0].len() {
            let prev = table.last().unwrap();
            let next: Vec<u32> = (0..prev.len() - w).map(|i| prev[i].min(prev[i + w])).collect();
            table.push(next);
            w *= 2;
        }
        Self { v, mask, table }
    }

    #[inline(always)]
    fn in_block(&self, l: usize, r: usize) -> u32 {
        let m = self.mask[r] & (!0u32 << (l & 31));
        self.v[(r & !31) + m.trailing_zeros() as usize]
    }

    /// Minimum of `v[l..=r]`, `l <= r`.
    #[inline]
    pub fn min(&self, l: usize, r: usize) -> u32 {
        let (bl, br) = (l >> 5, r >> 5);
        if bl == br {
            return self.in_block(l, r);
        }
        let mut res = self.in_block(l, bl * 32 + 31).min(self.in_block(br * 32, r));
        if bl + 1 < br {
            let len = br - bl - 1;
            let t = len.ilog2() as usize;
            let row = &self.table[t];
            res = res.min(row[bl + 1]).min(row[br - (1 << t)]);
        }
        res
    }
}

/// `O(1)` deterministic LCE over `a · # · b` (Landau–Vishkin's original
/// oracle, here with a sequential SA-IS + Kasai + RMQ build).
pub struct SaLce {
    n: usize,
    m: usize,
    rank: Vec<u32>,
    rmq: Rmq,
    queries: u64,
}

impl SaLce {
    pub fn new(a: &[u8], b: &[u8]) -> Self {
        let (n, m) = (a.len(), b.len());
        assert!(n + m + 1 < u32::MAX as usize, "text too long for u32 suffix array");
        // Bytes map to 1..=256; the separator 0 occurs once, so no common
        // prefix of an `a`-suffix and a `b`-suffix can cross it.
        let mut text = Vec::with_capacity(n + m + 1);
        text.extend(a.iter().map(|&c| c as u32 + 1));
        text.push(0);
        text.extend(b.iter().map(|&c| c as u32 + 1));
        let sa = suffix_array(&text, 256);
        let (lcp, rank) = lcp_array(&text, &sa);
        drop(sa);
        drop(text);
        Self { n, m, rank, rmq: Rmq::new(lcp), queries: 0 }
    }
}

impl Lce for SaLce {
    #[inline]
    fn lce(&mut self, i: usize, j: usize) -> usize {
        if i == self.n || j == self.m {
            return 0;
        }
        self.queries += 1;
        let r1 = self.rank[i] as usize;
        let r2 = self.rank[self.n + 1 + j] as usize;
        let (lo, hi) = if r1 < r2 { (r1, r2) } else { (r2, r1) };
        self.rmq.min(lo + 1, hi) as usize
    }
    fn work(&self) -> u64 {
        self.queries
    }
}
