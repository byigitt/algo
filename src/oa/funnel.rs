//! Funnel hashing (Farach-Colton, Krapivin, Kuszmaul, arXiv 2501.02305,
//! §3, Theorem 2): greedy open addressing, worst-case expected probes
//! `O(log² δ⁻¹)`.
//!
//! With `δ = 2^-d` (and `δ ≤ 1/8` without loss of generality, so `d ≥ 3` is
//! used for the layout): `α = ⌈4 log δ⁻¹⌉ + 10` levels, buckets of
//! `β = ⌈2 log δ⁻¹⌉` slots. A special array `A_{α+1}` of size in
//! `[⌈δn/2⌉, ⌊3δn/4⌋]` makes the rest divisible by `β`; the rest is split into
//! levels `A_i` of `a_i` buckets with `a_{i+1} = ⌊3a_i/4⌋` (+1 on the first
//! few levels so they sum exactly). For finite `n` the tail levels can have
//! zero buckets; they are skipped. An insertion hashes to one bucket per
//! level and takes its first free slot, trying `A_1, A_2, …` in order; if
//! all are full it goes to `A_{α+1}`: half `B`, uniform probing with
//! `⌈log log n⌉` attempts, then half `C`, two-choice buckets of
//! `2⌈log log n⌉` slots probed alternately. If `C`'s two buckets are both
//! full the paper's table fails (probability `1/poly(n)`); here the key goes
//! to a stash scanned linearly, and [`Funnel::stash_len`] reports it.
//! Queries follow the same path and stop at the key or the first free slot.

use super::hash::{Tabulation, probe, reduce};
use super::{Stats, span};

const EMPTY: u64 = u64::MAX;
const SALT_B: u64 = 1 << 32;
const SALT_C: u64 = (1 << 32) + 1;

enum Loc {
    Hit(usize),
    Free(usize),
    Stash(Option<usize>),
}

#[derive(Clone)]
pub struct Funnel {
    keys: Vec<u64>,
    vals: Vec<u64>,
    beta: usize,
    /// `(base, buckets)` per level.
    levels: Vec<(usize, usize)>,
    b_base: usize,
    b_size: usize,
    b_attempts: u64,
    c_base: usize,
    c_buckets: usize,
    c_bsize: usize,
    stash: Vec<(u64, u64)>,
    len: usize,
    cap: usize,
    side: Option<u64>,
    tab: Tabulation,
    pub stats: Stats,
    /// Insertions that reached the special array `A_{α+1}`.
    pub special: u64,
}

/// `a_1 ≥ a_2 ≥ …`, `a_{i+1} = ⌊3a_i/4⌋` plus 1 on the first levels, summing
/// to `total`.
fn level_buckets(total: usize, alpha: usize) -> Vec<usize> {
    let gen_levels = |a1: usize| {
        let mut v = Vec::with_capacity(alpha);
        let mut a = a1;
        for _ in 0..alpha {
            v.push(a);
            a = a * 3 / 4;
        }
        v
    };
    let sum = |a1: usize| gen_levels(a1).iter().sum::<usize>();
    let (mut lo, mut hi) = (0usize, total);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if sum(mid) <= total {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let mut v = gen_levels(lo);
    let r = total - sum(lo);
    for i in 0..r {
        v[i % alpha] += 1;
    }
    v
}

impl Funnel {
    /// `n` slots, `δ = 2^-d`, capacity `n - ⌊δn⌋`.
    pub fn new(n: usize, d: u32, seed: u64) -> Self {
        assert!(n >= 64 && d >= 1 && (d as usize) < usize::BITS as usize);
        let de = d.max(3) as usize;
        let (alpha, beta) = (4 * de + 10, 2 * de);
        let half = ((n as f64) / (1u64 << de) as f64 / 2.0).ceil() as usize;
        let special = half + (n - half) % beta;
        let lv = level_buckets((n - special) / beta, alpha);
        let mut levels = Vec::with_capacity(alpha);
        let mut base = 0;
        for &a in &lv {
            levels.push((base, a));
            base += a * beta;
        }
        debug_assert_eq!(base, n - special);
        let ll = ((n as f64).log2().log2().ceil() as usize).max(1);
        let c_bsize = 2 * ll;
        let c_buckets = special / 2 / c_bsize;
        let c_size = c_buckets * c_bsize;
        let b_size = special - c_size;
        Self {
            keys: vec![EMPTY; n],
            vals: vec![0; n],
            beta,
            levels,
            b_base: base,
            b_size,
            b_attempts: ll as u64,
            c_base: base + b_size,
            c_buckets,
            c_bsize,
            stash: Vec::new(),
            len: 0,
            cap: n - (n >> d),
            side: None,
            tab: Tabulation::new(seed),
            stats: Stats::default(),
            special: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len + self.side.is_some() as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn stash_len(&self) -> usize {
        self.stash.len()
    }

    /// Test hook: route every insertion to the special array and stash.
    #[cfg(test)]
    pub(crate) fn disable_levels(&mut self) {
        for l in &mut self.levels {
            l.1 = 0;
        }
    }

    /// `(α, β, non-empty levels)`.
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.levels.len(), self.beta, self.levels.iter().filter(|l| l.1 > 0).count())
    }

    #[inline]
    fn check(&mut self, s: usize, k: u64) -> Option<Loc> {
        self.stats.probes += 1;
        let key = self.keys[s];
        if key == k {
            Some(Loc::Hit(s))
        } else if key == EMPTY {
            Some(Loc::Free(s))
        } else {
            None
        }
    }

    /// The greedy path: first slot that holds `k` or is free.
    fn locate(&mut self, k: u64) -> (Loc, bool) {
        let h = self.tab.hash(k);
        for li in 0..self.levels.len() {
            let (base, buckets) = self.levels[li];
            if buckets == 0 {
                continue;
            }
            let start = base + reduce(probe(h, li as u64 + 1, 0), buckets) * self.beta;
            for s in start..start + self.beta {
                if let Some(l) = self.check(s, k) {
                    self.stats.lines += span(start, s);
                    return (l, false);
                }
            }
            self.stats.lines += span(start, start + self.beta - 1);
        }
        for t in 0..self.b_attempts.min(self.b_size as u64) {
            let s = self.b_base + reduce(probe(h, SALT_B, t), self.b_size);
            self.stats.lines += 1;
            if let Some(l) = self.check(s, k) {
                return (l, true);
            }
        }
        if self.c_buckets > 0 {
            let a = self.c_base + reduce(probe(h, SALT_C, 0), self.c_buckets) * self.c_bsize;
            let b = self.c_base + reduce(probe(h, SALT_C, 1), self.c_buckets) * self.c_bsize;
            for r in 0..self.c_bsize {
                for (i, bucket) in [a, b].into_iter().enumerate() {
                    if let Some(l) = self.check(bucket + r, k) {
                        // Bucket `b` has seen `r` slots if `a` hit, `r + 1` if `b` hit.
                        let b_seen = r + i;
                        self.stats.lines += span(a, a + r) + if b_seen > 0 { span(b, b + b_seen - 1) } else { 0 };
                        return (l, true);
                    }
                }
            }
            self.stats.lines += span(a, a + self.c_bsize - 1) + span(b, b + self.c_bsize - 1);
        }
        for i in 0..self.stash.len() {
            self.stats.probes += 1;
            if self.stash[i].0 == k {
                return (Loc::Stash(Some(i)), true);
            }
        }
        (Loc::Stash(None), true)
    }

    pub fn get(&mut self, k: u64) -> Option<u64> {
        if k == EMPTY {
            return self.side;
        }
        match self.locate(k).0 {
            Loc::Hit(s) => Some(self.vals[s]),
            Loc::Stash(Some(i)) => Some(self.stash[i].1),
            _ => None,
        }
    }

    /// Inserts or updates; returns the previous value.
    pub fn insert(&mut self, k: u64, v: u64) -> Option<u64> {
        if k == EMPTY {
            return self.side.replace(v);
        }
        let (loc, special) = self.locate(k);
        match loc {
            Loc::Hit(s) => return Some(std::mem::replace(&mut self.vals[s], v)),
            Loc::Stash(Some(i)) => return Some(std::mem::replace(&mut self.stash[i].1, v)),
            _ => {}
        }
        assert!(self.len < self.cap, "Funnel: capacity exceeded");
        match loc {
            Loc::Free(s) => {
                self.keys[s] = k;
                self.vals[s] = v;
            }
            _ => self.stash.push((k, v)),
        }
        self.len += 1;
        self.special += special as u64;
        None
    }
}
