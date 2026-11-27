//! Elastic hashing (Farach-Colton, Krapivin, Kuszmaul, arXiv 2501.02305,
//! §2, Theorem 1): open addressing without reordering, non-greedy.
//!
//! The `n` slots are split into arrays `A_1, A_2, …` with
//! `|A_{i+1}| = |A_i|/2 ± 1` (here `⌈rest/2⌉` each). Probe `h_{i,j}` is a
//! hashed slot of `A_i`; the one-dimensional probe sequence is
//! `h_{φ(i,j)} = h_{i,j}` with the injection `φ` of Lemma 1 (binary
//! `1 b_1 1 b_2 … 1 b_q 0 a_1 … a_p` for `j = b_1…b_q`, `i = a_1…a_p`), so
//! a key at `h_{i,j}` has probe complexity `φ(i,j) = O(i j²)`.
//!
//! Batch `B_0` fills `A_1` to `⌈0.75|A_1|⌉`. Batch `B_i` (`i ≥ 1`) inserts into
//! `A_i` and `A_{i+1}` until `A_i` holds `|A_i| - ⌊δ|A_i|/2⌋` keys and `A_{i+1}`
//! holds `⌈0.75|A_{i+1}|⌉`. With `A_i` `1-ε₁` full and `A_{i+1}` `1-ε₂` full:
//! 1. `ε₁ > δ/2` and `ε₂ > 0.25`: try `h_{i,1..f(ε₁)}`, else first free of
//!    `h_{i+1,·}`; `f(ε) = c·min(log² ε⁻¹, log δ⁻¹)` (log base 2).
//! 2. `ε₁ ≤ δ/2`: first free of `h_{i+1,·}`.
//! 3. `ε₂ ≤ 0.25`: first free of `h_{i,·}` (the rare expensive case).
//!
//! Queries probe in increasing `φ` order (merging the per-array streams).
//! Every placement in `A_i` is at the first free slot of `h_{i,·}` at that
//! time, so a stream can stop at a free slot, and also after `max_j[i]`, the
//! largest index ever used in `A_i`; that bounds negative queries (which
//! the paper does not treat) even in full arrays.
//!
//! [`Elastic::insert_new`] is the paper's insertion (key must be absent);
//! [`Elastic::insert`] adds a lookup first for map semantics.

use super::Stats;
use super::hash::{Tabulation, probe, reduce};

const EMPTY: u64 = u64::MAX;

/// The injection `φ(i, j)` of Lemma 1, `φ(i,j) < 16·i·j²`.
pub fn phi(i: u64, j: u64) -> u128 {
    debug_assert!(i >= 1 && j >= 1);
    let mut r: u128 = 0;
    for t in (0..64 - j.leading_zeros()).rev() {
        r = (r << 2) | 2 | ((j >> t) & 1) as u128;
    }
    let p = 64 - i.leading_zeros();
    ((r << 1) << p) | i as u128
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cases {
    pub batch0: u64,
    /// Case 1, placed within the first `f(ε₁)` probes of `A_i`.
    pub case1_first: u64,
    /// Case 1, fell through to `A_{i+1}`.
    pub case1_next: u64,
    pub case2: u64,
    pub case3: u64,
}

#[derive(Clone, Copy, Debug)]
struct Arr {
    base: usize,
    size: usize,
    cnt: usize,
    /// Largest probe index `j` used by a placement (0: none).
    max_j: u64,
    /// `|A| - ⌊δ|A|/2⌋`.
    target: usize,
    /// `⌈0.75|A|⌉`.
    q75: usize,
}

#[derive(Clone)]
pub struct Elastic {
    keys: Vec<u64>,
    vals: Vec<u64>,
    arrays: Vec<Arr>,
    d: u32,
    c: f64,
    batch: usize,
    len: usize,
    cap: usize,
    used: usize,
    side: Option<u64>,
    tab: Tabulation,
    pub stats: Stats,
    pub cases: Cases,
}

impl Elastic {
    /// `n` slots, `δ = 2^-d`, capacity `n - ⌊δn⌋`, constant `c` of `f`.
    pub fn new(n: usize, d: u32, c: f64, seed: u64) -> Self {
        assert!(n >= 2 && d >= 1 && (d as usize) < usize::BITS as usize && c > 0.0);
        let mut arrays = Vec::new();
        let (mut rest, mut base) = (n, 0);
        while rest > 0 {
            let size = rest.div_ceil(2);
            arrays.push(Arr { base, size, cnt: 0, max_j: 0, target: size - (size >> (d + 1)), q75: (3 * size).div_ceil(4) });
            base += size;
            rest -= size;
        }
        assert!(arrays.len() <= 64);
        Self {
            keys: vec![EMPTY; n],
            vals: vec![0; n],
            arrays,
            d,
            c,
            batch: 0,
            len: 0,
            cap: n - (n >> d),
            used: 0,
            side: None,
            tab: Tabulation::new(seed),
            stats: Stats::default(),
            cases: Cases::default(),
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

    /// Number of sub-arrays `A_i`.
    pub fn arrays(&self) -> usize {
        self.arrays.len()
    }

    #[inline]
    fn slot(&self, h: u64, ai: usize, j: u64) -> usize {
        let a = &self.arrays[ai];
        a.base + reduce(probe(h, ai as u64 + 1, j), a.size)
    }

    fn f(&self, free: usize, size: usize) -> u64 {
        let l = (size as f64 / free as f64).log2();
        ((self.c * (l * l).min(self.d as f64)).ceil() as u64).max(1)
    }

    fn place(&mut self, ai: usize, s: usize, j: u64, k: u64, v: u64) {
        self.keys[s] = k;
        self.vals[s] = v;
        let a = &mut self.arrays[ai];
        a.cnt += 1;
        a.max_j = a.max_j.max(j);
        self.used = self.used.max(ai + 1);
        self.len += 1;
    }

    /// First free slot of `h_{ai+1, ·}`.
    fn place_first_free(&mut self, h: u64, ai: usize, k: u64, v: u64) {
        assert!(self.arrays[ai].cnt < self.arrays[ai].size, "Elastic: array full");
        let mut j = 1;
        loop {
            let s = self.slot(h, ai, j);
            self.stats.probes += 1;
            self.stats.lines += 1;
            if self.keys[s] == EMPTY {
                return self.place(ai, s, j, k, v);
            }
            j += 1;
        }
    }

    /// Inserts a key that is not present (the paper's insertion).
    pub fn insert_new(&mut self, k: u64, v: u64) {
        if k == EMPTY {
            assert!(self.side.replace(v).is_none(), "insert_new: key present");
            return;
        }
        assert!(self.len < self.cap, "Elastic: capacity exceeded");
        // Absence is the caller's contract (checking costs a full query).
        let h = self.tab.hash(k);
        if self.batch == 0 {
            if self.arrays[0].cnt < self.arrays[0].q75 {
                self.cases.batch0 += 1;
                return self.place_first_free(h, 0, k, v);
            }
            self.batch = 1;
        }
        loop {
            let ai = self.batch - 1;
            let cur = self.arrays[ai];
            let Some(&next) = self.arrays.get(ai + 1) else {
                // Last array: only reachable when δ|A|/2 < 1 for the tail.
                self.cases.case3 += 1;
                return self.place_first_free(h, ai, k, v);
            };
            let at_target = cur.cnt >= cur.target;
            let next_full = next.cnt >= next.q75;
            if at_target && next_full {
                self.batch += 1;
                continue;
            }
            if at_target {
                self.cases.case2 += 1;
                return self.place_first_free(h, ai + 1, k, v);
            }
            if next_full {
                self.cases.case3 += 1;
                return self.place_first_free(h, ai, k, v);
            }
            let f = self.f(cur.size - cur.cnt, cur.size);
            for j in 1..=f {
                let s = self.slot(h, ai, j);
                self.stats.probes += 1;
                self.stats.lines += 1;
                if self.keys[s] == EMPTY {
                    self.cases.case1_first += 1;
                    return self.place(ai, s, j, k, v);
                }
            }
            self.cases.case1_next += 1;
            return self.place_first_free(h, ai + 1, k, v);
        }
    }

    /// Probes in increasing `φ(i, j)` order; returns the slot holding `k`.
    fn find(&mut self, k: u64) -> Option<usize> {
        let h = self.tab.hash(k);
        let mut next = [1u64; 64];
        let mut cur = [0u128; 64];
        let mut active = 0u64;
        for ai in 0..self.used {
            if self.arrays[ai].max_j > 0 {
                active |= 1 << ai;
                cur[ai] = phi(ai as u64 + 1, 1);
            }
        }
        while active != 0 {
            let mut bits = active;
            let mut best = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            while bits != 0 {
                let ai = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if cur[ai] < cur[best] {
                    best = ai;
                }
            }
            let j = next[best];
            let s = self.slot(h, best, j);
            self.stats.probes += 1;
            self.stats.lines += 1;
            let key = self.keys[s];
            if key == k {
                return Some(s);
            }
            if key == EMPTY || j >= self.arrays[best].max_j {
                active &= !(1 << best);
            } else {
                next[best] = j + 1;
                cur[best] = phi(best as u64 + 1, j + 1);
            }
        }
        None
    }

    /// The paper's probe complexity `φ(i, j)` of a stored key (its index in
    /// the one-dimensional probe sequence), without touching `stats`.
    pub fn probe_complexity(&mut self, k: u64) -> Option<u128> {
        let saved = self.stats;
        let s = self.find(k);
        self.stats = saved;
        let s = s?;
        let ai = self.arrays.partition_point(|a| a.base + a.size <= s);
        let h = self.tab.hash(k);
        let j = (1..=self.arrays[ai].max_j).find(|&j| self.slot(h, ai, j) == s)?;
        Some(phi(ai as u64 + 1, j))
    }

    pub fn get(&mut self, k: u64) -> Option<u64> {
        if k == EMPTY {
            return self.side;
        }
        self.find(k).map(|s| self.vals[s])
    }

    /// Map insert: lookup, then update or [`Self::insert_new`].
    pub fn insert(&mut self, k: u64, v: u64) -> Option<u64> {
        if k == EMPTY {
            return self.side.replace(v);
        }
        match self.find(k) {
            Some(s) => Some(std::mem::replace(&mut self.vals[s], v)),
            None => {
                self.insert_new(k, v);
                None
            }
        }
    }
}
