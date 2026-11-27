//! Ordered linear probing (BKK §2) and graveyard hashing (BKK §8).
//!
//! Entries and tombstones in every run are sorted by hash (home slot), so
//! a query stops at the first slot whose hash exceeds its own. An insertion
//! walks to the position `j` where its hash belongs, inserts there and
//! shifts the entries `j, j+1, …` right by one until the first tombstone or
//! free slot, which it consumes. Its running time is the number of slots
//! from its home through the consumed slot; that is what `probes` counts.
//! A tombstone keeps the hash of the key it replaced.
//!
//! Rebuild policies:
//! - [`Policy::Tombstone`]: every `R = n/(2x)` insertions, `x = n / free` at
//!   the rebuild (the classical window; BKK Theorem 1 gives `Θ̃(x^1.5)`).
//! - [`Policy::Graveyard`]: every `n/(4x)` operations (insertions and
//!   deletions), and each rebuild places `⌊n/(2x)⌋` primitive tombstones
//!   with hashes `⌊2ix⌋`, `i = 0, 1, …` (BKK §8, footnote 21).
//!
//! Slots extend past `n` instead of wrapping (allowed by BKK §2), grow on
//! demand and always end in a free slot. Capacity is `n - 1` keys.

use super::Stats;
use super::hash::{Tabulation, reduce};

const EMPTY: u32 = u32::MAX;
const TOMB: u32 = 1 << 31;
const HOME: u32 = TOMB - 1;
const GROW: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Tombstone,
    Graveyard,
}

#[derive(Clone)]
pub struct OrderedLinearProbing {
    n: usize,
    meta: Vec<u32>,
    kv: Vec<[u64; 2]>,
    len: usize,
    policy: Policy,
    budget: usize,
    tab: Tabulation,
    newpos: Vec<u32>,
    tpos: Vec<u32>,
    pub stats: Stats,
}

impl OrderedLinearProbing {
    pub fn new(n: usize, policy: Policy, seed: u64) -> Self {
        assert!((2..=HOME as usize).contains(&n));
        let mut t = Self {
            n,
            meta: vec![EMPTY; n + GROW],
            kv: vec![[0; 2]; n + GROW],
            len: 0,
            policy,
            budget: 1,
            tab: Tabulation::new(seed),
            newpos: Vec::new(),
            tpos: Vec::new(),
            stats: Stats::default(),
        };
        t.rebuild();
        t.stats = Stats::default();
        t
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.n - 1
    }

    /// Tombstones currently in the table.
    pub fn tombstones(&self) -> usize {
        self.meta.iter().filter(|&&m| m != EMPTY && m & TOMB != 0).count()
    }

    #[inline]
    fn home(&self, k: u64) -> usize {
        reduce(self.tab.hash(k), self.n)
    }

    fn ensure_len(&mut self, len: usize) {
        if len > self.meta.len() {
            let l = len + GROW;
            self.meta.resize(l, EMPTY);
            self.kv.resize(l, [0; 2]);
        }
    }

    fn find(&mut self, k: u64) -> Option<usize> {
        let h = self.home(k) as u32;
        let mut p = h as usize;
        loop {
            self.stats.probes += 1;
            let m = self.meta[p];
            if m == EMPTY || m & HOME > h {
                return None;
            }
            if m == h && self.kv[p][0] == k {
                return Some(p);
            }
            p += 1;
        }
    }

    pub fn get(&mut self, k: u64) -> Option<u64> {
        self.find(k).map(|p| self.kv[p][1])
    }

    /// Inserts or updates; returns the previous value.
    pub fn insert(&mut self, k: u64, v: u64) -> Option<u64> {
        let h = self.home(k);
        let h32 = h as u32;
        let mut p = h;
        let mut tomb_eq = usize::MAX;
        loop {
            self.stats.probes += 1;
            let m = self.meta[p];
            if m == EMPTY || m & HOME > h32 {
                break;
            }
            if m & HOME == h32 {
                if m & TOMB != 0 {
                    if tomb_eq == usize::MAX {
                        tomb_eq = p;
                    }
                } else if self.kv[p][0] == k {
                    return Some(std::mem::replace(&mut self.kv[p][1], v));
                }
            }
            p += 1;
        }
        assert!(self.len + 1 < self.n, "OrderedLinearProbing: capacity exceeded");
        if tomb_eq != usize::MAX {
            // A tombstone with the same hash: reuse it in place, order kept.
            self.meta[tomb_eq] = h32;
            self.kv[tomb_eq] = [k, v];
        } else {
            let j = p;
            let mut q = j;
            while self.meta[q] & TOMB == 0 {
                q += 1;
                self.stats.probes += 1;
            }
            self.meta.copy_within(j..q, j + 1);
            self.kv.copy_within(j..q, j + 1);
            self.stats.moves += (q - j) as u64;
            self.meta[j] = h32;
            self.kv[j] = [k, v];
            self.ensure_len(q + 2);
        }
        self.len += 1;
        self.tick();
        None
    }

    pub fn remove(&mut self, k: u64) -> Option<u64> {
        let p = self.find(k)?;
        let v = self.kv[p][1];
        self.meta[p] |= TOMB;
        self.len -= 1;
        if self.policy == Policy::Graveyard {
            self.tick();
        }
        Some(v)
    }

    #[inline]
    fn tick(&mut self) {
        self.budget -= 1;
        if self.budget == 0 {
            self.rebuild();
        }
    }

    /// Removes every tombstone (in-place left compaction, `pos = max(home,
    /// prev + 1)`); graveyard then spreads the new primitive tombstones.
    pub fn rebuild(&mut self) {
        self.stats.rebuilds += 1;
        let total = self.meta.len();
        self.stats.rebuild_slots += total as u64;
        let mut w = 0;
        for p in 0..total {
            let m = self.meta[p];
            if m == EMPTY {
                continue;
            }
            if m & TOMB != 0 {
                self.meta[p] = EMPTY;
                continue;
            }
            let np = w.max(m as usize);
            if np != p {
                self.meta[np] = m;
                self.kv[np] = self.kv[p];
                self.meta[p] = EMPTY;
                self.stats.rebuild_moves += 1;
            }
            w = np + 1;
        }
        let free = self.n - self.len;
        match self.policy {
            Policy::Tombstone => self.budget = (free / 2).max(1),
            Policy::Graveyard => {
                self.spread_tombstones(free);
                self.budget = (free / 4).max(1);
            }
        }
    }

    /// Merges `⌊free/2⌋ = ⌊n/(2x)⌋` tombstones with hashes `⌊2ix⌋`,
    /// `x = n/free`, into the compacted (hash-sorted) layout: a left-to-right
    /// pass computes new positions (all `>=` the old ones), a right-to-left
    /// pass moves entries, then the tombstones are written.
    fn spread_tombstones(&mut self, free: usize) {
        let count = free / 2;
        if count == 0 {
            return;
        }
        let n = self.n as u128;
        let thash = |i: usize| (2 * i as u128 * n / free as u128) as usize;
        let mut newpos = std::mem::take(&mut self.newpos);
        let mut tpos = std::mem::take(&mut self.tpos);
        newpos.clear();
        tpos.clear();
        let total = self.meta.len();
        let (mut w, mut ti) = (0usize, 0usize);
        for &m in &self.meta {
            if m == EMPTY {
                continue;
            }
            let h = m as usize;
            while ti < count && thash(ti) <= h {
                let tp = w.max(thash(ti));
                tpos.push(tp as u32);
                w = tp + 1;
                ti += 1;
            }
            let np = w.max(h);
            newpos.push(np as u32);
            w = np + 1;
        }
        while ti < count {
            let tp = w.max(thash(ti));
            tpos.push(tp as u32);
            w = tp + 1;
            ti += 1;
        }
        self.ensure_len(w + 1);
        let mut idx = newpos.len();
        for p in (0..total).rev() {
            let m = self.meta[p];
            if m == EMPTY {
                continue;
            }
            idx -= 1;
            let np = newpos[idx] as usize;
            if np != p {
                self.meta[np] = m;
                self.kv[np] = self.kv[p];
                self.meta[p] = EMPTY;
                self.stats.rebuild_moves += 1;
            }
        }
        for (i, &tp) in tpos.iter().enumerate() {
            self.meta[tp as usize] = thash(i) as u32 | TOMB;
        }
        self.newpos = newpos;
        self.tpos = tpos;
    }

    /// Loads distinct keys sorted by home (see [`super::hash::sort_by_home`]
    /// with this table's seed) into an empty table, then rebuilds (which
    /// places graveyard tombstones). Equal to inserting them one by one
    /// followed by a rebuild.
    pub fn bulk_load(&mut self, items: impl IntoIterator<Item = (u64, u64)>) {
        assert!(self.len == 0);
        self.meta.fill(EMPTY);
        let mut w = 0;
        let mut last = 0;
        for (k, v) in items {
            let h = self.home(k);
            assert!(h >= last, "bulk_load: keys not sorted by home");
            last = h;
            let np = w.max(h);
            self.ensure_len(np + 2);
            self.meta[np] = h as u32;
            self.kv[np] = [k, v];
            w = np + 1;
            self.len += 1;
        }
        assert!(self.len < self.n);
        let s = self.stats;
        self.rebuild();
        self.stats = s;
    }

    /// Asserts the ordered-linear-probing invariants.
    #[cfg(test)]
    pub(crate) fn check(&self) {
        let mut run_start = 0;
        let mut prev = 0;
        let mut live = 0;
        for (p, &m) in self.meta.iter().enumerate() {
            if m == EMPTY {
                run_start = p + 1;
                continue;
            }
            let h = (m & HOME) as usize;
            assert!(h >= run_start && h <= p, "slot {p} hash {h} run {run_start}");
            if p > run_start {
                assert!(h >= prev, "run not sorted at {p}");
            }
            prev = h;
            if m & TOMB == 0 {
                live += 1;
                assert_eq!(self.home(self.kv[p][0]), h);
            }
        }
        assert_eq!(live, self.len);
        assert_eq!(*self.meta.last().unwrap(), EMPTY);
    }
}
