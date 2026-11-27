//! Classical (unordered) linear probing over `n` home slots.
//!
//! The slot array extends past `n` instead of wrapping around (BKK §2 allow
//! either); it grows on demand and always ends in an empty slot, so every
//! scan terminates. `meta[p]` holds the home slot of the entry at `p`, or
//! `EMPTY` / `TOMB`. Capacity is `n - 1` keys.
//!
//! An insertion must prove the key absent, so it scans to the first empty
//! slot (tombstones do not stop it) and then uses the first tombstone it
//! passed, else that empty slot. Probes = slots examined.

use super::Stats;
use super::hash::{Tabulation, reduce};

const EMPTY: u32 = u32::MAX;
const TOMB: u32 = u32::MAX - 1;
const GROW: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Deletion {
    /// Tombstones; rebuild every `n/(2x)` insertions, `x = n / free` at the
    /// last rebuild.
    Tombstone,
    /// Knuth's Algorithm R: close the gap by moving later run entries back.
    BackwardShift,
}

#[derive(Clone)]
pub struct LinearProbing {
    n: usize,
    meta: Vec<u32>,
    kv: Vec<[u64; 2]>,
    len: usize,
    mode: Deletion,
    budget: usize,
    tab: Tabulation,
    buf: Vec<(u32, u32, [u64; 2])>,
    pub stats: Stats,
}

impl LinearProbing {
    pub fn new(n: usize, mode: Deletion, seed: u64) -> Self {
        assert!((2..TOMB as usize).contains(&n));
        Self {
            n,
            meta: vec![EMPTY; n + GROW],
            kv: vec![[0; 2]; n + GROW],
            len: 0,
            mode,
            budget: (n / 2).max(1),
            tab: Tabulation::new(seed),
            buf: Vec::new(),
            stats: Stats::default(),
        }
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

    #[inline]
    fn home(&self, k: u64) -> usize {
        reduce(self.tab.hash(k), self.n)
    }

    fn ensure_tail(&mut self, p: usize) {
        if p + 1 >= self.meta.len() {
            let l = self.meta.len() + GROW;
            self.meta.resize(l, EMPTY);
            self.kv.resize(l, [0; 2]);
        }
    }

    fn find(&mut self, k: u64) -> Option<usize> {
        let mut p = self.home(k);
        loop {
            self.stats.probes += 1;
            let m = self.meta[p];
            if m == EMPTY {
                return None;
            }
            if m != TOMB && self.kv[p][0] == k {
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
        let mut p = h;
        let mut tomb = usize::MAX;
        loop {
            self.stats.probes += 1;
            let m = self.meta[p];
            if m == EMPTY {
                break;
            }
            if m == TOMB {
                if tomb == usize::MAX {
                    tomb = p;
                }
            } else if self.kv[p][0] == k {
                return Some(std::mem::replace(&mut self.kv[p][1], v));
            }
            p += 1;
        }
        assert!(self.len + 1 < self.n, "LinearProbing: capacity exceeded");
        let at = if tomb != usize::MAX { tomb } else { p };
        self.meta[at] = h as u32;
        self.kv[at] = [k, v];
        self.len += 1;
        self.ensure_tail(at);
        if self.mode == Deletion::Tombstone {
            self.budget -= 1;
            if self.budget == 0 {
                self.rebuild();
            }
        }
        None
    }

    pub fn remove(&mut self, k: u64) -> Option<u64> {
        let p = self.find(k)?;
        let v = self.kv[p][1];
        self.len -= 1;
        match self.mode {
            Deletion::Tombstone => self.meta[p] = TOMB,
            Deletion::BackwardShift => {
                let mut hole = p;
                let mut q = p + 1;
                loop {
                    self.stats.probes += 1;
                    let m = self.meta[q];
                    if m == EMPTY {
                        break;
                    }
                    if m as usize <= hole {
                        self.meta[hole] = m;
                        self.kv[hole] = self.kv[q];
                        hole = q;
                        self.stats.moves += 1;
                    }
                    q += 1;
                }
                self.meta[hole] = EMPTY;
            }
        }
        Some(v)
    }

    /// Drops tombstones: each run is sorted by home and re-laid with
    /// `pos = max(home, prev + 1)`, which stays inside the run.
    pub fn rebuild(&mut self) {
        self.stats.rebuilds += 1;
        let total = self.meta.len();
        self.stats.rebuild_slots += total as u64;
        let mut buf = std::mem::take(&mut self.buf);
        let mut p = 0;
        while p < total {
            if self.meta[p] == EMPTY {
                p += 1;
                continue;
            }
            let a = p;
            buf.clear();
            while self.meta[p] != EMPTY {
                let m = self.meta[p];
                if m != TOMB {
                    buf.push((m, p as u32, self.kv[p]));
                }
                self.meta[p] = EMPTY;
                p += 1;
            }
            buf.sort_unstable_by_key(|e| e.0);
            let mut w = a;
            for &(m, old, e) in &buf {
                let np = w.max(m as usize);
                self.meta[np] = m;
                self.kv[np] = e;
                self.stats.rebuild_moves += (np != old as usize) as u64;
                w = np + 1;
            }
        }
        self.buf = buf;
        self.budget = ((self.n - self.len) / 2).max(1);
    }

    /// Loads distinct keys sorted by home (see [`super::hash::sort_by_home`]
    /// with this table's seed) into an empty table in O(len); the result is
    /// a valid table identical in run structure to inserting them one by one.
    pub fn bulk_load(&mut self, items: impl IntoIterator<Item = (u64, u64)>) {
        assert!(self.len == 0);
        let mut w = 0;
        let mut last = 0;
        for (k, v) in items {
            let h = self.home(k);
            assert!(h >= last, "bulk_load: keys not sorted by home");
            last = h;
            let np = w.max(h);
            self.ensure_tail(np);
            self.meta[np] = h as u32;
            self.kv[np] = [k, v];
            w = np + 1;
            self.len += 1;
        }
        assert!(self.len < self.n);
        self.budget = ((self.n - self.len) / 2).max(1);
    }

    /// Asserts the linear-probing invariant: every slot between an entry's
    /// home and its position is non-empty.
    #[cfg(test)]
    pub(crate) fn check(&self) {
        let mut run_start = 0;
        let mut live = 0;
        for (p, &m) in self.meta.iter().enumerate() {
            if m == EMPTY {
                run_start = p + 1;
                continue;
            }
            if m != TOMB {
                live += 1;
                let h = m as usize;
                assert!(h >= run_start && h <= p, "entry at {p} home {h} run {run_start}");
                assert_eq!(self.home(self.kv[p][0]), h);
            }
        }
        assert_eq!(live, self.len);
        assert_eq!(*self.meta.last().unwrap(), EMPTY);
    }
}
