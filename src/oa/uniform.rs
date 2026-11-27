//! Uniform (random) probing: probe `j` of a key is an independent hash of
//! `(key, j)` into `[0, n)` (sampling with replacement; for `δn ≫ 1` this
//! differs from a random permutation by `O(1/δn)` in expected cost). Greedy:
//! insert into the first free slot; a query stops at the key or a free slot.
//! Insertion-only. Capacity `n - 1`; key `u64::MAX` (the empty marker) is
//! stored out of band.

use super::Stats;
use super::hash::{Tabulation, probe, reduce};

const EMPTY: u64 = u64::MAX;

#[derive(Clone)]
pub struct UniformProbing {
    keys: Vec<u64>,
    vals: Vec<u64>,
    len: usize,
    side: Option<u64>,
    tab: Tabulation,
    pub stats: Stats,
}

impl UniformProbing {
    pub fn new(n: usize, seed: u64) -> Self {
        assert!(n >= 2);
        Self { keys: vec![EMPTY; n], vals: vec![0; n], len: 0, side: None, tab: Tabulation::new(seed), stats: Stats::default() }
    }

    pub fn len(&self) -> usize {
        self.len + self.side.is_some() as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `Ok(slot)` holding `k`, or `Err(slot)`, the first free slot.
    #[inline]
    fn locate(&mut self, k: u64) -> Result<usize, usize> {
        let h = self.tab.hash(k);
        let n = self.keys.len();
        let mut j = 0;
        loop {
            let s = reduce(probe(h, 0, j), n);
            self.stats.probes += 1;
            self.stats.lines += 1;
            let key = self.keys[s];
            if key == k {
                return Ok(s);
            }
            if key == EMPTY {
                return Err(s);
            }
            j += 1;
        }
    }

    pub fn get(&mut self, k: u64) -> Option<u64> {
        if k == EMPTY {
            return self.side;
        }
        self.locate(k).ok().map(|s| self.vals[s])
    }

    /// Inserts or updates; returns the previous value.
    pub fn insert(&mut self, k: u64, v: u64) -> Option<u64> {
        if k == EMPTY {
            return self.side.replace(v);
        }
        match self.locate(k) {
            Ok(s) => Some(std::mem::replace(&mut self.vals[s], v)),
            Err(s) => {
                assert!(self.len + 1 < self.keys.len(), "UniformProbing: capacity exceeded");
                self.keys[s] = k;
                self.vals[s] = v;
                self.len += 1;
                None
            }
        }
    }
}
