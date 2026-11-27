//! Straightforward reference models (`HashMap` + linked list / `VecDeque`)
//! that define the semantics the compact caches must reproduce exactly.

use std::collections::{HashMap, VecDeque};

use super::fingerprint;

struct Node {
    key: u64,
    val: u64,
    visited: bool,
    /// Towards the head (newer).
    prev: Option<usize>,
    /// Towards the tail (older).
    next: Option<usize>,
}

/// SIEVE exactly as in the NSDI'24 pseudocode: doubly linked FIFO, hand
/// moving from the tail towards the head via `prev`.
pub struct RefSieve {
    cap: usize,
    map: HashMap<u64, usize>,
    nodes: Vec<Node>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    hand: Option<usize>,
}

impl RefSieve {
    pub fn new(cap: usize) -> Self {
        assert!(cap >= 1);
        RefSieve { cap, map: HashMap::new(), nodes: Vec::new(), free: Vec::new(), head: None, tail: None, hand: None }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn get(&mut self, key: u64) -> Option<u64> {
        let &i = self.map.get(&key)?;
        self.nodes[i].visited = true;
        Some(self.nodes[i].val)
    }

    pub fn insert(&mut self, key: u64, val: u64) {
        if let Some(&i) = self.map.get(&key) {
            self.nodes[i].visited = true;
            self.nodes[i].val = val;
        } else {
            self.insert_new(key, val);
        }
    }

    pub fn access(&mut self, key: u64, val: u64) -> bool {
        if self.get(key).is_some() {
            true
        } else {
            self.insert_new(key, val);
            false
        }
    }

    fn insert_new(&mut self, key: u64, val: u64) {
        if self.map.len() == self.cap {
            self.evict();
        }
        let node = Node { key, val, visited: false, prev: None, next: self.head };
        let i = match self.free.pop() {
            Some(i) => {
                self.nodes[i] = node;
                i
            }
            None => {
                self.nodes.push(node);
                self.nodes.len() - 1
            }
        };
        match self.head {
            Some(h) => self.nodes[h].prev = Some(i),
            None => self.tail = Some(i),
        }
        self.head = Some(i);
        self.map.insert(key, i);
    }

    fn evict(&mut self) {
        let tail = self.tail.expect("evict from empty cache");
        let mut o = self.hand.unwrap_or(tail);
        while self.nodes[o].visited {
            self.nodes[o].visited = false;
            o = self.nodes[o].prev.unwrap_or(tail);
        }
        self.hand = self.nodes[o].prev;
        let (p, n) = (self.nodes[o].prev, self.nodes[o].next);
        match p {
            Some(p) => self.nodes[p].next = n,
            None => self.head = n,
        }
        match n {
            Some(n) => self.nodes[n].prev = p,
            None => self.tail = p,
        }
        self.map.remove(&self.nodes[o].key);
        self.free.push(o);
    }

    /// Resident keys from oldest to newest with visited bits.
    pub fn order(&self) -> Vec<(u64, bool)> {
        let mut v = Vec::new();
        let mut o = self.tail;
        while let Some(i) = o {
            v.push((self.nodes[i].key, self.nodes[i].visited));
            o = self.nodes[i].prev;
        }
        v
    }
}

/// S3-FIFO as in libCacheSim (`small-size-ratio=0.1, ghost-size-ratio=0.9,
/// move-to-main-threshold=2`, counters capped at 3, moved objects restart at
/// 0), with the ghost defined as a window over the last `⌊0.9 c⌋` ghost
/// insertions. Ghost identity is the 32-bit [`fingerprint`] (as in the
/// compact cache) or, with [`RefS3Fifo::exact`], the key itself.
pub struct RefS3Fifo {
    cap: usize,
    s_cap: usize,
    exact: bool,
    map: HashMap<u64, (u64, u8)>,
    /// Front = head (newest), back = tail (oldest).
    s: VecDeque<u64>,
    m: VecDeque<u64>,
    ring: Vec<Option<u64>>,
    gpos: usize,
    ghost: HashMap<u64, usize>,
    has_evicted: bool,
}

impl RefS3Fifo {
    pub fn new(cap: usize) -> Self {
        Self::build(cap, false)
    }

    /// Ghost remembers full keys instead of fingerprints.
    pub fn exact(cap: usize) -> Self {
        Self::build(cap, true)
    }

    fn build(cap: usize, exact: bool) -> Self {
        assert!(cap >= 2);
        RefS3Fifo {
            cap,
            s_cap: (cap / 10).max(1),
            exact,
            map: HashMap::new(),
            s: VecDeque::new(),
            m: VecDeque::new(),
            ring: vec![None; cap * 9 / 10],
            gpos: 0,
            ghost: HashMap::new(),
            has_evicted: false,
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    fn gid(&self, key: u64) -> u64 {
        if self.exact { key } else { fingerprint(key) as u64 }
    }

    pub fn get(&mut self, key: u64) -> Option<u64> {
        let e = self.map.get_mut(&key)?;
        e.1 = (e.1 + 1).min(3);
        Some(e.0)
    }

    pub fn insert(&mut self, key: u64, val: u64) {
        self.access_with(key, val, true);
    }

    pub fn access(&mut self, key: u64, val: u64) -> bool {
        self.access_with(key, val, false)
    }

    fn access_with(&mut self, key: u64, val: u64, update: bool) -> bool {
        if let Some(e) = self.map.get_mut(&key) {
            e.1 = (e.1 + 1).min(3);
            if update {
                e.0 = val;
            }
            return true;
        }
        let ghost_hit = match self.ghost.remove(&self.gid(key)) {
            Some(slot) => {
                self.ring[slot] = None;
                true
            }
            None => false,
        };
        if self.map.len() == self.cap {
            self.has_evicted = true;
            loop {
                let done = if self.m.len() > self.cap - self.s_cap || self.s.is_empty() {
                    self.evict_main()
                } else {
                    self.evict_small()
                };
                if done {
                    break;
                }
            }
        }
        if ghost_hit || (!self.has_evicted && self.s.len() >= self.s_cap) {
            self.m.push_front(key);
        } else {
            self.s.push_front(key);
        }
        self.map.insert(key, (val, 0));
        false
    }

    fn evict_small(&mut self) -> bool {
        while let Some(t) = self.s.pop_back() {
            let e = self.map.get_mut(&t).unwrap();
            if e.1 >= 2 {
                e.1 = 0;
                self.m.push_front(t);
            } else {
                self.map.remove(&t);
                self.ghost_insert(self.gid(t));
                return true;
            }
        }
        false
    }

    fn evict_main(&mut self) -> bool {
        while let Some(t) = self.m.pop_back() {
            let e = self.map.get_mut(&t).unwrap();
            if e.1 >= 1 {
                e.1 -= 1;
                self.m.push_front(t);
            } else {
                self.map.remove(&t);
                return true;
            }
        }
        false
    }

    fn ghost_insert(&mut self, id: u64) {
        if self.ring.is_empty() || self.ghost.contains_key(&id) {
            return;
        }
        let slot = self.gpos;
        self.gpos = (slot + 1) % self.ring.len();
        if let Some(old) = self.ring[slot] {
            self.ghost.remove(&old);
        }
        self.ring[slot] = Some(id);
        self.ghost.insert(id, slot);
    }

    /// S and M (oldest first) with counters, and ghost ids oldest first.
    #[allow(clippy::type_complexity)]
    pub fn state(&self) -> (Vec<(u64, u32)>, Vec<(u64, u32)>, Vec<u64>) {
        let q = |d: &VecDeque<u64>| d.iter().rev().map(|k| (*k, self.map[k].1 as u32)).collect();
        let n = self.ring.len();
        let g = (0..n).filter_map(|k| self.ring[(self.gpos + k) % n]).collect();
        (q(&self.s), q(&self.m), g)
    }
}
