//! SIEVE on a `(key, value)` arena, a singly linked FIFO of 24-bit links and
//! a `u32` cuckoo index.

use super::table::Table;
use super::{ALPHA, Links, fingerprint, grown};

const VIS: u32 = 1 << 23;
const NIL: u32 = VIS - 1;

/// SIEVE cache, `u64 -> u64`, capacity in entries (`1..2^23`).
///
/// The FIFO list runs from `tail` (oldest) to `head` (newest) through
/// `link[i]` (next-newer arena index in 23 bits, visited bit on top, 3 B per
/// entry). The hand walks the same direction, so it keeps its older
/// neighbour in `hand_older` to unlink the victim without a back pointer.
/// Links live apart from the 16 B `(key, value)` records so the hand's walk
/// stays in a `3c`-byte array (L2-resident at `c = 1e6`).
pub struct Sieve {
    t: Table,
    kv: Vec<(u64, u64)>,
    link: Links,
    cap: u32,
    head: u32,
    tail: u32,
    hand: u32,
    hand_older: u32,
}

impl Sieve {
    pub fn new(cap: usize) -> Self {
        Self::with_load_factor(cap, ALPHA)
    }

    /// `alpha`: index load factor once full (default 0.9).
    pub fn with_load_factor(cap: usize, alpha: f64) -> Self {
        assert!((1..NIL as usize).contains(&cap), "Sieve: capacity must be in 1..2^23-1");
        Sieve {
            t: Table::new(cap, cap, alpha),
            kv: Vec::with_capacity(cap),
            link: Links::new(cap),
            cap: cap as u32,
            head: NIL,
            tail: NIL,
            hand: NIL,
            hand_older: NIL,
        }
    }

    pub fn len(&self) -> usize {
        self.kv.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kv.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.cap as usize
    }

    /// Heap bytes owned (records, links, index).
    pub fn heap_bytes(&self) -> usize {
        self.kv.capacity() * 16 + self.link.heap_bytes() + self.t.heap_bytes()
    }

    #[inline(always)]
    fn lookup(&self, key: u64, fp: u32) -> Option<u32> {
        let kv = &self.kv;
        self.t.find(fp, |_, i| kv[i as usize].0 == key).map(|(_, i)| i)
    }

    /// Sets the visited bit, skipping the store when it is already set.
    #[inline(always)]
    fn touch(&mut self, idx: u32) {
        let l = self.link.get(idx);
        if l & VIS == 0 {
            self.link.set(idx, l | VIS);
        }
    }

    /// Value of `key`, marking it visited.
    #[inline]
    pub fn get(&mut self, key: u64) -> Option<u64> {
        let idx = self.lookup(key, fingerprint(key))?;
        self.touch(idx);
        Some(self.kv[idx as usize].1)
    }

    /// Inserts or updates `key`; an update counts as a hit.
    #[inline]
    pub fn insert(&mut self, key: u64, val: u64) {
        let fp = fingerprint(key);
        match self.lookup(key, fp) {
            Some(idx) => {
                self.touch(idx);
                self.kv[idx as usize].1 = val;
            }
            None => self.insert_new(key, val, fp),
        }
    }

    /// Get-or-insert in one probe; returns whether `key` was resident.
    #[inline]
    pub fn access(&mut self, key: u64, val: u64) -> bool {
        let fp = fingerprint(key);
        match self.lookup(key, fp) {
            Some(idx) => {
                self.touch(idx);
                true
            }
            None => {
                self.insert_new(key, val, fp);
                false
            }
        }
    }

    #[cold]
    fn rebuild(&mut self) {
        let mut nb = self.t.buckets();
        'grow: loop {
            nb = grown(nb);
            let mut t = Table::with_buckets(nb, self.cap as usize);
            for (i, r) in self.kv.iter().enumerate() {
                if t.insert(fingerprint(r.0), i as u32).is_err() {
                    continue 'grow;
                }
            }
            self.t = t;
            return;
        }
    }

    fn insert_new(&mut self, key: u64, val: u64, fp: u32) {
        let idx = if self.kv.len() < self.cap as usize {
            self.kv.push((key, val));
            self.kv.len() as u32 - 1
        } else {
            let v = self.evict();
            self.kv[v as usize] = (key, val);
            v
        };
        self.link.set(idx, NIL);
        if self.head == NIL {
            self.tail = idx;
        } else {
            let h = self.link.get(self.head);
            self.link.set(self.head, (h & VIS) | idx);
        }
        self.head = idx;
        if self.t.insert(fp, idx).is_err() {
            self.rebuild();
        }
    }

    /// Runs the hand, unlinks the victim and removes it from the index;
    /// returns its (now free) arena slot.
    fn evict(&mut self) -> u32 {
        let (mut o, mut older) = if self.hand == NIL { (self.tail, NIL) } else { (self.hand, self.hand_older) };
        let next = loop {
            let l = self.link.get(o);
            if l & VIS == 0 {
                break l;
            }
            self.link.set(o, l & !VIS);
            if l & NIL == NIL {
                (o, older) = (self.tail, NIL);
            } else {
                (o, older) = (l & NIL, o);
            }
        };
        if older == NIL {
            self.tail = next;
        } else {
            let l = self.link.get(older);
            self.link.set(older, (l & VIS) | next);
        }
        if o == self.head {
            self.head = older;
        }
        self.hand = next;
        self.hand_older = older;
        let p = self.t.pos_of(fingerprint(self.kv[o as usize].0), o);
        self.t.remove_at(p);
        o
    }

    /// Resident keys from oldest to newest with their visited bits (tests).
    #[cfg(test)]
    pub(crate) fn order(&self) -> Vec<(u64, bool)> {
        let mut v = Vec::new();
        let mut o = self.tail;
        while o != NIL {
            let l = self.link.get(o);
            v.push((self.kv[o as usize].0, l & VIS != 0));
            o = l & NIL;
        }
        v
    }

    /// Replaces the (empty) index with an `m`-bucket one, to exercise the
    /// kick-failure rebuild path (tests).
    #[cfg(test)]
    pub(crate) fn force_buckets(&mut self, m: u64) {
        assert!(self.kv.is_empty());
        self.t = Table::with_buckets(m, self.cap as usize);
    }
}
