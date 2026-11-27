//! S3-FIFO on a `(key, value)` arena, two singly linked FIFOs of 24-bit
//! links, a `u32` fingerprint ghost ring and one shared `u32` cuckoo index.

use super::table::Table;
use super::{ALPHA, Links, fingerprint, grown};

/// 2-bit access counter in the top bits of `link`.
const FREQ_SHIFT: u32 = 22;
const ONE: u32 = 1 << FREQ_SHIFT;
const NIL: u32 = ONE - 1;

#[derive(Clone, Copy)]
struct Fifo {
    head: u32,
    tail: u32,
    len: u32,
}

impl Fifo {
    const EMPTY: Fifo = Fifo { head: NIL, tail: NIL, len: 0 };
}

/// S3-FIFO cache, `u64 -> u64`, capacity in entries (`2..2^22-1`).
///
/// `link[i]` is the next-newer arena index in i's queue (S or M) with the
/// 2-bit counter on top. Index slots `< cap` are arena records; slots
/// `cap + g` are ghost ring slot `g`, whose ring entry holds the full 32-bit
/// fingerprint.
pub struct S3Fifo {
    t: Table,
    kv: Vec<(u64, u64)>,
    link: Links,
    cap: u32,
    s_cap: u32,
    s: Fifo,
    m: Fifo,
    ghost: Vec<u32>,
    ghost_live: Vec<u64>,
    gpos: u32,
    has_evicted: bool,
}

#[inline(always)]
fn freq(link: u32) -> u32 {
    link >> FREQ_SHIFT
}

impl S3Fifo {
    pub fn new(cap: usize) -> Self {
        Self::with_load_factor(cap, ALPHA)
    }

    /// `alpha`: index load factor with every resident and ghost slot used.
    pub fn with_load_factor(cap: usize, alpha: f64) -> Self {
        assert!((2..NIL as usize).contains(&cap), "S3Fifo: capacity must be in 2..2^22-1");
        let gcap = cap * 9 / 10;
        S3Fifo {
            t: Table::new(cap + gcap, cap + gcap, alpha),
            kv: Vec::with_capacity(cap),
            link: Links::new(cap),
            cap: cap as u32,
            s_cap: (cap / 10).max(1) as u32,
            s: Fifo::EMPTY,
            m: Fifo::EMPTY,
            ghost: vec![0; gcap],
            ghost_live: vec![0; gcap.div_ceil(64)],
            gpos: 0,
            has_evicted: false,
        }
    }

    pub fn len(&self) -> usize {
        (self.s.len + self.m.len) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        self.cap as usize
    }

    /// Heap bytes owned (records, links, index, ghost ring, ghost live bits).
    pub fn heap_bytes(&self) -> usize {
        self.kv.capacity() * 16
            + self.link.heap_bytes()
            + self.t.heap_bytes()
            + self.ghost.capacity() * 4
            + self.ghost_live.capacity() * 8
    }

    /// Resident slot of `key`, else the index position and ghost slot of a
    /// ghost entry with its fingerprint (if any). One probe serves both; a
    /// ghost match does not stop it, since a resident with a colliding
    /// fingerprint may follow.
    #[inline(always)]
    fn lookup(&self, key: u64, fp: u32) -> Result<u32, Option<(usize, u32)>> {
        let (kv, ghost, cap) = (&self.kv, &self.ghost, self.cap);
        let mut gp = None;
        let r = self.t.find(fp, |p, i| {
            if i < cap {
                kv[i as usize].0 == key
            } else {
                if gp.is_none() && ghost[(i - cap) as usize] == fp {
                    gp = Some((p, i - cap));
                }
                false
            }
        });
        match r {
            Some((_, i)) => Ok(i),
            None => Err(gp),
        }
    }

    /// Bumps the counter, skipping the store once it saturates at 3.
    #[inline(always)]
    fn touch(&mut self, idx: u32) {
        let l = self.link.get(idx);
        if l < 3 << FREQ_SHIFT {
            self.link.set(idx, l + ONE);
        }
    }

    /// Value of `key`, bumping its counter. Does not consult the ghost.
    #[inline]
    pub fn get(&mut self, key: u64) -> Option<u64> {
        let fp = fingerprint(key);
        let (kv, cap) = (&self.kv, self.cap);
        let (_, idx) = self.t.find(fp, |_, i| i < cap && kv[i as usize].0 == key)?;
        self.touch(idx);
        Some(self.kv[idx as usize].1)
    }

    /// Inserts or updates `key`; an update counts as a hit.
    #[inline]
    pub fn insert(&mut self, key: u64, val: u64) {
        self.access_with(key, val, true);
    }

    /// Get-or-insert in one probe; returns whether `key` was resident.
    #[inline]
    pub fn access(&mut self, key: u64, val: u64) -> bool {
        self.access_with(key, val, false)
    }

    #[inline(always)]
    fn access_with(&mut self, key: u64, val: u64, update: bool) -> bool {
        let fp = fingerprint(key);
        match self.lookup(key, fp) {
            Ok(idx) => {
                self.touch(idx);
                if update {
                    self.kv[idx as usize].1 = val;
                }
                true
            }
            Err(gpos) => {
                self.insert_new(key, val, fp, gpos);
                false
            }
        }
    }

    /// Inserts `(fp, idx)` into the index, rebuilding it (without arena
    /// slot `skip`, which is free) if the kick walk fails.
    #[inline]
    fn index_insert(&mut self, fp: u32, idx: u32, skip: Option<u32>) {
        if self.t.insert(fp, idx).is_err() {
            self.rebuild(skip);
        }
    }

    #[inline]
    fn ghost_slot_live(&self, g: u32) -> bool {
        self.ghost_live[(g / 64) as usize] >> (g % 64) & 1 != 0
    }

    #[inline]
    fn set_ghost_live(&mut self, g: u32, live: bool) {
        let w = &mut self.ghost_live[(g / 64) as usize];
        *w = (*w & !(1 << (g % 64))) | ((live as u64) << (g % 64));
    }

    fn insert_new(&mut self, key: u64, val: u64, fp: u32, ghost: Option<(usize, u32)>) {
        let ghost_hit = if let Some((p, g)) = ghost {
            // Removed before evicting, while `p` is still its position.
            self.t.remove_at(p);
            self.set_ghost_live(g, false);
            true
        } else {
            false
        };
        let idx = if self.kv.len() < self.cap as usize {
            self.kv.push((key, val));
            self.kv.len() as u32 - 1
        } else {
            let v = loop {
                let v = if self.m.len > self.cap - self.s_cap || self.s.len == 0 {
                    self.evict_main()
                } else {
                    self.evict_small()
                };
                if let Some(v) = v {
                    break v;
                }
            };
            self.has_evicted = true;
            self.kv[v as usize] = (key, val);
            v
        };
        self.link.set(idx, NIL);
        if ghost_hit || (!self.has_evicted && self.s.len >= self.s_cap) {
            self.push(false, idx);
        } else {
            self.push(true, idx);
        }
        self.index_insert(fp, idx, None);
    }

    /// Appends `idx` (link already NIL, counter set) at the head of S or M.
    #[inline]
    fn push(&mut self, small: bool, idx: u32) {
        let q = if small { self.s } else { self.m };
        let q = if q.len == 0 {
            Fifo { head: idx, tail: idx, len: 1 }
        } else {
            let h = self.link.get(q.head);
            self.link.set(q.head, (h & !NIL) | idx);
            Fifo { head: idx, tail: q.tail, len: q.len + 1 }
        };
        if small { self.s = q } else { self.m = q }
    }

    /// Detaches the oldest entry of S or M; returns it with its counter.
    #[inline]
    fn pop(&mut self, small: bool) -> (u32, u32) {
        let q = if small { &mut self.s } else { &mut self.m };
        let t = q.tail;
        let l = self.link.get(t);
        q.len -= 1;
        q.tail = l & NIL;
        if q.len == 0 {
            q.head = NIL;
        }
        (t, freq(l))
    }

    /// Removes arena slot `t` from the index; returns its fingerprint.
    #[inline]
    fn unindex(&mut self, t: u32) -> u32 {
        let fp = fingerprint(self.kv[t as usize].0);
        let p = self.t.pos_of(fp, t);
        self.t.remove_at(p);
        fp
    }

    fn evict_small(&mut self) -> Option<u32> {
        while self.s.len > 0 {
            let (t, f) = self.pop(true);
            if f >= 2 {
                self.link.set(t, NIL);
                self.push(false, t);
            } else {
                let fp = self.unindex(t);
                self.ghost_insert(fp, t);
                return Some(t);
            }
        }
        None
    }

    fn evict_main(&mut self) -> Option<u32> {
        while self.m.len > 0 {
            let (t, f) = self.pop(false);
            if f >= 1 {
                self.link.set(t, (f - 1) << FREQ_SHIFT | NIL);
                self.push(false, t);
            } else {
                self.unindex(t);
                return Some(t);
            }
        }
        None
    }

    /// Adds `fp` to the ghost window unless already there. `freed` is the
    /// arena slot just released (skipped if the index must be rebuilt).
    fn ghost_insert(&mut self, fp: u32, freed: u32) {
        let gcap = self.ghost.len() as u32;
        if gcap == 0 {
            return;
        }
        let (ghost, cap) = (&self.ghost, self.cap);
        if self.t.find(fp, |_, i| i >= cap && ghost[(i - cap) as usize] == fp).is_some() {
            return;
        }
        let g = self.gpos;
        self.gpos = if g + 1 == gcap { 0 } else { g + 1 };
        if self.ghost_slot_live(g) {
            let p = self.t.pos_of(self.ghost[g as usize], cap + g);
            self.t.remove_at(p);
        }
        self.ghost[g as usize] = fp;
        self.set_ghost_live(g, true);
        self.index_insert(fp, cap + g, Some(freed));
    }

    #[cold]
    fn rebuild(&mut self, skip: Option<u32>) {
        let cap = self.cap;
        let mut nb = self.t.buckets();
        'grow: loop {
            nb = grown(nb);
            let mut t = Table::with_buckets(nb, cap as usize + self.ghost.len());
            for (i, r) in self.kv.iter().enumerate() {
                if Some(i as u32) != skip && t.insert(fingerprint(r.0), i as u32).is_err() {
                    continue 'grow;
                }
            }
            for g in 0..self.ghost.len() as u32 {
                if self.ghost_slot_live(g) && t.insert(self.ghost[g as usize], cap + g).is_err() {
                    continue 'grow;
                }
            }
            self.t = t;
            return;
        }
    }

    /// Resident keys of S and M (oldest first) with counters, and live ghost
    /// fingerprints oldest first (tests).
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn state(&self) -> (Vec<(u64, u32)>, Vec<(u64, u32)>, Vec<u32>) {
        let walk = |q: Fifo| {
            let mut v = Vec::new();
            let mut o = q.tail;
            for _ in 0..q.len {
                let l = self.link.get(o);
                v.push((self.kv[o as usize].0, freq(l)));
                o = l & NIL;
            }
            v
        };
        let gcap = self.ghost.len() as u32;
        let ghosts = (0..gcap)
            .map(|k| (self.gpos + k) % gcap)
            .filter(|&g| self.ghost_slot_live(g))
            .map(|g| self.ghost[g as usize])
            .collect();
        (walk(self.s), walk(self.m), ghosts)
    }

    /// Replaces the (empty) index with an `m`-bucket one, to exercise the
    /// kick-failure rebuild path (tests).
    #[cfg(test)]
    pub(crate) fn force_buckets(&mut self, m: u64) {
        assert!(self.kv.is_empty());
        self.t = Table::with_buckets(m, self.cap as usize + self.ghost.len());
    }
}
