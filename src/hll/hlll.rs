//! HyperLogLogLog (Karppa & Pagh, KDD'22, arXiv 2205.11327).
//!
//! Register values `v` with `base <= v < base + 2^K` are stored densely as
//! `K`-bit offsets, `64 / K` per `u64` word. The others ("exceptions") live in
//! two sorted lists of 3-byte entries `(j << 6) | v`, one below and one above
//! the window; their dense field holds a marker: `0` below, `2^K - 1` above.
//! With the markers the dense field alone decides most updates; a list is
//! searched only when the field is `0` and the (short) below list is
//! non-empty, or when the field is `2^K - 1` and the new rank is above the
//! window.
//!
//! The base is kept where the window holds the most registers: counters of
//! exceptions just outside the window trigger a one-step move in `O(1)`, and
//! every time the lists grow by 1/8 the full histogram (`O(exceptions + 64)`)
//! is checked for far moves. A move re-encodes all registers (`O(m)`, rare).
//!
//! Work skipping: the minimum register value is tracked (with the number of
//! registers holding it), and an insert whose rank is `<= min` returns
//! without touching the registers. Once `n >> m` this is almost every insert.

use super::{Histogram, Sketch, check_p, index, prefetch, rank, swar_ge, swar_max, swar_sub};

/// HyperLogLogLog with 3-bit offsets (the paper's choice).
pub type Hlll3 = Hlll<3>;
/// HyperLogLogLog with 4-bit offsets: fewer exceptions, larger dense part.
pub type Hlll4 = Hlll<4>;

/// `v` replicated into `f` fields of `k` bits.
const fn rep(v: u64, k: u32, f: u32) -> u64 {
    let mut x = 0;
    let mut i = 0;
    while i < f {
        x |= v << (k * i);
        i += 1;
    }
    x
}

/// Exception list: 3-byte little-endian entries `(j << 6) | value`
/// (`j < 2^18`, `value < 64`), in two sorted runs: `[0, main)` and a short
/// tail `[main, len)` that takes new entries. A full tail is merged into the
/// main run in place, so an insert moves at most `TAIL` entries plus, every
/// `TAIL` inserts, the whole list: `O(len / TAIL)` amortised instead of
/// `O(len)`. Grows by ~6 % instead of doubling.
#[derive(Clone, Debug, Default)]
struct Sparse {
    b: Vec<u8>,
    main: usize,
}

const TAIL: usize = 64;

impl Sparse {
    #[inline]
    fn len(&self) -> usize {
        self.b.len() / 3
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.b.is_empty()
    }
    #[inline]
    fn entry(&self, k: usize) -> u32 {
        let s = &self.b[3 * k..3 * k + 3];
        s[0] as u32 | (s[1] as u32) << 8 | (s[2] as u32) << 16
    }
    #[inline]
    fn value(&self, k: usize) -> u8 {
        (self.entry(k) & 63) as u8
    }
    fn values(&self) -> impl Iterator<Item = u8> + '_ {
        (0..self.len()).map(|k| self.value(k))
    }
    /// First position in `[lo, hi)` whose index is `>= j`. Exception indices
    /// are hash-uniform, so a few interpolation steps narrow the range to a
    /// handful of entries; binary search finishes (and bounds adversarial
    /// key layouts).
    fn lower_bound(&self, mut lo: usize, mut hi: usize, j: u32) -> usize {
        // Invariant: keys before `lo` are < j, the key at `hi` (if any) >= j.
        for _ in 0..3 {
            if hi - lo <= 8 {
                break;
            }
            let (a, z) = (self.entry(lo) >> 6, self.entry(hi - 1) >> 6);
            if j <= a {
                return lo;
            }
            if j > z {
                return hi;
            }
            let g = lo + ((j - a) as u64 * (hi - 1 - lo) as u64 / (z - a) as u64) as usize;
            if self.entry(g) >> 6 < j {
                lo = g + 1;
            } else {
                hi = g;
            }
        }
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.entry(mid) >> 6 < j {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
    /// Position of register `j`'s entry.
    fn find(&self, j: u32) -> Option<usize> {
        let k = self.lower_bound(0, self.main, j);
        if k < self.main && self.entry(k) >> 6 == j {
            return Some(k);
        }
        let k = self.lower_bound(self.main, self.len(), j);
        (k < self.len() && self.entry(k) >> 6 == j).then_some(k)
    }
    /// Whether some entry has an index in `[lo, hi)`.
    fn any_in(&self, lo: u32, hi: u32) -> bool {
        let k = self.lower_bound(0, self.main, lo);
        if k < self.main && self.entry(k) >> 6 < hi {
            return true;
        }
        let k = self.lower_bound(self.main, self.len(), lo);
        k < self.len() && self.entry(k) >> 6 < hi
    }
    #[inline]
    fn set(&mut self, k: usize, e: u32) {
        self.b[3 * k..3 * k + 3].copy_from_slice(&e.to_le_bytes()[..3]);
    }
    /// Adds an entry for a register that has none.
    fn insert(&mut self, e: u32) {
        let k = self.lower_bound(self.main, self.len(), e >> 6);
        if self.b.len() + 3 > self.b.capacity() {
            // ~6 % slack: memory matters more than realloc count here.
            let extra = (self.b.len() / 16).max(48);
            self.b.reserve_exact(extra - extra % 3);
        }
        let n = self.b.len();
        self.b.resize(n + 3, 0);
        self.b.copy_within(3 * k..n, 3 * k + 3);
        self.set(k, e);
        if self.len() - self.main >= TAIL {
            self.flush();
        }
    }
    /// Merges the tail into the main run, back to front.
    fn flush(&mut self) {
        let (n, t) = (self.len(), self.len() - self.main);
        let mut tail = [0u32; TAIL];
        for (x, k) in tail.iter_mut().zip(self.main..n) {
            *x = self.entry(k);
        }
        let (mut i, mut k) = (self.main, t);
        for out in (0..n).rev() {
            if k == 0 {
                break;
            }
            if i > 0 && self.entry(i - 1) > tail[k - 1] {
                i -= 1;
                let e = self.entry(i);
                self.set(out, e);
            } else {
                k -= 1;
                self.set(out, tail[k]);
            }
        }
        self.main = n;
    }
    /// Appends an entry with a larger index than all others (empty tail);
    /// for building a list, then [`Sparse::shrink_to_fit`].
    #[inline]
    fn push(&mut self, e: u32) {
        debug_assert_eq!(self.main, self.len());
        self.b.extend_from_slice(&e.to_le_bytes()[..3]);
        self.main += 1;
    }
    fn shrink_to_fit(&mut self) {
        self.b.shrink_to_fit();
    }
    fn remove(&mut self, k: usize) {
        let n = self.b.len();
        self.b.copy_within(3 * k + 3..n, 3 * k);
        self.b.truncate(n - 3);
        if k < self.main {
            self.main -= 1;
        }
        // Give memory back once the list is well below its peak.
        let slack = (self.b.len() / 16).max(48);
        if self.b.capacity() > self.b.len() + 4 * slack {
            self.b.shrink_to(self.b.len() + slack);
        }
    }
    fn bytes(&self) -> usize {
        self.b.capacity()
    }
}

/// Walks a [`Sparse`] list in index order (merging its two runs).
struct Cursor {
    a: usize,
    t: usize,
}

impl Cursor {
    fn new(s: &Sparse) -> Self {
        Cursor { a: 0, t: s.main }
    }
    /// Exception value of register `j`, if any; `j` must be non-decreasing.
    #[inline]
    fn take(&mut self, s: &Sparse, j: u32) -> Option<u8> {
        if self.a < s.main {
            let e = s.entry(self.a);
            if e >> 6 == j {
                self.a += 1;
                return Some((e & 63) as u8);
            }
        }
        if self.t < s.len() {
            let e = s.entry(self.t);
            if e >> 6 == j {
                self.t += 1;
                return Some((e & 63) as u8);
            }
        }
        None
    }
    /// Next entry in index order (`u32::MAX` when done).
    #[inline]
    fn peek(&self, s: &Sparse) -> u32 {
        let a = if self.a < s.main { s.entry(self.a) } else { u32::MAX };
        let t = if self.t < s.len() { s.entry(self.t) } else { u32::MAX };
        a.min(t)
    }
}

/// Where an updated register's old value came from.
enum At {
    Dense,
    Lo(usize),
    Hi(usize),
}

#[derive(Clone, Debug)]
pub struct Hlll<const K: u32> {
    dense: Box<[u64]>,
    /// Exceptions below / above the window.
    lo: Sparse,
    hi: Sparse,
    /// `cnt[i]`: registers stored densely with value `base + i`.
    cnt: [u32; 16],
    /// Exceptions with value `base + 2^K` / `base - 1`: the window gains
    /// `up - cnt[0]` (`down - cnt[last]`) registers by moving up (down) one.
    up: u32,
    down: u32,
    /// Exception count at which the next full base check runs.
    check_at: u32,
    /// Registers equal to `min`.
    min_cnt: u32,
    p: u8,
    base: u8,
    min: u8,
}

impl<const K: u32> Hlll<K> {
    const F: usize = (64 / K) as usize;
    const W: u8 = 1 << K;
    const MASK: u64 = (1 << K) - 1;
    const HI: u64 = rep(1 << (K - 1), K, 64 / K);
    const LO: u64 = rep((1 << (K - 1)) - 1, K, 64 / K);
    const ONE: u64 = rep(1, K, 64 / K);
    /// Spare top bit of each word when `K` does not divide 64 (`K = 3`):
    /// set iff one of the word's registers is a below-window exception, so
    /// most `0` fields skip the list search. `0` when there is no spare bit.
    const FLAG: u64 = if 64 % K != 0 { 1 << 63 } else { 0 };

    /// Current base value.
    pub fn base(&self) -> u8 {
        self.base
    }

    /// Number of exceptions (registers outside the dense window).
    pub fn exceptions(&self) -> usize {
        self.lo.len() + self.hi.len()
    }

    /// Smallest register value.
    pub fn min(&self) -> u8 {
        self.min
    }

    #[inline(always)]
    fn field(&self, j: usize) -> u8 {
        ((self.dense[j / Self::F] >> ((j % Self::F) as u32 * K)) & Self::MASK) as u8
    }

    #[inline(always)]
    fn set_field(&mut self, j: usize, d: u64) {
        let (wi, sh) = (j / Self::F, (j % Self::F) as u32 * K);
        self.dense[wi] = (self.dense[wi] & !(Self::MASK << sh)) | d << sh;
    }

    /// Whether register `j`, whose field is `0`, may be a below-window
    /// exception rather than a dense `base`.
    #[inline(always)]
    fn maybe_lo(&self, j: usize) -> bool {
        !self.lo.is_empty() && (Self::FLAG == 0 || self.dense[j / Self::F] & Self::FLAG != 0)
    }

    /// Insert of rank `r > min` into register `j`. Inlined part: the
    /// register is stored densely and `r` does not leave the window.
    #[inline(always)]
    fn update(&mut self, j: usize, r: u8) {
        let (b, w) = (self.base, Self::W);
        let d = self.field(j);
        if (d == 0 && self.maybe_lo(j)) || r >= b + w {
            return self.update_slow(j, r);
        }
        // Dense register (a MASK field may also be an exception above the
        // window; its value is `>= r`, so it maps to itself below; `r < b`
        // maps to `d`). No data-dependent branch: in the cold phase about
        // half of these updates do not raise the register, which a branch
        // would mispredict.
        let nd = d.max(r.saturating_sub(b));
        let raised = nd != d;
        self.cnt[d as usize] = self.cnt[d as usize].wrapping_sub(1);
        self.cnt[nd as usize] = self.cnt[nd as usize].wrapping_add(1);
        self.set_field(j, nd as u64);
        self.min_cnt -= (raised & (b + d == self.min)) as u32;
        if self.min_cnt == 0 {
            self.recompute_min();
        }
        if self.up > self.cnt[0] {
            self.compress();
        }
    }

    /// General insert of rank `r > min`: exceptions involved.
    #[cold]
    #[inline(never)]
    fn update_slow(&mut self, j: usize, r: u8) {
        let (b, w) = (self.base, Self::W);
        let d = self.field(j);
        let (old, at) = if d == 0 && self.maybe_lo(j) {
            match self.lo.find(j as u32) {
                Some(k) => (self.lo.value(k), At::Lo(k)),
                None => (b, At::Dense),
            }
        } else if d == Self::MASK as u8 && r >= b + w {
            match self.hi.find(j as u32) {
                Some(k) => (self.hi.value(k), At::Hi(k)),
                None => (b + d, At::Dense),
            }
        } else {
            (b + d, At::Dense)
        };
        if r <= old {
            return;
        }
        if old == self.min {
            self.min_cnt -= 1;
        }
        match at {
            At::Dense => self.cnt[(old - b) as usize] -= 1,
            At::Lo(_) => self.down -= (old + 1 == b) as u32,
            At::Hi(_) => self.up -= (old == b + w) as u32,
        }
        let e = (j as u32) << 6 | r as u32;
        if r < b {
            // old < r < b: `old` was a below-window exception.
            let At::Lo(k) = at else { unreachable!() };
            self.lo.set(k, e);
            self.down += (r + 1 == b) as u32;
        } else {
            if let At::Lo(k) = at {
                self.lo.remove(k);
                let wi = j / Self::F;
                if Self::FLAG != 0 && !self.lo.any_in((wi * Self::F) as u32, ((wi + 1) * Self::F) as u32) {
                    self.dense[wi] &= !Self::FLAG;
                }
            }
            if r < b + w {
                self.set_field(j, (r - b) as u64);
                self.cnt[(r - b) as usize] += 1;
            } else {
                self.set_field(j, Self::MASK);
                self.up += (r == b + w) as u32;
                if let At::Hi(k) = at {
                    self.hi.set(k, e);
                } else {
                    self.hi.insert(e);
                    if self.exceptions() >= self.check_at as usize {
                        // Far moves are not seen by the edge counters: check
                        // the full histogram each time the lists grow by 1/8.
                        self.compress();
                    }
                }
            }
        }
        if self.min_cnt == 0 {
            self.recompute_min();
        }
        // Shifting the window by one would hold more registers: rebase.
        if self.up > self.cnt[0] || self.down > self.cnt[w as usize - 1] {
            self.compress();
        }
    }

    /// Recomputes `up` and `down` from the exception lists.
    fn recount_edges(&mut self) {
        let (b, w) = (self.base, Self::W);
        self.up = self.hi.values().filter(|&v| v == b + w).count() as u32;
        self.down = self.lo.values().filter(|&v| v + 1 == b).count() as u32;
    }

    #[cold]
    #[inline(never)]
    fn recompute_min(&mut self) {
        let h = self.histogram();
        let k = h.iter().position(|&c| c > 0).unwrap();
        self.min = k as u8;
        self.min_cnt = h[k];
    }

    /// Moves the base to the window holding the most registers, if that
    /// beats the current one. `O(exceptions + 64)`, plus `O(m)` to rebase.
    #[cold]
    #[inline(never)]
    fn compress(&mut self) {
        let h = self.histogram();
        let w = Self::W as usize;
        let mut sum: u32 = h[..w].iter().sum();
        let cur: u32 = self.cnt[..w].iter().sum();
        let (mut best, mut best_sum) = (self.base, cur);
        for c in 0..=64 - w {
            if sum > best_sum {
                best = c as u8;
                best_sum = sum;
            }
            if c + w < 64 {
                sum = sum + h[c + w] - h[c];
            }
        }
        if best != self.base {
            self.rebase(best);
        }
        let s = self.exceptions() as u32;
        self.check_at = s + (s / 8).max(16);
    }

    /// Re-encodes every register against base `nb`. `O(m + exceptions)`.
    fn reencode(&mut self, nb: u8) {
        let m = 1usize << self.p;
        let (ob, w) = (self.base, Self::W);
        let (mut lo, mut hi) = (Sparse::default(), Sparse::default());
        let (mut clo, mut chi) = (Cursor::new(&self.lo), Cursor::new(&self.hi));
        let mut cnt = [0u32; 16];
        for wi in 0..self.dense.len() {
            let word = self.dense[wi];
            let mut nw = 0u64;
            for f in 0..Self::F {
                let j = wi * Self::F + f;
                if j >= m {
                    break;
                }
                let (sh, ju) = (f as u32 * K, j as u32);
                let v = clo
                    .take(&self.lo, ju)
                    .or_else(|| chi.take(&self.hi, ju))
                    .unwrap_or(ob + ((word >> sh) & Self::MASK) as u8);
                let nf = if v < nb {
                    lo.push(ju << 6 | v as u32);
                    nw |= Self::FLAG;
                    0
                } else if v - nb < w {
                    cnt[(v - nb) as usize] += 1;
                    (v - nb) as u64
                } else {
                    hi.push(ju << 6 | v as u32);
                    Self::MASK
                };
                nw |= nf << sh;
            }
            self.dense[wi] = nw;
        }
        lo.shrink_to_fit();
        hi.shrink_to_fit();
        (self.lo, self.hi, self.cnt, self.base) = (lo, hi, cnt, nb);
        self.recount_edges();
    }

    /// `self = max(self, o)` for `o.base <= self.base`, keeping `self.base`,
    /// without decoding registers one by one: `o`'s dense offsets are shifted
    /// down by the base difference (saturating at 0, which is right because
    /// every dense register of `self` is `>= base`) and combined by SWAR
    /// field-wise max; only registers in some exception list are computed
    /// exactly and patched in.
    fn merge_into(&mut self, o: &Self) {
        let (b, w) = (self.base, Self::W);
        let delta = b - o.base;
        // Exact values of registers that are exceptions in either sketch,
        // read before the dense words change.
        let mut fix = Vec::with_capacity(self.exceptions() + o.exceptions());
        let (mut alo, mut ahi) = (Cursor::new(&self.lo), Cursor::new(&self.hi));
        let (mut blo, mut bhi) = (Cursor::new(&o.lo), Cursor::new(&o.hi));
        loop {
            let e = alo.peek(&self.lo).min(ahi.peek(&self.hi)).min(blo.peek(&o.lo)).min(bhi.peek(&o.hi));
            if e == u32::MAX {
                break;
            }
            let j = e >> 6;
            let va = alo.take(&self.lo, j).or_else(|| ahi.take(&self.hi, j));
            let vb = blo.take(&o.lo, j).or_else(|| bhi.take(&o.hi, j));
            let va = va.unwrap_or_else(|| b + self.field(j as usize));
            fix.push((j, va.max(vb.unwrap_or_else(|| o.base + o.field(j as usize)))));
        }
        let rd = delta as u64 * Self::ONE;
        for (x, &y) in self.dense.iter_mut().zip(o.dense.iter()) {
            let y = y & !Self::FLAG;
            let y = match delta {
                0 => y,
                d if d >= w => 0,
                _ => swar_sub(y, rd, Self::HI) & swar_ge(y, rd, Self::HI, K),
            };
            *x = swar_max(*x & !Self::FLAG, y, Self::HI, K);
        }
        let (mut lo, mut hi) = (Sparse::default(), Sparse::default());
        for (j, v) in fix {
            let (j, e) = (j as usize, j << 6 | v as u32);
            if v < b {
                lo.push(e);
                self.set_field(j, 0);
                self.dense[j / Self::F] |= Self::FLAG;
            } else if v < b + w {
                self.set_field(j, (v - b) as u64);
            } else {
                hi.push(e);
                self.set_field(j, Self::MASK);
            }
        }
        lo.shrink_to_fit();
        hi.shrink_to_fit();
        (self.lo, self.hi) = (lo, hi);
        self.recount();
    }

    /// Recomputes `cnt` from the dense words (SWAR) and the edge counters.
    fn recount(&mut self) {
        let w = Self::W as usize;
        // Count fields equal to each offset: a field is nonzero iff adding
        // LO to its low bits carries into, or it already has, the top bit.
        let mut cnt = [0u32; 16];
        for (v, c) in cnt.iter_mut().enumerate().take(w) {
            let rv = v as u64 * Self::ONE;
            let mut nz = 0;
            for &x in self.dense.iter() {
                let y = x ^ rv;
                nz += ((((y & Self::LO) + Self::LO) | y) & Self::HI).count_ones();
            }
            *c = (Self::F * self.dense.len()) as u32 - nz;
        }
        // Padding fields past m are 0; marker fields belong to exceptions.
        cnt[0] -= (Self::F * self.dense.len() - (1 << self.p) + self.lo.len()) as u32;
        cnt[w - 1] -= self.hi.len() as u32;
        self.cnt = cnt;
        self.recount_edges();
    }

    /// Moves the base to `nb` with SWAR shifts of the dense words: only
    /// registers that leave the window (found from a per-word mask) or that
    /// were exceptions are touched individually. `O(m / F + changes)`;
    /// [`Self::reencode`] when the window moves by `2^K` or more.
    fn rebase(&mut self, nb: u8) {
        let (ob, w) = (self.base, Self::W);
        let (up, d) = if nb > ob { (true, nb - ob) } else { (false, ob - nb) };
        if d == 0 {
            return;
        }
        if d >= w {
            return self.reencode(nb);
        }
        let m = 1usize << self.p;
        let fields = Self::HI | Self::LO;
        let rd = d as u64 * Self::ONE;
        let keep_max = (w - 1 - d) as u64 * Self::ONE;
        // Moving up, every old below-window exception has field 0 < d; moving
        // down, every old above-window exception has field MASK > MASK - d:
        // both are visited in index order below and stay exceptions.
        let old = if up { std::mem::take(&mut self.lo) } else { std::mem::take(&mut self.hi) };
        let mut cur = Cursor::new(&old);
        let mut moved = Sparse::default();
        for wi in 0..self.dense.len() {
            let x = self.dense[wi] & !Self::FLAG;
            let (nw, out) = if up {
                let ge = swar_ge(x, rd, Self::HI, K);
                (swar_sub(x, rd, Self::HI) & ge, !ge & fields)
            } else {
                let lt = swar_ge(keep_max, x, Self::HI, K);
                (((x & lt) + (rd & lt)) | (fields & !lt), !lt & fields)
            };
            self.dense[wi] = nw;
            let mut bits = out & Self::ONE;
            while bits != 0 {
                let f = bits.trailing_zeros() / K;
                bits &= bits - 1;
                let j = wi * Self::F + f as usize;
                if j >= m {
                    break;
                }
                let ju = j as u32;
                let v = cur.take(&old, ju).unwrap_or(ob + ((x >> (f * K)) & Self::MASK) as u8);
                moved.push(ju << 6 | v as u32);
            }
        }
        // Padding fields past m must stay 0 (moving down adds d to them).
        let last = self.dense.len() - 1;
        let used = m - last * Self::F;
        if used < Self::F {
            self.dense[last] &= (1u64 << (used as u32 * K)) - 1;
        }
        self.base = nb;
        // The other list: entries that stay exceptions get their marker back,
        // the rest enter the window.
        let other = if up { std::mem::take(&mut self.hi) } else { std::mem::take(&mut self.lo) };
        let mut kept = Sparse::default();
        let mut c = Cursor::new(&other);
        loop {
            let e = c.peek(&other);
            if e == u32::MAX {
                break;
            }
            let (j, v) = (e >> 6, (e & 63) as u8);
            c.take(&other, j);
            if v < nb {
                kept.push(e);
                self.set_field(j as usize, 0);
            } else if v >= nb + w {
                kept.push(e);
                self.set_field(j as usize, Self::MASK);
            } else {
                self.set_field(j as usize, (v - nb) as u64);
            }
        }
        moved.shrink_to_fit();
        kept.shrink_to_fit();
        (self.lo, self.hi) = if up { (moved, kept) } else { (kept, moved) };
        for k in 0..self.lo.len() {
            self.dense[(self.lo.entry(k) >> 6) as usize / Self::F] |= Self::FLAG;
        }
        self.recount();
    }
}

impl<const K: u32> Sketch for Hlll<K> {
    fn new(p: u8) -> Self {
        const { assert!(K >= 2 && K <= 4) };
        check_p(p);
        let m = 1usize << p;
        let mut cnt = [0; 16];
        cnt[0] = m as u32;
        Self {
            dense: vec![0; m.div_ceil(Self::F)].into_boxed_slice(),
            lo: Sparse::default(),
            hi: Sparse::default(),
            cnt,
            up: 0,
            down: 0,
            check_at: 16,
            min_cnt: m as u32,
            p,
            base: 0,
            min: 0,
        }
    }

    fn precision(&self) -> u8 {
        self.p
    }

    #[inline]
    fn insert_hash(&mut self, h: u64) {
        let r = rank(h, self.p);
        if r > self.min {
            self.update(index(h, self.p), r);
        }
    }

    /// Filters out ranks `<= min` branch-free in blocks of 64, prefetches the
    /// dense words of the survivors (large `p`), then applies them. While
    /// `min < 3` (cold sketch) most ranks survive and the filter is skipped.
    fn insert_hashes(&mut self, hs: &[u64]) {
        let p = self.p;
        let mut buf = [0u64; 64];
        for chunk in hs.chunks(64) {
            let min = self.min;
            if min < 3 {
                chunk.iter().for_each(|&h| self.insert_hash(h));
                continue;
            }
            let mut n = 0;
            for &h in chunk {
                buf[n] = h;
                n += (rank(h, p) > min) as usize;
            }
            if p >= 16 {
                for &h in &buf[..n] {
                    prefetch(self.dense.as_ptr().wrapping_add(index(h, p) / Self::F));
                }
            }
            for &h in &buf[..n] {
                self.insert_hash(h);
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        assert_eq!(self.p, other.p, "precision mismatch");
        if other.base <= self.base {
            self.merge_into(other);
        } else {
            let mut c = other.clone();
            c.merge_into(self);
            *self = c;
        }
        self.recompute_min();
        self.compress();
    }

    fn histogram(&self) -> Histogram {
        let mut h = [0u32; 64];
        let w = Self::W as usize;
        let b = self.base as usize;
        h[b..b + w].copy_from_slice(&self.cnt[..w]);
        for v in self.lo.values().chain(self.hi.values()) {
            h[v as usize] += 1;
        }
        h
    }

    fn registers(&self) -> Vec<u8> {
        let (mut lo, mut hi) = (Cursor::new(&self.lo), Cursor::new(&self.hi));
        (0..1u32 << self.p)
            .map(|j| {
                lo.take(&self.lo, j)
                    .or_else(|| hi.take(&self.hi, j))
                    .unwrap_or(self.base + self.field(j as usize))
            })
            .collect()
    }

    fn bytes(&self) -> usize {
        size_of::<Self>() + self.dense.len() * 8 + self.lo.bytes() + self.hi.bytes()
    }
}

#[cfg(test)]
impl<const K: u32> Hlll<K> {
    /// Checks every cached field against a recount from the registers.
    pub(super) fn check_invariants(&self) {
        self.check_structure();
        let w = Self::W as usize;
        assert!(self.up <= self.cnt[0] && self.down <= self.cnt[w - 1], "window not one-step optimal");
    }

    /// Moves the base to `nb` whether or not that is optimal.
    pub(super) fn force_rebase(&mut self, nb: u8) {
        self.rebase(nb);
    }

    /// [`Self::check_invariants`] without the optimality of the base.
    pub(super) fn check_structure(&self) {
        let regs = self.registers();
        let mut h = [0u32; 64];
        regs.iter().for_each(|&r| h[r as usize] += 1);
        assert_eq!(h, self.histogram(), "histogram");
        let min = h.iter().position(|&c| c > 0).unwrap();
        assert_eq!((self.min as usize, self.min_cnt), (min, h[min]), "min");
        let (b, w) = (self.base, Self::W);
        for (s, below) in [(&self.lo, true), (&self.hi, false)] {
            assert!(s.len() - s.main < TAIL, "tail");
            for k in 0..s.len() {
                let (j, v) = (s.entry(k) >> 6, s.value(k));
                if k > 0 && k != s.main {
                    assert!(s.entry(k - 1) >> 6 < j, "unsorted");
                }
                assert_eq!(v < b, below, "exception on the wrong side");
                assert!(v < b || v >= b + w, "exception inside window");
                let marker = if below { 0 } else { Self::MASK as u8 };
                assert_eq!(self.field(j as usize), marker, "marker");
            }
        }
        let up = self.hi.values().filter(|&v| v == b + w).count() as u32;
        let down = self.lo.values().filter(|&v| v + 1 == b).count() as u32;
        assert_eq!((up, down), (self.up, self.down), "edges");
        let m = 1usize << self.p;
        for wi in 0..self.dense.len() {
            for f in 0..Self::F {
                if wi * Self::F + f >= m {
                    assert_eq!(self.dense[wi] >> (f as u32 * K) & Self::MASK, 0, "padding");
                }
            }
            if Self::FLAG != 0 {
                let any = self.lo.any_in((wi * Self::F) as u32, ((wi + 1) * Self::F) as u32);
                assert_eq!(self.dense[wi] & Self::FLAG != 0, any, "lo flag");
            }
        }
    }
}
