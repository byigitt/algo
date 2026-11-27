//! Reference model: one `u8` per register.

use super::{Histogram, Sketch, check_p, index, prefetch, rank};

/// Dense HyperLogLog with a byte per register.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefHll {
    regs: Box<[u8]>,
    p: u8,
}

impl Sketch for RefHll {
    fn new(p: u8) -> Self {
        check_p(p);
        Self { regs: vec![0; 1 << p].into_boxed_slice(), p }
    }

    fn precision(&self) -> u8 {
        self.p
    }

    #[inline]
    fn insert_hash(&mut self, h: u64) {
        let r = &mut self.regs[index(h, self.p)];
        *r = (*r).max(rank(h, self.p));
    }

    fn insert_hashes(&mut self, hs: &[u64]) {
        let p = self.p;
        if p < 16 {
            return hs.iter().for_each(|&h| self.insert_hash(h));
        }
        // Registers exceed L1 at large p: prefetch 16 items ahead.
        const D: usize = 16;
        for (i, &h) in hs.iter().enumerate() {
            if let Some(&f) = hs.get(i + D) {
                prefetch(self.regs.as_ptr().wrapping_add(index(f, p)));
            }
            self.insert_hash(h);
        }
    }

    fn merge(&mut self, other: &Self) {
        assert_eq!(self.p, other.p, "precision mismatch");
        for (a, &b) in self.regs.iter_mut().zip(other.regs.iter()) {
            *a = (*a).max(b);
        }
    }

    fn histogram(&self) -> Histogram {
        let mut h = [0u32; 64];
        for &r in self.regs.iter() {
            h[r as usize] += 1;
        }
        h
    }

    fn registers(&self) -> Vec<u8> {
        self.regs.to_vec()
    }

    fn bytes(&self) -> usize {
        size_of::<Self>() + self.regs.len()
    }
}
