//! Dense 6-bit packed registers, as in Redis: register `j` occupies bits
//! `6j .. 6j + 6` of a little-endian byte stream. Every access is one
//! unaligned 2-byte window (`6j mod 8 <= 6`, so the field never spans three
//! bytes); two pad bytes keep the window and the 8-byte merge loads in bounds.

use super::{Histogram, Sketch, check_p, index, prefetch, rank, swar_max};

/// Top bit of each 6-bit field in the low 48 bits.
const HI48: u64 = 0x8208_2082_0820;
const LOW48: u64 = (1 << 48) - 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dense6 {
    b: Box<[u8]>,
    p: u8,
}

impl Dense6 {
    #[inline(always)]
    fn window(j: usize) -> (usize, u32) {
        let bit = 6 * j;
        (bit >> 3, (bit & 7) as u32)
    }

    /// Value of register `j`.
    #[inline]
    pub fn get(&self, j: usize) -> u8 {
        let (i, s) = Self::window(j);
        let w = u16::from_le_bytes([self.b[i], self.b[i + 1]]);
        ((w >> s) & 63) as u8
    }

    /// `register[j] = max(register[j], r)` without a data-dependent branch.
    #[inline(always)]
    fn raise(&mut self, j: usize, r: u8) {
        let (i, s) = Self::window(j);
        let w: &mut [u8; 2] = (&mut self.b[i..i + 2]).try_into().unwrap();
        let x = u16::from_le_bytes(*w);
        let old = ((x >> s) & 63) as u8;
        let v = old.max(r) as u16;
        *w = ((x & !(63 << s)) | (v << s)).to_le_bytes();
    }
}

impl Sketch for Dense6 {
    fn new(p: u8) -> Self {
        check_p(p);
        Self { b: vec![0; (6usize << p) / 8 + 2].into_boxed_slice(), p }
    }

    fn precision(&self) -> u8 {
        self.p
    }

    #[inline]
    fn insert_hash(&mut self, h: u64) {
        self.raise(index(h, self.p), rank(h, self.p));
    }

    fn insert_hashes(&mut self, hs: &[u64]) {
        let p = self.p;
        if p < 17 {
            return hs.iter().for_each(|&h| self.insert_hash(h));
        }
        const D: usize = 16;
        for (i, &h) in hs.iter().enumerate() {
            if let Some(&f) = hs.get(i + D) {
                prefetch(self.b.as_ptr().wrapping_add(Self::window(index(f, p)).0));
            }
            self.insert_hash(h);
        }
    }

    fn merge(&mut self, other: &Self) {
        assert_eq!(self.p, other.p, "precision mismatch");
        // 8 registers per 6-byte step; m is a multiple of 16, the pad covers
        // the final 8-byte load.
        let n = (6usize << self.p) / 8;
        for i in (0..n).step_by(6) {
            let a = u64::from_le_bytes(self.b[i..i + 8].try_into().unwrap()) & LOW48;
            let c = u64::from_le_bytes(other.b[i..i + 8].try_into().unwrap()) & LOW48;
            let x = swar_max(a, c, HI48, 6);
            self.b[i..i + 6].copy_from_slice(&x.to_le_bytes()[..6]);
        }
    }

    fn histogram(&self) -> Histogram {
        let mut h = [0u32; 64];
        let n = (6usize << self.p) / 8;
        // 4 registers per 3 bytes.
        for g in self.b[..n].as_chunks::<3>().0 {
            let w = g[0] as u32 | (g[1] as u32) << 8 | (g[2] as u32) << 16;
            h[(w & 63) as usize] += 1;
            h[(w >> 6 & 63) as usize] += 1;
            h[(w >> 12 & 63) as usize] += 1;
            h[(w >> 18) as usize] += 1;
        }
        h
    }

    fn registers(&self) -> Vec<u8> {
        (0..1usize << self.p).map(|j| self.get(j)).collect()
    }

    fn bytes(&self) -> usize {
        size_of::<Self>() + self.b.len()
    }
}
