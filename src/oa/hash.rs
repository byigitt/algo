//! Hashing shared by every table in [`super`].
//!
//! - Home positions come from 64-bit simple tabulation hashing
//!   ([`Tabulation`]): 8 tables of 256 seeded random words, one per key byte,
//!   XORed. Simple tabulation is 3-independent, and Pătraşcu–Thorup (JACM
//!   2012) prove linear probing with it matches the fully random bounds up to
//!   constants; Bender–Kuszmaul–Kuszmaul remark that their graveyard analysis
//!   also holds for tabulation hashing.
//! - Probe sequences (uniform, elastic, funnel) are derived from the 64-bit
//!   tabulation value by the SplitMix64 finalizer [`probe`]. That step is a
//!   strong mixer but carries no independence proof: the theorems for those
//!   tables assume fully random probe sequences, and this is the standard
//!   heuristic stand-in.
//! - Ranges use Lemire's multiply-shift [`reduce`], which is monotone in the
//!   hash (ordered linear probing needs that only within one table).

/// SplitMix64 finalizer (a bijection on `u64`).
#[inline]
pub fn mix64(mut z: u64) -> u64 {
    z ^= z >> 30;
    z = z.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z ^= z >> 27;
    z = z.wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// SplitMix64 generator.
#[derive(Clone, Debug)]
pub struct SplitMix(pub u64);

impl SplitMix {
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.0)
    }
}

/// Maps a 64-bit hash to `[0, n)` (multiply-shift, monotone in `h`).
#[inline]
pub fn reduce(h: u64, n: usize) -> usize {
    ((h as u128 * n as u128) >> 64) as usize
}

/// `j`-th probe hash of a key with tabulation hash `h` in sequence `salt`.
#[inline]
pub fn probe(h: u64, salt: u64, j: u64) -> u64 {
    mix64((h ^ salt.wrapping_mul(0xd6e8_feb8_6659_fd93)).wrapping_add(j.wrapping_mul(0x9e37_79b9_7f4a_7c15)))
}

/// Simple tabulation hashing, 8 × 256 seeded words (16 KiB, L1-resident).
#[derive(Clone)]
pub struct Tabulation {
    t: Box<[[u64; 256]; 8]>,
}

impl Tabulation {
    pub fn new(seed: u64) -> Self {
        let mut rng = SplitMix(seed);
        let mut t = Box::new([[0u64; 256]; 8]);
        for row in t.iter_mut() {
            for w in row.iter_mut() {
                *w = rng.next_u64();
            }
        }
        Self { t }
    }

    #[inline]
    pub fn hash(&self, k: u64) -> u64 {
        let b = k.to_le_bytes();
        let t = &*self.t;
        t[0][b[0] as usize]
            ^ t[1][b[1] as usize]
            ^ t[2][b[2] as usize]
            ^ t[3][b[3] as usize]
            ^ t[4][b[4] as usize]
            ^ t[5][b[5] as usize]
            ^ t[6][b[6] as usize]
            ^ t[7][b[7] as usize]
    }
}

/// Returns `keys` sorted by home slot `reduce(Tabulation::new(seed).hash(k), n)`
/// (counting sort, O(n + len)), the order the linear-probing `bulk_load`s need.
pub fn sort_by_home(keys: &[u64], n: usize, seed: u64) -> Vec<u64> {
    let tab = Tabulation::new(seed);
    let mut start = vec![0u32; n + 1];
    for &k in keys {
        start[reduce(tab.hash(k), n) + 1] += 1;
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let mut out = vec![0u64; keys.len()];
    for &k in keys {
        let h = reduce(tab.hash(k), n);
        out[start[h] as usize] = k;
        start[h] += 1;
    }
    out
}
