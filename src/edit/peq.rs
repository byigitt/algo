//! Pattern-match tables ("Peq"): for each symbol `c`, a bit vector with bit
//! `i` set iff `pattern[i] == c`, split into 64-bit words.

/// Symbol → match-mask lookup for word `w` of the pattern.
pub(crate) trait Peq<S: Copy> {
    /// Bits `64w .. 64w + 63` of the match mask of `c`.
    fn get(&self, w: usize, c: S) -> u64;
}

/// Single-word byte table (pattern of at most 64 bytes). Indexing by `u8`
/// needs no bounds check.
pub(crate) type Peq1 = [u64; 256];

impl Peq<u8> for Peq1 {
    #[inline(always)]
    fn get(&self, _w: usize, c: u8) -> u64 {
        self[c as usize]
    }
}

/// Builds the single-word table of `p` (`p.len() <= 64`).
pub(crate) fn peq1(p: &[u8]) -> Box<Peq1> {
    debug_assert!(p.len() <= 64);
    let mut t = Box::new([0u64; 256]);
    for (i, &c) in p.iter().enumerate() {
        t[c as usize] |= 1 << i;
    }
    t
}

/// Multi-word byte table: `rows[w][c]`.
pub(crate) struct PeqBytes {
    rows: Vec<[u64; 256]>,
}

impl PeqBytes {
    pub(crate) fn new(p: &[u8]) -> Self {
        let mut t = Self { rows: Vec::new() };
        t.load(p);
        t
    }

    /// An empty (all-zero) table.
    pub(crate) const fn empty() -> Self {
        Self { rows: Vec::new() }
    }

    /// Sets the match bits of `p` in an all-zero table, growing it to at
    /// least `ceil(|p| / 64)` words (extra words stay zero).
    pub(crate) fn load(&mut self, p: &[u8]) {
        let words = p.len().div_ceil(64).max(1);
        if self.rows.len() < words {
            self.rows.resize(words, [0; 256]);
        }
        for (i, &c) in p.iter().enumerate() {
            self.rows[i / 64][c as usize] |= 1 << (i % 64);
        }
    }

    /// Clears the entries `load(p)` set, restoring the all-zero table
    /// without touching the other `256 - |alphabet|` entries per word.
    pub(crate) fn unload(&mut self, p: &[u8]) {
        for (i, &c) in p.iter().enumerate() {
            self.rows[i / 64][c as usize] = 0;
        }
    }

    /// Word `w` as a single-word table.
    #[inline(always)]
    pub(crate) fn row(&self, w: usize) -> &Peq1 {
        &self.rows[w]
    }
}

impl Peq<u8> for PeqBytes {
    #[inline(always)]
    fn get(&self, w: usize, c: u8) -> u64 {
        self.rows[w][c as usize]
    }
}

/// Char table: direct rows for ASCII, open-addressing hash for the rest.
/// Chars absent from the pattern map to 0.
pub(crate) struct PeqChars {
    words: usize,
    /// `ascii[c * words + w]`.
    ascii: Vec<u64>,
    /// Hash slots holding a char (`EMPTY` = free).
    keys: Vec<u32>,
    /// `vals[slot * words + w]`.
    vals: Vec<u64>,
    shift: u32,
}

/// Not a Unicode scalar value, so never a key.
const EMPTY: u32 = u32::MAX;

impl PeqChars {
    pub(crate) fn new(p: &[char]) -> Self {
        let words = p.len().div_ceil(64).max(1);
        let mut ascii = vec![0u64; 128 * words];
        let non_ascii = p.iter().filter(|&&c| !c.is_ascii()).count();
        let cap = (2 * non_ascii).next_power_of_two().max(2);
        let mut t = Self {
            words,
            ascii: Vec::new(),
            keys: vec![EMPTY; cap],
            vals: vec![0; cap * words],
            shift: 32 - cap.trailing_zeros(),
        };
        for (i, &c) in p.iter().enumerate() {
            let bit = 1u64 << (i % 64);
            if c.is_ascii() {
                ascii[c as usize * words + i / 64] |= bit;
            } else {
                let s = t.slot(c as u32);
                t.keys[s] = c as u32;
                t.vals[s * words + i / 64] |= bit;
            }
        }
        t.ascii = ascii;
        t
    }

    /// Slot holding `c`, or the free slot where it would go.
    #[inline(always)]
    fn slot(&self, c: u32) -> usize {
        let mask = self.keys.len() - 1;
        let mut s = (c.wrapping_mul(0x9E37_79B1) >> self.shift) as usize;
        loop {
            let k = self.keys[s];
            if k == c || k == EMPTY {
                return s;
            }
            s = (s + 1) & mask;
        }
    }
}

impl Peq<char> for PeqChars {
    #[inline(always)]
    fn get(&self, w: usize, c: char) -> u64 {
        if c.is_ascii() {
            self.ascii[c as usize * self.words + w]
        } else {
            let s = self.slot(c as u32);
            // Free slots hold all-zero rows.
            self.vals[s * self.words + w]
        }
    }
}
