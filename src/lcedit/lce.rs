//! Longest-common-extension oracles over a pair `(a, b)`:
//! `lce(i, j)` = length of the longest common prefix of `a[i..]` and `b[j..]`.

/// LCE oracle with a cost counter in the unit its bound talks about.
pub trait Lce {
    /// Longest common prefix of `a[i..]` and `b[j..]` (`i <= |a|`, `j <= |b|`).
    fn lce(&mut self, i: usize, j: usize) -> usize;
    /// Accumulated cost: bytes, words, hash comparisons, or RMQ queries.
    fn work(&self) -> u64;
}

/// Byte-at-a-time compare: `O(1 + ℓ)` per query.
pub struct DirectLce<'a> {
    a: &'a [u8],
    b: &'a [u8],
    steps: u64,
}

impl<'a> DirectLce<'a> {
    pub fn new(a: &'a [u8], b: &'a [u8]) -> Self {
        Self { a, b, steps: 0 }
    }
}

impl Lce for DirectLce<'_> {
    fn lce(&mut self, i: usize, j: usize) -> usize {
        let l = self.a[i..].iter().zip(&self.b[j..]).take_while(|(x, y)| x == y).count();
        self.steps += l as u64 + 1;
        l
    }
    fn work(&self) -> u64 {
        self.steps
    }
}

/// Word-packed compare, 8 bytes per step (`u64` xor + trailing zeros):
/// `O(1 + ℓ/8)` per query.
pub struct WordLce<'a> {
    a: &'a [u8],
    b: &'a [u8],
    words: u64,
}

impl<'a> WordLce<'a> {
    pub fn new(a: &'a [u8], b: &'a [u8]) -> Self {
        Self { a, b, words: 0 }
    }
}

#[inline(always)]
fn load(s: &[u8]) -> u64 {
    u64::from_le_bytes(s[..8].try_into().unwrap())
}

impl Lce for WordLce<'_> {
    fn lce(&mut self, i: usize, j: usize) -> usize {
        let (x, y) = (&self.a[i..], &self.b[j..]);
        let lim = x.len().min(y.len());
        let (x, y) = (&x[..lim], &y[..lim]);
        let mut l = 0;
        while l + 8 <= lim {
            self.words += 1;
            let d = load(&x[l..]) ^ load(&y[l..]);
            if d != 0 {
                return l + (d.trailing_zeros() / 8) as usize;
            }
            l += 8;
        }
        self.words += 1;
        l + x[l..].iter().zip(&y[l..]).take_while(|(p, q)| p == q).count()
    }
    fn work(&self) -> u64 {
        self.words
    }
}

const P: u64 = (1 << 61) - 1;

#[inline(always)]
fn mulmod(x: u64, y: u64) -> u64 {
    let t = x as u128 * y as u128;
    let r = (t as u64 & P) + (t >> 61) as u64;
    if r >= P { r - P } else { r }
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Karp–Rabin LCE: polynomial prefix hashes mod `2^61 − 1` with a base drawn
/// from `seed`, then exponential + binary search: `O(log ℓ)` hash compares
/// per query after `O(n + m)` build. Monte Carlo: two distinct strings of
/// length `L` collide with probability `≤ L / (2^61 − 1)` over the base, so
/// a query errs (overestimates ℓ) with probability `≤ 2 log₂(ℓ+1) · L / p`.
pub struct KarpRabinLce {
    ha: Vec<u64>,
    hb: Vec<u64>,
    pw: Vec<u64>,
    compares: u64,
}

fn prefix_hashes(s: &[u8], base: u64) -> Vec<u64> {
    let mut h = Vec::with_capacity(s.len() + 1);
    let mut acc = 0;
    h.push(0);
    for &c in s {
        acc = mulmod(acc, base) + c as u64 + 1;
        if acc >= P {
            acc -= P;
        }
        h.push(acc);
    }
    h
}

impl KarpRabinLce {
    pub fn new(a: &[u8], b: &[u8], seed: u64) -> Self {
        let base = 256 + splitmix(seed) % (P - 512);
        let mut pw = Vec::with_capacity(a.len().max(b.len()) + 1);
        let mut x = 1;
        for _ in 0..=a.len().max(b.len()) {
            pw.push(x);
            x = mulmod(x, base);
        }
        Self { ha: prefix_hashes(a, base), hb: prefix_hashes(b, base), pw, compares: 0 }
    }

    #[inline(always)]
    fn sub(h: &[u64], pw: &[u64], i: usize, l: usize) -> u64 {
        let x = h[i + l] + P - mulmod(h[i], pw[l]);
        if x >= P { x - P } else { x }
    }

    #[inline(always)]
    fn eq(&mut self, i: usize, j: usize, l: usize) -> bool {
        self.compares += 1;
        Self::sub(&self.ha, &self.pw, i, l) == Self::sub(&self.hb, &self.pw, j, l)
    }
}

impl Lce for KarpRabinLce {
    fn lce(&mut self, i: usize, j: usize) -> usize {
        let lim = (self.ha.len() - 1 - i).min(self.hb.len() - 1 - j);
        if lim == 0 || !self.eq(i, j, 1) {
            return 0;
        }
        // Invariant: prefix of length `lo` equal, of length `hi` unequal (or hi = lim + 1).
        let mut lo = 1;
        let mut hi = lim + 1;
        let mut step = 2;
        while step <= lim {
            if self.eq(i, j, step) {
                lo = step;
                step *= 2;
            } else {
                hi = step;
                break;
            }
        }
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if self.eq(i, j, mid) { lo = mid } else { hi = mid }
        }
        lo
    }
    fn work(&self) -> u64 {
        self.compares
    }
}

/// Default [`HybridLce`] budget: slide words per input character before the
/// suffix array is built (≈ SA-IS build cost / word-step cost on Apple M4).
pub const HYBRID_WORDS_PER_CHAR: u64 = 128;

/// Word-packed LCE until `budget` slide words (words beyond the first of
/// each query, i.e. `≈ S/8`) have been spent, then a suffix-array oracle
/// ([`super::SaLce`]) for the remaining queries (ski rental). The first word
/// of a query is not charged: both oracles pay `O(1)` per query anyway. With
/// `budget = Θ(n + m)`, Landau–Vishkin over this oracle runs in
/// `O(k² + min(S/8, n + m))` where `S` is the total slide length.
pub struct HybridLce<'a> {
    word: WordLce<'a>,
    calls: u64,
    sa: Option<super::SaLce>,
    budget: u64,
}

impl<'a> HybridLce<'a> {
    pub fn new(a: &'a [u8], b: &'a [u8], budget: u64) -> Self {
        Self { word: WordLce::new(a, b), calls: 0, sa: None, budget }
    }

    /// Budget `HYBRID_WORDS_PER_CHAR · (|a| + |b|)`.
    pub fn with_default_budget(a: &'a [u8], b: &'a [u8]) -> Self {
        Self::new(a, b, HYBRID_WORDS_PER_CHAR * (a.len() + b.len()) as u64)
    }

    /// Whether the suffix array has been built.
    pub fn switched(&self) -> bool {
        self.sa.is_some()
    }
}

impl Lce for HybridLce<'_> {
    #[inline]
    fn lce(&mut self, i: usize, j: usize) -> usize {
        if let Some(sa) = &mut self.sa {
            return sa.lce(i, j);
        }
        let l = self.word.lce(i, j);
        self.calls += 1;
        if self.word.words - self.calls > self.budget {
            self.sa = Some(super::SaLce::new(self.word.a, self.word.b));
        }
        l
    }
    /// Word steps plus RMQ queries.
    fn work(&self) -> u64 {
        self.word.words + self.sa.as_ref().map_or(0, |s| s.work())
    }
}
