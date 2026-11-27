//! HyperLogLog distinct-count sketches over 64-bit hashes, precision
//! `p` in `4..=18` (`m = 2^p` registers).
//!
//! Register `j` is the top `p` bits of the hash; the rank is the 1-based
//! position of the first one bit in the remaining `64 - p` bits, capped at
//! `65 - p`. All sketches here hold exactly the same register values for the
//! same input, so every estimate is bit-identical: estimates are computed from
//! the register histogram by one shared function.
//!
//! - [`RefHll`]: one `u8` per register (reference model).
//! - [`Dense6`]: 6-bit packed registers (the Redis layout), branch-free get/set.
//! - [`Hlll`]: HyperLogLogLog (Karppa & Pagh, KDD'22): `K`-bit offsets from a
//!   base value plus a sorted list of exceptions for registers outside
//!   `[base, base + 2^K)`, with the base chosen to minimise the exception count.
//!   Inserts whose rank cannot raise any register (`rank <= min register`) are
//!   skipped without touching memory.
//!
//! [`estimate`] is Ertl's improved raw estimator (arXiv 1702.01284, Alg. 6);
//! [`estimate_classic`] is the original HyperLogLog estimator with the
//! linear-counting small-range correction.

mod dense6;
mod hlll;
mod reference;

pub use dense6::Dense6;
pub use hlll::{Hlll, Hlll3, Hlll4};
pub use reference::RefHll;

#[cfg(test)]
mod tests;

/// Register-value histogram: `h[k]` = number of registers equal to `k`.
/// Register values never exceed `65 - 4 = 61`.
pub type Histogram = [u32; 64];

/// Smallest and largest supported precision.
pub const MIN_P: u8 = 4;
pub const MAX_P: u8 = 18;

/// Common interface of the sketches (used by tests and benchmarks).
pub trait Sketch: Clone {
    /// Empty sketch with `2^p` registers. Panics unless `4 <= p <= 18`.
    fn new(p: u8) -> Self;
    fn precision(&self) -> u8;
    /// Adds an already-hashed item.
    fn insert_hash(&mut self, h: u64);
    /// Adds many already-hashed items; equivalent to calling
    /// [`Sketch::insert_hash`] on each in order.
    fn insert_hashes(&mut self, hs: &[u64]) {
        for &h in hs {
            self.insert_hash(h);
        }
    }
    /// Adds an item, hashed with [`mix64`].
    #[inline]
    fn insert(&mut self, x: u64) {
        self.insert_hash(mix64(x));
    }
    /// Register-wise maximum with `other` (same precision).
    fn merge(&mut self, other: &Self);
    fn histogram(&self) -> Histogram;
    /// All register values, one byte each.
    fn registers(&self) -> Vec<u8>;
    /// Bytes owned by the sketch: inline struct plus heap capacity.
    fn bytes(&self) -> usize;
    /// Ertl's improved estimator.
    fn estimate(&self) -> f64 {
        estimate(&self.histogram(), self.precision())
    }
    /// Classic HyperLogLog estimator with small-range correction.
    fn estimate_classic(&self) -> f64 {
        estimate_classic(&self.histogram(), self.precision())
    }
}

/// Bijective 64-bit mixer (MurmurHash3 `fmix64`): distinct inputs give
/// distinct hashes.
#[inline]
pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// Register index of hash `h`.
#[inline(always)]
pub fn index(h: u64, p: u8) -> usize {
    (h >> (64 - p)) as usize
}

/// Rank of hash `h`: in `1..=65 - p`.
#[inline(always)]
pub fn rank(h: u64, p: u8) -> u8 {
    // The sentinel bit caps the leading-zero count at 64 - p.
    (((h << p) | (1 << (p - 1))).leading_zeros() + 1) as u8
}

#[inline]
fn check_p(p: u8) {
    assert!((MIN_P..=MAX_P).contains(&p), "precision {p} outside 4..=18");
}

/// `2^-k` exactly.
#[inline]
fn pow2_neg(k: usize) -> f64 {
    f64::from_bits((1023 - k as u64) << 52)
}

/// Ertl's improved raw estimator (no empirical bias correction needed).
pub fn estimate(c: &Histogram, p: u8) -> f64 {
    let m = (1u64 << p) as f64;
    let q = 64 - p as usize;
    let mut z = m * tau(1.0 - c[q + 1] as f64 / m);
    for k in (1..=q).rev() {
        z = 0.5 * (z + c[k] as f64);
    }
    z += m * sigma(c[0] as f64 / m);
    // alpha_inf = 1 / (2 ln 2)
    0.5 / std::f64::consts::LN_2 * m * m / z
}

fn sigma(mut x: f64) -> f64 {
    if x == 1.0 {
        return f64::INFINITY;
    }
    let mut y = 1.0;
    let mut z = x;
    loop {
        x *= x;
        let old = z;
        z += x * y;
        y += y;
        if old == z {
            return z;
        }
    }
}

fn tau(mut x: f64) -> f64 {
    if x == 0.0 || x == 1.0 {
        return 0.0;
    }
    let mut y = 1.0;
    let mut z = 1.0 - x;
    loop {
        x = x.sqrt();
        let old = z;
        y *= 0.5;
        z -= (1.0 - x) * (1.0 - x) * y;
        if old == z {
            return z / 3.0;
        }
    }
}

/// Classic HyperLogLog estimate (Flajolet et al.) with linear counting
/// below `2.5 m`. No large-range correction: hashes are 64-bit.
pub fn estimate_classic(c: &Histogram, p: u8) -> f64 {
    let m = (1u64 << p) as f64;
    let alpha = match p {
        4 => 0.673,
        5 => 0.697,
        6 => 0.709,
        _ => 0.7213 / (1.0 + 1.079 / m),
    };
    let s: f64 = c.iter().enumerate().map(|(k, &n)| n as f64 * pow2_neg(k)).sum();
    let e = alpha * m * m / s;
    if e <= 2.5 * m && c[0] > 0 { m * (m / c[0] as f64).ln() } else { e }
}

/// Software prefetch of the cache line holding `*p`. Never faults.
#[inline(always)]
fn prefetch<T>(p: *const T) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm` is a hint: no architectural side effects, cannot fault.
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `prefetcht0` is a hint: no architectural side effects, cannot fault.
    unsafe {
        core::arch::asm!("prefetcht0 [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}

/// SWAR field-wise unsigned maximum of `a` and `b`, fields of `k` bits whose
/// top bits are `hi` (one bit per field; bits outside fields must be 0 in
/// both inputs or are ignored by the caller).
#[inline(always)]
fn swar_max(a: u64, b: u64, hi: u64, k: u32) -> u64 {
    let mask = swar_ge(a, b, hi, k);
    (a & mask) | (b & !mask)
}

/// All-ones in each field where `a >= b` (unsigned), zero elsewhere.
#[inline(always)]
fn swar_ge(a: u64, b: u64, hi: u64, k: u32) -> u64 {
    // Low k-1 bits compare without cross-field borrow: field (a|h) >= h > b_low.
    let t = (a | hi).wrapping_sub(b & !hi);
    let ge = ((a & !b) | (!(a ^ b) & t)) & hi;
    // Spread each top bit over its field (fields do not overlap).
    (ge >> (k - 1)).wrapping_mul((1u64 << k) - 1)
}

/// Field-wise `a - b` modulo `2^k`, no borrow across fields (bits outside
/// fields must be 0 in both inputs).
#[inline(always)]
fn swar_sub(a: u64, b: u64, hi: u64) -> u64 {
    ((a | hi).wrapping_sub(b & !hi)) ^ ((a ^ !b) & hi)
}
