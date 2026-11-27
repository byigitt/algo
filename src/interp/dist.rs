//! Key distributions for tests and benches (deterministic, seeded).

use super::Key;
use crate::graph::generate::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dist {
    /// Uniform over the full key width.
    Uniform,
    /// Mean `2^(bits-1)`, sd `2^(bits-4)`, clamped.
    Normal,
    /// `2^(bits-16) * e^(2Z)` (paper: mu = 0, sigma = 2), clamped: heavy skew
    /// and many duplicates at the low end.
    LogNormal,
    /// 1024 clusters of width `2^(bits-14)` at uniform centres, cluster
    /// popularity Zipf(1.2): a step-shaped CDF.
    Zipf,
    /// Adversarial `x = 2^(bits * u)`, `u` uniform: sorted, `x_i ~ 2^(bits*i/n)`.
    Exp,
}

impl Dist {
    pub const ALL: [Dist; 5] = [Dist::Uniform, Dist::Normal, Dist::LogNormal, Dist::Zipf, Dist::Exp];

    pub fn name(self) -> &'static str {
        match self {
            Dist::Uniform => "uniform",
            Dist::Normal => "normal",
            Dist::LogNormal => "lognormal",
            Dist::Zipf => "zipf",
            Dist::Exp => "exp",
        }
    }
}

/// Seeded sampler for one distribution at one key width.
pub struct Sampler {
    dist: Dist,
    bits: u32,
    rng: Rng,
    /// Zipf: (cumulative probability, cluster start).
    clusters: Vec<(f64, u64)>,
}

const CLUSTERS: usize = 1024;

impl Sampler {
    pub fn new(dist: Dist, bits: u32, seed: u64) -> Self {
        assert!((16..=64).contains(&bits));
        // Cluster layout depends on the distribution, not the seed, so keys
        // and queries drawn with different seeds share it.
        let mut layout = Rng::new(0x5EED_C1A5);
        let mut clusters = Vec::new();
        if dist == Dist::Zipf {
            let total: f64 = (1..=CLUSTERS).map(|r| (r as f64).powf(-1.2)).sum();
            let mut acc = 0.0;
            for r in 1..=CLUSTERS {
                acc += (r as f64).powf(-1.2) / total;
                clusters.push((acc, layout.next_u64() >> (64 - bits)));
            }
        }
        Sampler { dist, bits, rng: Rng::new(seed), clusters }
    }

    fn max(&self) -> u64 {
        u64::MAX >> (64 - self.bits)
    }

    /// Uniform in `(0, 1]`.
    fn unit(&mut self) -> f64 {
        ((self.rng.next_u64() >> 11) + 1) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn gauss(&mut self) -> f64 {
        let (u1, u2) = (self.unit(), self.unit());
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }

    /// Float to key, clamped to `[0, max]`.
    fn clamp(&self, x: f64) -> u64 {
        // `as` saturates (and maps NaN to 0).
        (x as u64).min(self.max())
    }

    pub fn sample(&mut self) -> u64 {
        let bits = self.bits;
        match self.dist {
            Dist::Uniform => self.rng.next_u64() >> (64 - bits),
            Dist::Normal => {
                let z = self.gauss();
                self.clamp(2f64.powi(bits as i32 - 1) + 2f64.powi(bits as i32 - 4) * z)
            }
            Dist::LogNormal => {
                let z = self.gauss();
                self.clamp(2f64.powi(bits as i32 - 16) * (2.0 * z).exp())
            }
            Dist::Zipf => {
                let u = self.unit();
                let c = self.clusters.partition_point(|&(p, _)| p < u).min(CLUSTERS - 1);
                let width = 1u64 << (bits - 14);
                self.clusters[c].1.saturating_add(self.rng.below(width)).min(self.max())
            }
            Dist::Exp => {
                let u = self.unit();
                self.clamp((bits as f64 * u).exp2() - 1.0)
            }
        }
    }

    pub fn take<K: Key>(&mut self, n: usize) -> Vec<K> {
        (0..n).map(|_| K::from_u64(self.sample())).collect()
    }
}

/// `n` sorted keys of `dist` at `K`'s width.
pub fn sorted_keys<K: Key>(dist: Dist, n: usize, seed: u64) -> Vec<K> {
    let mut v = Sampler::new(dist, K::BITS, seed).take(n);
    v.sort_unstable();
    v
}
