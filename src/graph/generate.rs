//! Deterministic graph generators (own PRNG so the library has no deps).

use super::Csr;

/// wyrand: tiny, fast 64-bit PRNG; plenty for workload generation.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0xA076_1D64_78BD_642F);
        let t = (self.0 as u128).wrapping_mul((self.0 ^ 0xE703_7ED1_A0B4_28DB) as u128);
        (t >> 64) as u64 ^ t as u64
    }

    /// Uniform in `0..bound` (Lemire multiply-shift; bias < bound/2^64).
    #[inline]
    pub fn below(&mut self, bound: u64) -> u64 {
        ((self.next_u64() as u128 * bound as u128) >> 64) as u64
    }
}

/// Graph500 RMAT/Kronecker graph: `2^scale` vertices, `edgefactor * 2^scale`
/// undirected edges, quadrant probabilities `a, b, c` (d = 1 - a - b - c).
/// Vertex ids are randomly permuted as in the Graph500 reference generator,
/// so hubs are not clustered at low ids. Self-loops and multi-edges are kept.
pub fn rmat_edges(scale: u32, edgefactor: usize, a: f64, b: f64, c: f64, seed: u64) -> Vec<(u32, u32)> {
    assert!(scale < 32);
    let n = 1usize << scale;
    let m = edgefactor * n;
    let mut rng = Rng::new(seed);
    // 32-bit thresholds: two quadrant decisions per 64-bit draw.
    let t_a = (a * 4294967296.0) as u64;
    let t_ab = ((a + b) * 4294967296.0) as u64;
    let t_abc = ((a + b + c) * 4294967296.0) as u64;
    let mut edges = Vec::with_capacity(m);
    for _ in 0..m {
        let (mut u, mut v) = (0u32, 0u32);
        let mut bit = 0;
        while bit < scale {
            let r = rng.next_u64();
            for half in [r & 0xFFFF_FFFF, r >> 32] {
                if bit == scale {
                    break;
                }
                let (du, dv) = if half < t_a {
                    (0, 0)
                } else if half < t_ab {
                    (0, 1)
                } else if half < t_abc {
                    (1, 0)
                } else {
                    (1, 1)
                };
                u |= du << bit;
                v |= dv << bit;
                bit += 1;
            }
        }
        edges.push((u, v));
    }
    let perm = random_permutation(n, &mut rng);
    for e in &mut edges {
        *e = (perm[e.0 as usize], perm[e.1 as usize]);
    }
    edges
}

/// Graph500 defaults: a = .57, b = c = .19.
pub fn graph500(scale: u32, edgefactor: usize, seed: u64) -> Csr {
    let edges = rmat_edges(scale, edgefactor, 0.57, 0.19, 0.19, seed);
    Csr::from_undirected_edges(1 << scale, &edges)
}

/// G(n, m) with replacement: `m` uniformly random endpoint pairs
/// (self-loops and multi-edges possible). Average degree = 2m / n.
pub fn erdos_renyi_edges(n: usize, m: usize, seed: u64) -> Vec<(u32, u32)> {
    let mut rng = Rng::new(seed);
    (0..m)
        .map(|_| (rng.below(n as u64) as u32, rng.below(n as u64) as u32))
        .collect()
}

pub fn erdos_renyi(n: usize, m: usize, seed: u64) -> Csr {
    Csr::from_undirected_edges(n, &erdos_renyi_edges(n, m, seed))
}

/// `rows x cols` 4-neighbor grid, row-major ids.
pub fn grid_edges(rows: usize, cols: usize) -> Vec<(u32, u32)> {
    let mut edges = Vec::with_capacity(2 * rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let v = (r * cols + c) as u32;
            if c + 1 < cols {
                edges.push((v, v + 1));
            }
            if r + 1 < rows {
                edges.push((v, v + cols as u32));
            }
        }
    }
    edges
}

pub fn grid(rows: usize, cols: usize) -> Csr {
    Csr::from_undirected_edges(rows * cols, &grid_edges(rows, cols))
}

/// Fisher–Yates permutation of `0..n`.
pub fn random_permutation(n: usize, rng: &mut Rng) -> Vec<u32> {
    let mut p: Vec<u32> = (0..n as u32).collect();
    for i in (1..n).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        p.swap(i, j);
    }
    p
}
