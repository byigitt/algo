//! Single-source BFS hop distances on undirected graphs stored as CSR.
//!
//! Every BFS returns `Vec<u32>` indexed by vertex: the hop distance from the
//! source, or [`UNREACHED`] (`u32::MAX`) for vertices in other components.
//!
//! - [`bfs::bfs_vecdeque`] / [`bfs::bfs_queue`]: textbook top-down baselines.
//! - [`bfs::bfs_bitset`]: top-down with a bitset visited set.
//! - [`bfs::bfs_direction_optimizing`]: Beamer et al. (SC'12) hybrid.
//! - [`relabel`]: locality-improving vertex relabelings (preprocessing).
//! - [`generate`]: RMAT/Kronecker, Erdős–Rényi and 2D-grid generators.

pub mod bfs;
pub mod generate;
pub mod relabel;
#[cfg(test)]
mod tests;

/// Distance of a vertex the BFS never reached.
pub const UNREACHED: u32 = u32::MAX;

/// Compressed sparse row adjacency with `u32` offsets and targets.
///
/// Undirected graphs store each edge in both directions, so `m()` counts arcs
/// (twice the number of undirected edges; a self-loop appears twice in its
/// own list). Multi-edges are kept.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Csr {
    offsets: Vec<u32>,
    targets: Vec<u32>,
    max_degree: u32,
}

impl Csr {
    fn new(offsets: Vec<u32>, targets: Vec<u32>) -> Self {
        let max_degree = offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        Csr { offsets, targets, max_degree }
    }

    /// Largest vertex degree (0 for an edgeless graph).
    #[inline]
    pub fn max_degree(&self) -> u32 {
        self.max_degree
    }
}

impl Csr {
    /// Builds a symmetric CSR from undirected edges by counting sort.
    /// Neighbor order inside a list follows the edge order.
    ///
    /// # Panics
    /// If an endpoint is `>= n`, `n >= u32::MAX`, or there are `>= 2^32` arcs.
    pub fn from_undirected_edges(n: usize, edges: &[(u32, u32)]) -> Self {
        assert!(n < u32::MAX as usize, "too many vertices for u32 ids");
        let arcs = edges.len() * 2;
        assert!(arcs <= u32::MAX as usize, "too many arcs for u32 offsets");
        let mut offsets = vec![0u32; n + 1];
        for &(u, v) in edges {
            assert!((u as usize) < n && (v as usize) < n, "edge endpoint out of range");
            offsets[u as usize + 1] += 1;
            offsets[v as usize + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut cursor: Vec<u32> = offsets[..n].to_vec();
        let mut targets = vec![0u32; arcs];
        for &(u, v) in edges {
            targets[cursor[u as usize] as usize] = v;
            cursor[u as usize] += 1;
            targets[cursor[v as usize] as usize] = u;
            cursor[v as usize] += 1;
        }
        Csr::new(offsets, targets)
    }

    /// Assembles a CSR from raw parts (`offsets.len() == n + 1`, monotone,
    /// last offset equal to `targets.len()`, every target `< n`).
    pub fn from_parts(offsets: Vec<u32>, targets: Vec<u32>) -> Self {
        assert!(!offsets.is_empty() && offsets[0] == 0);
        assert_eq!(*offsets.last().unwrap() as usize, targets.len());
        assert!(offsets.windows(2).all(|w| w[0] <= w[1]));
        let n = offsets.len() - 1;
        assert!(targets.iter().all(|&t| (t as usize) < n));
        Csr::new(offsets, targets)
    }

    /// Number of vertices.
    #[inline]
    pub fn n(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Number of arcs (sum of degrees).
    #[inline]
    pub fn m(&self) -> usize {
        self.targets.len()
    }

    #[inline]
    pub fn degree(&self, v: u32) -> u32 {
        self.offsets[v as usize + 1] - self.offsets[v as usize]
    }

    #[inline]
    pub fn neighbors(&self, v: u32) -> &[u32] {
        let v = v as usize;
        &self.targets[self.offsets[v] as usize..self.offsets[v + 1] as usize]
    }

    #[inline]
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    #[inline]
    pub fn targets(&self) -> &[u32] {
        &self.targets
    }

    /// Sorts every adjacency list ascending (after degree relabeling this puts
    /// high-degree neighbors first, which shortens bottom-up parent searches).
    pub fn sort_neighbors(&mut self) {
        for v in 0..self.n() {
            let (a, b) = (self.offsets[v] as usize, self.offsets[v + 1] as usize);
            self.targets[a..b].sort_unstable();
        }
    }

    /// Graph500-style traversed-edge count for a BFS result: undirected edges
    /// (arcs / 2) incident to reached vertices.
    pub fn traversed_edges(&self, dist: &[u32]) -> u64 {
        let arcs: u64 = (0..self.n() as u32)
            .filter(|&v| dist[v as usize] != UNREACHED)
            .map(|v| self.degree(v) as u64)
            .sum();
        arcs / 2
    }
}
