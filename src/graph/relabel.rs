//! Vertex relabeling as BFS preprocessing.
//!
//! A [`Relabeled`] graph stores the permuted CSR plus `new_of_old`; run any BFS
//! on `graph` with `new_of_old[src]`, then [`Relabeled::to_original`] maps the
//! distances back (one gather, reported separately from the BFS).

use super::Csr;

#[derive(Clone, Debug)]
pub struct Relabeled {
    pub graph: Csr,
    pub new_of_old: Vec<u32>,
}

impl Relabeled {
    #[inline]
    pub fn source(&self, old: u32) -> u32 {
        self.new_of_old[old as usize]
    }

    /// `dist_old[v] = dist_new[new_of_old[v]]`.
    pub fn to_original(&self, dist_new: &[u32]) -> Vec<u32> {
        self.new_of_old.iter().map(|&nv| dist_new[nv as usize]).collect()
    }
}

/// Applies a permutation given as `order[new] = old`; every adjacency list is
/// sorted ascending in the new ids.
pub fn permute(g: &Csr, order: &[u32]) -> Relabeled {
    let n = g.n();
    assert_eq!(order.len(), n);
    let mut new_of_old = vec![0u32; n];
    for (new, &old) in order.iter().enumerate() {
        new_of_old[old as usize] = new as u32;
    }
    let mut offsets = Vec::with_capacity(n + 1);
    offsets.push(0u32);
    let mut targets = Vec::with_capacity(g.m());
    for &old in order {
        let start = targets.len();
        targets.extend(g.neighbors(old).iter().map(|&t| new_of_old[t as usize]));
        targets[start..].sort_unstable();
        offsets.push(targets.len() as u32);
    }
    Relabeled { graph: Csr::new(offsets, targets), new_of_old }
}

/// Degree-descending order (stable counting sort): hubs get the low ids, so
/// their adjacency lists and distance entries share cache lines, and sorted
/// neighbor lists start with the hubs the bottom-up step is likely to hit.
pub fn degree_order(g: &Csr) -> Vec<u32> {
    let n = g.n();
    let max_deg = (0..n as u32).map(|v| g.degree(v)).max().unwrap_or(0) as usize;
    let mut start = vec![0u32; max_deg + 2];
    for v in 0..n as u32 {
        start[max_deg - g.degree(v) as usize + 1] += 1;
    }
    for i in 0..=max_deg {
        start[i + 1] += start[i];
    }
    let mut order = vec![0u32; n];
    for v in 0..n as u32 {
        let k = max_deg - g.degree(v) as usize;
        order[start[k] as usize] = v;
        start[k] += 1;
    }
    order
}

/// BFS order (Cuthill–McKee without the reversal): components in order of
/// their highest-degree vertex, each traversed from that vertex. Vertices of
/// one BFS level become contiguous ids.
pub fn bfs_order(g: &Csr) -> Vec<u32> {
    let n = g.n();
    let mut seen = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for root in degree_order(g) {
        if seen[root as usize] {
            continue;
        }
        seen[root as usize] = true;
        let mut head = order.len();
        order.push(root);
        while head < order.len() {
            let u = order[head];
            head += 1;
            for &v in g.neighbors(u) {
                if !seen[v as usize] {
                    seen[v as usize] = true;
                    order.push(v);
                }
            }
        }
    }
    order
}

pub fn by_degree(g: &Csr) -> Relabeled {
    permute(g, &degree_order(g))
}

pub fn by_bfs(g: &Csr) -> Relabeled {
    permute(g, &bfs_order(g))
}

/// Keeps vertex ids but reorders every adjacency list by neighbor degree,
/// descending (ties by id). Bottom-up steps then probe hubs, the likeliest
/// frontier members, first. No distance remapping is needed.
pub fn hubs_first(g: &Csr) -> Csr {
    let mut targets = g.targets.clone();
    for v in 0..g.n() {
        let (a, b) = (g.offsets[v] as usize, g.offsets[v + 1] as usize);
        targets[a..b].sort_unstable_by_key(|&t| (std::cmp::Reverse(g.degree(t)), t));
    }
    Csr::new(g.offsets.clone(), targets)
}
