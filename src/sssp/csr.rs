/// Directed, compressed sparse row graph. The three arrays use 8 bytes per
/// edge and 4 bytes per offset (one offset per vertex plus a sentinel).
#[derive(Debug)]
pub struct Csr {
    offsets: Vec<u32>,
    targets: Vec<u32>,
    weights: Vec<u32>,
    max_weight: u32,
}

impl Csr {
    /// Builds the CSR in O(vertices + edges) by counting outgoing edges.
    /// Parallel edges, self-loops, and the input order within each row are preserved.
    pub fn from_edges(vertices: u32, edges: &[(u32, u32, u32)]) -> Self {
        let end = u32::try_from(edges.len()).expect("CSR requires at most u32::MAX edges");
        let mut offsets = vec![0u32; vertices as usize + 1];
        let mut max_weight = 0;
        for &(from, to, weight) in edges {
            assert!(
                from < vertices && to < vertices,
                "edge endpoint outside graph"
            );
            offsets[from as usize + 1] += 1;
            max_weight = max_weight.max(weight);
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut targets = vec![0; edges.len()];
        let mut weights = vec![0; edges.len()];
        for &(from, to, weight) in edges {
            let cursor = &mut offsets[from as usize];
            targets[*cursor as usize] = to;
            weights[*cursor as usize] = weight;
            *cursor += 1;
        }
        offsets.rotate_right(1);
        offsets[0] = 0;
        debug_assert_eq!(offsets.last(), Some(&end));
        Self {
            offsets,
            targets,
            weights,
            max_weight,
        }
    }

    pub fn node_count(&self) -> usize {
        self.offsets.len() - 1
    }
    pub fn edge_count(&self) -> usize {
        self.targets.len()
    }
    pub fn max_weight(&self) -> u32 {
        self.max_weight
    }

    #[inline]
    pub fn neighbors(&self, vertex: u32) -> impl Iterator<Item = (u32, u32)> + '_ {
        let i = vertex as usize;
        let row = self.offsets[i] as usize..self.offsets[i + 1] as usize;
        self.targets[row.clone()]
            .iter()
            .copied()
            .zip(self.weights[row].iter().copied())
    }
}
