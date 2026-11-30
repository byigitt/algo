//! Iterative Pearce SCC on a directed compressed sparse row graph.
//! Components are numbered sink-first. For the same node and edge insertions,
//! both levels of iteration match petgraph 0.8.3's `tarjan_scc` on a `DiGraph`.

const NONROOT: u32 = 1 << 31;

/// Dense vertex IDs start at zero. Parallel edges and self-loops are retained.
pub struct Csr {
    offsets: Vec<u32>,
    targets: Vec<u32>,
}

impl Csr {
    /// Builds rows in reverse insertion order, as in petgraph's directed Graph.
    ///
    /// Panics for invalid endpoints, more than 2³¹ vertices or more than
    /// `u32::MAX` edges.
    pub fn from_edges(vertices: u32, edges: &[(u32, u32)]) -> Self {
        assert!(vertices <= NONROOT, "vertex ID needs 31 bits");
        let m = u32::try_from(edges.len()).expect("edge count exceeds u32");
        let mut offsets = vec![0u32; vertices as usize + 1];
        for &(source, target) in edges {
            assert!(source < vertices && target < vertices, "invalid endpoint");
            offsets[source as usize] += 1;
        }
        let mut end = 0;
        for count in &mut offsets {
            end += *count;
            *count = end;
        }
        // Consume row ends backwards. What remains are exactly the row starts.
        let mut targets = vec![0; m as usize];
        for &(source, target) in edges {
            let cursor = &mut offsets[source as usize];
            *cursor -= 1;
            targets[*cursor as usize] = target;
        }
        Self { offsets, targets }
    }

    /// Computes both ordered member lists and the lookup table in one traversal.
    pub fn components(&self) -> Components {
        let mut ends = Vec::new();
        let mut members = Vec::with_capacity(self.offsets.len() - 1);
        let ids = self.visit(|component| {
            members.extend_from_slice(component);
            ends.push(members.len() as u32);
        });
        Components { ids, members, ends }
    }

    /// Computes only the per-vertex lookup table.
    pub fn component_ids(&self) -> ComponentIds {
        self.visit(|_| {})
    }

    fn visit(&self, mut emit: impl FnMut(&[u32])) -> ComponentIds {
        let n = self.offsets.len() - 1;
        let mut ranks = vec![0; n];
        let mut dfs: Vec<(u32, u32)> = Vec::new();
        let mut pending = Vec::<u32>::new();
        let mut next_rank = 1;
        let mut label = u32::MAX;
        for start in 0..n as u32 {
            if ranks[start as usize] != 0 {
                continue;
            }
            let mut vertex = start;
            let mut cursor = self.offsets[start as usize];
            ranks[start as usize] = next_rank;
            next_rank += 1;
            'visit: loop {
                // The high vertex bit stores Pearce's frame-local root flag.
                let v = (vertex & !NONROOT) as usize;
                let end = self.offsets[v + 1] as usize;
                for &w in &self.targets[cursor as usize..end] {
                    cursor += 1;
                    let rank = ranks[w as usize];
                    if rank == 0 {
                        dfs.push((vertex, cursor));
                        vertex = w;
                        cursor = self.offsets[w as usize];
                        ranks[w as usize] = next_rank;
                        next_rank += 1;
                        continue 'visit;
                    }
                    if rank < ranks[v] {
                        ranks[v] = rank;
                        vertex |= NONROOT;
                    }
                }

                if vertex & NONROOT == 0 {
                    let root_rank = ranks[v];
                    let mut first = pending.len();
                    while first > 0 {
                        let w = pending[first - 1] as usize;
                        if ranks[w] < root_rank {
                            break;
                        }
                        ranks[w] = label;
                        first -= 1;
                    }
                    ranks[v] = label;
                    label -= 1;
                    pending.push(v as u32);
                    emit(&pending[first..]);
                    next_rank -= (pending.len() - first) as u32;
                    pending.truncate(first);
                } else {
                    pending.push(v as u32);
                }

                let Some((parent, resume)) = dfs.pop() else {
                    break;
                };
                vertex = parent;
                cursor = resume;
                let p = (parent & !NONROOT) as usize;
                if ranks[v] < ranks[p] {
                    ranks[p] = ranks[v];
                    vertex |= NONROOT;
                }
            }
        }
        ComponentIds { ranks }
    }
}

/// Completed ranks reused as a lookup table, with zero denoting the first
/// emitted component in the public numbering.
pub struct ComponentIds {
    ranks: Vec<u32>,
}

impl ComponentIds {
    /// Returns the component's position in sink-first order. Panics for an invalid vertex.
    pub fn component_id(&self, vertex: u32) -> u32 {
        u32::MAX - self.ranks[vertex as usize]
    }
}

/// Packed member lists, one cumulative end per component and a lookup table.
pub struct Components {
    ids: ComponentIds,
    members: Vec<u32>,
    ends: Vec<u32>,
}

impl Components {
    /// Iterates over component members in emission order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &[u32]> {
        let mut start = 0;
        self.ends.iter().map(move |&end| {
            let members = &self.members[start..end as usize];
            start = end as usize;
            members
        })
    }

    /// Returns the index of the member list containing this vertex.
    pub fn component_id(&self, vertex: u32) -> u32 {
        self.ids.component_id(vertex)
    }
}

#[cfg(test)]
mod tests;
