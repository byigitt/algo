//! Single-entry dominator trees for dense, zero-based vertex IDs.
//! All traversals and path compression use heap storage.

/// Outgoing and incoming compressed sparse rows. Each row retains insertion order.
pub struct Csr {
    outgoing: Rows,
    incoming: Rows,
}

struct Rows {
    offsets: Vec<u32>,
    nodes: Vec<u32>,
}

impl Rows {
    fn row(&self, v: u32) -> &[u32] {
        let i = v as usize;
        &self.nodes[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }
}

impl Csr {
    /// Builds both directions from a multigraph, retaining isolated vertices.
    pub fn from_edges(vertices: u32, edges: &[(u32, u32)]) -> Self {
        Self::from_edge_iter(vertices, edges.iter().copied())
    }

    /// Reads the same edge sequence twice. A cloned iterator must restart at
    /// the same position. Panics on invalid endpoints or more than u32::MAX edges.
    pub fn from_edge_iter(vertices: u32, edges: impl Iterator<Item = (u32, u32)> + Clone) -> Self {
        let mut outgoing = vec![0u32; vertices as usize + 1];
        let mut incoming = outgoing.clone();
        for (u, v) in edges.clone() {
            assert!(u < vertices && v < vertices, "invalid endpoint");
            outgoing[u as usize + 1] = outgoing[u as usize + 1]
                .checked_add(1)
                .expect("too many edges");
            incoming[v as usize + 1] = incoming[v as usize + 1]
                .checked_add(1)
                .expect("too many edges");
        }
        fn allocate(mut offsets: Vec<u32>) -> Rows {
            let mut end = 0u32;
            for count in &mut offsets[1..] {
                let start = end;
                end = end.checked_add(*count).expect("too many edges");
                *count = start;
            }
            Rows {
                offsets,
                nodes: vec![0; end as usize],
            }
        }
        let mut outgoing = allocate(outgoing);
        let mut incoming = allocate(incoming);
        for (u, v) in edges {
            // Slot i+1 starts at the row start and finishes at its end.
            let out = &mut outgoing.offsets[u as usize + 1];
            outgoing.nodes[*out as usize] = v;
            *out += 1;
            let inc = &mut incoming.offsets[v as usize + 1];
            incoming.nodes[*inc as usize] = u;
            *inc += 1;
        }
        Self { outgoing, incoming }
    }

    /// SEMI-NCA with simple linking and path compression. Panics for an invalid root.
    pub fn semi_nca(&self, root: u32) -> Dominators {
        self.compute::<true, false>(root)
    }

    /// Lengauer–Tarjan with simple linking and path compression.
    pub fn lengauer_tarjan(&self, root: u32) -> Dominators {
        self.compute::<false, false>(root)
    }

    /// Lengauer–Tarjan with balanced linking and path compression.
    pub fn lengauer_tarjan_balanced(&self, root: u32) -> Dominators {
        self.compute::<false, true>(root)
    }

    fn preorder(&self, root: u32) -> Preorder {
        let n = self.outgoing.offsets.len() - 1;
        assert!((root as usize) < n, "invalid root");
        let mut number = vec![0; n];
        let mut vertex = vec![root, root];
        let mut parent = vec![0, 0];
        let mut stack = vec![(root, self.outgoing.offsets[root as usize])];
        number[root as usize] = 1;
        while let Some((node, cursor)) = stack.last_mut() {
            if *cursor == self.outgoing.offsets[*node as usize + 1] {
                stack.pop();
                continue;
            }
            let child = self.outgoing.nodes[*cursor as usize];
            *cursor += 1;
            if number[child as usize] == 0 {
                number[child as usize] = vertex.len() as u32;
                parent.push(number[*node as usize]);
                vertex.push(child);
                stack.push((child, self.outgoing.offsets[child as usize]));
            }
        }
        Preorder {
            number,
            vertex,
            parent,
        }
    }

    fn compute<const NCA: bool, const BALANCED: bool>(&self, root: u32) -> Dominators {
        let Preorder {
            mut number,
            vertex,
            mut parent,
        } = self.preorder(root);
        let len = vertex.len();
        let mut semi: Vec<u32> = (0..len).map(|v| v as u32).collect();
        let mut forest = Forest::new(&semi, BALANCED);
        let mut buckets = if NCA { Vec::new() } else { vec![0; len] };
        let mut idom = if NCA { Vec::new() } else { vec![0; len] };

        for w in (2..len).rev() {
            let p = parent[w];
            let mut best = p; // the DFS tree edge is always a candidate
            for &pred in self.incoming.row(vertex[w]) {
                let v = number[pred as usize];
                if v > w as u32 {
                    let label = forest.eval::<BALANCED>(v, &semi);
                    best = best.min(semi[label as usize]);
                } else if v != 0 {
                    best = best.min(v);
                }
            }
            semi[w] = best;
            forest.link::<BALANCED>(p, w as u32, &semi);
            if !NCA {
                // Until a bucket is drained, idom doubles as its linked list.
                if best == p {
                    idom[w] = p;
                } else {
                    idom[w] = buckets[best as usize];
                    buckets[best as usize] = w as u32;
                }
                let mut v = std::mem::take(&mut buckets[p as usize]);
                while v != 0 {
                    let y = forest.eval::<BALANCED>(v, &semi);
                    let next = idom[v as usize];
                    idom[v as usize] = if semi[y as usize] < p { y } else { p };
                    v = next;
                }
            }
        }
        if NCA {
            // Overwrite DFS parents in preorder. Every step after the first
            // follows a final immediate dominator (GTW, Lemma 3).
            for w in 2..len {
                let mut v = parent[w];
                while v > semi[w] {
                    v = parent[v as usize];
                }
                parent[w] = v;
            }
            idom = parent;
        } else {
            for w in 2..len {
                if idom[w] != semi[w] {
                    idom[w] = idom[idom[w] as usize];
                }
            }
        }
        // Reuse the node-to-preorder map as the returned node-to-idom map.
        idom[1] = 1;
        for w in 1..len {
            number[vertex[w] as usize] = vertex[idom[w] as usize] + 1;
        }
        Dominators {
            root,
            parents: number,
        }
    }
}

struct Preorder {
    number: Vec<u32>,
    vertex: Vec<u32>,
    parent: Vec<u32>,
}

struct Forest {
    ancestor: Vec<u32>,
    label: Vec<u32>,
    path: Vec<u32>,
    size: Vec<u32>,
    child: Vec<u32>,
}

impl Forest {
    fn new(labels: &[u32], balanced: bool) -> Self {
        let len = labels.len();
        let mut size = if balanced { vec![1; len] } else { Vec::new() };
        if balanced {
            size[0] = 0;
        }
        Self {
            ancestor: vec![0; len],
            label: labels.to_vec(),
            path: Vec::new(),
            size,
            child: if balanced { vec![0; len] } else { Vec::new() },
        }
    }

    fn eval<const BALANCED: bool>(&mut self, v: u32, semi: &[u32]) -> u32 {
        let mut x = v;
        while self.ancestor[self.ancestor[x as usize] as usize] != 0 {
            self.path.push(x);
            x = self.ancestor[x as usize];
        }
        while let Some(x) = self.path.pop() {
            let a = self.ancestor[x as usize] as usize;
            if semi[self.label[a] as usize] < semi[self.label[x as usize] as usize] {
                self.label[x as usize] = self.label[a];
            }
            self.ancestor[x as usize] = self.ancestor[a];
        }
        let label = self.label[v as usize];
        let a = self.ancestor[v as usize];
        if BALANCED && a != 0 && semi[self.label[a as usize] as usize] < semi[label as usize] {
            self.label[a as usize]
        } else {
            label
        }
    }

    fn link<const BALANCED: bool>(&mut self, p: u32, w: u32, semi: &[u32]) {
        if !BALANCED {
            self.ancestor[w as usize] = p;
            return;
        }
        // LT Appendix, p. 140. Zero is the empty child with size and label zero.
        let mut s = w;
        let label = self.label[w as usize];
        while semi[label as usize] < semi[self.label[self.child[s as usize] as usize] as usize] {
            let child = self.child[s as usize];
            let grandchild = self.child[child as usize];
            let weight =
                u64::from(self.size[s as usize]) + u64::from(self.size[grandchild as usize]);
            if weight >= 2 * u64::from(self.size[child as usize]) {
                self.ancestor[child as usize] = s;
                self.child[s as usize] = grandchild;
            } else {
                self.size[child as usize] = self.size[s as usize];
                self.ancestor[s as usize] = child;
                s = child;
            }
        }
        self.label[s as usize] = label;
        self.size[p as usize] += self.size[w as usize];
        if u64::from(self.size[p as usize]) < 2 * u64::from(self.size[w as usize]) {
            std::mem::swap(&mut s, &mut self.child[p as usize]);
        }
        while s != 0 {
            self.ancestor[s as usize] = p;
            s = self.child[s as usize];
        }
    }
}

/// Immediate dominators in original vertex numbering.
pub struct Dominators {
    root: u32,
    parents: Vec<u32>, // zero = unreachable, otherwise one plus the parent
}

impl Dominators {
    pub fn root(&self) -> u32 {
        self.root
    }

    /// None for the entry and for unreachable or unknown vertices.
    pub fn immediate_dominator(&self, node: u32) -> Option<u32> {
        if node == self.root {
            None
        } else {
            self.parents.get(node as usize)?.checked_sub(1)
        }
    }

    /// The inclusive chain, from node to root, or None when unreachable.
    pub fn dominators(&self, node: u32) -> Option<impl Iterator<Item = u32> + '_> {
        self.parents.get(node as usize)?.checked_sub(1)?;
        Some(std::iter::successors(Some(node), |&v| {
            self.immediate_dominator(v)
        }))
    }
}

#[cfg(test)]
mod tests;
