use super::UnionFind;

/// Textbook (CLRS) disjoint sets: `usize` parents, `u8` ranks, union by
/// rank, two-pass full path compression.
#[derive(Clone, Debug)]
pub struct Textbook {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind for Textbook {
    const BYTES_PER_ELEMENT: usize = size_of::<usize>() + 1;

    fn new(n: usize) -> Self {
        Textbook { parent: (0..n).collect(), rank: vec![0; n] }
    }

    fn len(&self) -> usize {
        self.parent.len()
    }

    #[inline]
    fn find(&mut self, x: u32) -> u32 {
        let mut r = x as usize;
        while self.parent[r] != r {
            r = self.parent[r];
        }
        let mut y = x as usize;
        while self.parent[y] != r {
            let next = self.parent[y];
            self.parent[y] = r;
            y = next;
        }
        r as u32
    }

    #[inline]
    fn union(&mut self, a: u32, b: u32) -> bool {
        let (ra, rb) = (self.find(a) as usize, self.find(b) as usize);
        if ra == rb {
            return false;
        }
        match self.rank[ra].cmp(&self.rank[rb]) {
            std::cmp::Ordering::Less => self.parent[ra] = rb,
            std::cmp::Ordering::Greater => self.parent[rb] = ra,
            std::cmp::Ordering::Equal => {
                self.parent[rb] = ra;
                self.rank[ra] += 1;
            }
        }
        true
    }

    #[inline(always)]
    fn prefetch(&self, x: u32) {
        super::prefetch_read(self.parent.as_ptr().wrapping_add(x as usize));
    }
}
