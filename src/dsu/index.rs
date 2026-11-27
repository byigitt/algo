use super::{HALVE, SPLIT, UnionFind};

/// Fixed pseudo-random priority: multiplication by an odd constant is a
/// bijection on `u32`, so priorities are distinct.
#[inline(always)]
pub(crate) fn priority(x: u32) -> u32 {
    x.wrapping_mul(0x9E37_79B1)
}

/// Parent array only (roots point to themselves), linking by a fixed
/// pseudo-random priority instead of rank or size (randomized linking by
/// index). Path policy [`SPLIT`] or [`HALVE`].
#[derive(Clone, Debug)]
pub struct IndexLinked<const C: u8> {
    p: Vec<u32>,
}

impl<const C: u8> UnionFind for IndexLinked<C> {
    const BYTES_PER_ELEMENT: usize = 4;

    fn new(n: usize) -> Self {
        assert!(n <= u32::MAX as usize + 1);
        assert!(C == SPLIT || C == HALVE, "IndexLinked supports SPLIT or HALVE");
        IndexLinked { p: (0..n).map(|x| x as u32).collect() }
    }

    fn len(&self) -> usize {
        self.p.len()
    }

    #[inline]
    fn find(&mut self, x: u32) -> u32 {
        let p = &mut self.p;
        let mut x = x;
        loop {
            let px = p[x as usize];
            if px == x {
                return x;
            }
            let g = p[px as usize];
            p[x as usize] = g;
            x = if C == SPLIT { px } else { g };
        }
    }

    #[inline]
    fn union(&mut self, a: u32, b: u32) -> bool {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return false;
        }
        if priority(ra) < priority(rb) {
            self.p[ra as usize] = rb;
        } else {
            self.p[rb as usize] = ra;
        }
        true
    }

    #[inline(always)]
    fn prefetch(&self, x: u32) {
        super::prefetch_read(self.p.as_ptr().wrapping_add(x as usize));
    }

    #[inline(always)]
    fn prefetch_parent(&self, x: u32) {
        let px = self.p[x as usize];
        super::prefetch_read(self.p.as_ptr().wrapping_add(px as usize));
    }
}
