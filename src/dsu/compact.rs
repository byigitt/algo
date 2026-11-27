use super::{FULL, HALVE, SPLIT, UnionFind};

/// One `i32` per element: a non-negative entry is the parent, a negative
/// entry marks a root and stores `-size`. Union by size; the path policy is
/// [`FULL`], [`SPLIT`] or [`HALVE`]. Requires `n <= i32::MAX`.
#[derive(Clone, Debug)]
pub struct SizeLinked<const C: u8> {
    a: Vec<i32>,
}

impl<const C: u8> UnionFind for SizeLinked<C> {
    const BYTES_PER_ELEMENT: usize = 4;

    fn new(n: usize) -> Self {
        assert!(n <= i32::MAX as usize, "SizeLinked supports at most i32::MAX elements");
        SizeLinked { a: vec![-1; n] }
    }

    fn len(&self) -> usize {
        self.a.len()
    }

    #[inline]
    fn find(&mut self, x: u32) -> u32 {
        let a = &mut self.a;
        let mut x = x as usize;
        match C {
            FULL => {
                let mut r = x;
                while a[r] >= 0 {
                    r = a[r] as usize;
                }
                while a[x] >= 0 && a[x] as usize != r {
                    let next = a[x] as usize;
                    a[x] = r as i32;
                    x = next;
                }
                r as u32
            }
            SPLIT | HALVE => loop {
                let p = a[x];
                if p < 0 {
                    return x as u32;
                }
                let g = a[p as usize];
                if g < 0 {
                    return p as u32;
                }
                a[x] = g;
                x = if C == SPLIT { p as usize } else { g as usize };
            },
            _ => unreachable!("unknown path policy"),
        }
    }

    #[inline]
    fn union(&mut self, a: u32, b: u32) -> bool {
        let (mut ra, mut rb) = (self.find(a) as usize, self.find(b) as usize);
        if ra == rb {
            return false;
        }
        // Both entries are negative sizes; the larger set has the more
        // negative entry.
        if self.a[ra] > self.a[rb] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.a[ra] += self.a[rb];
        self.a[rb] = ra as i32;
        true
    }

    #[inline(always)]
    fn prefetch(&self, x: u32) {
        super::prefetch_read(self.a.as_ptr().wrapping_add(x as usize));
    }

    #[inline(always)]
    fn prefetch_parent(&self, x: u32) {
        let p = self.a[x as usize];
        if p >= 0 {
            super::prefetch_read(self.a.as_ptr().wrapping_add(p as usize));
        }
    }
}
