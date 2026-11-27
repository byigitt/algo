use super::UnionFind;
use super::index::priority;

/// Rem's algorithm with splicing (RemSP, Patwary–Blair–Manne SEA'10).
///
/// One `u32` parent per element; roots point to themselves. Invariant:
/// `key(parent(x)) >= key(x)`, where `key` is the identity (`HASH = false`,
/// Rem's original linking by index) or a fixed bijective hash (`HASH = true`,
/// pseudo-random priorities that do not depend on how ids were assigned).
/// `union` climbs both find-paths at once, always advancing the side whose
/// parent has the smaller key; the two sets are the same exactly when the
/// parents meet. Each step splices the lower node onto the other side's
/// parent, which compresses the tree without a second pass.
#[derive(Clone, Debug)]
pub struct Rem<const HASH: bool> {
    p: Vec<u32>,
}

impl<const HASH: bool> Rem<HASH> {
    #[inline(always)]
    fn key(x: u32) -> u32 {
        if HASH { priority(x) } else { x }
    }
}

impl<const HASH: bool> UnionFind for Rem<HASH> {
    const BYTES_PER_ELEMENT: usize = 4;

    fn new(n: usize) -> Self {
        assert!(n <= u32::MAX as usize + 1);
        Rem { p: (0..n).map(|x| x as u32).collect() }
    }

    fn len(&self) -> usize {
        self.p.len()
    }

    /// Path splitting; keeps the key invariant since keys grow toward the root.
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
            x = px;
        }
    }

    #[inline]
    fn union(&mut self, a: u32, b: u32) -> bool {
        use std::hint::select_unpredictable as sel;
        let p = &mut self.p;
        // (x, px) and (y, py): current nodes and their parents. Only the side
        // that advances needs a fresh load; the other parent is unchanged.
        let (mut x, mut y) = (a, b);
        let (mut px, mut py) = (p[a as usize], p[b as usize]);
        loop {
            if px == py {
                return false;
            }
            // The side whose parent has the smaller key moves up. Which side
            // that is, is a coin flip on random inputs: use selects, not a
            // branch.
            let s = Self::key(px) < Self::key(py);
            let (lo, plo) = (sel(s, x, y), sel(s, px, py));
            let (hi, phi) = (sel(s, y, x), sel(s, py, px));
            // Splice (or link, if lo is a root) lo under the other parent.
            p[lo as usize] = phi;
            if lo == plo {
                return true;
            }
            x = plo;
            px = p[plo as usize];
            y = hi;
            py = phi;
        }
    }

    /// Interleaved climb like `union`, but compacts by splitting within each
    /// tree instead of splicing across trees.
    #[inline]
    fn same(&mut self, a: u32, b: u32) -> bool {
        use std::hint::select_unpredictable as sel;
        let p = &mut self.p;
        let (mut x, mut y) = (a, b);
        let (mut px, mut py) = (p[a as usize], p[b as usize]);
        loop {
            if px == py {
                return true;
            }
            // Advance the side with the smaller parent key. If that side is a
            // root, every ancestor of the other side has a larger key, so the
            // root cannot be among them: different sets.
            let s = Self::key(px) < Self::key(py);
            let (lo, plo) = (sel(s, x, y), sel(s, px, py));
            let (hi, phi) = (sel(s, y, x), sel(s, py, px));
            if lo == plo {
                return false;
            }
            let g = p[plo as usize];
            p[lo as usize] = g;
            x = plo;
            px = g;
            y = hi;
            py = phi;
        }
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
