//! Dependency-correct blocked Floyd–Warshall (Venkataraman, Sahni and
//! Mukhopadhyaya, "A blocked all-pairs shortest-paths algorithm", ACM JEA 8,
//! 2003), generic over a SIMD lane abstraction.
//!
//! Each round `K` (vertices `k0..k1`) runs four phases:
//! 1. the diagonal block `D[K][K]` (plain Floyd–Warshall, dependent);
//! 2. the row panel `D[K][J]` and the column panel `D[I][K]`, each relaxed
//!    through the finished diagonal block, `k` outermost (dependent);
//! 3. every other block `D[I][J] = min(D[I][J], D[I][K] ⊗ D[K][J])`, an
//!    independent min-plus product done with a register-tiled micro-kernel.
//!
//! The matrix is row-major with stride `n`; every block boundary is a multiple
//! of 16, so the row tiles (`R` rows) and column strips (`C * L` columns) used
//! below always fit a block exactly.

/// One SIMD flavour for one element type. All methods are `unsafe`: the caller
/// guarantees that the CPU supports the instruction set and that every pointer
/// is valid for `L` elements.
pub(crate) trait Lanes {
    type W: Copy;
    /// `L` weights.
    type V: Copy;
    /// A broadcast weight prepared for [`Lanes::relax`].
    type A: Copy;
    const L: usize;

    unsafe fn load(p: *const Self::W) -> Self::V;
    unsafe fn store(p: *mut Self::W, v: Self::V);
    /// Broadcast `*p`.
    unsafe fn prep(p: *const Self::W) -> Self::A;
    /// `min(acc, a ⊕ b)` lane-wise, where `⊕` is saturating addition (or an
    /// equivalent under the module's no-underflow precondition).
    unsafe fn relax(acc: Self::V, a: Self::A, b: Self::V) -> Self::V;
}

/// Lanes that also carry a next-hop index per weight (same lane count).
pub(crate) trait PathLanes: Lanes {
    type H: Copy;
    type I: Copy;
    unsafe fn load_i(p: *const Self::H) -> Self::I;
    unsafe fn store_i(p: *mut Self::H, v: Self::I);
    /// Broadcast `*p`.
    unsafe fn splat_i(p: *const Self::H) -> Self::I;
    /// `relax`, and where the candidate is strictly smaller also `nx = na`.
    unsafe fn relax_path(acc: &mut Self::V, nx: &mut Self::I, a: Self::A, na: Self::I, b: Self::V);
}

/// The two block operations of one kernel variant. `row(i, k, j0, len)`
/// relaxes `d[i][j0..j0+len]` through `k`; `tile(i, j, k0, k1)` updates one
/// `R × W` tile through `k0..k1`. (A trait with `#[inline(always)]` methods
/// rather than closures: LLVM refused to inline the closures into the
/// `#[target_feature]` entry points.)
trait Ops {
    const R: usize;
    const W: usize;
    unsafe fn row(&self, i: usize, k: usize, j0: usize, len: usize);
    unsafe fn tile(&self, i: usize, j: usize, k0: usize, k1: usize);
}

/// The round/phase schedule.
///
/// # Safety
/// `o`'s matrices are valid for `n * n` elements and its ISA is available.
#[inline(always)]
unsafe fn schedule<O: Ops>(o: &O, n: usize, b: usize) {
    assert!(n.is_multiple_of(16) && b.is_multiple_of(16) && b > 0 && 16usize.is_multiple_of(O::R) && 16usize.is_multiple_of(O::W));
    let others = |x0: usize| (0..n).step_by(b).filter(move |&s| s != x0).map(move |s| (s, (s + b).min(n)));
    let mut k0 = 0;
    while k0 < n {
        let k1 = (k0 + b).min(n);
        // SAFETY (all calls): i, k < n, j0 + len <= n, i + R <= n, j + W <= n
        // and k1 <= n, because every block boundary is a multiple of 16.
        unsafe {
            // Phase 1: diagonal block.
            for k in k0..k1 {
                for i in k0..k1 {
                    o.row(i, k, k0, k1 - k0);
                }
            }
            // Phase 2: row panel D[K][J], then column panel D[I][K].
            for (j0, j1) in others(k0) {
                for k in k0..k1 {
                    for i in k0..k1 {
                        o.row(i, k, j0, j1 - j0);
                    }
                }
            }
            for (i0, i1) in others(k0) {
                for k in k0..k1 {
                    for i in i0..i1 {
                        o.row(i, k, k0, k1 - k0);
                    }
                }
            }
            // Phase 3: a column strip of the row panel (`(k1-k0) × W`) stays
            // in L1 while every row tile streams past it.
            for (j0, j1) in others(k0) {
                for j in (j0..j1).step_by(O::W) {
                    for (i0, i1) in others(k0) {
                        for i in (i0..i1).step_by(O::R) {
                            o.tile(i, j, k0, k1);
                        }
                    }
                }
            }
        }
        k0 = k1;
    }
}

struct Plain<S: Lanes, const R: usize, const C: usize> {
    d: *mut S::W,
    n: usize,
}

impl<S: Lanes, const R: usize, const C: usize> Ops for Plain<S, R, C> {
    const R: usize = R;
    const W: usize = C * S::L;

    #[inline(always)]
    unsafe fn row(&self, i: usize, k: usize, j0: usize, len: usize) {
        let (d, n) = (self.d, self.n);
        // SAFETY: `schedule` keeps every index inside the n × n matrix.
        unsafe {
            let a = S::prep(d.add(i * n + k));
            let dst = d.add(i * n + j0);
            let src = d.add(k * n + j0).cast_const();
            let mut v = 0;
            while v < len {
                // `i == k` aliases dst and src; the update is element-wise.
                S::store(dst.add(v), S::relax(S::load(dst.add(v)), a, S::load(src.add(v))));
                v += S::L;
            }
        }
    }

    /// The tile is disjoint from both operand panels (phase 3 skips block K).
    #[inline(always)]
    unsafe fn tile(&self, i: usize, j: usize, k0: usize, k1: usize) {
        let (d, n) = (self.d, self.n);
        // SAFETY: `schedule` keeps every index inside the n × n matrix.
        unsafe {
            let mut acc: [[S::V; C]; R] = core::array::from_fn(|r| core::array::from_fn(|c| S::load(d.add((i + r) * n + j + c * S::L))));
            for k in k0..k1 {
                let bk = d.add(k * n + j).cast_const();
                let bv: [S::V; C] = core::array::from_fn(|c| S::load(bk.add(c * S::L)));
                for (r, acc_r) in acc.iter_mut().enumerate() {
                    let a = S::prep(d.add((i + r) * n + k));
                    for c in 0..C {
                        acc_r[c] = S::relax(acc_r[c], a, bv[c]);
                    }
                }
            }
            for (r, acc_r) in acc.iter().enumerate() {
                for (c, &v) in acc_r.iter().enumerate() {
                    S::store(d.add((i + r) * n + j + c * S::L), v);
                }
            }
        }
    }
}

struct WithPath<S: PathLanes, const R: usize, const C: usize> {
    d: *mut S::W,
    nx: *mut S::H,
    n: usize,
}

impl<S: PathLanes, const R: usize, const C: usize> Ops for WithPath<S, R, C> {
    const R: usize = R;
    const W: usize = C * S::L;

    #[inline(always)]
    unsafe fn row(&self, i: usize, k: usize, j0: usize, len: usize) {
        let (d, nx, n) = (self.d, self.nx, self.n);
        // SAFETY: as in `Plain::row`; `nx` has the same shape as `d`.
        unsafe {
            let a = S::prep(d.add(i * n + k));
            let na = S::splat_i(nx.add(i * n + k));
            let (dst, ndst) = (d.add(i * n + j0), nx.add(i * n + j0));
            let src = d.add(k * n + j0).cast_const();
            let mut v = 0;
            while v < len {
                let mut acc = S::load(dst.add(v));
                let mut h = S::load_i(ndst.add(v));
                S::relax_path(&mut acc, &mut h, a, na, S::load(src.add(v)));
                S::store(dst.add(v), acc);
                S::store_i(ndst.add(v), h);
                v += S::L;
            }
        }
    }

    #[inline(always)]
    unsafe fn tile(&self, i: usize, j: usize, k0: usize, k1: usize) {
        let (d, nx, n) = (self.d, self.nx, self.n);
        let at = |r: usize, c: usize| (i + r) * n + j + c * S::L;
        // SAFETY: as in `Plain::tile`; `nx` has the same shape as `d`.
        unsafe {
            let mut acc: [[S::V; C]; R] = core::array::from_fn(|r| core::array::from_fn(|c| S::load(d.add(at(r, c)))));
            let mut hop: [[S::I; C]; R] = core::array::from_fn(|r| core::array::from_fn(|c| S::load_i(nx.add(at(r, c)))));
            for k in k0..k1 {
                let bk = d.add(k * n + j).cast_const();
                let bv: [S::V; C] = core::array::from_fn(|c| S::load(bk.add(c * S::L)));
                for r in 0..R {
                    let a = S::prep(d.add((i + r) * n + k));
                    let na = S::splat_i(nx.add((i + r) * n + k));
                    for c in 0..C {
                        S::relax_path(&mut acc[r][c], &mut hop[r][c], a, na, bv[c]);
                    }
                }
            }
            for r in 0..R {
                for c in 0..C {
                    S::store(d.add(at(r, c)), acc[r][c]);
                    S::store_i(nx.add(at(r, c)), hop[r][c]);
                }
            }
        }
    }
}

/// Blocked Floyd–Warshall in place on the `n × n` matrix `d`, block size `b`
/// (`n`, `b` positive multiples of 16, checked).
///
/// # Safety
/// `d` valid for `n * n` elements; the CPU supports `S`'s instruction set.
#[inline(always)]
pub(crate) unsafe fn blocked<S: Lanes, const R: usize, const C: usize>(d: *mut S::W, n: usize, b: usize) {
    // SAFETY: forwarded caller contract.
    unsafe { schedule(&Plain::<S, R, C> { d, n }, n, b) }
}

/// [`blocked`] that also maintains the next-hop matrix `nx` (same shape):
/// on a strict improvement through `k`, `nx[i][j] = nx[i][k]`.
///
/// # Safety
/// As [`blocked`], and `nx` valid for `n * n` elements.
#[inline(always)]
pub(crate) unsafe fn blocked_path<S: PathLanes, const R: usize, const C: usize>(d: *mut S::W, nx: *mut S::H, n: usize, b: usize) {
    // SAFETY: forwarded caller contract.
    unsafe { schedule(&WithPath::<S, R, C> { d, nx, n }, n, b) }
}

/// Portable lanes: four scalars, saturating add. LLVM vectorizes these to the
/// target's baseline SIMD (SSE2 on x86_64).
#[cfg(not(target_arch = "aarch64"))]
pub(crate) struct Scalar<W>(core::marker::PhantomData<W>);

#[cfg(not(target_arch = "aarch64"))]
macro_rules! scalar_lanes {
    ($w:ty) => {
        impl Lanes for Scalar<$w> {
            type W = $w;
            type V = [$w; 4];
            type A = $w;
            const L: usize = 4;

            #[inline(always)]
            unsafe fn load(p: *const $w) -> [$w; 4] {
                // SAFETY: caller guarantees 4 readable elements.
                unsafe { p.cast::<[$w; 4]>().read_unaligned() }
            }
            #[inline(always)]
            unsafe fn store(p: *mut $w, v: [$w; 4]) {
                // SAFETY: caller guarantees 4 writable elements.
                unsafe { p.cast::<[$w; 4]>().write_unaligned(v) }
            }
            #[inline(always)]
            unsafe fn prep(p: *const $w) -> $w {
                // SAFETY: caller guarantees `p` is readable.
                unsafe { *p }
            }
            #[inline(always)]
            unsafe fn relax(acc: [$w; 4], a: $w, b: [$w; 4]) -> [$w; 4] {
                core::array::from_fn(|l| acc[l].min(a.saturating_add(b[l])))
            }
        }
    };
}
#[cfg(not(target_arch = "aarch64"))]
scalar_lanes!(i32);
#[cfg(not(target_arch = "aarch64"))]
scalar_lanes!(i64);

#[cfg(not(target_arch = "aarch64"))]
impl PathLanes for Scalar<i64> {
    type H = u64;
    type I = [u64; 4];
    #[inline(always)]
    unsafe fn load_i(p: *const u64) -> [u64; 4] {
        // SAFETY: caller guarantees 4 readable elements.
        unsafe { p.cast::<[u64; 4]>().read_unaligned() }
    }
    #[inline(always)]
    unsafe fn store_i(p: *mut u64, v: [u64; 4]) {
        // SAFETY: caller guarantees 4 writable elements.
        unsafe { p.cast::<[u64; 4]>().write_unaligned(v) }
    }
    #[inline(always)]
    unsafe fn splat_i(p: *const u64) -> [u64; 4] {
        // SAFETY: caller guarantees `p` is readable.
        unsafe { [*p; 4] }
    }
    #[inline(always)]
    unsafe fn relax_path(acc: &mut [i64; 4], nx: &mut [u64; 4], a: i64, na: [u64; 4], b: [i64; 4]) {
        for l in 0..4 {
            let c = a.saturating_add(b[l]);
            if c < acc[l] {
                acc[l] = c;
                nx[l] = na[l];
            }
        }
    }
}
