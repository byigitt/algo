//! All-pairs shortest paths by Floyd–Warshall (Floyd, "Algorithm 97: Shortest
//! path", CACM 5(6), 1962) on a contiguous row-major matrix, blocked after
//! Venkataraman, Sahni and Mukhopadhyaya (2003) with NEON / AVX2 min-plus
//! micro-kernels (see `kernel.rs`).
//!
//! # Semantics (identical to `petgraph::algo::floyd_warshall`)
//! - Input: `n` vertices and an edge list `(source, target, weight)`; for an
//!   undirected graph every edge is used in both directions. Parallel edges
//!   keep the minimum weight; an edge of weight `W::INF` (`MAX`) is no edge.
//! - The diagonal is set to 0 after the edges are loaded, so self-loops (even
//!   negative ones) are ignored, exactly as petgraph does.
//! - Unreachable pairs hold `MAX`. Like petgraph, `MAX` is an ordinary large
//!   number, not an absorbing infinity: `MAX + (-5)` is a valid candidate, so
//!   an unreachable pair `i → j` may end up as `MAX - x` when `j` is reachable
//!   from some vertex `k` with `d(k, j) = -x < 0`. These values are reproduced
//!   bit for bit.
//! - `Err(NegativeCycle)` iff some diagonal entry is negative at the end.
//!
//! # Exactness
//! petgraph skips a candidate whose `overflowing_add` overflows; the SIMD
//! kernels saturate instead. Let `W = max(0, -min weight)` over non-loop
//! edges and `N` the padded size (`n` rounded up to 16). If
//! `2 (N - 1) W <= 2^(bits-1)` the two give identical `Ok`/`Err` and identical
//! distances; otherwise every entry point falls back to the scalar
//! [`checked_floyd_warshall`], which replays petgraph's arithmetic and order
//! exactly. The proof is in `docs/results/apsp.md`.

mod kernel;

#[cfg(target_arch = "aarch64")]
mod neon;

#[cfg(target_arch = "x86_64")]
mod avx2;

#[cfg(test)]
mod tests;

use core::fmt::Debug;

/// Default block size (vertices per round). Overridable via
/// [`floyd_warshall_with_block`] for tuning.
pub const DEFAULT_BLOCK: usize = 64;

/// The graph has a negative cycle (same condition as petgraph's `NegativeCycle`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NegativeCycle;

mod sealed {
    pub trait Sealed {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
}

/// Edge weights supported by the SIMD kernels.
pub trait Weight: sealed::Sealed + Copy + Ord + Default + Debug + Send + Sync + 'static {
    /// "No edge" / unreachable: `MAX`, as in petgraph.
    const INF: Self;
    #[doc(hidden)]
    fn sat_add(self, o: Self) -> Self;
    #[doc(hidden)]
    fn checked_add_(self, o: Self) -> Option<Self>;
    /// `2 (n_pad - 1) W <= 2^(bits-1)` where `W = -min(most_negative, 0)`.
    #[doc(hidden)]
    fn fast_ok(n_pad: usize, most_negative: Self) -> bool;
    /// Blocked kernel with the best available instruction set.
    #[doc(hidden)]
    fn blocked(d: &mut [Self], n: usize, b: usize);
}

macro_rules! weight {
    ($w:ty, $kernel:ident) => {
        impl Weight for $w {
            const INF: $w = <$w>::MAX;
            #[inline(always)]
            fn sat_add(self, o: $w) -> $w {
                self.saturating_add(o)
            }
            #[inline(always)]
            fn checked_add_(self, o: $w) -> Option<$w> {
                self.checked_add(o)
            }
            fn fast_ok(n_pad: usize, most_negative: $w) -> bool {
                let w = -i128::from(most_negative.min(0));
                2 * (n_pad as i128 - 1).max(0) * w <= 1i128 << (<$w>::BITS - 1)
            }
            fn blocked(d: &mut [$w], n: usize, b: usize) {
                assert_eq!(d.len(), n * n);
                let dp = d.as_mut_ptr();
                #[cfg(target_arch = "aarch64")]
                // SAFETY: length asserted; `schedule` checks n and b; NEON is mandatory.
                unsafe {
                    neon::$kernel(dp, n, b)
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx2") {
                        // SAFETY: AVX2 detected; length asserted; `schedule` checks n and b.
                        unsafe { avx2::$kernel(dp, n, b) };
                        return;
                    }
                    // SAFETY: length asserted; portable code.
                    unsafe { kernel::blocked::<kernel::Scalar<$w>, 4, 4>(dp, n, b) }
                }
            }
        }
    };
}

weight!(i32, blocked_i32);
weight!(i64, blocked_i64);

/// Blocked kernel on `i64` keys with next hops (path variant).
fn blocked_key_path(d: &mut [i64], nx: &mut [u64], n: usize, b: usize) {
    assert!(d.len() == n * n && nx.len() == n * n);
    let (dp, np) = (d.as_mut_ptr(), nx.as_mut_ptr());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: lengths asserted; `schedule` checks n and b; NEON is mandatory.
    unsafe {
        neon::blocked_i64_path(dp, np, n, b)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected; lengths asserted; `schedule` checks n and b.
            unsafe { avx2::blocked_i64_path(dp, np, n, b) };
            return;
        }
        // SAFETY: lengths asserted; portable code.
        unsafe { kernel::blocked_path::<kernel::Scalar<i64>, 4, 2>(dp, np, n, b) }
    }
}

/// All-pairs distances, row-major with a padded stride.
#[derive(Clone, Debug)]
pub struct Apsp<W: Weight> {
    n: usize,
    stride: usize,
    dist: Vec<W>,
}

impl<W: Weight> Apsp<W> {
    /// Number of vertices.
    pub fn n(&self) -> usize {
        self.n
    }
    /// Distance from `i` to `j` (`W::INF` if unreachable; see module docs).
    #[inline]
    pub fn dist(&self, i: usize, j: usize) -> W {
        assert!(i < self.n && j < self.n);
        self.dist[i * self.stride + j]
    }
    /// Distances from `i` to every vertex.
    pub fn row(&self, i: usize) -> &[W] {
        assert!(i < self.n);
        &self.dist[i * self.stride..i * self.stride + self.n]
    }
    /// Bytes of distance storage (padding included).
    pub fn heap_bytes(&self) -> usize {
        self.dist.capacity() * size_of::<W>()
    }
}

/// `i32` distances plus a next-hop matrix, from [`floyd_warshall_paths`].
#[derive(Clone, Debug)]
pub struct ApspPaths {
    apsp: Apsp<i32>,
    next: Vec<u32>,
}

/// "No next hop" marker in [`ApspPaths`].
const NO_HOP: u32 = u32::MAX;

impl ApspPaths {
    /// The distances (identical to [`floyd_warshall`]'s).
    pub fn distances(&self) -> &Apsp<i32> {
        &self.apsp
    }
    /// First vertex after `i` on the stored `i → j` path (`Some(i)` if `i == j`).
    pub fn next_hop(&self, i: usize, j: usize) -> Option<usize> {
        assert!(i < self.apsp.n && j < self.apsp.n);
        let h = self.next[i * self.apsp.stride + j];
        (h != NO_HOP).then_some(h as usize)
    }
    /// The vertex sequence `i, …, j` of a shortest path over real edges whose
    /// weights sum to `dist(i, j)`, or `None`. Guaranteed `Some` whenever
    /// `dist(i, j) < MAX - 2 (N - 1) W` (proof in `docs/results/apsp.md`);
    /// above that, `dist` may be a petgraph `MAX - x` value with no real path.
    pub fn path(&self, i: usize, j: usize) -> Option<Vec<usize>> {
        let mut p = vec![i];
        let mut u = i;
        while u != j {
            u = self.next_hop(u, j)?;
            p.push(u);
            if p.len() > self.apsp.n {
                return None; // unreachable under the precondition (no pointer cycles)
            }
        }
        Some(p)
    }
    /// Bytes of distance + next-hop storage.
    pub fn heap_bytes(&self) -> usize {
        self.apsp.heap_bytes() + self.next.capacity() * size_of::<u32>()
    }
}

/// Initial matrix with petgraph's rules; returns it and the most negative
/// non-loop weight (0 if none).
fn init<W: Weight>(n: usize, stride: usize, edges: &[(u32, u32, W)], directed: bool) -> (Vec<W>, W) {
    let mut d = vec![W::INF; stride * stride];
    let mut most_neg = W::default();
    for &(s, t, w) in edges {
        let (s, t) = (s as usize, t as usize);
        assert!(s < n && t < n, "edge ({s}, {t}) out of range for n = {n}");
        if s != t {
            most_neg = most_neg.min(w);
        }
        if w < d[s * stride + t] {
            d[s * stride + t] = w;
            if !directed {
                d[t * stride + s] = w;
            }
        }
    }
    for i in 0..stride {
        d[i * stride + i] = W::default();
    }
    (d, most_neg)
}

fn has_negative_diagonal<W: Weight>(d: &[W], n: usize, stride: usize) -> bool {
    (0..n).any(|i| d[i * stride + i] < W::default())
}

fn padded(n: usize) -> usize {
    n.div_ceil(16).max(1) * 16
}

/// Blocked SIMD Floyd–Warshall; identical results to petgraph's
/// `floyd_warshall` on the same graph (see module docs).
pub fn floyd_warshall<W: Weight>(n: usize, edges: &[(u32, u32, W)], directed: bool) -> Result<Apsp<W>, NegativeCycle> {
    floyd_warshall_with_block(n, edges, directed, DEFAULT_BLOCK)
}

/// [`floyd_warshall`] with block size `b` (a positive multiple of 16).
pub fn floyd_warshall_with_block<W: Weight>(
    n: usize, edges: &[(u32, u32, W)], directed: bool, b: usize,
) -> Result<Apsp<W>, NegativeCycle> {
    let stride = padded(n);
    let (mut dist, most_neg) = init(n, stride, edges, directed);
    if !W::fast_ok(stride, most_neg) {
        return checked_floyd_warshall(n, edges, directed);
    }
    W::blocked(&mut dist, stride, b);
    if has_negative_diagonal(&dist, n, stride) {
        return Err(NegativeCycle);
    }
    Ok(Apsp { n, stride, dist })
}

/// [`floyd_warshall`] for `i32` weights that also records next hops for
/// [`ApspPaths::path`]. Distances are identical to [`floyd_warshall`]'s.
///
/// Runs the blocked kernel on `i64` keys `(d << 32) | hops` with saturating
/// add: the high half is exactly the distance (no carry while hops < 2^32),
/// and ties in distance are broken by hop count, which rules out pointer
/// cycles through zero-weight cycles (plain next-hop blocked FW does form
/// them; see `docs/results/apsp.md`). Peak extra memory: 16 B per padded pair.
pub fn floyd_warshall_paths(n: usize, edges: &[(u32, u32, i32)], directed: bool) -> Result<ApspPaths, NegativeCycle> {
    let stride = padded(n);
    let (d0, most_neg) = init(n, stride, edges, directed);
    if !i32::fast_ok(stride, most_neg) {
        return checked_paths(n, edges, directed);
    }
    let key = |d: i32| (i64::from(d) << 32) | 1;
    let mut keys: Vec<i64> = d0.iter().map(|&d| key(d)).collect();
    drop(d0);
    let mut next: Vec<u64> = vec![u64::from(NO_HOP); stride * stride];
    for i in 0..stride {
        keys[i * stride + i] = 0;
        next[i * stride + i] = i as u64;
    }
    // A finite edge entry is exactly one whose weight beat MAX in `init`.
    for &(s, t, w) in edges {
        if w < i32::MAX {
            let (s, t) = (s as usize, t as usize);
            if s != t {
                next[s * stride + t] = t as u64;
                if !directed {
                    next[t * stride + s] = s as u64;
                }
            }
        }
    }
    blocked_key_path(&mut keys, &mut next, stride, DEFAULT_BLOCK);
    if has_negative_diagonal(&keys, n, stride) {
        return Err(NegativeCycle);
    }
    let dist: Vec<i32> = keys.iter().map(|&k| (k >> 32) as i32).collect();
    drop(keys);
    let next: Vec<u32> = next.iter().map(|&h| h as u32).collect();
    Ok(ApspPaths { apsp: Apsp { n, stride, dist }, next })
}

/// Baseline: the textbook contiguous triple loop (`k`, `i`, `j`) with
/// saturating add, as one would write it on a flat `Vec`. Row `k` is skipped
/// at step `k` (it can only change once `d[k][k] < 0`, which already decides
/// `Err`). Same results as [`floyd_warshall`] under the same precondition.
pub fn naive_floyd_warshall<W: Weight>(n: usize, edges: &[(u32, u32, W)], directed: bool) -> Result<Apsp<W>, NegativeCycle> {
    let (mut d, most_neg) = init(n, n, edges, directed);
    if !W::fast_ok(n, most_neg) {
        return checked_floyd_warshall(n, edges, directed);
    }
    for k in 0..n {
        let (head, rest) = d.split_at_mut(k * n);
        let (rk, tail) = rest.split_at_mut(n);
        for ri in head.chunks_exact_mut(n).chain(tail.chunks_exact_mut(n)) {
            let a = ri[k];
            for (x, &y) in ri.iter_mut().zip(rk.iter()) {
                *x = (*x).min(a.sat_add(y));
            }
        }
    }
    if has_negative_diagonal(&d, n, n) {
        return Err(NegativeCycle);
    }
    Ok(Apsp { n, stride: n, dist: d })
}

/// Scalar reference with petgraph's exact arithmetic (skip on overflow) and
/// update order, on a contiguous matrix. Used as the fallback when the SIMD
/// precondition fails.
pub fn checked_floyd_warshall<W: Weight>(n: usize, edges: &[(u32, u32, W)], directed: bool) -> Result<Apsp<W>, NegativeCycle> {
    let (mut d, _) = init(n, n, edges, directed);
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                // petgraph re-reads d[i][k] for every j; keep that order.
                if let Some(c) = d[i * n + k].checked_add_(d[k * n + j])
                    && c < d[i * n + j]
                {
                    d[i * n + j] = c;
                }
            }
        }
    }
    if has_negative_diagonal(&d, n, n) {
        return Err(NegativeCycle);
    }
    Ok(Apsp { n, stride: n, dist: d })
}

/// [`checked_floyd_warshall`] with next hops, ties broken by hop count (the
/// distance trajectory is unchanged). Fallback of [`floyd_warshall_paths`].
fn checked_paths(n: usize, edges: &[(u32, u32, i32)], directed: bool) -> Result<ApspPaths, NegativeCycle> {
    let (mut d, _) = init(n, n, edges, directed);
    let w0 = d.clone();
    let mut next: Vec<u32> = (0..n * n).map(|x| if d[x] < i32::MAX { (x % n) as u32 } else { NO_HOP }).collect();
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                let (ik, kj, ij) = (i * n + k, k * n + j, i * n + j);
                if let Some(c) = d[ik].checked_add(d[kj])
                    && c < d[ij]
                {
                    d[ij] = c;
                    next[ij] = next[ik];
                }
            }
        }
    }
    if has_negative_diagonal(&d, n, n) {
        return Err(NegativeCycle);
    }
    // Overflow skips void the next-hop invariants here, so validate every
    // chain exactly (i128) and drop the hop of any pair whose chain cycles,
    // dead-ends or does not sum to its distance. Dropping only turns paths
    // into `None`, so every surviving path stays valid.
    let bad: Vec<bool> = (0..n * n)
        .map(|ij| {
            let (i, j) = (ij / n, ij % n);
            let (mut u, mut sum) = (i, 0i128);
            for _ in 0..n {
                if u == j {
                    break;
                }
                let h = next[u * n + j];
                if h == NO_HOP {
                    return true;
                }
                sum += i128::from(w0[u * n + h as usize]);
                u = h as usize;
            }
            u != j || sum != i128::from(d[ij])
        })
        .collect();
    for (h, b) in next.iter_mut().zip(bad) {
        if b {
            *h = NO_HOP;
        }
    }
    Ok(ApspPaths { apsp: Apsp { n, stride: n, dist: d }, next })
}
