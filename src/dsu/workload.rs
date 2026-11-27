//! Workload drivers: connected components over an edge stream and Kruskal's
//! minimum spanning forest, generic over the [`UnionFind`] variant.

use super::UnionFind;
use crate::graph::generate::Rng;

/// Undirected weighted edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightedEdge {
    pub u: u32,
    pub v: u32,
    pub w: u32,
}

/// Attaches uniform random `u32` weights to `edges`.
pub fn with_random_weights(edges: &[(u32, u32)], seed: u64) -> Vec<WeightedEdge> {
    let mut rng = Rng::new(seed);
    edges.iter().map(|&(u, v)| WeightedEdge { u, v, w: rng.next_u64() as u32 }).collect()
}

/// Feeds `edges` to `d.union` in order; calls `merged` for every edge that
/// joined two sets and stops as soon as it returns `true`.
///
/// With `DIST > 0` the stream is software-pipelined: the slots of the
/// endpoints of edge `i + DIST` are prefetched, and for edge `i + DIST/2`
/// (whose slots should have arrived by then) the parent slots are prefetched.
#[inline(always)]
fn stream<D: UnionFind, T: Copy, const DIST: usize>(
    d: &mut D,
    edges: &[T],
    ends: impl Fn(T) -> (u32, u32),
    mut merged: impl FnMut(T) -> bool,
) {
    if DIST == 0 {
        for &e in edges {
            let (a, b) = ends(e);
            if d.union(a, b) && merged(e) {
                return;
            }
        }
        return;
    }
    let half = DIST / 2;
    let head = edges.len().saturating_sub(DIST);
    for (i, &e) in edges[..head].iter().enumerate() {
        let (fa, fb) = ends(edges[i + DIST]);
        d.prefetch(fa);
        d.prefetch(fb);
        if half > 0 {
            let (ha, hb) = ends(edges[i + half]);
            d.prefetch_parent(ha);
            d.prefetch_parent(hb);
        }
        let (a, b) = ends(e);
        if d.union(a, b) && merged(e) {
            return;
        }
    }
    for &e in &edges[head..] {
        let (a, b) = ends(e);
        if d.union(a, b) && merged(e) {
            return;
        }
    }
}

/// Number of connected components of the graph on `0..n` with `edges`
/// (prefetch distance `DIST`, 0 = no prefetching). Stops early once one
/// component remains.
pub fn count_components<D: UnionFind, const DIST: usize>(n: usize, edges: &[(u32, u32)]) -> usize {
    let mut d = D::new(n);
    let mut comps = n;
    stream::<D, _, DIST>(&mut d, edges, |e| e, |_| {
        comps -= 1;
        comps == 1
    });
    comps
}

/// Kruskal over edges already sorted by weight: total weight of the minimum
/// spanning forest. Stops after `n - 1` merges.
pub fn kruskal_sorted<D: UnionFind, const DIST: usize>(n: usize, sorted: &[WeightedEdge]) -> u64 {
    let mut d = D::new(n);
    let mut total = 0u64;
    let mut left = n.saturating_sub(1);
    stream::<D, _, DIST>(&mut d, sorted, |e| (e.u, e.v), |e| {
        total += e.w as u64;
        left -= 1;
        left == 0
    });
    total
}

/// Kruskal including the sort (copies `edges`, `sort_unstable_by_key` on
/// the weight).
pub fn kruskal<D: UnionFind, const DIST: usize>(n: usize, edges: &[WeightedEdge]) -> u64 {
    let mut e = edges.to_vec();
    e.sort_unstable_by_key(|e| e.w);
    kruskal_sorted::<D, DIST>(n, &e)
}

/// Kruskal with a one-pass bucket scatter instead of a full sort, plus
/// filtering (from Filter-Kruskal): edges are distributed by the top bits of
/// `w - min_w` into at most 2048 weight-ordered buckets of ~1000+ edges.
/// Each bucket is sorted only when the scan reaches it, which keeps the sort
/// in L1/L2, and once the previous bucket merged fewer than half of its
/// edges (the giant component has formed), the bucket is first filtered with
/// `same`, so mostly the surviving inter-component edges get sorted. Same
/// result as [`kruskal`]; extra memory: one copy of the edges, like
/// [`kruskal`], plus the bucket offsets.
pub fn bucket_kruskal<D: UnionFind, const DIST: usize>(n: usize, edges: &[WeightedEdge]) -> u64 {
    let m = edges.len();
    if m == 0 {
        return 0;
    }
    let (lo, hi) = edges.iter().fold((u32::MAX, 0), |(a, b), e| (a.min(e.w), b.max(e.w)));
    let bits = (usize::BITS - (m / 1024).leading_zeros()).min(11);
    let shift = (u32::BITS - (hi - lo).leading_zeros()).saturating_sub(bits);
    // `shift` can be 32 (one bucket for a full-range span): shift in u64.
    let key = |e: &WeightedEdge| ((e.w - lo) as u64 >> shift) as usize;
    let nb = key(&WeightedEdge { u: 0, v: 0, w: hi }) + 1;
    let mut start = vec![0usize; nb + 1];
    for e in edges {
        start[key(e) + 1] += 1;
    }
    for b in 0..nb {
        start[b + 1] += start[b];
    }
    let mut pos = start.clone();
    let mut out = vec![WeightedEdge { u: 0, v: 0, w: 0 }; m];
    for e in edges {
        let k = key(e);
        out[pos[k]] = *e;
        pos[k] += 1;
    }

    let mut d = D::new(n);
    let mut total = 0u64;
    let mut left = n.saturating_sub(1);
    let mut filter = false;
    for b in 0..nb {
        let bucket = &mut out[start[b]..start[b + 1]];
        let len = if filter { retain_unconnected::<D, DIST>(&mut d, bucket) } else { bucket.len() };
        let bucket = &mut bucket[..len];
        bucket.sort_unstable_by_key(|e| e.w);
        let mut merged = 0;
        stream::<D, _, DIST>(&mut d, bucket, |e| (e.u, e.v), |e| {
            total += e.w as u64;
            merged += 1;
            left -= 1;
            left == 0
        });
        if left == 0 {
            break;
        }
        filter = 2 * merged < len;
    }
    total
}

/// Compacts the edges whose endpoints are in different sets to the front of
/// `e` (unstable); returns their count. Prefetches like [`stream`].
fn retain_unconnected<D: UnionFind, const DIST: usize>(d: &mut D, e: &mut [WeightedEdge]) -> usize {
    let mut k = 0;
    for i in 0..e.len() {
        if DIST > 0
            && let Some(f) = e.get(i + DIST)
        {
            d.prefetch(f.u);
            d.prefetch(f.v);
        }
        let x = e[i];
        e[k] = x;
        k += !d.same(x.u, x.v) as usize;
    }
    k
}

/// Below this many edges Filter-Kruskal sorts and scans.
const FILTER_BASE: usize = 4096;

struct Forest<D> {
    d: D,
    total: u64,
    left: usize,
}

/// Filter-Kruskal (Osipov, Sanders, Singler, ALENEX'09): quicksort-style
/// partition around a random pivot weight, recurse on the light half, then
/// drop heavy edges whose endpoints are already connected before recursing on
/// them. Most heavy edges of dense-ish graphs are filtered and never sorted.
/// Same result as [`kruskal`] (copies `edges`).
pub fn filter_kruskal<D: UnionFind>(n: usize, edges: &[WeightedEdge]) -> u64 {
    let mut e = edges.to_vec();
    let mut f = Forest { d: D::new(n), total: 0, left: n.saturating_sub(1) };
    let mut rng = Rng::new(0xF117_E4ED);
    filter_rec(&mut f, &mut e, &mut rng);
    f.total
}

fn filter_rec<D: UnionFind>(f: &mut Forest<D>, e: &mut [WeightedEdge], rng: &mut Rng) {
    if f.left == 0 {
        return;
    }
    if e.len() > FILTER_BASE {
        let pick = |rng: &mut Rng| e[rng.below(e.len() as u64) as usize].w;
        let (a, b, c) = (pick(rng), pick(rng), pick(rng));
        let pivot = a.max(b).min(a.min(b).max(c));
        let mut k = partition(e, |x| x.w <= pivot);
        if k == e.len() {
            // Pivot is the maximum weight: split off the edges equal to it.
            k = partition(e, |x| x.w < pivot);
        }
        if k != 0 {
            let (light, heavy) = e.split_at_mut(k);
            filter_rec(f, light, rng);
            if f.left == 0 {
                return;
            }
            let d = &mut f.d;
            let kept = partition(heavy, |x| !d.same(x.u, x.v));
            filter_rec(f, &mut heavy[..kept], rng);
            return;
        }
        // All weights equal: fall through to the base case.
    }
    e.sort_unstable_by_key(|x| x.w);
    for x in e.iter() {
        if f.d.union(x.u, x.v) {
            f.total += x.w as u64;
            f.left -= 1;
            if f.left == 0 {
                return;
            }
        }
    }
}

/// Moves the elements satisfying `pred` to the front (unstable); returns
/// their count. `pred` is called exactly once per element, in order.
fn partition<T>(e: &mut [T], mut pred: impl FnMut(&T) -> bool) -> usize {
    let mut k = 0;
    for j in 0..e.len() {
        if pred(&e[j]) {
            e.swap(k, j);
            k += 1;
        }
    }
    k
}
