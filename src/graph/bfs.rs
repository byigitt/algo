//! BFS variants. All return identical distance vectors.

use std::collections::VecDeque;

use super::{Csr, UNREACHED};

/// Baseline 1: petgraph-style top-down BFS with a `VecDeque` and the distance
/// array doubling as the visited set.
pub fn bfs_vecdeque(g: &Csr, src: u32) -> Vec<u32> {
    let n = g.n();
    let mut dist = vec![UNREACHED; n];
    if n == 0 {
        return dist;
    }
    let mut q = VecDeque::new();
    dist[src as usize] = 0;
    q.push_back(src);
    while let Some(u) = q.pop_front() {
        let d = dist[u as usize] + 1;
        for &v in g.neighbors(u) {
            if dist[v as usize] == UNREACHED {
                dist[v as usize] = d;
                q.push_back(v);
            }
        }
    }
    dist
}

/// Baseline 2: tight top-down BFS; a preallocated `Vec` used as a FIFO (every
/// vertex enters at most once, so `n` slots suffice).
pub fn bfs_queue(g: &Csr, src: u32) -> Vec<u32> {
    let n = g.n();
    let mut dist = vec![UNREACHED; n];
    if n == 0 {
        return dist;
    }
    let mut q: Vec<u32> = Vec::with_capacity(n);
    dist[src as usize] = 0;
    q.push(src);
    let mut head = 0;
    while head < q.len() {
        let u = q[head];
        head += 1;
        let d = dist[u as usize] + 1;
        for &v in g.neighbors(u) {
            if dist[v as usize] == UNREACHED {
                dist[v as usize] = d;
                q.push(v);
            }
        }
    }
    dist
}

#[inline(always)]
fn test_bit(bits: &[u64], v: u32) -> bool {
    bits[(v >> 6) as usize] >> (v & 63) & 1 != 0
}

#[inline(always)]
fn set_bit(bits: &mut [u64], v: u32) {
    bits[(v >> 6) as usize] |= 1 << (v & 63);
}

/// Top-down BFS with a bitset visited set (n/8 bytes, L1/L2 resident for
/// 1M vertices) so the hot test does not touch the 4n-byte distance array.
/// Level-synchronous: the queue is processed one level at a time, so the
/// distance is a register instead of a load of `dist[u]`.
pub fn bfs_bitset(g: &Csr, src: u32) -> Vec<u32> {
    let n = g.n();
    let mut dist = vec![UNREACHED; n];
    if n == 0 {
        return dist;
    }
    let mut visited = vec![0u64; n.div_ceil(64)];
    let mut q: Vec<u32> = Vec::with_capacity(n);
    set_bit(&mut visited, src);
    dist[src as usize] = 0;
    q.push(src);
    let (mut head, mut level) = (0, 0u32);
    while head < q.len() {
        level += 1;
        let end = q.len();
        while head < end {
            let u = q[head];
            head += 1;
            for &v in g.neighbors(u) {
                let (w, b) = ((v >> 6) as usize, 1u64 << (v & 63));
                if visited[w] & b == 0 {
                    visited[w] |= b;
                    dist[v as usize] = level;
                    q.push(v);
                }
            }
        }
    }
    dist
}

/// Switching thresholds for [`bfs_direction_optimizing_with`].
#[derive(Clone, Copy, Debug)]
pub struct DoParams {
    /// Top-down → bottom-up when frontier arcs `m_f > m_u / alpha`
    /// (`m_u` = arcs incident to unvisited vertices) ...
    pub alpha: u64,
    /// ... and `m_f > gamma * ceil(n / 64)` (the bottom-up bitmap scan cost).
    /// 0 disables this floor (plain Beamer).
    pub gamma: u64,
    /// Bottom-up → top-down when the frontier shrinks below `n / beta`.
    pub beta: u64,
}

impl Default for DoParams {
    /// Tuned on M4 (see docs/results/graph.md).
    fn default() -> Self {
        DoParams { alpha: 8, gamma: 1, beta: 24 }
    }
}

/// Direction of one BFS level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    TopDown,
    BottomUp,
}

/// Direction-optimizing BFS (Beamer, Asanović, Patterson, SC'12) with
/// [`DoParams::default`].
pub fn bfs_direction_optimizing(g: &Csr, src: u32) -> Vec<u32> {
    direction_optimizing(g, src, DoParams::default(), None)
}

/// Direction-optimizing BFS with explicit thresholds.
///
/// - Top-down levels expand a frontier array into a second one (swapped per
///   level). If a single hub can exceed the bottom-up floor, top-down tests
///   a visited bitset from the start. Otherwise it tests `dist` until the
///   first switch. Bottom-up folds zero-degree vertices into the bitset
///   (their distances stay UNREACHED).
/// - Bottom-up levels iterate the set bits of `!visited` word by word
///   (`trailing_zeros`), so finished regions cost one load per 64 vertices,
///   and stop each vertex's scan at the first neighbor in the frontier bitmap.
pub fn bfs_direction_optimizing_with(g: &Csr, src: u32, p: DoParams) -> Vec<u32> {
    direction_optimizing(g, src, p, None)
}

/// Like [`bfs_direction_optimizing_with`], also returning the direction taken
/// at each level (level `i` computes the vertices at distance `i + 1`).
pub fn bfs_direction_optimizing_traced(g: &Csr, src: u32, p: DoParams) -> (Vec<u32>, Vec<Direction>) {
    let mut trace = Vec::new();
    let dist = direction_optimizing(g, src, p, Some(&mut trace));
    (dist, trace)
}

fn direction_optimizing(g: &Csr, src: u32, p: DoParams, mut trace: Option<&mut Vec<Direction>>) -> Vec<u32> {
    let n = g.n();
    let mut dist = vec![UNREACHED; n];
    if n == 0 {
        return dist;
    }
    assert!((src as usize) < n, "source out of range");
    let alpha = p.alpha.max(1);
    let beta = p.beta.max(1);
    let words = n.div_ceil(64);
    let floor = p.gamma.saturating_mul(words as u64);
    let offsets = g.offsets();
    let deg = |v: u32| (offsets[v as usize + 1] - offsets[v as usize]) as u64;
    let max_deg = g.max_degree() as u64;

    // Top-down frontier `queue[..q_len]` and the buffer for the next one,
    // swapped after each level. Zeroed allocations: only the pages the widest
    // frontier touches get faulted in.
    let mut queue = vec![0u32; n];
    let mut next = vec![0u32; n];
    let mut q_len = 1;
    // An empty visited set selects the distance-only top-down kernel.
    // The frontier bitmaps are needed only at the first bottom-up switch.
    let mut visited: Vec<u64> = Vec::new();
    let mut front: Vec<u64> = Vec::new();
    let mut nextb: Vec<u64> = Vec::new();

    if max_deg > floor {
        // A single hub can span the bottom-up floor. Its neighbors scatter
        // across dist, so use the more compact visited array from the start.
        visited.resize(words, 0);
        set_bit(&mut visited, src);
    }
    dist[src as usize] = 0;
    queue[0] = src;
    // Arcs incident to unvisited vertices or to the current frontier. Exact
    // unless `m_open_stale`: levels whose frontier cannot trigger a switch
    // skip the degree sum, and the next switch test recomputes it from `dist`.
    let mut m_open = g.m() as u64;
    let mut m_open_stale = false;
    // Exact arc count of the current frontier, when already known.
    let mut m_front: Option<u64> = None;
    let mut n_f = 1u64;
    let mut level = 0u32;
    let mut top_down = true;

    loop {
        if top_down {
            // Beamer: go bottom-up when m_f * alpha > m_u, m_u = m_open - m_f.
            // Added floor: a bottom-up step always scans all n/64 visited
            // words, so it cannot beat top-down while m_f <= gamma * n/64.
            // Without it, the tail of a high-diameter graph (grid) flips to
            // bottom-up for hundreds of tiny levels, each costing n/64 loads.
            // m_f <= n_f * max_deg, so skip the exact degree sum (a pass over
            // the frontier) while even that bound cannot trigger the switch.
            let bound = n_f.saturating_mul(max_deg);
            let switch = bound > floor && {
                if m_open_stale {
                    m_open = open_arcs(offsets, &dist, level);
                    m_open_stale = false;
                }
                bound.saturating_mul(alpha.saturating_add(1)) > m_open && {
                    let m_f = *m_front.get_or_insert_with(|| queue[..q_len].iter().map(|&v| deg(v)).sum());
                    m_f > floor && m_f.saturating_mul(alpha) > m_open - m_f
                }
            };
            if switch {
                // Queue → bitmap.
                if front.is_empty() {
                    let tracked = !visited.is_empty();
                    visited.resize(words, 0);
                    front = vec![0u64; words];
                    nextb = vec![0u64; words];
                    if tracked {
                        init_visited::<true>(&mut visited, &dist, offsets);
                    } else {
                        init_visited::<false>(&mut visited, &dist, offsets);
                    }
                } else {
                    front.fill(0);
                }
                for &v in &queue[..q_len] {
                    set_bit(&mut front, v);
                }
                top_down = false;
                continue;
            }
            level += 1;
            if let Some(t) = trace.as_deref_mut() {
                t.push(Direction::TopDown);
            }
            let next_len = if visited.is_empty() {
                top_down_level(g, &queue[..q_len], &mut next, &mut dist, level)
            } else {
                top_down_level_bitset(g, &queue[..q_len], &mut next, &mut visited, &mut dist, level)
            };
            if next_len == 0 {
                break;
            }
            // Arcs just scanned. Summed in a separate pass, not in the
            // expansion loop (slower on x86, see top_down_level), and only
            // while switching is possible: a high-diameter graph (grid) has
            // thousands of small levels and never needs m_open.
            match m_front {
                Some(m_f) => m_open -= m_f,
                None if bound > floor => m_open -= queue[..q_len].iter().map(|&v| deg(v)).sum::<u64>(),
                None => m_open_stale = true,
            }
            std::mem::swap(&mut queue, &mut next);
            q_len = next_len;
            m_front = None;
            n_f = q_len as u64;
        } else {
            level += 1;
            if let Some(t) = trace.as_deref_mut() {
                t.push(Direction::BottomUp);
            }
            let (count, m_next) = bottom_up_level(g, &front, &mut nextb, &mut visited, &mut dist, level);
            std::mem::swap(&mut front, &mut nextb);
            if count == 0 {
                break;
            }
            m_open -= m_front.expect("bottom-up frontier arcs are always known");
            m_front = Some(m_next);
            let shrinking = count < n_f;
            n_f = count;
            if shrinking && count < n as u64 / beta {
                // Bitmap → queue.
                q_len = 0;
                for (w, &word) in front.iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        queue[q_len] = (w as u32) << 6 | bits.trailing_zeros();
                        q_len += 1;
                        bits &= bits - 1;
                    }
                }
                top_down = true;
            }
        }
    }
    dist
}

/// Expands the frontier `queue` (one level), writing the next frontier to
/// the front of `next`. Returns the next frontier size.
///
/// The loop is the plain `dist`-testing queue loop, which on the grid on x86
/// (Intel Core Ultra 9 275HX) ran faster than each of these, measured
/// variant by variant: a visited-bitset test-and-set (neighbors `v - 1` and
/// `v + 1` share a word, so the tests chain through the stores to it), a
/// `Vec::push` instead of the indexed write, and summing degrees here
/// instead of in a separate pass.
///
/// Kept out of line: inlined into the big driver, LLVM generated a loop
/// ~1.7x slower on the grid.
#[inline(never)]
fn top_down_level(g: &Csr, queue: &[u32], next: &mut [u32], dist: &mut [u32], level: u32) -> usize {
    let mut k = 0;
    for &u in queue {
        for &v in g.neighbors(u) {
            if dist[v as usize] == UNREACHED {
                dist[v as usize] = level;
                next[k] = v;
                k += 1;
            }
        }
    }
    k
}

/// [`top_down_level`] using the smaller visited bitset for random probes.
#[inline(never)]
fn top_down_level_bitset(
    g: &Csr,
    queue: &[u32],
    next: &mut [u32],
    visited: &mut [u64],
    dist: &mut [u32],
    level: u32,
) -> usize {
    let mut k = 0;
    for &u in queue {
        for &v in g.neighbors(u) {
            let (w, b) = ((v >> 6) as usize, 1u64 << (v & 63));
            if visited[w] & b == 0 {
                visited[w] |= b;
                dist[v as usize] = level;
                next[k] = v;
                k += 1;
            }
        }
    }
    k
}

/// Arcs incident to the vertices at distance `level` (the current frontier)
/// or unvisited; no vertex is farther than `level` yet.
#[inline(never)]
fn open_arcs(offsets: &[u32], dist: &[u32], level: u32) -> u64 {
    dist.iter()
        .zip(offsets.windows(2))
        .map(|(&d, o)| if d >= level { u64::from(o[1] - o[0]) } else { 0 })
        .sum()
}

/// At the first switch, fold zero-degree vertices and padding into the
/// visited set. Reconstruct earlier visits from `dist` only if top-down
/// traversed without a bitset.
///
/// The flags go to bytes first, then each 8 bytes are packed into 8 bits by
/// one multiply. Packing bit by bit (`bits |= flag << i`) took 1.2–3 ms per
/// BFS on RMAT/ER on x86 (n = 2^20); this takes 0.3–0.4 ms.
#[inline(never)]
fn init_visited<const TRACKED: bool>(visited: &mut [u64], dist: &[u32], offsets: &[u32]) {
    for (w, (word, d)) in visited.iter_mut().zip(dist.chunks(64)).enumerate() {
        let o = &offsets[w * 64..=w * 64 + d.len()];
        let mut flags = [0u8; 64];
        for ((f, &x), pair) in flags.iter_mut().zip(d).zip(o.windows(2)) {
            *f = u8::from(!TRACKED && x != UNREACHED) | u8::from(pair[0] == pair[1]);
        }
        let mut bits = if d.len() < 64 { !0u64 << d.len() } else { 0 };
        for (j, b) in flags.as_chunks::<8>().0.iter().enumerate() {
            // Byte j of x is 0 or 1; the product gathers byte j into bit
            // 56 + j (all partial products are distinct powers of two).
            let x = u64::from_le_bytes(*b);
            bits |= (x.wrapping_mul(0x0102_0408_1020_4080) >> 56) << (8 * j);
        }
        *word |= bits;
    }
}

/// One bottom-up level: every unvisited vertex (set bits of `!visited`)
/// searches its neighbors for one in `front`; stops at the first hit.
/// Writes the new frontier to `next` and returns (its size, its arcs).
#[inline(never)]
fn bottom_up_level(
    g: &Csr,
    front: &[u64],
    next: &mut [u64],
    visited: &mut [u64],
    dist: &mut [u32],
    level: u32,
) -> (u64, u64) {
    let mut count = 0u64;
    let mut m_next = 0u64;
    for (w, (vis, nxt)) in visited.iter_mut().zip(next.iter_mut()).enumerate() {
        let mut todo = !*vis;
        let mut found = 0u64;
        while todo != 0 {
            let i = todo.trailing_zeros();
            todo &= todo - 1;
            let v = (w as u32) << 6 | i;
            let nb = g.neighbors(v);
            for &u in nb {
                if test_bit(front, u) {
                    found |= 1 << i;
                    dist[v as usize] = level;
                    m_next += nb.len() as u64;
                    break;
                }
            }
        }
        *nxt = found;
        *vis |= found;
        count += found.count_ones() as u64;
    }
    (count, m_next)
}
