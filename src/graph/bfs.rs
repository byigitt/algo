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
/// - Top-down levels use a sparse queue and a visited bitset.
/// - Bottom-up levels iterate the set bits of `!visited` word by word
///   (`trailing_zeros`), so finished regions cost one load per 64 vertices,
///   and stop each vertex's scan at the first neighbor in the frontier bitmap.
/// - Zero-degree vertices are folded into `visited` on the first bottom-up
///   switch so bottom-up never visits them (their distance stays UNREACHED).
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

    let mut visited = vec![0u64; words];
    // Padding bits past n count as visited so `!visited` never yields them.
    if !n.is_multiple_of(64) {
        visited[words - 1] = !0u64 << (n % 64);
    }
    // One FIFO for all top-down levels; the frontier is `queue[head..]`.
    let mut queue: Vec<u32> = Vec::with_capacity(n);
    let mut head = 0;
    // Frontier bitmaps, allocated on the first bottom-up switch.
    let mut front: Vec<u64> = Vec::new();
    let mut nextb: Vec<u64> = Vec::new();
    let mut isolated_folded = false;

    set_bit(&mut visited, src);
    dist[src as usize] = 0;
    queue.push(src);
    // Arcs incident to unvisited vertices or to the current frontier.
    let mut m_open = g.m() as u64;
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
            let switch = bound > floor
                && bound.saturating_mul(alpha.saturating_add(1)) > m_open
                && {
                    let m_f = *m_front.get_or_insert_with(|| queue[head..].iter().map(|&v| deg(v)).sum());
                    m_f > floor && m_f.saturating_mul(alpha) > m_open - m_f
                };
            if switch {
                // Queue → bitmap.
                if front.is_empty() {
                    front = vec![0u64; words];
                    nextb = vec![0u64; words];
                } else {
                    front.fill(0);
                }
                for &v in &queue[head..] {
                    set_bit(&mut front, v);
                }
                if !isolated_folded {
                    isolated_folded = true;
                    for (w, word) in visited.iter_mut().enumerate() {
                        let base = w * 64;
                        let o = &offsets[base..=(base + 64).min(n)];
                        let mut iso = 0u64;
                        for (i, pair) in o.windows(2).enumerate() {
                            iso |= ((pair[0] == pair[1]) as u64) << i;
                        }
                        *word |= iso;
                    }
                }
                top_down = false;
                continue;
            }
            level += 1;
            if let Some(t) = trace.as_deref_mut() {
                t.push(Direction::TopDown);
            }
            let expanded = top_down_level(g, &mut queue, &mut head, &mut visited, &mut dist, level);
            if head == queue.len() {
                break;
            }
            m_open -= expanded;
            m_front = None;
            n_f = (queue.len() - head) as u64;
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
                queue.clear();
                head = 0;
                for (w, &word) in front.iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        queue.push((w as u32) << 6 | bits.trailing_zeros());
                        bits &= bits - 1;
                    }
                }
                top_down = true;
            }
        }
    }
    dist
}

/// Expands the frontier `queue[*head..]` (one level), appending the next
/// frontier. Returns the number of arcs scanned. Kept out of line: inlined
/// into the big driver, LLVM generated a loop ~1.7x slower on the grid.
#[inline(never)]
fn top_down_level(
    g: &Csr,
    queue: &mut Vec<u32>,
    head: &mut usize,
    visited: &mut [u64],
    dist: &mut [u32],
    level: u32,
) -> u64 {
    let end = queue.len();
    let mut expanded = 0u64;
    for i in *head..end {
        let nb = g.neighbors(queue[i]);
        expanded += nb.len() as u64;
        for &v in nb {
            let (w, b) = ((v >> 6) as usize, 1u64 << (v & 63));
            if visited[w] & b == 0 {
                visited[w] |= b;
                dist[v as usize] = level;
                queue.push(v);
            }
        }
    }
    *head = end;
    expanded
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
