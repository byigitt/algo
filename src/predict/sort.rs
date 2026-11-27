//! Displacement Sort (Bai & Coester, "Sorting with Predictions", NeurIPS
//! 2023, Algorithm 2): bucket sort the items by predicted rank, then insert
//! them in that order into a finger search structure whose finger is the
//! last inserted item. Theorem 1.3: `O(sum_i log(2 + eta_i))` comparisons,
//! `eta_i = |predicted rank - true rank|`.
//!
//! Finger structures:
//! - [`FingerTree`]: level-linked B+-tree (Huddleston–Mehlhorn style
//!   finger search). Insertion at distance `d` from the finger costs
//!   `O(log(2 + d))` comparisons and amortized `O(log(2 + d) + LEAF)` time,
//!   so comparisons and time both follow the theorem (up to the leaf shift).
//! - [`local_insertion_sort_by`]: a plain sorted `Vec`, galloping from the
//!   finger index. Same comparisons, time `O(n + inversions)` and
//!   inversions `<= sum eta_i` (Diaconis–Graham), so it wins for small
//!   errors and is quadratic for bad ones.
//! - [`displacement_sort_by`]: the `Vec` until the shifted-element count
//!   passes `SHIFT_BUDGET * n`, then bulk-loads the `Vec` into a
//!   [`FingerTree`] (no comparisons) and continues there. Comparisons are
//!   unchanged; worst-case time `O(n log n)`.

use super::search::lower_bound_by;

const NIL: u32 = u32::MAX;
/// Leaf capacity (keys) and inner fan-out.
pub const LEAF: usize = 64;
pub const FAN: usize = 16;
/// Average shifted keys per key the array phase of [`displacement_sort_by`]
/// may spend before switching to the tree.
pub const SHIFT_BUDGET: usize = 64;

struct Leaf<T> {
    keys: Vec<T>,
    prev: u32,
    next: u32,
    parent: u32,
}

struct Inner<T> {
    kids: Vec<u32>,
    /// `mins[j]` = smallest key under `kids[j]`. Never changes once set for
    /// a non-leftmost node (see [`FingerTree::insert`]); `mins[0]` of a
    /// leftmost node may be stale and is never read.
    mins: Vec<T>,
    prev: u32,
    next: u32,
    parent: u32,
}

#[derive(Clone, Copy)]
enum Entry {
    /// Gallop from the finger position.
    Finger,
    /// Answer near the node's start (search came from the left neighbour).
    FromLeft,
    /// Answer near the node's end.
    FromRight,
    /// Reached from above: plain binary search.
    Bin,
}

/// Sorted multiset with finger insertion: keys are kept in a B+-tree whose
/// nodes are linked to both neighbours on their level. Insert walks up from
/// the finger leaf, testing at each level the current node and one
/// neighbour; if both miss, every key under the neighbour lies between the
/// finger and the new key, so reaching level `h` implies distance
/// `>= (FAN/2)^(h-1) * LEAF/2`. The way down binary searches each inner node
/// and gallops in the leaf when it never left level 0.
///
/// Equal keys go after existing equal keys (upper bound), so a node's
/// minimum only changes if the node is the leftmost on its level.
pub struct FingerTree<T, L> {
    leaves: Vec<Leaf<T>>,
    inners: Vec<Inner<T>>,
    root: u32,
    /// Number of inner levels (0: the root is a leaf).
    height: u32,
    finger: u32,
    fpos: usize,
    len: usize,
    less: L,
}

impl<T: Copy, L: FnMut(&T, &T) -> bool> FingerTree<T, L> {
    pub fn new(less: L) -> Self {
        FingerTree {
            leaves: vec![Leaf { keys: Vec::with_capacity(LEAF + 1), prev: NIL, next: NIL, parent: NIL }],
            inners: Vec::new(),
            root: 0,
            height: 0,
            finger: 0,
            fpos: 0,
            len: 0,
            less,
        }
    }

    /// Bulk load sorted `keys` (no comparisons), finger on `keys[finger]`.
    /// Nodes are filled to 3/4 so the next insertions do not split at once.
    pub fn from_sorted(keys: &[T], finger: usize, less: L) -> Self {
        let mut t = Self::new(less);
        let n = keys.len();
        if n == 0 {
            return t;
        }
        t.leaves.clear();
        let nl = n.div_ceil(LEAF * 3 / 4);
        for i in 0..nl {
            let (a, b) = (i * n / nl, (i + 1) * n / nl);
            let mut v = Vec::with_capacity(LEAF + 1);
            v.extend_from_slice(&keys[a..b]);
            let prev = if i == 0 { NIL } else { i as u32 - 1 };
            let next = if i + 1 == nl { NIL } else { i as u32 + 1 };
            t.leaves.push(Leaf { keys: v, prev, next, parent: NIL });
            if (a..b).contains(&finger.min(n - 1)) {
                t.finger = i as u32;
                t.fpos = finger.min(n - 1) - a;
            }
        }
        t.len = n;
        // Build inner levels over `level` (ids of the level below, in order).
        let mut level: Vec<u32> = (0..nl as u32).collect();
        let mut lvl = 0;
        while level.len() > 1 {
            let m = level.len();
            let np = m.div_ceil(FAN * 3 / 4);
            let base = t.inners.len() as u32;
            let mut up = Vec::with_capacity(np);
            for i in 0..np {
                let (a, b) = (i * m / np, (i + 1) * m / np);
                let id = base + i as u32;
                let kids = level[a..b].to_vec();
                let mins = kids.iter().map(|&k| t.min_of(lvl, k)).collect();
                for &k in &kids {
                    t.set_parent(lvl, k, id);
                }
                let prev = if i == 0 { NIL } else { id - 1 };
                let next = if i + 1 == np { NIL } else { id + 1 };
                t.inners.push(Inner { kids, mins, prev, next, parent: NIL });
                up.push(id);
            }
            level = up;
            lvl += 1;
        }
        t.root = level[0];
        t.height = lvl;
        t
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    fn prev(&self, lvl: u32, x: u32) -> u32 {
        if lvl == 0 { self.leaves[x as usize].prev } else { self.inners[x as usize].prev }
    }

    #[inline(always)]
    fn next(&self, lvl: u32, x: u32) -> u32 {
        if lvl == 0 { self.leaves[x as usize].next } else { self.inners[x as usize].next }
    }

    #[inline(always)]
    fn parent(&self, lvl: u32, x: u32) -> u32 {
        if lvl == 0 { self.leaves[x as usize].parent } else { self.inners[x as usize].parent }
    }

    #[inline(always)]
    fn set_parent(&mut self, lvl: u32, x: u32, p: u32) {
        if lvl == 0 {
            self.leaves[x as usize].parent = p;
        } else {
            self.inners[x as usize].parent = p;
        }
    }

    #[inline(always)]
    fn min_of(&self, lvl: u32, x: u32) -> T {
        if lvl == 0 { self.leaves[x as usize].keys[0] } else { self.inners[x as usize].mins[0] }
    }

    /// `v < min(x)`.
    #[inline(always)]
    fn below_min(&mut self, v: &T, lvl: u32, x: u32) -> bool {
        let m = self.min_of(lvl, x);
        (self.less)(v, &m)
    }

    /// Leaf and position where `v` goes (after equal keys).
    fn locate(&mut self, v: &T) -> (u32, usize) {
        let mut x = self.finger;
        let mut lvl = 0;
        // Bounds of `x` already known to hold after moving up a level.
        let (mut left_known, mut right_known) = (false, false);
        let (mut z, entry) = loop {
            if !left_known && self.prev(lvl, x) != NIL && self.below_min(v, lvl, x) {
                let y = self.prev(lvl, x);
                if self.prev(lvl, y) == NIL || !self.below_min(v, lvl, y) {
                    break (y, if lvl == 0 { Entry::FromRight } else { Entry::Bin });
                }
                x = self.parent(lvl, x);
                lvl += 1;
                (left_known, right_known) = (false, true);
                continue;
            }
            let nx = self.next(lvl, x);
            if right_known || nx == NIL || self.below_min(v, lvl, nx) {
                break (x, if lvl == 0 { Entry::Finger } else { Entry::Bin });
            }
            let ny = self.next(lvl, nx);
            if ny == NIL || self.below_min(v, lvl, ny) {
                break (nx, if lvl == 0 { Entry::FromLeft } else { Entry::Bin });
            }
            x = self.parent(lvl, x);
            lvl += 1;
            (left_known, right_known) = (true, false);
        };
        let less = &mut self.less;
        while lvl > 0 {
            let mins = &self.inners[z as usize].mins[1..];
            let j = mins.partition_point(|m| !less(v, m));
            z = self.inners[z as usize].kids[j];
            lvl -= 1;
        }
        let keys = &self.leaves[z as usize].keys;
        let le = |x: &T| !less(v, x);
        let pos = match entry {
            Entry::Finger => lower_bound_by(keys, self.fpos, le),
            Entry::FromLeft => lower_bound_by(keys, 0, le),
            Entry::FromRight => lower_bound_by(keys, keys.len(), le),
            Entry::Bin => keys.partition_point(le),
        };
        (z, pos)
    }

    /// Inserts `v` after any equal keys; the finger moves to it.
    pub fn insert(&mut self, v: T) {
        let (leaf, pos) = if self.len == 0 { (self.root, 0) } else { self.locate(&v) };
        // `pos >= 1` unless `leaf` is leftmost, so mins of other nodes stay.
        self.leaves[leaf as usize].keys.insert(pos, v);
        self.len += 1;
        self.finger = leaf;
        self.fpos = pos;
        if self.leaves[leaf as usize].keys.len() > LEAF {
            self.split_leaf(leaf);
        }
    }

    fn split_leaf(&mut self, a: u32) {
        let mid = LEAF.div_ceil(2);
        let mut right = Vec::with_capacity(LEAF + 1);
        right.extend_from_slice(&self.leaves[a as usize].keys[mid..]);
        self.leaves[a as usize].keys.truncate(mid);
        let b = self.leaves.len() as u32;
        let (next, parent) = (self.leaves[a as usize].next, self.leaves[a as usize].parent);
        let bmin = right[0];
        self.leaves.push(Leaf { keys: right, prev: a, next, parent });
        self.leaves[a as usize].next = b;
        if next != NIL {
            self.leaves[next as usize].prev = b;
        }
        if self.finger == a && self.fpos >= mid {
            self.finger = b;
            self.fpos -= mid;
        }
        self.add_child(0, a, b, bmin);
    }

    fn split_inner(&mut self, lvl: u32, a: u32) {
        let mid = FAN.div_ceil(2);
        let node = &mut self.inners[a as usize];
        let kids = node.kids.split_off(mid);
        let mins = node.mins.split_off(mid);
        let (next, parent) = (node.next, node.parent);
        let b = self.inners.len() as u32;
        let bmin = mins[0];
        for &k in &kids {
            self.set_parent(lvl - 1, k, b);
        }
        self.inners.push(Inner { kids, mins, prev: a, next, parent });
        self.inners[a as usize].next = b;
        if next != NIL {
            self.inners[next as usize].prev = b;
        }
        self.add_child(lvl, a, b, bmin);
    }

    /// Hooks node `b` (level `lvl`, min `bmin`) in right after its left
    /// neighbour `a` under `a`'s parent.
    fn add_child(&mut self, lvl: u32, a: u32, b: u32, bmin: T) {
        let p = self.parent(lvl, a);
        if p == NIL {
            let r = self.inners.len() as u32;
            let amin = self.min_of(lvl, a);
            self.inners.push(Inner { kids: vec![a, b], mins: vec![amin, bmin], prev: NIL, next: NIL, parent: NIL });
            self.set_parent(lvl, a, r);
            self.set_parent(lvl, b, r);
            self.root = r;
            self.height += 1;
            return;
        }
        let node = &mut self.inners[p as usize];
        let i = node.kids.iter().position(|&k| k == a).expect("child under its parent");
        node.kids.insert(i + 1, b);
        node.mins.insert(i + 1, bmin);
        if node.kids.len() > FAN {
            self.split_inner(lvl + 1, p);
        }
    }

    /// Keys in order (leaf 0 is always the leftmost leaf).
    pub fn write_to(&self, out: &mut [T]) {
        assert_eq!(out.len(), self.len);
        let mut at = 0;
        let mut l = 0;
        while l != NIL {
            let keys = &self.leaves[l as usize].keys;
            out[at..at + keys.len()].copy_from_slice(keys);
            at += keys.len();
            l = self.leaves[l as usize].next;
        }
    }
}

/// `v` reordered by predicted rank (stable counting sort; predictions
/// `>= n` count as `n - 1`). No comparisons.
pub fn by_prediction<T: Copy>(v: &[T], pred: &[usize]) -> Vec<T> {
    let n = v.len();
    assert_eq!(pred.len(), n);
    if n == 0 {
        return Vec::new();
    }
    let mut start = vec![0u32; n + 1];
    for &p in pred {
        start[p.min(n - 1) + 1] += 1;
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let mut out = vec![v[0]; n];
    for (&x, &p) in v.iter().zip(pred) {
        let s = &mut start[p.min(n - 1)];
        out[*s as usize] = x;
        *s += 1;
    }
    out
}

/// Displacement Sort on [`FingerTree`] only.
pub fn displacement_sort_tree_by<T: Copy>(v: &mut [T], pred: &[usize], less: impl FnMut(&T, &T) -> bool) {
    let arrival = by_prediction(v, pred);
    let mut t = FingerTree::new(less);
    for &x in &arrival {
        t.insert(x);
    }
    t.write_to(v);
}

/// Mannila's local insertion sort on a `Vec` in predicted order (gallop
/// from the previous insertion point). Comparisons as Displacement Sort;
/// time `O(n + sum eta)`, quadratic worst case.
pub fn local_insertion_sort_by<T: Copy>(v: &mut [T], pred: &[usize], less: impl FnMut(&T, &T) -> bool) {
    let arrival = by_prediction(v, pred);
    let (out, _) = array_phase(&arrival, less, usize::MAX);
    v.copy_from_slice(&out);
}

/// Inserts `arrival` into a sorted `Vec` until more than `budget` keys have
/// been shifted. Returns the `Vec`, the finger and how many keys went in.
fn array_phase<T: Copy>(arrival: &[T], mut less: impl FnMut(&T, &T) -> bool, budget: usize) -> (Vec<T>, usize) {
    let mut out: Vec<T> = Vec::with_capacity(arrival.len());
    let mut finger = 0;
    let mut moved = 0usize;
    for &x in arrival {
        let pos = lower_bound_by(&out, finger, |y| !less(&x, y));
        moved += out.len() - pos;
        out.insert(pos, x);
        finger = pos;
        if moved > budget {
            break;
        }
    }
    (out, finger)
}

/// Displacement Sort: `Vec` phase, switching to a [`FingerTree`] once the
/// shifted-key count exceeds `SHIFT_BUDGET * n`. `pred[i]` is the predicted
/// rank of `v[i]` (any values; `>= n` clamps to `n - 1`).
/// `O(sum log(2 + eta_i))` comparisons, `O(n log n)` worst-case time.
pub fn displacement_sort_by<T: Copy>(v: &mut [T], pred: &[usize], mut less: impl FnMut(&T, &T) -> bool) {
    let arrival = by_prediction(v, pred);
    let n = v.len();
    let (out, finger) = array_phase(&arrival, &mut less, SHIFT_BUDGET.saturating_mul(n));
    if out.len() == n {
        v.copy_from_slice(&out);
        return;
    }
    let mut t = FingerTree::from_sorted(&out, finger, &mut less);
    for &x in &arrival[out.len()..] {
        t.insert(x);
    }
    t.write_to(v);
}

/// [`displacement_sort_by`] with `<`.
pub fn displacement_sort<T: Copy + Ord>(v: &mut [T], pred: &[usize]) {
    displacement_sort_by(v, pred, |a, b| a < b);
}
