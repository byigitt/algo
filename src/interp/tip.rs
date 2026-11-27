//! TIP: three-point interpolation search (Jarratt–Nudds linear fractions).

use super::guard::{guarded, scan_backward, scan_forward, tiny};
use super::{Key, LowerBound};

/// Jarratt–Nudds: position where the linear fraction through
/// `(x0, y0), (x1, y1), (x2, y2)` crosses zero (`y_i = keys[x_i] - q`),
/// paper Eq. 2. Exact for linear data; may return NaN/inf on duplicate
/// values, which [`to_pos`] maps into range.
#[inline(always)]
fn jn(x0: f64, y0: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let a = x1 - x2;
    let b = x1 - x0;
    let num = y1 * a * b * (y2 - y0);
    let den = y2 * a * (y0 - y1) + y0 * b * (y1 - y2);
    x1 + num / den
}

/// Clamp a float prediction into `[lo, hi]` (NaN ⇒ `lo`).
#[inline(always)]
fn to_pos(e: f64, lo: usize, hi: usize) -> usize {
    e.max(lo as f64).min(hi as f64) as usize
}

#[inline(always)]
fn y<K: Key>(v: K, q: f64) -> f64 {
    v.to_u64() as f64 - q
}

/// First, middle and last key, cached so the first fit costs no loads.
#[derive(Clone, Copy)]
struct Ends<K> {
    first: K,
    last: K,
    mid: usize,
    mid_val: K,
}

impl<K: Key> Ends<K> {
    fn new(keys: &[K]) -> Self {
        let n = keys.len();
        let at = |i: usize| keys.get(i).copied().unwrap_or_default();
        Ends { first: at(0), last: at(n.saturating_sub(1)), mid: n / 2, mid_val: at(n / 2) }
    }
}

/// The paper's TIP (Algorithm 3 / `tip.h`) with real comparisons: brackets
/// move only on keys compared against `q`, so results are exact. Guard
/// `G = 8`: a prediction within `G` of the previous one or of a bracket end
/// switches to an unbounded linear scan, as in the paper. Deviation: the
/// paper skips the bracket update when the old and new probe hold equal
/// keys; that can cycle forever between two equal keys, so here the bracket
/// always moves (the fit may then degenerate to the far bracket, which the
/// guard turns into a scan).
pub struct Tip<'a, K, const W: usize = 16, const G: usize = 8> {
    keys: &'a [K],
    ends: Ends<K>,
}

impl<'a, K: Key, const W: usize, const G: usize> Tip<'a, K, W, G> {
    /// `keys` must be sorted ascending. O(1) extra memory.
    pub fn new(keys: &'a [K]) -> Self {
        debug_assert!(keys.is_sorted());
        Tip { keys, ends: Ends::new(keys) }
    }
}

impl<K: Key, const W: usize, const G: usize> LowerBound<K> for Tip<'_, K, W, G> {
    #[inline]
    fn lower_bound(&self, q: K) -> usize {
        let keys = self.keys;
        let n = keys.len();
        if n <= W.max(3) {
            return tiny(keys, q);
        }
        let e = self.ends;
        if q <= e.first {
            return 0;
        }
        if q > e.last {
            return n;
        }
        let qf = q.to_u64() as f64;
        // Brackets: keys[lx] < q <= keys[rx]; answer in [lx + 1, rx].
        let (mut lx, mut ly) = (0, y(e.first, qf));
        let (mut rx, mut ry) = (n - 1, y(e.last, qf));
        let (mut mx, mut mv) = (e.mid, e.mid_val);
        let mut my = y(mv, qf);
        let mut ex = to_pos(jn(0.0, ly, mx as f64, my, rx as f64, ry), 1, n - 1);
        loop {
            if ex.abs_diff(mx) <= G {
                // Sequential search from the prediction (clamped into the bracket).
                let ex = ex.clamp(lx + 1, rx);
                return if keys[ex] >= q {
                    scan_backward::<K, W>(keys, lx + 1, ex, q)
                } else {
                    scan_forward::<K, W>(keys, ex + 1, rx, q)
                };
            }
            let ev = keys[ex];
            if mv < q {
                (lx, ly) = (mx, my);
            } else {
                (rx, ry) = (mx, my);
            }
            if ex + G >= rx {
                return scan_backward::<K, W>(keys, lx + 1, rx, q);
            }
            if ex <= lx + G {
                return scan_forward::<K, W>(keys, lx + 1, rx, q);
            }
            (mx, mv) = (ex, ev);
            my = y(mv, qf);
            ex = to_pos(jn(lx as f64, ly, mx as f64, my, rx as f64, ry), lx + 1, rx);
        }
    }
}

/// Three-point fit through the two bracket points and the newest probe.
struct ThreePoint<K> {
    q: K,
    qf: f64,
    n: usize,
    lx: f64,
    ly: f64,
    rx: f64,
    ry: f64,
}

impl<K: Key> ThreePoint<K> {
    #[inline(always)]
    fn next(&mut self, pos: usize, v: K) -> usize {
        let (px, py) = (pos as f64, y(v, self.qf));
        let next = jn(self.lx, self.ly, px, py, self.rx, self.ry);
        if v < self.q {
            (self.lx, self.ly) = (px, py);
        } else {
            (self.rx, self.ry) = (px, py);
        }
        to_pos(next, 0, self.n)
    }
}

/// TIP predictor driven by the progress-guarded block-probe loop:
/// O(log n) worst case, O(1) memory. The fit uses the two brackets and the
/// newest probe.
pub struct GuardedTip<'a, K, const W: usize = 32> {
    keys: &'a [K],
    ends: Ends<K>,
}

impl<'a, K: Key, const W: usize> GuardedTip<'a, K, W> {
    /// `keys` must be sorted ascending. O(1) extra memory.
    pub fn new(keys: &'a [K]) -> Self {
        debug_assert!(keys.is_sorted());
        GuardedTip { keys, ends: Ends::new(keys) }
    }
}

impl<K: Key, const W: usize> LowerBound<K> for GuardedTip<'_, K, W> {
    #[inline]
    fn lower_bound(&self, q: K) -> usize {
        let keys = self.keys;
        let n = keys.len();
        if n <= W.max(3) {
            return tiny(keys, q);
        }
        let e = self.ends;
        if q <= e.first {
            return 0;
        }
        if q > e.last {
            return n;
        }
        let qf = q.to_u64() as f64;
        let mut fit = ThreePoint { q, qf, n, lx: 0.0, ly: y(e.first, qf), rx: (n - 1) as f64, ry: y(e.last, qf) };
        let (mx, my) = (e.mid as f64, y(e.mid_val, qf));
        let p = to_pos(jn(fit.lx, fit.ly, mx, my, fit.rx, fit.ry), 0, n);
        // The cached middle key is a free first probe.
        let (lo, hi) = if e.mid_val < q {
            (fit.lx, fit.ly) = (mx, my);
            (e.mid + 1, n - 1)
        } else {
            (fit.rx, fit.ry) = (mx, my);
            (1, e.mid)
        };
        guarded::<K, W>(keys, q, lo, hi, p, |pos, v| fit.next(pos, v))
    }
}
