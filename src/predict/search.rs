//! Lower bound from a predicted position: exponential search outward from
//! the prediction, then binary search inside the bracket it found.

/// `keys.partition_point(&mut below)` when the answer is predicted to be
/// near `p` (clamped to `[0, len]`). `below` must be monotone over `keys`
/// (true on a prefix, false on the rest).
///
/// With `eta = |p - answer|`, `below` runs at most
/// `2 + 2 * ceil(log2(1 + eta))` times: one probe at `p`, a doubling walk
/// whose last step is the first one reaching past the answer
/// (`ceil(log2(eta))` probes), then `partition_point` on a bracket of
/// fewer than `eta` keys. Worst case (any `p`) `2 * log2(len) + O(1)`.
#[inline]
pub fn lower_bound_by<T>(keys: &[T], p: usize, mut below: impl FnMut(&T) -> bool) -> usize {
    let n = keys.len();
    let p = p.min(n);
    let (lo, hi);
    if p < n && below(&keys[p]) {
        // Answer in (p, n].
        let mut l = p + 1;
        let mut step = 1;
        loop {
            let i = p + step;
            if i >= n {
                hi = n;
                break;
            }
            if !below(&keys[i]) {
                hi = i;
                break;
            }
            l = i + 1;
            step *= 2;
        }
        lo = l;
    } else {
        // Answer in [0, p].
        let mut h = p;
        let mut step = 1;
        loop {
            if step > p {
                lo = 0;
                break;
            }
            let i = p - step;
            if below(&keys[i]) {
                lo = i + 1;
                break;
            }
            h = i;
            step *= 2;
        }
        hi = h;
    }
    lo + keys[lo..hi].partition_point(below)
}

/// `keys.partition_point(|&x| x < q)` searched outward from prediction `p`.
#[inline]
pub fn lower_bound<T: Ord>(keys: &[T], q: &T, p: usize) -> usize {
    lower_bound_by(keys, p, |x| x < q)
}
