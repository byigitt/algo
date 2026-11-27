//! Buffer extraction (GrailSort / Huang–Langston style): move the first
//! occurrence of up to `want` distinct values to the front of the slice,
//! sorted, keeping every other element in its original relative order.

/// Returns the number of keys collected into `v[..k]`. The scan stops after
/// `16 * want` elements: with fewer distinct values than that the buffer is
/// simply smaller, and the scan cost stays O(√n log n) instead of
/// O(n log k) (GrailSort scans everything). Moves: O(scanned + k²).
pub(super) fn collect_keys<T, F: FnMut(&T, &T) -> bool>(v: &mut [T], want: usize, is_less: &mut F) -> usize {
    let n = v.len();
    if n == 0 || want == 0 {
        return 0;
    }
    // Keys occupy v[h0 .. h0 + h], sorted and distinct.
    let (mut h0, mut h) = (0usize, 1usize);
    let limit = n.min(want.saturating_mul(16));
    let mut i = 1;
    while i < limit && h < want {
        let keys = &v[h0..h0 + h];
        let x = &v[i];
        let r = keys.partition_point(|k| is_less(k, x));
        if r == h || is_less(x, &keys[r]) {
            // Bring the key block up to i (the skipped duplicates move left
            // in order), then insert v[i] at rank r.
            if h0 + h < i {
                v[h0..i].rotate_left(h);
                h0 = i - h;
            }
            v[h0 + r..=i].rotate_right(1);
            h += 1;
        }
        i += 1;
    }
    v[..h0 + h].rotate_left(h0);
    h
}
