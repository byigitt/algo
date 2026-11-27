//! LSD radix sort for the final k keys: three 11-bit passes, all histograms
//! from one read, passes whose digit is constant skipped. Scratch is `len`
//! keys, taken from the candidate buffer's spare tail when it is large enough.

const BITS: u32 = 11;
const RADIX: usize = 1 << BITS;
const MASK: u32 = RADIX as u32 - 1;

/// Below this length `sort_unstable` wins (measured on M4).
pub const MIN_LEN: usize = 2048;

/// Sorts `keys` ascending using `scratch` (at least `keys.len()` long).
pub fn sort(keys: &mut [u32], scratch: &mut [u32]) {
    let n = keys.len();
    if n < MIN_LEN {
        keys.sort_unstable();
        return;
    }
    let scratch = &mut scratch[..n];
    let mut hist = [[0u32; RADIX]; 3];
    for &k in keys.iter() {
        hist[0][(k & MASK) as usize] += 1;
        hist[1][((k >> BITS) & MASK) as usize] += 1;
        hist[2][(k >> (2 * BITS)) as usize] += 1;
    }
    let mut in_keys = true;
    for (pass, h) in hist.iter_mut().enumerate() {
        // A digit shared by every key leaves the order unchanged.
        if h.iter().any(|&c| c as usize == n) {
            continue;
        }
        let mut sum = 0;
        for c in h.iter_mut() {
            let t = *c;
            *c = sum;
            sum += t;
        }
        let shift = pass as u32 * BITS;
        let (src, dst): (&[u32], &mut [u32]) =
            if in_keys { (&*keys, &mut *scratch) } else { (&*scratch, &mut *keys) };
        for &k in src {
            let d = ((k >> shift) & MASK) as usize;
            dst[h[d] as usize] = k;
            h[d] += 1;
        }
        in_keys = !in_keys;
    }
    if !in_keys {
        keys.copy_from_slice(scratch);
    }
}
