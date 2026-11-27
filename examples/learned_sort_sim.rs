//! Simulation backing `docs/asymptotic/theory_learned_sort.md`.
//!
//! Sorts n i.i.d. `f64` keys from heavy-tailed, singular and atomic distributions with
//! bucket sorts that differ in the cell map and in the in-cell sort, and reports in-cell
//! key comparisons per key (the only super-linear term; every variant also spends O(n)
//! on mapping and distribution passes).
//!
//! Variants:
//! - `range`: Devroye's single bucketing over the data range `[min, max]` (n cells),
//!   3-way quicksort inside cells. Known to need compact support.
//! - `hcomp`: the known corollary (Devroye 1986, Thm 3.1 + §3.2 transformation remark):
//!   `z = (T(x) - med) / iqr` with `T` = signed log2 and sample median / IQR from 256
//!   spread keys, then `u = z / (1 + |z|)` and n equal cells on (-1, 1); 3-way quicksort.
//! - `xb3`: exponent bucketing: cell = top `12 + k` bits of the order-preserving key bits
//!   (sign, exponent, top `k = ceil(log2 n)` mantissa bits), i.e. a grid of width
//!   `2^-k ≈ 1/n` in log2 space; cells are formed by LSD radix passes over those bits
//!   (a pass is skipped when all keys share its digit); 3-way quicksort with random
//!   pivots inside cells, merge-sort fallback at depth > 3 log2(len) + 8.
//! - `xbm`: same cells, plain top-down merge sort inside cells (no duplicate handling).
//! - `xbm+h`: `xbm` after heavy-key isolation as in `src/sort/adapt.rs` (256 spread
//!   sample keys, a value is heavy if it fills >= 1/64 of the sample and >= 2 slots;
//!   heavy keys are counted in a hash map and never enter cells).
//!
//! Every output is checked against `sort_unstable` on the order-preserving bits.
//!
//! Run: `cargo run --release --example learned_sort_sim`
//! Options: `--max-log N` (largest n = 2^N, default 22), `--seeds S` (default 3).

use std::collections::HashMap;
use std::time::Instant;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform on the open interval (0, 1).
    fn unif(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.unif(), self.unif());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 32) * n as u64 >> 32) as usize
    }
}

/// Order-preserving map from `f64` bits to `u64` (total order; -0 < +0).
fn ord(x: f64) -> u64 {
    let b = x.to_bits();
    if b >> 63 == 1 { !b } else { b | 1 << 63 }
}

fn unord(o: u64) -> f64 {
    f64::from_bits(if o >> 63 == 1 { o & !(1 << 63) } else { !o })
}

type Gen = fn(&mut Rng) -> f64;

const DISTS: &[(&str, Gen)] = &[
    ("uniform", |r| r.unif()),
    // P(X > x) = 1/x, x >= 1: infinite mean.
    ("pareto1", |r| 1.0 / r.unif()),
    // P(X > x) = x^-1/2: log X is Exp(1/2).
    ("pareto.5", |r| r.unif().powi(-2)),
    ("lognorm3", |r| (3.0 * r.normal()).exp()),
    ("cauchy", |r| (std::f64::consts::PI * (r.unif() - 0.5)).tan()),
    // exp(Cauchy): log|X| is Cauchy. f64 rounds the tails to atoms at 0 and +inf.
    ("logcauchy", |r| (std::f64::consts::PI * (r.unif() - 0.5)).tan().exp()),
    // density x^-3/4 / 4 on (0, 1): f unbounded, int f^2 = inf, int f log f < inf.
    ("x^-3/4", |r| r.unif().powi(4)),
    // density 1/(x log^2(1/x)) on (0, 1/e): int f log f = inf in x, fine in log x.
    // f64 underflow turns U < 1/745 into an atom at 0.
    ("loglog0", |r| (-1.0 / r.unif()).exp()),
    // 0.5 lognormal(1) + 0.3 atom at 1 + 0.2 uniform over 16 atoms k/16.
    ("mix-atoms", |r| {
        let u = r.unif();
        if u < 0.5 {
            r.normal().exp()
        } else if u < 0.8 {
            1.0
        } else {
            (r.below(16) + 1) as f64 / 16.0
        }
    }),
    // P(X = k) = 1/k - 1/(k+1): countably many atoms, infinite mean.
    ("zipf2", |r| (1.0 / r.unif()).floor()),
    // 0.5 Cauchy + 0.5 Zipf atoms: continuous mass and atoms in the same cells.
    ("cauchy+zipf", |r| {
        if r.next() & 1 == 0 {
            (std::f64::consts::PI * (r.unif() - 0.5)).tan()
        } else {
            (1.0 / r.unif()).floor()
        }
    }),
    // lognormal(2) rounded to cents: dense grid of light atoms.
    ("lognorm2-cents", |r| ((2.0 * r.normal()).exp() * 100.0).round() / 100.0),
];

// ---------- comparison-counting in-cell sorts on order-preserving bits ----------

fn insertion(v: &mut [u64], cmp: &mut u64) {
    for i in 1..v.len() {
        let x = v[i];
        let mut j = i;
        while j > 0 {
            *cmp += 1;
            if v[j - 1] <= x {
                break;
            }
            v[j] = v[j - 1];
            j -= 1;
        }
        v[j] = x;
    }
}

fn merge_sort(v: &mut [u64], buf: &mut Vec<u64>, cmp: &mut u64) {
    let n = v.len();
    if n <= 12 {
        insertion(v, cmp);
        return;
    }
    let (a, b) = v.split_at_mut(n / 2);
    merge_sort(a, buf, cmp);
    merge_sort(b, buf, cmp);
    buf.clear();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        *cmp += 1;
        if b[j] < a[i] {
            buf.push(b[j]);
            j += 1;
        } else {
            buf.push(a[i]);
            i += 1;
        }
    }
    buf.extend_from_slice(&a[i..]);
    buf.extend_from_slice(&b[j..]);
    v.copy_from_slice(buf);
}

/// 3-way (Dijkstra) quicksort with uniformly random pivots; loops on the larger part.
/// Expected comparisons for a key of multiplicity c in a cell of C keys:
/// <= 2 + 4 ln(C / c) (the doc's Lemma 2). Merge sort below a depth budget keeps the
/// worst case at O(C log C).
fn quick3(mut v: &mut [u64], rng: &mut Rng, buf: &mut Vec<u64>, cmp: &mut u64, mut depth: u32) {
    loop {
        let n = v.len();
        if n <= 12 {
            insertion(v, cmp);
            return;
        }
        if depth == 0 {
            merge_sort(v, buf, cmp);
            return;
        }
        depth -= 1;
        let p = v[rng.below(n)];
        let (mut lt, mut i, mut gt) = (0, 0, n);
        while i < gt {
            let x = v[i];
            *cmp += 1;
            if x < p {
                v.swap(lt, i);
                lt += 1;
                i += 1;
            } else {
                *cmp += 1;
                if x > p {
                    gt -= 1;
                    v.swap(i, gt);
                } else {
                    i += 1;
                }
            }
        }
        let (left, rest) = v.split_at_mut(lt);
        let right = &mut rest[gt - lt..];
        if left.len() < right.len() {
            quick3(left, rng, buf, cmp, depth);
            v = right;
        } else {
            quick3(right, rng, buf, cmp, depth);
            v = left;
        }
    }
}

fn depth_budget(n: usize) -> u32 {
    3 * (usize::BITS - n.leading_zeros()) + 8
}

#[derive(Clone, Copy)]
enum Inner {
    Quick3,
    Merge,
}

fn sort_cells(v: &mut [u64], bounds: &[usize], inner: Inner, rng: &mut Rng, cmp: &mut u64) {
    let mut buf = Vec::new();
    for w in bounds.windows(2) {
        let c = &mut v[w[0]..w[1]];
        if c.len() > 1 {
            match inner {
                Inner::Quick3 => quick3(c, rng, &mut buf, cmp, depth_budget(c.len())),
                Inner::Merge => merge_sort(c, &mut buf, cmp),
            }
        }
    }
}

/// Stable counting sort of `v` by `cell[i] < m`; returns the cell boundaries.
fn counting_by(v: &[u64], cell: &[usize], m: usize) -> (Vec<u64>, Vec<usize>) {
    let mut start = vec![0usize; m + 1];
    for &c in cell {
        start[c + 1] += 1;
    }
    for i in 0..m {
        start[i + 1] += start[i];
    }
    let bounds = start.clone();
    let mut out = vec![0u64; v.len()];
    for (&x, &c) in v.iter().zip(cell) {
        out[start[c]] = x;
        start[c] += 1;
    }
    (out, bounds)
}

// ---------- cell maps ----------

/// Data-range single bucketing (n cells over [min, max] of the finite keys).
fn range_sort(o: &[u64], rng: &mut Rng, cmp: &mut u64) -> Vec<u64> {
    let n = o.len();
    let xs: Vec<f64> = o.iter().map(|&k| unord(k)).collect();
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &x in &xs {
        if x.is_finite() {
            lo = lo.min(x);
            hi = hi.max(x);
        }
    }
    let scale = if hi > lo { n as f64 / (hi - lo) } else { 0.0 };
    let cell: Vec<usize> = xs
        .iter()
        .map(|&x| {
            if x == f64::INFINITY {
                n - 1
            } else if x == f64::NEG_INFINITY {
                0
            } else {
                (((x - lo) * scale) as usize).min(n - 1)
            }
        })
        .collect();
    let (mut out, bounds) = counting_by(o, &cell, n);
    sort_cells(&mut out, &bounds, Inner::Quick3, rng, cmp);
    out
}

/// `i`-th of `s` spread sample positions in `0..n` (golden-ratio sequence).
fn spread(i: usize, n: usize) -> usize {
    ((((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) * n as u64) >> 32) as usize
}

/// Signed log2 that is monotone on all finite and infinite f64: positives map to
/// [0, 2100], negatives to [-2100, 0].
fn slog(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x.signum() * (1076.0 + x.abs().log2()).max(0.0)
    }
}

/// Known corollary: fixed log transform, sample location/scale, compactification
/// z / (1 + |z|), n equal cells on (-1, 1).
fn hcomp_sort(o: &[u64], rng: &mut Rng, cmp: &mut u64) -> Vec<u64> {
    let n = o.len();
    let mut s: Vec<f64> = (0..256).map(|i| slog(unord(o[spread(i, n)]))).collect();
    s.sort_by(f64::total_cmp);
    let med = s[128];
    let iqr = (s[192] - s[64]).max(1e-9);
    let cell: Vec<usize> = o
        .iter()
        .map(|&k| {
            let z = (slog(unord(k)) - med) / iqr;
            let u = if z.is_finite() { z / (1.0 + z.abs()) } else { z.signum() };
            (((u + 1.0) * 0.5 * n as f64) as usize).min(n - 1)
        })
        .collect();
    let (mut out, bounds) = counting_by(o, &cell, n);
    sort_cells(&mut out, &bounds, Inner::Quick3, rng, cmp);
    out
}

/// Exponent bucketing: cells = top (12 + k) bits of the order-preserving bits,
/// LSD radix passes of 11 bits over those bits (skipping constant digits).
/// Returns (sorted keys, radix passes run).
fn xb_sort(o: &[u64], inner: Inner, rng: &mut Rng, cmp: &mut u64) -> (Vec<u64>, u32) {
    let n = o.len();
    let k = (usize::BITS - (n.max(2) - 1).leading_zeros()).min(52);
    let low = 52 - k; // bits below the cell index
    let mut a = o.to_vec();
    let mut b = vec![0u64; n];
    let mut passes = 0;
    let mut shift = low;
    while shift < 64 {
        let bits = (64 - shift).min(11);
        let mask = (1u64 << bits) - 1;
        let mut cnt = vec![0usize; 1 << bits];
        for &x in &a {
            cnt[((x >> shift) & mask) as usize] += 1;
        }
        if cnt.iter().filter(|&&c| c > 0).count() > 1 {
            let mut sum = 0;
            for c in cnt.iter_mut() {
                let t = *c;
                *c = sum;
                sum += t;
            }
            for &x in &a {
                let d = ((x >> shift) & mask) as usize;
                b[cnt[d]] = x;
                cnt[d] += 1;
            }
            std::mem::swap(&mut a, &mut b);
            passes += 1;
        }
        shift += bits;
    }
    let mut bounds = vec![0];
    for i in 1..n {
        if a[i] >> low != a[i - 1] >> low {
            bounds.push(i);
        }
    }
    bounds.push(n);
    sort_cells(&mut a, &bounds, inner, rng, cmp);
    (a, passes)
}

/// Heavy-key isolation (rule of `src/sort/adapt.rs`) in front of `xbm`.
fn xbm_heavy_sort(o: &[u64], rng: &mut Rng, cmp: &mut u64) -> Vec<u64> {
    let n = o.len();
    let mut sc: HashMap<u64, usize> = HashMap::new();
    for i in 0..256 {
        *sc.entry(o[spread(i, n)]).or_default() += 1;
    }
    let mut heavy: HashMap<u64, usize> =
        sc.into_iter().filter(|&(_, c)| c >= 4).map(|(k, _)| (k, 0)).collect();
    let mut light = Vec::with_capacity(n);
    for &x in o {
        match heavy.get_mut(&x) {
            Some(c) => *c += 1,
            None => light.push(x),
        }
    }
    let (sorted, _) = xb_sort(&light, Inner::Merge, rng, cmp);
    let mut hk: Vec<(u64, usize)> = heavy.into_iter().collect();
    hk.sort_unstable();
    // Merge the heavy runs into the sorted light keys (O(n + h) after the sort).
    let mut out = Vec::with_capacity(n);
    let mut j = 0;
    for (k, c) in hk {
        while j < sorted.len() && sorted[j] < k {
            out.push(sorted[j]);
            j += 1;
        }
        out.extend(std::iter::repeat_n(k, c));
    }
    out.extend_from_slice(&sorted[j..]);
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str, d: u32| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .map_or(d, |v| v.parse().expect("integer option"))
    };
    let max_log = opt("--max-log", 22);
    let seeds = opt("--seeds", 3) as u64;
    let logs: Vec<u32> = (14..=max_log).step_by(2).collect();
    println!("in-cell comparisons per key, mean over {seeds} seeds; last column: xb3 ns/key and radix passes");
    println!();
    println!("| dist | n | range | hcomp | xb3 | xbm | xbm+h | xb3 ns/key (passes) |");
    println!("|---|---|---|---|---|---|---|---|");
    for &(name, draw) in DISTS {
        for &lg in &logs {
            let n = 1usize << lg;
            let mut tot = [0f64; 5];
            let mut ns = 0f64;
            let mut passes = 0;
            for seed in 0..seeds {
                let mut rng = Rng(0xD1B5_4A32_D192_ED03 ^ (seed << 32) ^ lg as u64);
                let o: Vec<u64> = (0..n).map(|_| ord(draw(&mut rng))).collect();
                let mut want = o.clone();
                want.sort_unstable();
                let mut c = [0u64; 5];
                let r = range_sort(&o, &mut rng, &mut c[0]);
                assert!(r == want, "range {name}");
                let r = hcomp_sort(&o, &mut rng, &mut c[1]);
                assert!(r == want, "hcomp {name}");
                let t = Instant::now();
                let (r, p) = xb_sort(&o, Inner::Quick3, &mut rng, &mut c[2]);
                ns += t.elapsed().as_nanos() as f64 / n as f64;
                passes = p;
                assert!(r == want, "xb3 {name}");
                let (r, _) = xb_sort(&o, Inner::Merge, &mut rng, &mut c[3]);
                assert!(r == want, "xbm {name}");
                let r = xbm_heavy_sort(&o, &mut rng, &mut c[4]);
                assert!(r == want, "xbm+h {name}");
                for i in 0..5 {
                    tot[i] += c[i] as f64 / n as f64;
                }
            }
            let s = seeds as f64;
            println!(
                "| {name} | 2^{lg} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.0} ({passes}) |",
                tot[0] / s,
                tot[1] / s,
                tot[2] / s,
                tot[3] / s,
                tot[4] / s,
                ns / s
            );
        }
    }
}
