//! Paired small-batch KS rules. Run with --bench for tester-only timings.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

// xoroshiro128++ with SplitMix64 initialization; one stream per experiment tuple.
struct Rng(u64, u64);

impl Rng {
    fn new(depth: usize, law: usize, trial: u64) -> Self {
        fn mix(mut x: u64) -> u64 {
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        }
        let key = 0xb0d128b605681f73 ^ ((depth as u64) << 56) ^ ((law as u64) << 48) ^ trial;
        Self(mix(key), mix(key.wrapping_add(0x9e3779b97f4a7c15)))
    }

    fn next(&mut self) -> u64 {
        let a = self.0;
        let b = self.1 ^ a;
        let out = a.wrapping_add(self.1).rotate_left(17).wrapping_add(a);
        self.0 = a.rotate_left(49) ^ b ^ (b << 21);
        self.1 = b.rotate_left(28);
        out
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Law {
    Null,
    Trail,
    Tent,
    Global,
}
const LAWS: [Law; 4] = [Law::Null, Law::Trail, Law::Tent, Law::Global];
const UNIT: u64 = 1 << 53;

// The simulator alone sees the CDF. Both schedules receive the same leaves.
fn grid_cdf(depth: usize, law: Law, rng: &mut Rng) -> Vec<u64> {
    let grid = 1 << depth;
    let eps = 4.0 / grid as f64;
    let bits = rng.next();
    let y = if law == Law::Trail {
        (0..26).fold(0.0, |tail, i| (tail + 1.0 + ((bits >> i) & 1) as f64) / 4.0)
    } else {
        0.25 + 0.5 * (bits >> 11) as f64 / UNIT as f64
    };
    // Smaller root on the increasing branch of d ln(R/d).
    let radius = 0.25;
    let (mut lo, mut hi) = (0.0, radius / std::f64::consts::E);
    if law == Law::Trail {
        assert!(eps < hi);
        for _ in 0..64 {
            let mid = (lo + hi) * 0.5;
            if mid * (radius / mid).ln() < eps {
                lo = mid
            } else {
                hi = mid
            }
        }
    }
    let edges: Vec<_> = (0..=grid)
        .map(|k| {
            let u = k as f64 / grid as f64;
            let dist = (u - y).abs();
            let g = match law {
                Law::Null => 0.0,
                Law::Trail => (hi * (radius / dist).ln()).clamp(0.0, eps),
                Law::Tent => (eps - dist).max(0.0),
                Law::Global => 2.0 * eps * u.min(1.0 - u),
            };
            ((u + g) * UNIT as f64).round() as u64
        })
        .collect();
    assert_eq!((edges[0], edges[grid]), (0, UNIT));
    assert!(edges.windows(2).all(|w| w[0] <= w[1]));
    edges
}

#[derive(Clone, Copy)]
struct Level {
    offset: usize,
    width: usize,
    duration: usize,
}

#[derive(Clone, Copy, Default)]
struct Range {
    lo: i64,
    hi: i64,
}

impl Range {
    fn join(self, other: Self, left_error: i64) -> Self {
        Self {
            lo: self.lo.min(other.lo + left_error),
            hi: self.hi.max(other.hi + left_error),
        }
    }
}

struct Tester {
    depth: usize,
    log_batch: usize,
    n: usize,
    levels: Vec<Level>,
    counts: Vec<usize>,
    pending: Vec<Range>,
    peak_pairs: usize,
    paper: i64,
}

impl Tester {
    fn new(depth: usize, batch: usize, n: usize, prefix: bool) -> Self {
        assert!(batch >= 2 && batch.is_power_of_two());
        assert!(n.is_power_of_two() && n >= 1 << depth);
        assert!((1..=16).contains(&depth), "leaf IDs fit in u16");
        let batch = batch.min(1 << depth);
        let mut words = 0;
        let levels = (0..=depth)
            .map(|j| {
                let width = batch.min(1 << j);
                let level = Level {
                    offset: words,
                    width,
                    duration: n / ((1 << j) / width),
                };
                // Level zero is only the DP root.
                if j > 0 {
                    words += width;
                }
                level
            })
            .collect();
        let log_batch = batch.ilog2() as usize;
        let max_pairs = (1 + depth.saturating_sub(log_batch)) * batch.min(1 << depth) / 2;
        Self {
            depth,
            log_batch,
            n,
            levels,
            counts: vec![0; words],
            pending: Vec::with_capacity(if prefix { max_pairs } else { 0 }),
            peak_pairs: 0,
            paper: 0,
        }
    }

    // Active spatial windows are nested. Charge the sample to its deepest
    // active level now and pass its count to ancestors at batch boundaries.
    #[inline]
    fn observe_scalar(&mut self, leaf: u16, phase: usize) {
        let leaf = usize::from(leaf);
        let bits = usize::BITS - (leaf ^ phase).leading_zeros();
        let shift = (bits as usize).saturating_sub(self.log_batch);
        let level = self.levels[self.depth - shift];
        self.counts[level.offset + ((leaf >> shift) & (level.width - 1))] += 1;
    }

    // A slice can be any part of the current finest-level window.
    fn observe_slice(&mut self, leaves: &[u16], phase: usize) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // The runtime feature check guards every call to the AVX2 kernel.
            unsafe { observe_avx2(self, leaves, phase) };
            return;
        }
        for &leaf in leaves {
            self.observe_scalar(leaf, phase);
        }
    }

    fn close<const PAPER: bool, const PREFIX: bool>(&mut self, end: usize) {
        for j in (1..=self.depth).rev() {
            let level = self.levels[j];
            if !end.is_multiple_of(level.duration) {
                break;
            }
            let first = (end / level.duration - 1) * level.width;
            // Child extrema for this window occupy the top of the stack.
            // Overwrite each pair in place, retaining older partial windows.
            let base = if !PREFIX || j == self.depth {
                self.pending.len()
            } else {
                self.pending.len() - level.width
            };
            // Keep errors in units of 1/n. All window lengths divide n.
            let multiplier = (self.n / level.duration) as i64;
            let expectation = (self.n >> j) as i64;
            let inverse_weight = (j * j).min(self.depth + 1) as i64;
            for i in (0..level.width).step_by(2) {
                let left = std::mem::take(&mut self.counts[level.offset + i]);
                let right = std::mem::take(&mut self.counts[level.offset + i + 1]);
                let a = left as i64 * multiplier - expectation;
                let b = right as i64 * multiplier - expectation;
                if PAPER {
                    self.paper = self.paper.max(inverse_weight * a.abs().max(b.abs()));
                }
                if j > 1 {
                    let parent = self.levels[j - 1];
                    self.counts[parent.offset + (((first + i) / 2) % parent.width)] += left + right;
                }
                if !PREFIX {
                    continue;
                }
                if j == self.depth {
                    self.pending
                        .push(Range::default().join(Range::default(), a));
                } else {
                    self.pending[base + i / 2] =
                        self.pending[base + i].join(self.pending[base + i + 1], a);
                }
            }
            if PREFIX {
                self.pending.truncate(base + level.width / 2);
                self.peak_pairs = self.peak_pairs.max(self.pending.len());
            }
        }
    }

    fn prefix(&self) -> i64 {
        assert_eq!(self.pending.len(), 1);
        self.pending[0].hi.max(-self.pending[0].lo)
    }

    fn prefix_words(&self) -> usize {
        self.counts.len() + 2 * self.peak_pairs
    }
}

// Convert eight leaf IDs to counter indices at once. All inputs to the
// floating-point exponent extraction fit exactly in a binary32 significand.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn observe_avx2(tester: &mut Tester, leaves: &[u16], phase: usize) {
    use std::arch::x86_64::*;
    let log_b = tester.log_batch as i32;
    let mask = _mm256_set1_epi32((1 << log_b) - 1);
    // The biased exponent of (diff | (B-1)), minus (126 + lg B), gives
    // max(0, bit_length(diff) - lg B), just as in the scalar feed.
    let exp_zero = _mm256_set1_epi32(126 + log_b);
    // Every reachable level has width B, so base(shift) = base(0) - shift*B.
    let level_end = _mm256_set1_epi32((tester.counts.len() - (1 << log_b)) as i32);
    let window = _mm256_set1_epi32(phase as i32);
    let log_b = _mm_cvtsi32_si128(log_b);
    let (blocks, tail) = leaves.as_chunks::<8>();
    for block in blocks {
        // The unaligned load reads exactly the eight u16s in this block.
        let v = _mm256_cvtepu16_epi32(unsafe { _mm_loadu_si128(block.as_ptr().cast()) });
        let diff = _mm256_or_si256(_mm256_xor_si256(v, window), mask);
        let exponent = _mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(diff)));
        let shift = _mm256_sub_epi32(exponent, exp_zero);
        let local = _mm256_and_si256(_mm256_srlv_epi32(v, shift), mask);
        let base = _mm256_sub_epi32(level_end, _mm256_sll_epi32(shift, log_b));
        let indices = _mm256_add_epi32(base, local);
        let mut lanes = [0u32; 8];
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), indices) };
        // Apply increments one at a time so duplicate lanes accumulate.
        for i in lanes {
            tester.counts[i as usize] += 1;
        }
    }
    for &leaf in tail {
        tester.observe_scalar(leaf, phase);
    }
}

// Benchmark reference from ks_compare: same per-level sink updates and floating-point
// finalizer, specialized to prefix DP enabled and dyadic leaf IDs as input.
struct PerLevel {
    l: usize,
    eps: f64,
    tau: Vec<u64>,
    width: Vec<usize>,
    base: Vec<usize>,
    cnt: Vec<Vec<u32>>,
    wt: Vec<f64>,
    pend: Vec<Vec<(f64, f64)>>,
    pend_base: Vec<usize>,
    parents: Vec<(f64, f64)>,
    tau_mask: u64,
    path: f64,
    bucket: f64,
}

impl PerLevel {
    fn new(l: u32, lg_b: u32, lg_n: u32, eps: f64) -> PerLevel {
        let lu = l as usize;
        let tau: Vec<u64> = (0..=l)
            .map(|j| {
                if j <= lg_b {
                    1u64 << lg_n
                } else {
                    1u64 << (lg_n - (j - lg_b))
                }
            })
            .collect();
        let width: Vec<usize> = (0..=l).map(|j| (1usize << j).min(1 << lg_b)).collect();
        // paper: Delta = eps * max(1/j^2, 1/(lg(1/eps)+3)) / 20, lg(1/eps) + 3 = L + 1.
        let wt = (0..=l)
            .map(|j| {
                if j == 0 {
                    1.0
                } else {
                    (1.0 / (j * j) as f64).max(1.0 / (l + 1) as f64)
                }
            })
            .collect();
        PerLevel {
            l: lu,
            eps,
            tau_mask: tau[lu] - 1,
            tau,
            // one extra sink slot per level makes counting branch-free (not counted as a word)
            cnt: width.iter().map(|&w| vec![0; w + 1]).collect(),
            width,
            base: vec![0; lu + 1],
            wt,
            pend: vec![Vec::new(); lu + 1],
            pend_base: vec![0; lu + 1],
            parents: Vec::new(),
            path: 0.0,
            bucket: 0.0,
        }
    }

    #[inline]
    fn feed(&mut self, leaf: u16, s: u64) {
        for j in 1..=self.l {
            let d = (usize::from(leaf) >> (self.l - j)).wrapping_sub(self.base[j]);
            let w = self.width[j];
            self.cnt[j][d.min(w)] += 1;
        }
        if s & self.tau_mask == 0 {
            self.finalize(s);
        }
    }

    /// Close every level whose batch ends at sample s, finest to coarsest.
    fn finalize(&mut self, s: u64) {
        let l = self.l;
        for j in (1..=l).rev() {
            if !s.is_multiple_of(self.tau[j]) {
                continue;
            }
            let base = self.base[j];
            let w = self.width[j];
            let p = 1.0 / (1u64 << j) as f64;
            let tj = self.tau[j] as f64;
            let scale = 1.0 / (self.eps * self.wt[j]);
            let mut parents = std::mem::take(&mut self.parents);
            parents.clear();
            let mut left = (0.0, 0.0, 0.0);
            for k in 0..w {
                let idx = base + k;
                let e = self.cnt[j][k] as f64 / tj - p;
                self.cnt[j][k] = 0;
                self.bucket = self.bucket.max(e.abs() * scale);
                let (mx, mn) = if j == l {
                    (0.0, 0.0)
                } else {
                    self.pend[j][idx - self.pend_base[j]]
                };
                if idx.is_multiple_of(2) {
                    left = (e, mx, mn);
                } else {
                    let (el, mxl, mnl) = left;
                    parents.push((mxl.max(el + mx), mnl.min(el + mn)));
                }
            }
            if j < l {
                let used = base + w - self.pend_base[j];
                self.pend[j].drain(..used);
                self.pend_base[j] = base + w;
            }
            if j == 1 {
                let (mx, mn) = parents[0];
                self.path = mx.max(-mn) / self.eps;
            } else {
                self.pend[j - 1].extend_from_slice(&parents);
            }
            self.parents = parents;
            self.base[j] += w;
        }
    }
}

#[derive(Clone, Copy)]
struct Scores {
    paper: i64,
    prefix: i64,
    paper_large: i64,
}

struct Trial {
    scores: Scores,
    prefix_words: usize,
    large_counters: usize,
}

fn simulate(depth: usize, law: Law, trial: u64) -> Trial {
    let grid = 1 << depth;
    let n = grid * grid / 4;
    let mut rng = Rng::new(depth, law as usize, trial);
    let edges = grid_cdf(depth, law, &mut rng);
    let mut small = Tester::new(depth, depth.pow(2).next_power_of_two(), n, true);
    let mut large = Tester::new(depth, depth.pow(3).next_power_of_two(), n, false);
    let step = small.levels[depth].duration;
    for start in (0..n).step_by(step) {
        let phase = start / (n / grid);
        // Simulator scratch. Hand the tester slices entirely inside this
        // window, as a buffered caller would; the tester retains no leaves.
        let mut leaves = [0u16; 256];
        for offset in (0..step).step_by(leaves.len()) {
            let len = (step - offset).min(leaves.len());
            for slot in &mut leaves[..len] {
                let q = rng.next() >> 11;
                let mut leaf = (q >> (53 - depth)) as usize;
                while q < edges[leaf] {
                    leaf -= 1;
                }
                *slot = leaf as u16;
                large.observe_scalar(*slot, phase);
            }
            small.observe_slice(&leaves[..len], phase);
        }
        small.close::<true, true>(start + step);
        large.close::<true, false>(start + step);
    }
    Trial {
        scores: Scores {
            paper: small.paper,
            prefix: small.prefix(),
            paper_large: large.paper,
        },
        prefix_words: small.prefix_words(),
        large_counters: large.counts.len(),
    }
}

#[derive(Debug, Clone, Copy)]
enum Cut {
    PaperLarge(i64),
    Prefix(i64),
    Either { paper: i64, prefix: i64 },
}
impl Cut {
    fn rejects(self, s: Scores) -> bool {
        match self {
            Self::PaperLarge(t) => s.paper_large > t,
            Self::Prefix(t) => s.prefix > t,
            Self::Either { paper, prefix } => s.paper > paper || s.prefix > prefix,
        }
    }
}

fn interval(hits: usize, total: usize) -> String {
    let z = 1.959963984540054;
    let n = total as f64;
    let p = hits as f64 / n;
    let d = 1.0 + z * z / n;
    let center = (p + z * z / (2.0 * n)) / d;
    let radius = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / d;
    format!(
        "{:.2} [{:.2}, {:.2}]",
        100.0 * p,
        100.0 * (center - radius).max(0.0),
        100.0 * (center + radius).min(1.0)
    )
}

fn report(depth: usize, rows: &[(usize, usize, Trial)], nulls: usize, alternatives: usize) {
    let cal: Vec<_> = rows
        .iter()
        .filter(|(law, i, _)| *law == 0 && i % 2 == 0)
        .map(|(_, _, t)| t.scores)
        .collect();
    let sorted = |get: fn(Scores) -> i64| {
        let mut scores: Vec<_> = cal.iter().copied().map(get).collect();
        scores.sort_unstable();
        scores
    };
    let paper = sorted(|s| s.paper);
    let prefix = sorted(|s| s.prefix);
    let large = sorted(|s| s.paper_large);
    let m = cal.len();
    let union = |rank: usize| Cut::Either {
        paper: paper[rank - 1],
        prefix: prefix[rank - 1],
    };
    let count = |cut: Cut| cal.iter().filter(|&&s| cut.rejects(s)).count();
    // Rejections decrease with rank. Only the two ranks straddling 5% can
    // improve its distance. Prefer the conservative side on an exact tie.
    let mut lo = 1;
    let mut hi = m;
    while lo < hi {
        let mid = (lo + hi) / 2;
        if 20 * count(union(mid)) > m {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let rank = [lo, lo.saturating_sub(1).max(1)]
        .into_iter()
        .min_by_key(|&r| {
            let scaled = 20 * count(union(r));
            (scaled.abs_diff(m), scaled > m)
        })
        .unwrap();
    let single = (95 * m).div_ceil(100);
    let bonf = (975 * m).div_ceil(1000);
    let words = rows[0].2.prefix_words;
    let rules = [
        (
            "paper-B3",
            single,
            Cut::PaperLarge(large[single - 1]),
            rows[0].2.large_counters + 1,
        ),
        ("prefix-B2", single, Cut::Prefix(prefix[single - 1]), words),
        ("joint", rank, union(rank), words + 1),
        ("bonf", bonf, union(bonf), words + 1),
    ];
    for (label, r, cut, words) in rules {
        let mut hits = [0; 4];
        let mut gains = [0; 4];
        let mut losses = [0; 4];
        for (law, i, trial) in rows {
            if *law == 0 && i % 2 == 0 {
                continue;
            }
            let rejected = cut.rejects(trial.scores);
            hits[*law] += usize::from(rejected);
            let prefix_only = trial.scores.prefix > prefix[single - 1];
            gains[*law] += usize::from(rejected && !prefix_only);
            losses[*law] += usize::from(!rejected && prefix_only);
        }
        let rates: Vec<_> = hits
            .iter()
            .enumerate()
            .map(|(law, &h)| interval(h, if law == 0 { nulls / 2 } else { alternatives }))
            .collect();
        println!(
            "L={depth} {label} words={words} rank={r}/{m} thresholds={cut:?} cal={} hits={hits:?} rates={} gains_vs_prefix={gains:?} losses={losses:?}",
            count(cut),
            rates.join(" | ")
        );
    }
}

fn experiment() {
    let workers = thread::available_parallelism().unwrap().get();
    // Fresh cohort, disjoint from both ks_replicate plans.
    for (depth, nulls, alternatives) in [(10, 8000, 2500), (12, 6000, 2000), (14, 4000, 1500)] {
        let total = nulls + 3 * alternatives;
        let next = AtomicUsize::new(0);
        let start = Instant::now();
        let rows = thread::scope(|scope| {
            let tasks: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let mut rows = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= total {
                                break;
                            }
                            let (law, trial) = if i < nulls {
                                (0, i)
                            } else {
                                (1 + (i - nulls) / alternatives, (i - nulls) % alternatives)
                            };
                            rows.push((
                                law,
                                trial,
                                simulate(depth, LAWS[law], (2 << 32) + trial as u64),
                            ));
                        }
                        rows
                    })
                })
                .collect();
            tasks
                .into_iter()
                .flat_map(|t| t.join().unwrap())
                .collect::<Vec<_>>()
        });
        println!(
            "L={depth} workers={workers} nulls={nulls} per_alt={alternatives} seconds={:.3}",
            start.elapsed().as_secs_f64()
        );
        report(depth, &rows, nulls, alternatives);
    }
}
#[cfg(all(windows, target_arch = "x86_64"))]
fn pin_p_core() {
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessAffinityMask(
            process: *mut c_void,
            allowed: *mut usize,
            system: *mut usize,
        ) -> i32;
        fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize;
    }
    // Only the benchmark's own main thread changes affinity. CPUID leaf 1Ah
    // identifies the core actually executing the instruction (40h = Intel Core).
    unsafe {
        assert!(__cpuid(0).eax >= 0x1a, "Intel hybrid topology required");
        let (mut allowed, mut system) = (0, 0);
        assert_ne!(
            GetProcessAffinityMask(GetCurrentProcess(), &mut allowed, &mut system),
            0
        );
        for cpu in 0..usize::BITS {
            let mask = 1usize << cpu;
            if allowed & mask != 0
                && SetThreadAffinityMask(GetCurrentThread(), mask) != 0
                && __cpuid_count(0x1a, 0).eax >> 24 == 0x40
            {
                println!("Pinned benchmark thread to logical CPU {cpu}, CPUID core type 0x40.");
                return;
            }
        }
    }
    panic!("No eligible Intel P-core");
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn pin_p_core() {
    panic!("The pinned benchmark requires Windows x86-64 on an Intel hybrid processor");
}

type Measurement = ((i64, i64), std::time::Duration);

fn time_levels(leaves: &[u16], depth: usize, batch: usize) -> Measurement {
    let n = leaves.len();
    let eps = 4.0 / (1 << depth) as f64;
    let mut tester = PerLevel::new(depth as u32, batch.ilog2(), n.ilog2(), eps);
    let start = Instant::now();
    for (i, &leaf) in leaves.iter().enumerate() {
        tester.feed(leaf, (i + 1) as u64);
    }
    let scores = std::hint::black_box((tester.bucket, tester.path));
    let elapsed = start.elapsed();
    let integer = |v: f64| {
        let x = v * (n as f64 * eps);
        assert!((x - x.round()).abs() < 1e-6);
        x.round() as i64
    };
    ((integer(scores.0), integer(scores.1)), elapsed)
}

fn time_deep<const VECTOR: bool, const PAPER: bool>(
    leaves: &[u16],
    depth: usize,
    batch: usize,
) -> Measurement {
    let mut tester = Tester::new(depth, batch, leaves.len(), true);
    let step = tester.levels[depth].duration;
    let width = tester.levels[depth].width;
    let start = Instant::now();
    for (window, chunk) in leaves.chunks_exact(step).enumerate() {
        let phase = window * width;
        if VECTOR {
            tester.observe_slice(chunk, phase)
        } else {
            for &leaf in chunk {
                tester.observe_scalar(leaf, phase);
            }
        }
        tester.close::<PAPER, true>((window + 1) * step);
    }
    let scores = std::hint::black_box((tester.paper, tester.prefix()));
    (scores, start.elapsed())
}

fn validate() {
    // Uniform, concentrated and ordered streams exercise boundaries, ties and
    // maximal counts. Check all batch sizes, including one larger than the grid.
    for depth in 3..=8 {
        let grid = 1 << depth;
        let n = grid * 16;
        let mut rng = Rng::new(depth, 5, 1);
        for pattern in 0..4 {
            let leaves: Vec<_> = (0..n)
                .map(|i| {
                    (match pattern {
                        0 => rng.next() as usize % grid,
                        1 => 0,
                        2 => grid - 1,
                        _ => i * grid / n,
                    }) as u16
                })
                .collect();
            for log_batch in 1..=depth + 1 {
                let b = 1 << log_batch;
                let expected = time_levels(&leaves, depth, b).0;
                assert_eq!(time_deep::<false, true>(&leaves, depth, b).0, expected);
                // Deliberately split windows at non-lane boundaries to exercise
                // scalar tails and prove the scores are independent of chunking.
                let mut t = Tester::new(depth, b, n, true);
                let Level {
                    duration, width, ..
                } = t.levels[depth];
                for (window, chunk) in leaves.chunks_exact(duration).enumerate() {
                    for part in chunk.chunks(13) {
                        t.observe_slice(part, window * width);
                    }
                    t.close::<true, true>((window + 1) * duration);
                }
                assert_eq!((t.paper, t.prefix()), expected);
            }
        }
    }
    println!("156 small-stream cases passed.");
}

fn bench() {
    pin_p_core();
    #[cfg(target_arch = "x86_64")]
    println!("AVX2 = {}", is_x86_feature_detected!("avx2"));
    for depth in [10usize, 12, 14] {
        let n = 1 << (2 * depth - 2);
        let b = depth.pow(2).next_power_of_two();
        let mut rng = Rng::new(depth, 5, 2);
        let leaves: Vec<_> = (0..n)
            .map(|_| (rng.next() >> (64 - depth)) as u16)
            .collect();
        let labels = ["per-level", "deep-prefix", "deep-both", "combined"];
        let run = |id| match id {
            0 => time_levels(&leaves, depth, b),
            1 => time_deep::<false, false>(&leaves, depth, b),
            2 => time_deep::<false, true>(&leaves, depth, b),
            3 => time_deep::<true, true>(&leaves, depth, b),
            _ => unreachable!(),
        };
        let expected = run(0).0;
        let check = |id, scores: (i64, i64)| {
            if id == 1 {
                assert_eq!(scores.1, expected.1)
            } else {
                assert_eq!(scores, expected)
            }
        };
        for id in 1..labels.len() {
            check(id, run(id).0)
        }
        let repeats = (1usize << 24).div_ceil(n);
        let mut times = [[0.0; 4]; 3];
        for (round, measurements) in times.iter_mut().enumerate() {
            for offset in 0..labels.len() {
                let id = (round + offset) % labels.len();
                let mut seconds = 0.0;
                for _ in 0..repeats {
                    let (scores, duration) = run(id);
                    check(id, scores);
                    seconds += duration.as_secs_f64();
                }
                measurements[id] = seconds * 1e9 / (n * repeats) as f64;
            }
        }
        for (id, label) in labels.into_iter().enumerate() {
            let mut runs = times.map(|round| round[id]);
            print!("L={depth} {label} runs={runs:.4?}");
            runs.sort_by(f64::total_cmp);
            println!(" median={:.4} ns/sample", runs[1]);
        }
    }
}

fn main() {
    validate();
    match std::env::args().nth(1).as_deref() {
        None => experiment(),
        Some("--bench") => bench(),
        _ => panic!("usage: ks_combined [--bench]"),
    }
}
