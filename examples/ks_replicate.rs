//! Independent, paired Monte Carlo experiment for the dyadic KS testers.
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

// Only the simulator knows this CDF. All four testers receive just the leaf ID.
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
    fn new(depth: usize, batch: usize, n: usize) -> Self {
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
            pending: Vec::with_capacity(max_pairs),
            peak_pairs: 0,
            paper: 0,
        }
    }

    // Active spatial windows are nested. Charge the sample to its deepest
    // active level now and pass its count to ancestors at batch boundaries.
    #[inline]
    fn observe(&mut self, leaf: usize, differing_bits: usize) {
        let shift = differing_bits.saturating_sub(self.log_batch);
        let level = self.levels[self.depth - shift];
        self.counts[level.offset + ((leaf >> shift) & (level.width - 1))] += 1;
    }

    fn close(&mut self, end: usize, mut audit: impl FnMut(usize, usize, usize)) {
        for j in (1..=self.depth).rev() {
            let level = self.levels[j];
            if !end.is_multiple_of(level.duration) {
                break;
            }
            let first = (end / level.duration - 1) * level.width;
            // Child extrema for this window occupy the top of the stack.
            // Overwrite each pair in place, retaining older partial windows.
            let base = if j == self.depth {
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
                audit(j, first + i, left);
                audit(j, first + i + 1, right);
                let a = left as i64 * multiplier - expectation;
                let b = right as i64 * multiplier - expectation;
                self.paper = self.paper.max(inverse_weight * a.abs().max(b.abs()));
                if j > 1 {
                    let parent = self.levels[j - 1];
                    self.counts[parent.offset + (((first + i) / 2) % parent.width)] += left + right;
                }
                if j == self.depth {
                    self.pending
                        .push(Range::default().join(Range::default(), a));
                } else {
                    self.pending[base + i / 2] =
                        self.pending[base + i].join(self.pending[base + i + 1], a);
                }
            }
            self.pending.truncate(base + level.width / 2);
            self.peak_pairs = self.peak_pairs.max(self.pending.len());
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

// Deliberately literal oracle: revisit each sample in the specified window
// separately at every level, then enumerate every binary prefix decomposition.
fn validate() {
    let mut cases = 0;
    for depth in 3..=8 {
        let grid = 1usize << depth;
        let n = grid * 16;
        for log_batch in 1..=depth + 1 {
            let batch = 1 << log_batch;
            for trial in 0..4 {
                let mut rng = Rng::new(depth, 4, trial);
                let samples: Vec<_> = (0..n).map(|_| rng.next() as usize % grid).collect();
                let mut oracle = vec![0usize; 2 * grid];
                for j in 1..=depth {
                    let buckets = 1 << j;
                    let width = batch.min(buckets);
                    for (window, chunk) in samples.chunks(n / (buckets / width)).enumerate() {
                        for &leaf in chunk {
                            let id = leaf >> (depth - j);
                            if id / width == window {
                                oracle[buckets + id] += 1
                            }
                        }
                    }
                }
                let mut tester = Tester::new(depth, batch, n);
                let mut audited = 0;
                for (t, &leaf) in samples.iter().enumerate() {
                    let bits = usize::BITS - (leaf ^ (t * grid / n)).leading_zeros();
                    tester.observe(leaf, bits as usize);
                    if (t + 1).is_multiple_of(tester.levels[depth].duration) {
                        tester.close(t + 1, |j, id, count| {
                            assert_eq!(count, oracle[(1 << j) + id]);
                            audited += 1;
                        });
                    }
                }
                assert_eq!(audited, 2 * grid - 2);
                let mut brute_paper = 0.0_f64;
                for j in 1..=depth {
                    let buckets = 1 << j;
                    let duration = n / (buckets / batch.min(buckets));
                    let weight = (1.0 / (j * j) as f64).max(1.0 / (depth + 1) as f64);
                    for &count in &oracle[buckets..2 * buckets] {
                        let err = count as f64 / duration as f64 - 1.0 / buckets as f64;
                        brute_paper = brute_paper.max(err.abs() / weight);
                    }
                }
                assert!((tester.paper as f64 / n as f64 - brute_paper).abs() < 1e-12);
                let brute = (0..grid)
                    .map(|k| {
                        (1..=depth)
                            .filter_map(|j| {
                                let path = k >> (depth - j);
                                let buckets = 1 << j;
                                (path & 1 == 1).then(|| {
                                    let count = oracle[buckets + path - 1];
                                    (count * (buckets / batch.min(buckets))) as i64
                                        - (n >> j) as i64
                                })
                            })
                            .sum::<i64>()
                            .abs()
                    })
                    .max()
                    .unwrap();
                assert_eq!(tester.prefix(), brute);
                cases += 1;
            }
        }
    }
    println!(
        "Validated every closed counter and every trial's prefix maximum in {cases} cases (max error 0)."
    );
}

struct Trial {
    scores: [i64; 4],
    words: [usize; 4],
}

fn simulate(depth: usize, law: Law, trial: u64) -> Trial {
    let grid = 1 << depth;
    let n = grid * grid / 4;
    let mut rng = Rng::new(depth, law as usize, trial);
    let edges = grid_cdf(depth, law, &mut rng);
    let mut small = Tester::new(depth, depth.pow(2).next_power_of_two(), n);
    let mut large = Tester::new(depth, depth.pow(3).next_power_of_two(), n);
    let step = small.levels[depth].duration;
    for start in (0..n).step_by(step) {
        let phase = start / (n / grid);
        for _ in 0..step {
            let q = rng.next() >> 11;
            // F(u) >= u, so the uniform quantile gives an upper bound.
            let mut leaf = (q >> (53 - depth)) as usize;
            while q < edges[leaf] {
                leaf -= 1
            }
            let bits = (usize::BITS - (leaf ^ phase).leading_zeros()) as usize;
            small.observe(leaf, bits);
            large.observe(leaf, bits);
        }
        small.close(start + step, |_, _, _| {});
        large.close(start + step, |_, _, _| {});
    }
    Trial {
        scores: [large.paper, small.prefix(), small.paper, large.prefix()],
        words: [
            large.counts.len(),
            small.prefix_words(),
            small.counts.len(),
            large.prefix_words(),
        ],
    }
}

fn run(depth: usize, nulls: usize, alternatives: usize, workers: usize, seed_offset: u64) {
    let start = Instant::now();
    let total = nulls + 3 * alternatives;
    let next = AtomicUsize::new(0);
    let rows = thread::scope(|scope| {
        let mut tasks = Vec::new();
        for _ in 0..workers {
            tasks.push(scope.spawn(|| {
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
                        simulate(depth, LAWS[law], seed_offset + trial as u64),
                    ));
                }
                rows
            }));
        }
        tasks
            .into_iter()
            .flat_map(|t| t.join().unwrap())
            .collect::<Vec<_>>()
    });
    let mut unequal = [0; 4];
    let mut max_difference = [0; 4];
    for (law, _, row) in &rows {
        if row.scores[0] != row.scores[2] {
            unequal[*law] += 1;
            max_difference[*law] = max_difference[*law].max((row.scores[0] - row.scores[2]).abs());
        }
    }
    println!(
        "L={depth} null={nulls} per_alt={alternatives} wall={:.3}s unequal_paper={unequal:?}",
        start.elapsed().as_secs_f64()
    );
    let scale = (1usize << depth) as f64; // n * eps
    println!(
        "max absolute paper score difference by law: {:?}",
        max_difference.map(|v| v as f64 / scale)
    );
    let mut cutoffs = [0; 4];
    for config in 0..4 {
        let mut calibration: Vec<_> = rows
            .iter()
            .filter(|(law, i, _)| *law == 0 && i % 2 == 0)
            .map(|(_, _, r)| r.scores[config])
            .collect();
        calibration.sort_unstable();
        // First integer above the empirical 95th percentile. Reject at >=.
        let cutoff = calibration[(95 * calibration.len()).div_ceil(100) - 1] + 1;
        cutoffs[config] = cutoff;
        let mut hits = [0; 4];
        let mut words = 0;
        for (law, i, r) in &rows {
            words = words.max(r.words[config]);
            if (*law != 0 || i % 2 == 1) && r.scores[config] >= cutoff {
                hits[*law] += 1
            }
        }
        println!(
            "config={} words={words} threshold={:.8} hits={hits:?}",
            config + 1,
            cutoff as f64 / scale
        );
    }
    let mut discordant = [0; 4];
    for (law, i, row) in &rows {
        if (*law != 0 || i % 2 == 1)
            && ((row.scores[0] >= cutoffs[0]) != (row.scores[2] >= cutoffs[2]))
        {
            discordant[*law] += 1;
        }
    }
    println!("paper decision disagreements (held-out null, trail, tent, global): {discordant:?}");
}

fn main() {
    validate();
    let workers = thread::available_parallelism().unwrap().get();
    println!("workers={workers}");
    println!(
        "Configurations: paper B3, prefix B2, paper B2, prefix B3. Hits: held-out null, trail, tent, global."
    );
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (plan, seed_offset) = match args.as_slice() {
        [] => (
            [(10, 8000, 2500), (12, 6000, 2000), (14, 2400, 1000)],
            1 << 32,
        ),
        [flag] if flag == "--pilot" => ([(10, 1200, 600), (12, 800, 400), (14, 320, 160)], 0),
        _ => panic!("usage: ks_replicate [--pilot]"),
    };
    for (depth, nulls, alternatives) in plan {
        run(depth, nulls, alternatives, workers, seed_offset);
    }
}
