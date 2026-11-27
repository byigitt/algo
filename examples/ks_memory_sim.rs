//! Simulation backing `docs/asymptotic/open_ks_memory.md`.
//!
//! Identity testing under Kolmogorov distance (Lebeda–Tětek, SOSA 2025). WLOG the
//! reference is D* = Uniform[0,1) (quantile coordinates); the unknown D has CDF
//! G(u) = u + g(u). Both testers below share the *same* counters and the same sample
//! schedule: level j has 2^j dyadic buckets of D*-mass 2^-j, counted B at a time, each
//! batch for tau_j = n * min(1, B/2^j) samples, all levels in parallel. They differ only
//! in the decision statistic:
//!
//! * `bucket` (the paper's rule): max over buckets of |e_v| / max(1/j^2, 1/L), where
//!   e_v = count/tau_j - 2^-j.
//! * `path` (this write-up): max over grid points y = k 2^-L of |F^(y) - y|, where F^(y)
//!   is the sum of e_v over the dyadic decomposition of [0, y). It is computed online
//!   bottom-up (Mx(v) = max(Mx(l), e_l + Mx(r)), same for min) with O(B) pending values
//!   per level; `words` reports the measured peak of counters + pending values.
//!
//! Part 1 checks the streaming path statistic against a brute-force evaluation of all
//! 2^L prefix sums. Part 2 runs the real stream. Part 3 uses the Gaussian surrogate
//! (independent N(theta_v, D(v)/tau_j) bucket errors) to reach larger L and measures the
//! smallest B giving power >= 0.9 at a null-calibrated 5% level: theory predicts
//! B_min ~ L^2 for `path` and ~ L^3 for `bucket`.
//!
//! Run: `cargo run --release --example ks_memory_sim`

use std::thread;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        let u = self.unit().max(1e-300);
        let v = self.unit();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Alt {
    Null,
    Global,
    Tent,
    Boundary,
    LogCusp,
    Trail,
}
const NA: usize = 5;
const ALTS: [Alt; NA] = [Alt::Global, Alt::Tent, Alt::Boundary, Alt::LogCusp, Alt::Trail];
const NAMES: [&str; NA] = ["global", "tent", "bound", "cusp", "trail"];
/// Deviation g = G - id with sup|g| = eps and g' >= -1 (so G is a CDF).
struct Dev {
    alt: Alt,
    eps: f64,
    y: f64,
    d0: f64,
}
const CUSP_R: f64 = 0.25;
impl Dev {
    fn new(alt: Alt, eps: f64, rng: &mut Rng) -> Dev {
        let y = match alt {
            Alt::Boundary => 0.5,
            // run-free centre: bit pairs 01/10 chosen at random, so y is at distance
            // >= 2^-(j+3) from every level-j dyadic point (for j below 2 * 26).
            Alt::Trail => {
                let mut y = 0.0;
                let mut w = 0.25;
                for _ in 0..26 {
                    y += if rng.next() & 1 == 0 { w } else { 2.0 * w };
                    w /= 4.0;
                }
                y
            }
            _ => 0.3 + 0.4 * rng.unit(),
        };
        // log-cusp: g = d0 ln(R/d) for d = |u-y| in [d0, R], capped at eps = d0 ln(R/d0).
        let mut d0 = eps / 4.0;
        for _ in 0..100 {
            d0 = eps / (CUSP_R / d0).ln();
        }
        Dev { alt, eps, y, d0 }
    }
    fn g(&self, u: f64) -> f64 {
        let d = (u - self.y).abs();
        match self.alt {
            Alt::Null => 0.0,
            Alt::Global => 2.0 * self.eps * ((2.0 * u).min(1.0) - u),
            Alt::Tent | Alt::Boundary => (self.eps - d).max(0.0),
            Alt::LogCusp | Alt::Trail => {
                if d <= self.d0 {
                    self.eps
                } else if d >= CUSP_R {
                    0.0
                } else {
                    self.d0 * (CUSP_R / d).ln()
                }
            }
        }
    }
    /// (max over grid |g|, max over dyadic buckets of levels 1..=l of |increment|).
    fn profile(&self, l: u32) -> (f64, f64) {
        let m = 1usize << l;
        let gr: Vec<f64> = (0..=m).map(|k| self.g(k as f64 / m as f64)).collect();
        let sup = gr.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        let mut inc = 0.0f64;
        for j in 1..=l {
            let step = m >> j;
            for i in 0..(1usize << j) {
                inc = inc.max((gr[(i + 1) * step] - gr[i * step]).abs());
            }
        }
        (sup, inc)
    }
}

/// Inverse-CDF sampler for G via a monotone table.
struct Sampler {
    tab: Vec<f64>,
}
const TAB_LG: u32 = 21;
impl Sampler {
    fn new(dev: &Dev) -> Sampler {
        let k = 1usize << TAB_LG;
        let tab = (0..=k)
            .map(|i| {
                let u = i as f64 / k as f64;
                (u + dev.g(u)).clamp(0.0, 1.0)
            })
            .collect();
        Sampler { tab }
    }
    fn sample(&self, v: f64) -> f64 {
        let t = &self.tab;
        let (mut lo, mut hi) = (0usize, t.len() - 1);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if t[mid] <= v {
                lo = mid
            } else {
                hi = mid
            }
        }
        let span = t[hi] - t[lo];
        let frac = if span > 0.0 { (v - t[lo]) / span } else { 0.0 };
        (lo as f64 + frac) / (t.len() - 1) as f64
    }
}

fn bucket_weight(j: u32, l: u32) -> f64 {
    (1.0 / (j * j) as f64).max(1.0 / l as f64)
}

struct StreamOut {
    path: f64,
    bucket: f64,
    words: usize,
    samples: u64,
    brute_diff: f64,
}

/// One real streaming run. n = 2^lg_n samples per level, batch size b (power of two).
fn run_stream(l: u32, lg_n: u32, lg_b: u32, dev: &Dev, rng: &mut Rng, check: bool) -> StreamOut {
    let n = 1u64 << lg_n;
    let b = 1usize << lg_b;
    let lv = |j: u32| j as usize;
    let tau: Vec<u64> = (0..=l)
        .map(|j| if j <= lg_b { n } else { n >> (j - lg_b) })
        .collect();
    let width: Vec<usize> = (0..=l).map(|j| (1usize << j).min(b)).collect();
    let mut cnt: Vec<Vec<u32>> = (0..=l).map(|j| vec![0; width[lv(j)]]).collect();
    let mut batch: Vec<u64> = vec![0; l as usize + 1];
    // pend[j]: (mx, mn) for consecutive level-j nodes starting at pend_base[j].
    let mut pend: Vec<Vec<(f64, f64)>> = vec![Vec::new(); l as usize + 1];
    let mut pend_base: Vec<usize> = vec![0; l as usize + 1];
    let mut full_e: Vec<Vec<f64>> = if check {
        (0..=l).map(|j| vec![0.0; 1 << j]).collect()
    } else {
        Vec::new()
    };
    let counters: usize = width[1..].iter().sum();
    let mut peak = counters;
    let (mut path, mut bucket) = (0.0f64, 0.0f64);
    let sampler = if dev.alt == Alt::Null { None } else { Some(Sampler::new(dev)) };
    let tau_min = tau[lv(l)];
    for s in 1..=n {
        let v = rng.unit();
        let u = match &sampler {
            Some(sm) => sm.sample(v),
            None => v,
        };
        let x = ((u * (1u64 << 53) as f64) as u64).min((1u64 << 53) - 1);
        for j in 1..=l {
            let i = (x >> (53 - j)) as usize;
            let base = (batch[lv(j)] as usize) * width[lv(j)];
            if i >= base && i < base + width[lv(j)] {
                cnt[lv(j)][i - base] += 1;
            }
        }
        if s % tau_min != 0 {
            continue;
        }
        for j in (1..=l).rev() {
            if s % tau[lv(j)] != 0 {
                continue;
            }
            let base = (batch[lv(j)] as usize) * width[lv(j)];
            let p = 1.0 / (1u64 << j) as f64;
            let w = bucket_weight(j, l);
            let mut parents = Vec::with_capacity(width[lv(j)] / 2);
            let mut left = (0.0, 0.0, 0.0);
            for k in 0..width[lv(j)] {
                let idx = base + k;
                let e = cnt[lv(j)][k] as f64 / tau[lv(j)] as f64 - p;
                cnt[lv(j)][k] = 0;
                if check {
                    full_e[lv(j)][idx] = e;
                }
                bucket = bucket.max(e.abs() / w);
                let (mx, mn) = if j == l {
                    (0.0, 0.0)
                } else {
                    pend[lv(j)][idx - pend_base[lv(j)]]
                };
                if idx % 2 == 0 {
                    left = (e, mx, mn);
                } else {
                    let (el, mxl, mnl) = left;
                    parents.push((mxl.max(el + mx), mnl.min(el + mn)));
                }
            }
            if j < l {
                // consumed this batch's pending entries
                let used = base + width[lv(j)] - pend_base[lv(j)];
                pend[lv(j)].drain(..used);
                pend_base[lv(j)] = base + width[lv(j)];
            }
            if j == 1 {
                let (mx, mn) = parents[0];
                path = mx.max(-mn);
            } else {
                pend[lv(j - 1)].extend(parents);
            }
            batch[lv(j)] += 1;
            let live: usize = pend.iter().map(|q| 2 * q.len()).sum();
            peak = peak.max(counters + live);
        }
    }
    let mut brute_diff = 0.0;
    if check {
        let mut best = 0.0f64;
        for k in 0..(1usize << l) {
            let mut f = 0.0;
            for j in 1..=l {
                let pre = k >> (l - j);
                if pre & 1 == 1 {
                    f += full_e[lv(j)][pre - 1];
                }
            }
            best = best.max(f.abs());
        }
        brute_diff = (best - path).abs();
    }
    StreamOut { path, bucket, words: peak, samples: n, brute_diff }
}

/// Gaussian surrogate: bucket errors independent N(theta_v, D(v)/tau_j).
fn run_gauss(l: u32, n: f64, b: f64, dev: &Dev, rng: &mut Rng, gr: &mut Vec<f64>) -> (f64, f64) {
    let m = 1usize << l;
    gr.clear();
    gr.extend((0..=m).map(|k| dev.g(k as f64 / m as f64)));
    let mut mx = vec![0.0f64; m];
    let mut mn = vec![0.0f64; m];
    let mut bucket = 0.0f64;
    for j in (1..=l).rev() {
        let cnt = 1usize << j;
        let step = m >> j;
        let p = 1.0 / cnt as f64;
        let tau = n * (b / cnt as f64).min(1.0);
        let w = bucket_weight(j, l);
        for p_idx in 0..cnt / 2 {
            let mut e = [0.0; 2];
            for (c, ec) in e.iter_mut().enumerate() {
                let i = 2 * p_idx + c;
                let theta = gr[(i + 1) * step] - gr[i * step];
                let sd = ((p + theta).max(0.0) / tau).sqrt();
                *ec = theta + sd * rng.gauss();
                bucket = bucket.max(ec.abs() / w);
            }
            let (l0, r0) = (2 * p_idx, 2 * p_idx + 1);
            let nx = mx[l0].max(e[0] + mx[r0]);
            let nn = mn[l0].min(e[0] + mn[r0]);
            mx[p_idx] = nx;
            mn[p_idx] = nn;
        }
    }
    (mx[0].max(-mn[0]), bucket)
}

fn par_trials<F>(trials: usize, seed: u64, f: F) -> Vec<(f64, f64)>
where
    F: Fn(&mut Rng) -> (f64, f64) + Sync,
{
    let threads = thread::available_parallelism().map(|x| x.get()).unwrap_or(4);
    let per = trials.div_ceil(threads);
    thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let f = &f;
                sc.spawn(move || {
                    let mut rng = Rng(seed ^ (t as u64 + 1).wrapping_mul(0xA24B_AED4_963E_E407));
                    let lo = t * per;
                    let hi = ((t + 1) * per).min(trials);
                    (lo..hi).map(|_| f(&mut rng)).collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

fn quantile(xs: &mut [f64], q: f64) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs[((xs.len() as f64 * q) as usize).min(xs.len() - 1)]
}

/// Null-calibrated 5% thresholds, then power of each alternative for (path, bucket).
fn power_table<F>(trials_null: usize, trials_alt: usize, seed: u64, run: F) -> ([f64; NA], [f64; NA])
where
    F: Fn(Alt, &mut Rng) -> (f64, f64) + Sync,
{
    let null = par_trials(trials_null, seed, |r| run(Alt::Null, r));
    let mut a: Vec<f64> = null.iter().map(|x| x.0).collect();
    let mut bq: Vec<f64> = null.iter().map(|x| x.1).collect();
    let (ta, tb) = (quantile(&mut a, 0.95), quantile(&mut bq, 0.95));
    let mut pa = [0.0; NA];
    let mut pb = [0.0; NA];
    for (k, &alt) in ALTS.iter().enumerate() {
        let r = par_trials(trials_alt, seed.wrapping_add(k as u64 + 7), |rg| run(alt, rg));
        pa[k] = r.iter().filter(|x| x.0 > ta).count() as f64 / r.len() as f64;
        pb[k] = r.iter().filter(|x| x.1 > tb).count() as f64 / r.len() as f64;
    }
    (pa, pb)
}

fn main() {
    profiles();
    if !std::env::args().any(|a| a == "--part3") {
        stream_parts();
    }
    gauss_part();
}

/// Part 0: for each alternative, sup over the grid of |g| / eps and the largest single
/// dyadic-bucket deviation times L / eps (max over 50 random instances).
fn profiles() {
    println!("# Part 0: grid sup|g|/eps (min over instances) and max bucket |increment| * L/eps (max over instances)");
    print!("L  ");
    for n in NAMES {
        print!(" | {n:>6} sup  inc*L");
    }
    println!();
    let mut rng = Rng(777);
    for l in [8u32, 10, 12, 14, 16, 18] {
        let eps = (0.5f64).powi(l as i32 - 2);
        print!("{l:<3}");
        for &alt in &ALTS {
            let (mut sup, mut inc) = (f64::INFINITY, 0.0f64);
            for _ in 0..50 {
                let (s, i) = Dev::new(alt, eps, &mut rng).profile(l);
                sup = sup.min(s);
                inc = inc.max(i);
            }
            print!(" | {:>10.3} {:>6.2}", sup / eps, inc * l as f64 / eps);
        }
        println!();
    }
}

fn stream_parts() {
    // Part 1: streaming path statistic == brute-force max over all 2^L prefixes.
    let mut worst = 0.0f64;
    let mut rng = Rng(12345);
    for (lg_eps, lg_b) in [(4u32, 1u32), (4, 2), (5, 3), (6, 2), (6, 4)] {
        for alt in [Alt::Null, Alt::Tent, Alt::LogCusp, Alt::Global, Alt::Trail] {
            let l = lg_eps + 2;
            let dev = Dev::new(alt, (0.5f64).powi(lg_eps as i32), &mut rng);
            let o = run_stream(l, 2 * lg_eps + 2, lg_b, &dev, &mut rng, true);
            worst = worst.max(o.brute_diff);
        }
    }
    println!("# Part 1: max |streaming path stat - brute force| = {worst:.3e}");

    // Part 2: real streams, n = 4/eps^2, both statistics on identical counters.
    println!("\n# Part 2: stream, n = 4/eps^2 samples, null-calibrated 5% level, power per alternative");
    println!("lg(1/eps) L  B     words  L^3   L^4    | path: global tent bound cusp trail | bucket: same");
    for lg_eps in [6u32, 8, 10] {
        let l = lg_eps + 2;
        let eps = (0.5f64).powi(lg_eps as i32);
        let lg_n = 2 * lg_eps + 2;
        let (tn, ta) = if lg_eps == 10 { (100, 50) } else { (400, 200) };
        for lg_b in (2..=8).step_by(2) {
            let mut words = 0usize;
            let mut samples = 0u64;
            {
                let mut r = Rng(1);
                let dev = Dev::new(Alt::Null, eps, &mut r);
                let o = run_stream(l, lg_n, lg_b, &dev, &mut r, false);
                words = words.max(o.words);
                samples = samples.max(o.samples);
            }
            let (pa, pb) = power_table(tn, ta, 99 + lg_b as u64 + 1000 * lg_eps as u64, |alt, r| {
                let dev = Dev::new(alt, eps, r);
                let o = run_stream(l, lg_n, lg_b, &dev, r, false);
                (o.path, o.bucket)
            });
            assert_eq!(samples, 4 << (2 * lg_eps));
            let fmt = |p: &[f64; NA]| p.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(" ");
            println!(
                "{lg_eps:<9} {l:<2} {:<5} {words:<6} {:<5} {:<6} | {} | {}",
                1 << lg_b,
                l * l * l,
                l * l * l * l,
                fmt(&pa),
                fmt(&pb)
            );
        }
    }
}

/// Part 3: Gaussian surrogate, n = 64/eps^2. For each (statistic, alternative), the smallest
/// B on the grid 2^(k/4) (capped at 2^(L+1), beyond which every level is coarse) whose
/// power at the null-calibrated 5% level is >= 0.9.
fn gauss_part() {
    println!("\n# Part 3: Gaussian surrogate, n = 64/eps^2; B_min with power >= 0.9 (columns: global tent bound cusp trail)");
    println!("L   | path B_min/L^2              | bucket B_min/L^2              | bucket B_min/L^3");
    for l in [8u32, 10, 12, 14, 16, 18] {
        let eps = (0.5f64).powi(l as i32 - 2);
        let n = 64.0 / (eps * eps);
        let mut bmin = [[f64::NAN; NA]; 2];
        let kmax = 4 * (l + 1);
        for k in 0..=kmax {
            if bmin.iter().flatten().all(|x| !x.is_nan()) {
                break;
            }
            let b = 2f64.powf(k as f64 / 4.0);
            let (pa, pb) = power_table(400, 200, 7 + k as u64 + 100 * l as u64, |alt, r| {
                let dev = Dev::new(alt, eps, r);
                let mut gr = Vec::new();
                run_gauss(l, n, b, &dev, r, &mut gr)
            });
            for (t, p) in [pa, pb].iter().enumerate() {
                for a in 0..NA {
                    if bmin[t][a].is_nan() && p[a] >= 0.9 {
                        bmin[t][a] = b;
                    }
                }
            }
        }
        let l2 = (l * l) as f64;
        let row = |v: &[f64; NA], s: f64| v.iter().map(|x| format!("{:>6.3}", x / s)).collect::<Vec<_>>().join(" ");
        println!(
            "{l:<3} | {} | {} | {}",
            row(&bmin[0], l2),
            row(&bmin[1], l2),
            row(&bmin[1], l2 * l as f64)
        );
    }
}
