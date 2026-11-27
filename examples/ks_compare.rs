//! Head-to-head real-stream comparison for `docs/results/ks_compare.md`.
//!
//! Lebeda–Tětek's per-bucket rule (arXiv 2410.22123 §3) at its prescribed batch size
//! B3 = 2^ceil(lg L^3) versus the path-sum (prefix) rule of
//! `docs/asymptotic/open_ks_memory.md` at B2 = 2^ceil(lg L^2), plus the equal-memory
//! controls (paper rule at B2, prefix rule at B3).
//!
//! D* = U[0,1) (quantile coordinates), L = lg(1/eps) + 2, n = C/eps^2 samples. Each trial
//! draws ONE stream and feeds every sample to two counter structures (batch B2 and B3);
//! each structure evaluates both decision statistics on its counters. Level j has 2^j
//! buckets of D*-mass 2^-j, counted min(2^j, B) at a time for
//! t_j = n * min(1, B/2^j) samples (the paper's t with c = C), all levels in parallel.
//!
//! * paper rule: max_v |e_v| / (eps * max(1/j^2, 1/(lg(1/eps)+3))), e_v = count/t_j - 2^-j.
//!   The paper rejects above 1/20; here the threshold is null-calibrated.
//! * prefix rule: max over grid points of |sum of e_v over the dyadic chain| / eps,
//!   computed online with O(B) pending (max, min) pairs per level.
//!
//! Words: paper rule = live counters; prefix rule = counters + measured peak pending values.
//! Null trials are split in two: even trials calibrate the 5% threshold, odd trials give
//! the held-out false-positive rate.
//!
//! Run: `cargo run --release --example ks_compare -- --c 4 --plan 8:2000:600,10:1000:400,12:400:200,14:60:30`
//! (plan entries are L:null_trials:alt_trials).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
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
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Alt {
    Null,
    Trail,
    Tent,
    Global,
}
const NA: usize = 3;
const ALTS: [Alt; NA] = [Alt::Trail, Alt::Tent, Alt::Global];

/// Deviation g = G - id with sup|g| = eps and g' >= -1 (same shapes as `ks_memory_sim`).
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
            // Lemma 5: run-free centre built from random bit pairs 01/10.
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
            Alt::Tent => (self.eps - d).max(0.0),
            Alt::Trail => {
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
}

/// Inverse-CDF sampler: monotone table of G plus a guide table for O(1) lookup.
struct Sampler {
    tab: Vec<f64>,
    guide: Vec<u32>,
}
const TAB_LG: u32 = 21;
impl Sampler {
    fn new(dev: &Dev) -> Sampler {
        let k = 1usize << TAB_LG;
        let tab: Vec<f64> = (0..=k)
            .map(|i| {
                let u = i as f64 / k as f64;
                (u + dev.g(u)).clamp(0.0, 1.0)
            })
            .collect();
        // guide[m] = largest i < k with tab[i] <= m/k.
        let mut guide = vec![0u32; k];
        let mut i = 0usize;
        for (m, gm) in guide.iter_mut().enumerate() {
            let v = m as f64 / k as f64;
            while i + 1 < k && tab[i + 1] <= v {
                i += 1;
            }
            *gm = i as u32;
        }
        Sampler { tab, guide }
    }
    fn sample(&self, v: f64) -> f64 {
        let k = self.guide.len();
        let t = &self.tab;
        let mut lo = self.guide[((v * k as f64) as usize).min(k - 1)] as usize;
        while lo + 1 < k && t[lo + 1] <= v {
            lo += 1;
        }
        let span = t[lo + 1] - t[lo];
        let frac = if span > 0.0 { ((v - t[lo]) / span).min(1.0) } else { 0.0 };
        (lo as f64 + frac) / k as f64
    }
}

/// Counters for one batch size; evaluates both decision rules on them.
struct Tester {
    l: usize,
    dp: bool,
    eps: f64,
    tau: Vec<u64>,
    width: Vec<usize>,
    base: Vec<usize>,
    cnt: Vec<Vec<u32>>,
    wt: Vec<f64>,
    pend: Vec<Vec<(f64, f64)>>,
    pend_base: Vec<usize>,
    parents: Vec<(f64, f64)>,
    /// All finished e_v (only for the brute-force self-check).
    full: Option<Vec<Vec<f64>>>,
    tau_mask: u64,
    counters: usize,
    peak: usize,
    path: f64,
    bucket: f64,
}

impl Tester {
    fn new(l: u32, lg_b: u32, lg_n: u32, dp: bool, eps: f64) -> Tester {
        let lu = l as usize;
        let tau: Vec<u64> = (0..=l)
            .map(|j| if j <= lg_b { 1u64 << lg_n } else { 1u64 << (lg_n - (j - lg_b)) })
            .collect();
        let width: Vec<usize> = (0..=l).map(|j| (1usize << j).min(1 << lg_b)).collect();
        let counters = width[1..].iter().sum();
        // paper: Delta = eps * max(1/j^2, 1/(lg(1/eps)+3)) / 20, lg(1/eps) + 3 = L + 1.
        let wt = (0..=l)
            .map(|j| if j == 0 { 1.0 } else { (1.0 / (j * j) as f64).max(1.0 / (l + 1) as f64) })
            .collect();
        Tester {
            l: lu,
            dp,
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
            full: None,
            counters,
            peak: counters,
            path: 0.0,
            bucket: 0.0,
        }
    }

    #[inline]
    fn feed(&mut self, x: u64, s: u64) {
        for j in 1..=self.l {
            let d = ((x >> (53 - j)) as usize).wrapping_sub(self.base[j]);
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
            if s % self.tau[j] != 0 {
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
                if let Some(f) = &mut self.full {
                    f[j][idx] = e;
                }
                self.bucket = self.bucket.max(e.abs() * scale);
                if !self.dp {
                    continue;
                }
                let (mx, mn) = if j == l { (0.0, 0.0) } else { self.pend[j][idx - self.pend_base[j]] };
                if idx % 2 == 0 {
                    left = (e, mx, mn);
                } else {
                    let (el, mxl, mnl) = left;
                    parents.push((mxl.max(el + mx), mnl.min(el + mn)));
                }
            }
            if self.dp {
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
                let live: usize = self.pend.iter().map(|q| 2 * q.len()).sum();
                self.peak = self.peak.max(self.counters + live);
            }
            self.parents = parents;
            self.base[j] += w;
        }
    }
}

struct Setup {
    l: u32,
    lg_n: u32,
    lg_b2: u32,
    lg_b3: u32,
    eps: f64,
}

/// One trial: one stream fed to both batch sizes.
/// Returns stats in config order [paper@B3, prefix@B2, paper@B2, prefix@B3] and peak words.
fn trial(st: &Setup, alt: Alt, seed: u64) -> ([f64; 4], [usize; 4]) {
    let mut rng = Rng(seed);
    let dev = Dev::new(alt, st.eps, &mut rng);
    let sampler = if alt == Alt::Null { None } else { Some(Sampler::new(&dev)) };
    let mut t2 = Tester::new(st.l, st.lg_b2, st.lg_n, true, st.eps);
    let mut t3 = Tester::new(st.l, st.lg_b3, st.lg_n, true, st.eps);
    let n = 1u64 << st.lg_n;
    for s in 1..=n {
        let v = rng.unit();
        let u = match &sampler {
            Some(sm) => sm.sample(v),
            None => v,
        };
        let x = ((u * (1u64 << 53) as f64) as u64).min((1u64 << 53) - 1);
        t2.feed(x, s);
        t3.feed(x, s);
    }
    (
        [t3.bucket, t2.path, t2.bucket, t3.path],
        [t3.counters, t2.peak, t2.counters, t3.peak],
    )
}

/// Isolated single-tester run (one config) on a `tent` stream; returns seconds.
fn time_one(st: &Setup, lg_b: Option<(u32, bool)>, seed: u64) -> f64 {
    let t0 = Instant::now();
    let mut rng = Rng(seed);
    let dev = Dev::new(Alt::Tent, st.eps, &mut rng);
    let sm = Sampler::new(&dev);
    let mut t = lg_b.map(|(b, dp)| Tester::new(st.l, b, st.lg_n, dp, st.eps));
    let mut acc = 0u64;
    for s in 1..=(1u64 << st.lg_n) {
        let u = sm.sample(rng.unit());
        let x = ((u * (1u64 << 53) as f64) as u64).min((1u64 << 53) - 1);
        match &mut t {
            Some(t) => t.feed(x, s),
            None => acc = acc.wrapping_add(x),
        }
    }
    std::hint::black_box((acc, t.map(|t| t.path + t.bucket)));
    t0.elapsed().as_secs_f64()
}

/// Streaming prefix statistic vs brute force over all 2^L grid prefixes (small L).
fn self_check() -> f64 {
    let mut worst = 0.0f64;
    for (l, lg_b) in [(6u32, 1u32), (6, 2), (7, 3), (8, 2), (8, 4), (8, 9)] {
        for (a, alt) in [Alt::Null, Alt::Trail, Alt::Tent, Alt::Global].into_iter().enumerate() {
            let eps = 0.5f64.powi(l as i32 - 2);
            let lg_n = 2 * (l - 2) + 2;
            let mut rng = Rng(seed_of(l, a, 999));
            let dev = Dev::new(alt, eps, &mut rng);
            let sm = Sampler::new(&dev);
            let mut t = Tester::new(l, lg_b, lg_n, true, eps);
            t.full = Some((0..=l).map(|j| vec![0.0; 1 << j]).collect());
            for s in 1..=(1u64 << lg_n) {
                let u = if alt == Alt::Null { rng.unit() } else { sm.sample(rng.unit()) };
                t.feed(((u * (1u64 << 53) as f64) as u64).min((1u64 << 53) - 1), s);
            }
            let f = t.full.as_ref().unwrap();
            let mut best = 0.0f64;
            for k in 0..(1usize << l) {
                let mut sum = 0.0;
                for j in 1..=l {
                    let pre = k >> (l - j);
                    if pre & 1 == 1 {
                        sum += f[j as usize][pre - 1];
                    }
                }
                best = best.max(sum.abs());
            }
            worst = worst.max((best / eps - t.path).abs());
        }
    }
    worst
}

fn seed_of(l: u32, a: usize, i: usize) -> u64 {
    let mut r = Rng(((l as u64) << 48) ^ ((a as u64) << 40) ^ i as u64 ^ 0x5EED_CAFE);
    r.next()
}

fn quantile(xs: &mut [f64], q: f64) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs[((xs.len() as f64 * q) as usize).min(xs.len() - 1)]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let c: u64 = arg("--c").map_or(4, |s| s.parse().unwrap());
    assert!(c.is_power_of_two(), "--c must be a power of two");
    let plan: Vec<(u32, usize, usize)> = arg("--plan")
        .unwrap_or_else(|| "8:2000:600,10:1000:400,12:400:200,14:60:30".into())
        .split(',')
        .map(|e| {
            let v: Vec<usize> = e.split(':').map(|x| x.parse().unwrap()).collect();
            (v[0] as u32, v[1], v[2])
        })
        .collect();
    let threads = thread::available_parallelism().map_or(4, |x| x.get());
    let names = ["paper rule", "prefix rule", "paper rule (equal-mem control)", "prefix rule (equal-mem control)"];
    println!("# ks_compare: C = {c}, threads = {threads}");
    println!("self-check: max |streaming prefix stat - brute force| / eps = {:.3e}", self_check());
    for &(l, n_null, n_alt) in &plan {
        let lg_eps = l - 2;
        let eps = 0.5f64.powi(lg_eps as i32);
        let lg_b2 = ((l * l) as f64).log2().ceil() as u32;
        let lg_b3 = ((l * l * l) as f64).log2().ceil() as u32;
        let st = Setup { l, lg_n: c.trailing_zeros() + 2 * lg_eps, lg_b2, lg_b3, eps };
        let jobs: Vec<(usize, usize)> = (0..n_null)
            .map(|i| (0, i))
            .chain((0..n_alt).flat_map(|i| (1..=NA).map(move |a| (a, i))))
            .collect();
        let next = AtomicUsize::new(0);
        let t0 = Instant::now();
        let mut res: Vec<(usize, usize, [f64; 4], [usize; 4], f64)> = thread::scope(|sc| {
            let hs: Vec<_> = (0..threads)
                .map(|_| {
                    sc.spawn(|| {
                        let mut out = Vec::new();
                        loop {
                            let k = next.fetch_add(1, Ordering::Relaxed);
                            if k >= jobs.len() {
                                break out;
                            }
                            let (a, i) = jobs[k];
                            let alt = if a == 0 { Alt::Null } else { ALTS[a - 1] };
                            let ts = Instant::now();
                            let (s, w) = trial(&st, alt, seed_of(l, a, i));
                            out.push((a, i, s, w, ts.elapsed().as_secs_f64()));
                        }
                    })
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        let wall = t0.elapsed().as_secs_f64();
        res.sort_by_key(|r| (r.0, r.1));
        let words = res[0].3;
        let mean_trial = res.iter().map(|r| r.4).sum::<f64>() / res.len() as f64;

        // isolated per-config timing, run concurrently (one core each)
        let times: Vec<f64> = thread::scope(|sc| {
            let cfgs = [
                Some((lg_b3, false)),
                Some((lg_b2, true)),
                Some((lg_b2, false)),
                Some((lg_b3, true)),
                None,
            ];
            let st = &st;
            let hs: Vec<_> = cfgs.iter().map(|&cf| sc.spawn(move || time_one(st, cf, 42))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });

        println!(
            "\n## L = {l} (eps = 2^-{lg_eps}, n = {c}/eps^2 = 2^{}, B2 = {}, B3 = {}, L^3 = {}, L^4 = {})",
            st.lg_n,
            1 << lg_b2,
            1 << lg_b3,
            l.pow(3),
            l.pow(4)
        );
        println!(
            "trials: {n_null} null ({} calibrate / {} held out), {n_alt} per alternative; pool wall {wall:.1}s, mean joint trial {mean_trial:.2}s; sampler-only stream {:.2}s",
            n_null.div_ceil(2),
            n_null / 2,
            times[4]
        );
        println!("\n| config | B | words | threshold (units of eps) | held-out FPR | trail | tent | global | isolated s/trial |");
        println!("|---|---|---|---|---|---|---|---|---|");
        for cf in 0..4 {
            let b = if cf == 0 || cf == 3 { 1 << lg_b3 } else { 1 << lg_b2 };
            let mut cal: Vec<f64> = res.iter().filter(|r| r.0 == 0 && r.1 % 2 == 0).map(|r| r.2[cf]).collect();
            let thr = quantile(&mut cal, 0.95);
            let rate = |a: usize, odd: bool| {
                let v: Vec<f64> = res
                    .iter()
                    .filter(|r| r.0 == a && (!odd || r.1 % 2 == 1))
                    .map(|r| r.2[cf])
                    .collect();
                v.iter().filter(|&&x| x > thr).count() as f64 / v.len() as f64
            };
            println!(
                "| {} | {b} | {} | {thr:.4} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2} |",
                names[cf],
                words[cf],
                rate(0, true),
                rate(1, false),
                rate(2, false),
                rate(3, false),
                times[cf]
            );
        }
    }
}
