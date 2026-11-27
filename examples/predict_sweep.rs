//! Sweeps for `docs/asymptotic/predict.md`: comparison counts (exact) and
//! wall time (median of 3) for prediction-augmented search and sort.
//!
//! `cargo run --release --example predict_sweep -- <section>` with section
//! one of `search-eta search-n sort-eta sort-n sort-model sort-sample all`.
//! Prints CSV blocks, one header line per block.

use algo::interp::{Key, LogRadixSip, LowerBound, RadixSip};
use algo::predict::model::RadixModel;
use algo::predict::search::lower_bound_by;
use algo::predict::sort::{displacement_sort_by, displacement_sort_tree_by};
use algo::interp::dist::{Dist, Sampler};
use std::cell::Cell;
use std::cmp::Ordering;
use std::hint::black_box;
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
    fn below(&mut self, b: u64) -> u64 {
        ((self.next() as u128 * b as u128) >> 64) as u64
    }
}

thread_local! {
    static CMPS: Cell<u64> = const { Cell::new(0) };
    static BLOCKS: Cell<u64> = const { Cell::new(0) };
}

/// `u64` whose comparisons are counted (to instrument `crate::interp`).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Counted(u64);
impl PartialOrd for Counted {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Counted {
    fn cmp(&self, o: &Self) -> Ordering {
        CMPS.with(|c| c.set(c.get() + 1));
        self.0.cmp(&o.0)
    }
}
impl Key for Counted {
    const BITS: u32 = 64;
    fn to_u64(self) -> u64 {
        self.0
    }
    fn from_u64(x: u64) -> Self {
        Counted(x)
    }
    fn count_less<const W: usize>(block: &[Self; W], q: Self) -> usize {
        BLOCKS.with(|c| c.set(c.get() + 1));
        block.iter().filter(|x| x.0 < q.0).count()
    }
}

fn take_counts() -> (u64, u64) {
    (CMPS.with(|c| c.replace(0)), BLOCKS.with(|c| c.replace(0)))
}

/// Median of 3 runs of `f`, in ns.
fn time3(mut f: impl FnMut()) -> f64 {
    let mut t: Vec<f64> = (0..3)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_nanos() as f64
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[1]
}

fn lg(x: f64) -> f64 {
    x.log2()
}

// ---------------------------------------------------------------- search

fn search_eta() {
    let n = 1usize << 22;
    let mut rng = Rng(1);
    let mut keys: Vec<u64> = (0..n).map(|_| rng.next()).collect();
    keys.sort_unstable();
    let qn = 1 << 18;
    let qs: Vec<u64> = (0..qn).map(|_| rng.next()).collect();
    let rs: Vec<usize> = qs.iter().map(|&q| keys.partition_point(|&x| x < q)).collect();
    println!("# search-eta n={n} uniform u64, q={qn}; p = r +- eta (random sign, clamped)");
    println!("eta,mean_log2_1p_eta,cmp_pred,cmp_std,ns_pred,ns_std");
    let std_ns = time3(|| {
        let mut s = 0;
        for &q in &qs {
            s += keys.partition_point(|&x| x < q);
        }
        black_box(s);
    }) / qn as f64;
    let mut std_c = 0u64;
    for &q in &qs {
        black_box(keys.partition_point(|&x| {
            std_c += 1;
            x < q
        }));
    }
    let etas: Vec<usize> = std::iter::once(0).chain((0..=22).map(|e| 1usize << e)).collect();
    for &eta in &etas {
        let ps: Vec<usize> = rs
            .iter()
            .map(|&r| {
                let up = rng.next() & 1 == 1;
                if up { (r + eta).min(n) } else { r.saturating_sub(eta) }
            })
            .collect();
        let mle: f64 = ps.iter().zip(&rs).map(|(&p, &r)| lg(1.0 + p.abs_diff(r) as f64)).sum::<f64>() / qn as f64;
        let mut c = 0u64;
        for (&q, &p) in qs.iter().zip(&ps) {
            lower_bound_by(&keys, p, |&x| {
                c += 1;
                x < q
            });
        }
        let ns = time3(|| {
            let mut s = 0;
            for (&q, &p) in qs.iter().zip(&ps) {
                s += lower_bound_by(&keys, p, |&x| x < q);
            }
            black_box(s);
        }) / qn as f64;
        println!(
            "{eta},{mle:.3},{:.3},{:.3},{ns:.2},{std_ns:.2}",
            c as f64 / qn as f64,
            std_c as f64 / qn as f64
        );
    }
}

fn search_n() {
    println!("# search-n: queries drawn from the key distribution; tables n/16+2 entries (4 B each)");
    println!(
        "dist,n,eta_lin,eta_log,cmp_std,cmp_pred_lin,cmp_pred_log,cmp_rsip,blk_rsip,cmp_lrsip,blk_lrsip,ns_std,ns_pred_lin,ns_pred_log,ns_rsip,ns_lrsip"
    );
    let qn = 1usize << 18;
    for dist in [Dist::Uniform, Dist::Normal, Dist::LogNormal, Dist::Exp] {
        for lg_n in (16..=26).step_by(2) {
            let n = 1usize << lg_n;
            let mut keys = Sampler::new(dist, 64, 11).take::<u64>(n);
            keys.sort_unstable();
            let qs = Sampler::new(dist, 64, 12).take::<u64>(qn);
            let rs: Vec<usize> = qs.iter().map(|&q| keys.partition_point(|&x| x < q)).collect();
            let max = n / 16 + 2;
            let lin = RadixModel::<false>::from_sorted(&keys, max);
            let log = RadixModel::<true>::from_sorted(&keys, max);
            let mean_eta = |m: &dyn Fn(u64) -> usize| {
                qs.iter().zip(&rs).map(|(&q, &r)| m(q).abs_diff(r) as f64).sum::<f64>() / qn as f64
            };
            let eta_lin = mean_eta(&|q| lin.predict(q));
            let eta_log = mean_eta(&|q| log.predict(q));
            let count = |pred: &dyn Fn(u64) -> usize| {
                let mut c = 0u64;
                for &q in &qs {
                    lower_bound_by(&keys, pred(q), |&x| {
                        c += 1;
                        x < q
                    });
                }
                c as f64 / qn as f64
            };
            let mut sc = 0u64;
            for &q in &qs {
                black_box(keys.partition_point(|&x| {
                    sc += 1;
                    x < q
                }));
            }
            let cmp_std = sc as f64 / qn as f64;
            let cmp_lin = count(&|q| lin.predict(q));
            let cmp_log = count(&|q| log.predict(q));
            // Instrumented crate::interp searchers.
            let ck: Vec<Counted> = keys.iter().map(|&x| Counted(x)).collect();
            let (rsip_c, rsip_b, lrsip_c, lrsip_b) = {
                let a = RadixSip::<Counted>::with_max_entries(&ck, max);
                let b = LogRadixSip::<Counted>::with_max_entries(&ck, max);
                take_counts();
                for (&q, &r) in qs.iter().zip(&rs) {
                    assert_eq!(a.lower_bound(Counted(q)), r);
                }
                let (c1, b1) = take_counts();
                for &q in &qs {
                    black_box(b.lower_bound(Counted(q)));
                }
                let (c2, b2) = take_counts();
                let f = qn as f64;
                (c1 as f64 / f, b1 as f64 / f, c2 as f64 / f, b2 as f64 / f)
            };
            drop(ck);
            let run = |f: &dyn Fn(u64) -> usize| {
                time3(|| {
                    let mut s = 0;
                    for &q in &qs {
                        s += f(q);
                    }
                    black_box(s);
                }) / qn as f64
            };
            let ns_std = run(&|q| keys.partition_point(|&x| x < q));
            let ns_lin = run(&|q| lower_bound_by(&keys, lin.predict(q), |&x| x < q));
            let ns_log = run(&|q| lower_bound_by(&keys, log.predict(q), |&x| x < q));
            let rsip = RadixSip::<u64>::with_max_entries(&keys, max);
            let lrsip = LogRadixSip::<u64>::with_max_entries(&keys, max);
            let ns_rsip = run(&|q| rsip.lower_bound(q));
            let ns_lrsip = run(&|q| lrsip.lower_bound(q));
            println!(
                "{},{n},{eta_lin:.2},{eta_log:.2},{cmp_std:.2},{cmp_lin:.2},{cmp_log:.2},{rsip_c:.2},{rsip_b:.2},{lrsip_c:.2},{lrsip_b:.2},{ns_std:.1},{ns_lin:.1},{ns_log:.1},{ns_rsip:.1},{ns_lrsip:.1}",
                dist.name()
            );
        }
    }
}

// ------------------------------------------------------------------ sort

/// Stable true ranks.
fn ranks(v: &[u64]) -> Vec<usize> {
    let mut idx: Vec<u32> = (0..v.len() as u32).collect();
    idx.sort_unstable_by_key(|&i| (v[i as usize], i));
    let mut r = vec![0; v.len()];
    for (k, &i) in idx.iter().enumerate() {
        r[i as usize] = k;
    }
    r
}

fn sum_log_eta(p: &[usize], r: &[usize]) -> f64 {
    let n = r.len();
    p.iter().zip(r).map(|(&a, &b)| lg((a.min(n - 1).abs_diff(b) + 2) as f64)).sum()
}

struct SortRow {
    cmp_hyb: f64,
    cmp_tree: f64,
    ns_hyb: f64,
    ns_tree: f64,
}

/// Comparisons per key and ns per key of both Displacement Sort variants.
fn run_disp(v: &[u64], p: &[usize], tree: bool) -> SortRow {
    let n = v.len() as f64;
    let count = |t: bool| {
        let mut c = 0u64;
        let mut a = v.to_vec();
        let less = |x: &u64, y: &u64| {
            c += 1;
            x < y
        };
        if t { displacement_sort_tree_by(&mut a, p, less) } else { displacement_sort_by(&mut a, p, less) }
        c as f64 / n
    };
    let time = |t: bool| {
        time3(|| {
            let mut a = v.to_vec();
            if t {
                displacement_sort_tree_by(&mut a, p, |x, y| x < y)
            } else {
                displacement_sort_by(&mut a, p, |x, y| x < y)
            }
            black_box(&a);
        }) / n
    };
    let (cmp_tree, ns_tree) = if tree { (count(true), time(true)) } else { (f64::NAN, f64::NAN) };
    SortRow { cmp_hyb: count(false), cmp_tree, ns_hyb: time(false), ns_tree }
}

struct Base {
    cmp_std: f64,
    ns_std: f64,
    ns_radix: f64,
    ns_radix_inplace: f64,
}

fn baselines(v: &[u64]) -> Base {
    let n = v.len() as f64;
    let mut c = 0u64;
    let mut a = v.to_vec();
    a.sort_unstable_by(|x, y| {
        c += 1;
        x.cmp(y)
    });
    let copy_ns = time3(|| {
        black_box(v.to_vec());
    });
    let t = |f: fn(&mut [u64])| {
        (time3(|| {
            let mut a = v.to_vec();
            f(&mut a);
            black_box(&a);
        }) - copy_ns)
            .max(0.0)
            / n
    };
    Base {
        cmp_std: c as f64 / n,
        ns_std: t(|a| a.sort_unstable()),
        ns_radix: t(algo::sort::sort_fast),
        ns_radix_inplace: t(algo::sort::sort_inplace),
    }
}

fn noisy(r: &[usize], e: usize, rng: &mut Rng) -> Vec<usize> {
    r.iter().map(|&x| (x + rng.below(2 * e as u64 + 1) as usize).saturating_sub(e)).collect()
}

fn sort_eta() {
    let n = 1_000_000;
    let mut rng = Rng(21);
    let v: Vec<u64> = (0..n).map(|_| rng.next()).collect();
    let r = ranks(&v);
    let b = baselines(&v);
    println!("# sort-eta n={n} uniform u64; p = r + U[-e, e]; std cmp/key {:.2}, ns/key std {:.1} radix {:.1} radix-inplace {:.1}", b.cmp_std, b.ns_std, b.ns_radix, b.ns_radix_inplace);
    println!("e,sum_log2_2p_eta_per_key,cmp_hyb,cmp_tree,cmp_std,ns_hyb,ns_tree,ns_std,ns_radix");
    let mut cases: Vec<(String, Vec<usize>)> = (0..=21)
        .map(|k| {
            let e = if k == 0 { 0 } else { 1usize << (k - 1) };
            (e.to_string(), noisy(&r, e.min(n), &mut rng))
        })
        .collect();
    cases.push(("random".into(), (0..n).map(|_| rng.below(n as u64) as usize).collect()));
    cases.push(("constant".into(), vec![0; n]));
    cases.push(("reversed".into(), r.iter().map(|&x| n - 1 - x).collect()));
    cases.push(("shift_n/2".into(), r.iter().map(|&x| (x + n / 2) % n).collect()));
    // Monotone in the key but far off: eta ~ n/4 on average, yet ordered.
    cases.push(("monotone_r/2".into(), r.iter().map(|&x| x / 2).collect()));
    // Monotone with ties: groups of 1024 keys share one prediction.
    cases.push(("monotone_groups1024".into(), r.iter().map(|&x| x / 1024 * 1024).collect()));
    for (name, p) in &cases {
        let s = sum_log_eta(p, &r) / n as f64;
        let row = run_disp(&v, p, true);
        println!(
            "{name},{s:.3},{:.3},{:.3},{:.3},{:.1},{:.1},{:.1},{:.1}",
            row.cmp_hyb, row.cmp_tree, b.cmp_std, row.ns_hyb, row.ns_tree, b.ns_std, b.ns_radix
        );
    }
}

fn sort_n() {
    println!("# sort-n: uniform u64; p = r + U[-e, e] (e = n: p uniform-ish)");
    println!("n,e,sum_log2_2p_eta_per_key,cmp_hyb,cmp_tree,cmp_std,ns_hyb,ns_tree,ns_std,ns_radix,ns_radix_inplace");
    let mut rng = Rng(31);
    for &n in &[1_000usize, 3_162, 10_000, 31_623, 100_000, 316_228, 1_000_000, 3_162_278, 10_000_000] {
        let v: Vec<u64> = (0..n).map(|_| rng.next()).collect();
        let r = ranks(&v);
        let b = baselines(&v);
        for e in [0, 16, 1024, n] {
            let p = noisy(&r, e, &mut rng);
            let s = sum_log_eta(&p, &r) / n as f64;
            let row = run_disp(&v, &p, true);
            println!(
                "{n},{e},{s:.3},{:.3},{:.3},{:.3},{:.1},{:.1},{:.1},{:.1},{:.1}",
                row.cmp_hyb, row.cmp_tree, b.cmp_std, row.ns_hyb, row.ns_tree, b.ns_std, b.ns_radix, b.ns_radix_inplace
            );
        }
    }
}

/// Learned predictors on real distributions. `sample` = sqrt(n) sample,
/// `count` = one counting pass over all keys (n buckets).
fn sort_model() {
    println!("# sort-model: keys i.i.d. from dist (u64); predictor = log-bucketed RadixModel; ns include model build + predict");
    println!("dist,n,model,mean_eta,sum_log2_2p_eta_per_key,cmp_hyb,cmp_std,ns_model,ns_hyb_total,ns_std,ns_radix,ns_radix_inplace");
    for dist in [Dist::Uniform, Dist::Normal, Dist::LogNormal, Dist::Exp] {
        for &n in &[100_000usize, 1_000_000, 10_000_000] {
            let v = Sampler::new(dist, 64, 41).take::<u64>(n);
            let r = ranks(&v);
            let b = baselines(&v);
            let s_sqrt = (n as f64).sqrt() as usize;
            let models = [
                ("sample_sqrt_n", s_sqrt, s_sqrt, false),
                ("sample_sqrt_n_mix", s_sqrt, s_sqrt, true),
                ("sample_n/16", n / 16, n / 16, false),
                ("count_all", n, n, false),
            ];
            for (name, s, entries, mix) in models {
                let build = || {
                    let mut m = RadixModel::<true>::from_sample(&v, s, entries, 7);
                    if mix {
                        m = m.mix_uniform(1, 2);
                    }
                    v.iter().map(|&x| m.predict(x).min(n - 1)).collect::<Vec<usize>>()
                };
                let p = build();
                let mean_eta = p.iter().zip(&r).map(|(&a, &b)| a.abs_diff(b) as f64).sum::<f64>() / n as f64;
                let sl = sum_log_eta(&p, &r) / n as f64;
                let ns_model = time3(|| {
                    black_box(build());
                }) / n as f64;
                let row = run_disp(&v, &p, false);
                println!(
                    "{},{n},{name},{mean_eta:.1},{sl:.3},{:.3},{:.3},{ns_model:.1},{:.1},{:.1},{:.1},{:.1}",
                    dist.name(),
                    row.cmp_hyb,
                    b.cmp_std,
                    ns_model + row.ns_hyb,
                    b.ns_std,
                    b.ns_radix,
                    b.ns_radix_inplace
                );
            }
        }
    }
}

/// Sample size sweep (uniform keys, linear buckets): systematic error eta
/// shrinks only like n / sqrt(s), comparisons depend on how evenly the
/// (monotone) predictor spreads keys; `mix` = 1/2 uniform mixture.
fn sort_sample() {
    println!("# sort-sample: uniform u64, linear RadixModel from an s-key sample (s = n: exact counting pass), table <= s entries");
    println!("n,s,model,mean_eta,sum_log2_2p_eta_per_key,cmp_hyb,cmp_std,half_log2_n");
    for &n in &[1usize << 16, 1 << 20, 1 << 24] {
        let mut rng = Rng(51 + n as u64);
        let v: Vec<u64> = (0..n).map(|_| rng.next()).collect();
        let r = ranks(&v);
        let mut c = 0u64;
        v.clone().sort_unstable_by(|x, y| {
            c += 1;
            x.cmp(y)
        });
        let mut s = 16;
        while s <= n {
            for mix in [false, true] {
                let mut m = RadixModel::<false>::from_sample(&v, if s == n { usize::MAX } else { s }, s, 9);
                if mix {
                    m = m.mix_uniform(1, 2);
                }
                let p: Vec<usize> = v.iter().map(|&x| m.predict(x).min(n - 1)).collect();
                let mean_eta = p.iter().zip(&r).map(|(&a, &b)| a.abs_diff(b) as f64).sum::<f64>() / n as f64;
                let sl = sum_log_eta(&p, &r) / n as f64;
                let mut cc = 0u64;
                let mut a = v.clone();
                displacement_sort_by(&mut a, &p, |x, y| {
                    cc += 1;
                    x < y
                });
                println!(
                    "{n},{s},{},{mean_eta:.1},{sl:.3},{:.3},{:.3},{:.2}",
                    if mix { "mix" } else { "plain" },
                    cc as f64 / n as f64,
                    c as f64 / n as f64,
                    0.5 * lg(n as f64)
                );
            }
            s *= 4;
        }
    }
}

fn main() {
    let arg = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    let all = arg == "all";
    if all || arg == "search-eta" {
        search_eta();
    }
    if all || arg == "search-n" {
        search_n();
    }
    if all || arg == "sort-eta" {
        sort_eta();
    }
    if all || arg == "sort-n" {
        sort_n();
    }
    if all || arg == "sort-model" {
        sort_model();
    }
    if all || arg == "sort-sample" {
        sort_sample();
    }
}
