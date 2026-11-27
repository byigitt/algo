//! Sweeps for `docs/asymptotic/lcedit.md`. CSV on stdout:
//! `sweep,n,k,dist,algo,cost_unit,cost,lce_calls,slide,build_ns,ns,reps`
//! (`ns` = median total time incl. build, `build_ns` = median oracle build).
//!
//! `cargo run --release --example lcedit_sweep -- [n|k|adv|all]`
//! - `n`:   random ACGT string, k = 10 random edits, n = 1e3 .. 1e7
//! - `k`:   n = 1e6, k = 1 .. 1e4
//! - `adv`: n = 1e6, a = "AAAA…" (every diagonal has long runs), k = 1 .. 1e3

use algo::lcedit::*;
use rand::rngs::StdRng;
use rand::seq::index::sample;
use rand::{Rng, SeedableRng};
use std::hint::black_box;
use std::time::Instant;

const ACGT: &[u8; 4] = b"ACGT";
const REPS: usize = 3;

fn make_pair(rng: &mut StdRng, n: usize, k: usize, periodic: bool) -> (Vec<u8>, Vec<u8>) {
    let a: Vec<u8> = if periodic { vec![b'A'; n] } else { (0..n).map(|_| ACGT[rng.random_range(0..4)]).collect() };
    let mut pos = sample(rng, n, k.min(n)).into_vec();
    pos.sort_unstable();
    let mut b = Vec::with_capacity(n + k);
    let mut it = pos.into_iter().peekable();
    for (p, &c) in a.iter().enumerate() {
        if it.peek() == Some(&p) {
            it.next();
            match rng.random_range(0..3) {
                0 => b.push(ACGT[(ACGT.iter().position(|&x| x == c).unwrap() + rng.random_range(1..4)) % 4]),
                1 => {}
                _ => {
                    b.push(ACGT[rng.random_range(0..4)]);
                    b.push(c);
                }
            }
        } else {
            b.push(c);
        }
    }
    (a, b)
}

#[derive(Default, Clone, Copy)]
struct Run {
    dist: usize,
    cost: u64,
    calls: u64,
    slide: u64,
    build_ns: u64,
    ns: u64,
    switched: bool,
}

fn median(mut v: Vec<u64>) -> u64 {
    v.sort_unstable();
    v[v.len() / 2]
}

fn measure(reps: usize, mut f: impl FnMut() -> Run) -> Run {
    let mut runs: Vec<Run> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            let mut r = black_box(f());
            r.ns = t.elapsed().as_nanos() as u64;
            r
        })
        .collect();
    let mut out = runs[0];
    out.ns = median(runs.iter().map(|r| r.ns).collect());
    out.build_ns = median(runs.iter_mut().map(|r| r.build_ns).collect());
    out
}

fn lv_run<L: Lce>(n: usize, m: usize, build: impl FnOnce() -> L) -> Run {
    let t = Instant::now();
    let mut o = build();
    let build_ns = t.elapsed().as_nanos() as u64;
    let mut st = LvStats::default();
    let dist = landau_vishkin(n, m, &mut o, None, &mut st).unwrap();
    Run { dist, cost: o.work(), calls: st.lce_calls, slide: st.slide, build_ns, ..Run::default() }
}

fn emit(sweep: &str, n: usize, k: usize, algo: &str, unit: &str, reps: usize, r: Run) {
    let sw = if r.switched { "(switched)" } else { "" };
    println!(
        "{sweep},{n},{k},{},{algo},{unit}{sw},{},{},{},{},{},{reps}",
        r.dist, r.cost, r.calls, r.slide, r.build_ns, r.ns
    );
}

fn point(sweep: &str, rng: &mut StdRng, n: usize, k: usize, periodic: bool) {
    let (a, b) = make_pair(rng, n, k, periodic);
    let (a, b) = (&a[..], &b[..]);
    let (na, nb) = (a.len(), b.len());
    let mut dists = Vec::new();
    let mut go = |algo: &str, unit: &str, reps: usize, f: &mut dyn FnMut() -> Run| {
        let r = measure(reps, f);
        dists.push(r.dist);
        emit(sweep, n, k, algo, unit, reps, r);
    };
    // Beyond k = 1e4 only the two contenders of the crossover run (O(k²) calls cost ~40 ns each on SA/KR).
    let heavy = k <= 10_000;
    if heavy {
        go("lv_sa", "rmq", REPS, &mut || lv_run(na, nb, || SaLce::new(a, b)));
        go("lv_kr", "hash_cmp", REPS, &mut || lv_run(na, nb, || KarpRabinLce::new(a, b, 0x5eed)));
    }
    go("lv_word", "words8", REPS, &mut || lv_run(na, nb, || WordLce::new(a, b)));
    go("lv_hybrid", "words8+rmq", REPS, &mut || {
        let mut o = HybridLce::with_default_budget(a, b);
        let mut st = LvStats::default();
        let dist = landau_vishkin(na, nb, &mut o, None, &mut st).unwrap();
        Run { dist, cost: o.work(), calls: st.lce_calls, slide: st.slide, switched: o.switched(), ..Run::default() }
    });
    if heavy && (!periodic || k <= 300) {
        go("lv_direct", "bytes", REPS, &mut || lv_run(na, nb, || DirectLce::new(a, b)));
    }
    go("edit_myers_band", "-", REPS, &mut || Run { dist: algo::edit::levenshtein(a, b), ..Run::default() });
    if (n as u64) * (k as u64) <= 1_100_000_000 {
        go("band_dp", "cells", REPS, &mut || {
            let mut c = 0;
            Run { dist: band_dp_doubling(a, b, &mut c), cost: c, ..Run::default() }
        });
    }
    let words = (na as u64) * (nb as u64).div_ceil(64);
    let reps = if words <= 2_000_000_000 { REPS } else { 1 };
    if sweep == "n" && words <= 20_000_000_000 {
        go("myers_full", "words64", reps, &mut || {
            let mut w = 0;
            Run { dist: myers_full(b, a, &mut w), cost: w, ..Run::default() }
        });
    }
    assert!(dists.iter().all(|&d| d == dists[0]), "algorithms disagree at n={n} k={k}: {dists:?}");
}

fn main() {
    let which = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    let on = |s: &str| which == s || which == "all";
    println!("sweep,n,k,dist,algo,cost_unit,cost,lce_calls,slide,build_ns,ns,reps");
    if on("n") {
        let mut rng = StdRng::seed_from_u64(1);
        for n in [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000] {
            point("n", &mut rng, n, 10, false);
        }
    }
    if on("k") {
        let mut rng = StdRng::seed_from_u64(2);
        for k in [1, 3, 10, 30, 100, 300, 1_000, 3_000, 10_000, 20_000, 50_000] {
            point("k", &mut rng, 1_000_000, k, false);
        }
    }
    if on("adv") {
        let mut rng = StdRng::seed_from_u64(3);
        for k in [1, 3, 10, 30, 100, 300, 1_000, 3_000, 10_000] {
            point("adv", &mut rng, 1_000_000, k, true);
        }
    }
    // Not part of `all`: checks the predicted SA-vs-Myers window at large n.
    if which == "spot" {
        let mut rng = StdRng::seed_from_u64(4);
        for k in [3_000, 10_000] {
            point("spot", &mut rng, 10_000_000, k, false);
        }
    }
}
