//! Dynamic prefix sums over i64: textbook Fenwick vs the `fenwick` crate vs a
//! plain array vs padded Fenwick vs wide B-ary prefix trees.
//!
//! Per size, over 2^20 random operations (generated outside the timed loop;
//! 2^20 distinct leaf lines = 128 MB, so repeated passes cannot run from L2):
//! - `query` / `update` / `mix` (50/50): independent calls in a loop.
//! - `*_batch`: one batched call (prefetches `LOOKAHEAD` operations ahead).
//! - `query_latency`: each index is xored with the previous result's low bit.
//! - `lower_bound`: random targets in `[0, total]`.
//!
//! Env filters: `FENWICK_LOGS=10,24`, `FENWICK_VARIANTS=wide16,fenwick`,
//! `FENWICK_MODES=query,update`. `FENWICK_QUICK=<reps>` replaces criterion by
//! a round-robin min-of-reps table (see `quick`).

use algo::fenwick::{Fenwick, HoleFenwick, NarrowTree, Op, PlainArray, PrefixSum, WideTree};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::hint::black_box;
use std::num::Wrapping;
use std::time::Instant;

const OPS: usize = 1 << 20;

/// The `fenwick` crate (0-based, inclusive prefix) behind our trait.
struct Crate(Vec<Wrapping<i64>>);

impl PrefixSum for Crate {
    fn from_values(values: &[i64]) -> Self {
        let mut t = vec![Wrapping(0); values.len()];
        for (i, &v) in values.iter().enumerate() {
            fenwick::array::update(&mut t, i, Wrapping(v));
        }
        Self(t)
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    #[inline]
    fn add(&mut self, i: usize, delta: i64) {
        fenwick::array::update(&mut self.0, i, Wrapping(delta));
    }
    #[inline]
    fn prefix_sum(&self, k: usize) -> i64 {
        if k == 0 { 0 } else { fenwick::array::prefix_sum(&self.0, k - 1).0 }
    }
    fn lower_bound(&self, target: i64) -> usize {
        // The crate has no search; binary search over prefix sums.
        let (mut lo, mut hi) = (0, self.0.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.prefix_sum(mid + 1) >= target { hi = mid } else { lo = mid + 1 }
        }
        lo
    }
    fn heap_bytes(&self) -> usize {
        self.0.capacity() * 8
    }
}

struct Work {
    values: Vec<i64>,
    ks: Vec<usize>,
    adds: Vec<(usize, i64)>,
    mix: Vec<Op>,
    targets: Vec<i64>,
}

fn enabled(var: &str, name: &str) -> bool {
    std::env::var(var).map_or(true, |s| s.split(',').any(|x| x == name))
}

const MODES: [&str; 8] =
    ["query", "query_batch", "query_latency", "lower_bound", "update", "update_batch", "mix", "mix_batch"];

/// One variant's structure. Updates add non-negative deltas, so the values
/// stay non-negative and `lower_bound` stays meaningful between passes.
struct Runner<T> {
    t: T,
    out: Vec<i64>,
}

impl<T: PrefixSum> Runner<T> {
    fn new(w: &Work) -> Self {
        Self { t: T::from_values(&w.values), out: vec![0; OPS] }
    }

    /// One pass of `OPS` operations of `mode`; returns a checksum.
    #[inline(never)]
    fn pass(&mut self, mode: &str, w: &Work) -> i64 {
        let (t, out) = (&mut self.t, &mut self.out);
        match mode {
            "query" => w.ks.iter().fold(0i64, |s, &k| s.wrapping_add(t.prefix_sum(black_box(k)))),
            "query_batch" => {
                t.prefix_sum_batch(black_box(&w.ks), out);
                out[OPS - 1]
            }
            "query_latency" => w.ks.iter().fold(0i64, |prev, &k| t.prefix_sum(k ^ (prev as usize & 1))),
            "lower_bound" => {
                w.targets.iter().fold(0usize, |s, &x| s.wrapping_add(t.lower_bound(black_box(x)))) as i64
            }
            "update" => {
                for &(i, d) in &w.adds {
                    t.add(black_box(i), d);
                }
                0
            }
            "update_batch" => {
                t.add_batch(black_box(&w.adds));
                0
            }
            "mix" => w.mix.iter().fold(0i64, |s, &op| s.wrapping_add(t.apply(black_box(op)))),
            "mix_batch" => {
                t.apply_batch(black_box(&w.mix), out);
                out[OPS - 1]
            }
            _ => unreachable!("{mode}"),
        }
    }
}

fn modes() -> impl Iterator<Item = &'static str> {
    MODES.into_iter().filter(|m| enabled("FENWICK_MODES", m))
}

/// A variant's timed pass (owns its structure) and its heap bytes.
type Pass<'a> = Box<dyn FnMut(&str) -> i64 + 'a>;

/// Builds every enabled variant at size `log`, handing each to `sink`.
fn variants<'a>(log: u32, w: &'a Work, sink: &mut dyn FnMut(&'static str, Pass<'a>, usize)) {
    fn one<'a, T: PrefixSum + 'a>(name: &'static str, w: &'a Work, sink: &mut dyn FnMut(&'static str, Pass<'a>, usize)) {
        if !enabled("FENWICK_VARIANTS", name) {
            return;
        }
        let mut r = Runner::<T>::new(w);
        let bytes = r.t.heap_bytes();
        sink(name, Box::new(move |m| r.pass(m, w)), bytes);
    }
    one::<Fenwick>("fenwick", w, sink);
    one::<Crate>("crate", w, sink);
    if log <= 10 {
        one::<PlainArray>("plain", w, sink);
    }
    // Hole spacing sweep; S = 6 and 10 measured identical to 8 (docs).
    one::<HoleFenwick<4>>("hole4", w, sink);
    one::<HoleFenwick<8>>("hole8", w, sink);
    one::<HoleFenwick<12>>("hole12", w, sink);
    one::<WideTree<8>>("wide8", w, sink);
    one::<WideTree<16>>("wide16", w, sink);
    one::<WideTree<32>>("wide32", w, sink);
    one::<WideTree<16, 8>>("wide16x8", w, sink);
    one::<NarrowTree<32, 16>>("narrow", w, sink);
    one::<NarrowTree<16, 8>>("narrow16x8", w, sink);
    one::<NarrowTree<32, 8>>("narrow32x8", w, sink);
}

fn work(log: u32, rng: &mut StdRng) -> Work {
    let n = 1usize << log;
    let values: Vec<i64> = (0..n).map(|_| rng.random_range(0..1000)).collect();
    let total: i64 = values.iter().sum();
    Work {
        ks: (0..OPS).map(|_| rng.random_range(0..n)).collect(),
        adds: (0..OPS).map(|_| (rng.random_range(0..n), rng.random_range(0..1000))).collect(),
        mix: (0..OPS)
            .map(|_| {
                if rng.random_bool(0.5) {
                    Op::Add(rng.random_range(0..n), rng.random_range(0..1000))
                } else {
                    Op::Sum(rng.random_range(0..n))
                }
            })
            .collect(),
        targets: (0..OPS).map(|_| rng.random_range(0..=total)).collect(),
        values,
    }
}

fn logs() -> impl Iterator<Item = u32> {
    [10u32, 16, 20, 24].into_iter().filter(|l| enabled("FENWICK_LOGS", &l.to_string()))
}

fn bench(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(42);
    for log in logs() {
        let w = work(log, &mut rng);
        let n = w.values.len();
        let mut g = c.benchmark_group(format!("fenwick/2^{log}"));
        g.throughput(Throughput::Elements(OPS as u64));
        g.sample_size(20);
        variants(log, &w, &mut |name, mut pass, bytes| {
            eprintln!("mem n={n} {name}: {bytes} B, {:.3} B/element", bytes as f64 / n as f64);
            for m in modes() {
                g.bench_function(BenchmarkId::new(m, name), |b| b.iter(|| black_box(pass(m))));
            }
        });
        g.finish();
    }
}

/// `FENWICK_QUICK=reps`: instead of criterion, run every (variant, mode) pass
/// round-robin `reps` times and print the minimum ns/op. Robust to other
/// processes sharing the machine: every variant sees the same load phases.
/// Each timed pass follows an untimed one, so caches are warm as in criterion.
fn quick(reps: usize) {
    let mut rng = StdRng::seed_from_u64(42);
    for log in logs() {
        let w = work(log, &mut rng);
        let mut vs: Vec<(&str, Pass, usize)> = Vec::new();
        variants(log, &w, &mut |name, pass, bytes| vs.push((name, pass, bytes)));
        let ms: Vec<&str> = modes().collect();
        let mut best = vec![vec![f64::INFINITY; ms.len()]; vs.len()];
        for _ in 0..reps {
            for (vi, (_, pass, _)) in vs.iter_mut().enumerate() {
                for (mi, m) in ms.iter().enumerate() {
                    black_box(pass(m));
                    let t0 = Instant::now();
                    black_box(pass(m));
                    let ns = t0.elapsed().as_nanos() as f64 / OPS as f64;
                    best[vi][mi] = best[vi][mi].min(ns);
                }
            }
        }
        let n = 1usize << log;
        println!("2^{log:<3}{:<12}{:>7} {}", "variant", "B/el", ms.iter().map(|m| format!("{m:>14}")).collect::<String>());
        for (vi, (name, _, bytes)) in vs.iter().enumerate() {
            let cols: String = best[vi].iter().map(|ns| format!("{ns:>14.2}")).collect();
            println!("     {name:<12}{:>7.3} {cols}", *bytes as f64 / n as f64);
        }
    }
}

criterion_group!(benches, bench);

fn main() {
    match std::env::var("FENWICK_QUICK") {
        Ok(r) => quick(r.parse().expect("FENWICK_QUICK=<reps>")),
        Err(_) => {
            benches();
            Criterion::default().configure_from_args().final_summary();
        }
    }
}
