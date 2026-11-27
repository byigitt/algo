//! Probe-count and wall-time sweeps for `algo::oa` (docs/asymptotic/oa.md).
//!
//! `cargo run --release --example oa_sweep -- lp [log2n=24] [xmax=1024]`
//!   Fill to load 1 - 1/x (bulk load, equivalent to inserting then
//!   rebuilding), then hover: insert a fresh key, delete a uniformly random
//!   live key. Per x and table: probes per insert / delete / positive /
//!   negative query, shift moves, rebuild work per operation, ns per op.
//! `cargo run --release --example oa_sweep -- oa [log2n=23] [dmax=14] [trials=3] [c=2]`
//!   Insertion-only fill to load 1 - δ, δ = 2^-d, then query every key.
//!   Worst-window statistics: insertions are grouped in windows of
//!   ⌈δn/8⌉ consecutive operations, each window's mean is taken over all
//!   trials, and the maximum over windows estimates the worst-case expected
//!   cost (biased up by noise for flat profiles; see the doc).
//!
//! CSV on stdout; `# fit` lines give least-squares slopes.

use std::hint::black_box;
use std::time::Instant;

use algo::oa::Stats;
use algo::oa::elastic::Elastic;
use algo::oa::funnel::Funnel;
use algo::oa::hash::{SplitMix, mix64, reduce, sort_by_home};
use algo::oa::lp::{Deletion, LinearProbing};
use algo::oa::olp::{OrderedLinearProbing, Policy};
use algo::oa::uniform::UniformProbing;

const SEED: u64 = 0x5eed_0a11;
const KEY_SEED: u64 = 0x0123_4567_89ab_cdef;

/// Distinct pseudo-random keys: a bijection of the counter.
fn key(t: u64) -> u64 {
    mix64(t ^ KEY_SEED)
}

/// Keys never inserted (inserted counters stay below 2^62).
fn neg_key(t: u64) -> u64 {
    key(t | 1 << 62)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Least-squares slope of y on x.
fn slope(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len() as f64;
    let (sx, sy) = pts.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1));
    let (mx, my) = (sx / n, sy / n);
    let num: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let den: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    num / den
}

// ---------------------------------------------------------------- lp ----

trait Churn {
    fn ins(&mut self, k: u64, v: u64);
    fn del(&mut self, k: u64) -> bool;
    fn has(&mut self, k: u64) -> bool;
    fn stats(&self) -> Stats;
}

impl Churn for LinearProbing {
    fn ins(&mut self, k: u64, v: u64) {
        self.insert(k, v);
    }
    fn del(&mut self, k: u64) -> bool {
        self.remove(k).is_some()
    }
    fn has(&mut self, k: u64) -> bool {
        self.get(k).is_some()
    }
    fn stats(&self) -> Stats {
        self.stats
    }
}

impl Churn for OrderedLinearProbing {
    fn ins(&mut self, k: u64, v: u64) {
        self.insert(k, v);
    }
    fn del(&mut self, k: u64) -> bool {
        self.remove(k).is_some()
    }
    fn has(&mut self, k: u64) -> bool {
        self.get(k).is_some()
    }
    fn stats(&self) -> Stats {
        self.stats
    }
}

#[derive(Clone, Copy, PartialEq, Debug, Default)]
struct LpCounts {
    ins: f64,
    del: f64,
    pos: f64,
    neg: f64,
    moves_per_op: f64,
    rebuild_moves_per_op: f64,
    rebuild_slots_per_op: f64,
    rebuilds: u64,
}

const QBATCHES: usize = 32;
const QPER: usize = 64;

/// Returns counts and (ns per churn op, ns per positive, ns per negative query).
fn hover<T: Churn>(t: &mut T, sorted: &[u64], warm: usize, meas: usize) -> (LpCounts, [f64; 3]) {
    let m = sorted.len();
    let mut live = sorted.to_vec();
    let mut rng = SplitMix(SEED ^ 0x77);
    let mut next = m as u64;
    let mut negc = 0u64;
    let mut step = |t: &mut T, live: &mut Vec<u64>, rng: &mut SplitMix| {
        let k = key(next);
        next += 1;
        t.ins(k, !k);
        live.push(k);
        let d = live.swap_remove(reduce(rng.next_u64(), live.len()));
        assert!(t.del(d));
    };
    for _ in 0..warm {
        step(t, &mut live, &mut rng);
    }
    let s0 = t.stats();
    let (mut ins_p, mut del_p, mut pos_p, mut neg_p) = (0u64, 0u64, 0u64, 0u64);
    let (mut q_ns, mut pos_ns, mut neg_ns) = (0u128, 0u128, 0u128);
    let every = (meas / QBATCHES).max(1);
    let mut batches = 0;
    let start = Instant::now();
    for i in 0..meas {
        if i % every == 0 && batches < QBATCHES {
            batches += 1;
            let qs: Vec<u64> = (0..QPER).map(|_| live[reduce(rng.next_u64(), live.len())]).collect();
            let p0 = t.stats().probes;
            let a = Instant::now();
            for &k in &qs {
                assert!(black_box(t.has(k)));
            }
            let b = Instant::now();
            let p1 = t.stats().probes;
            for _ in 0..QPER {
                assert!(!black_box(t.has(neg_key(negc))));
                negc += 1;
            }
            let c = Instant::now();
            pos_p += p1 - p0;
            neg_p += t.stats().probes - p1;
            pos_ns += (b - a).as_nanos();
            neg_ns += (c - b).as_nanos();
            q_ns += (c - a).as_nanos();
        }
        let k = key(next);
        next += 1;
        let p0 = t.stats().probes;
        t.ins(k, !k);
        let p1 = t.stats().probes;
        live.push(k);
        let d = live.swap_remove(reduce(rng.next_u64(), live.len()));
        assert!(t.del(d));
        ins_p += p1 - p0;
        del_p += t.stats().probes - p1;
    }
    let total = start.elapsed().as_nanos() - q_ns;
    let s1 = t.stats();
    let ops = 2.0 * meas as f64;
    let nq = (batches * QPER) as f64;
    let c = LpCounts {
        ins: ins_p as f64 / meas as f64,
        del: del_p as f64 / meas as f64,
        pos: pos_p as f64 / nq,
        neg: neg_p as f64 / nq,
        moves_per_op: (s1.moves - s0.moves) as f64 / ops,
        rebuild_moves_per_op: (s1.rebuild_moves - s0.rebuild_moves) as f64 / ops,
        rebuild_slots_per_op: (s1.rebuild_slots - s0.rebuild_slots) as f64 / ops,
        rebuilds: s1.rebuilds - s0.rebuilds,
    };
    (c, [total as f64 / ops, pos_ns as f64 / nq, neg_ns as f64 / nq])
}

fn lp_sweep(log2n: u32, xmax: usize) {
    let n = 1usize << log2n;
    println!("table,x,n,warm_pairs,pairs,ins_probes,del_probes,pos_probes,neg_probes,moves_per_op,rebuild_moves_per_op,rebuild_slots_per_op,rebuilds,ns_per_op,ns_pos,ns_neg");
    let names = ["lp_tombstone", "lp_backshift", "olp_tombstone", "graveyard"];
    let mut rows: Vec<(usize, usize, LpCounts, [f64; 3])> = Vec::new();
    let mut x = 4;
    while x <= xmax {
        let m = n - n / x;
        let free = n - m;
        let keys: Vec<u64> = (0..m as u64).map(key).collect();
        let sorted = sort_by_home(&keys, n, SEED);
        drop(keys);
        for (vi, name) in names.iter().enumerate() {
            // lp_tombstone: one full classical window from a rebuild;
            // lp_backshift is history independent (no warm-up), capped by cost;
            // ordered variants: warm one classical window, measure two.
            let (warm, meas) = match vi {
                0 => (0, free / 2),
                1 => (0, free.min((1usize << 31) / (x * x))),
                _ => (free / 2, free),
            };
            let mut counts = Vec::new();
            let mut times = [Vec::new(), Vec::new(), Vec::new()];
            for _rep in 0..3 {
                let items = sorted.iter().map(|&k| (k, !k));
                let (c, t) = match vi {
                    0 | 1 => {
                        let mut t = LinearProbing::new(n, [Deletion::Tombstone, Deletion::BackwardShift][vi], SEED);
                        t.bulk_load(items);
                        hover(&mut t, &sorted, warm, meas)
                    }
                    _ => {
                        let mut t = OrderedLinearProbing::new(n, [Policy::Tombstone, Policy::Graveyard][vi - 2], SEED);
                        t.bulk_load(items);
                        hover(&mut t, &sorted, warm, meas)
                    }
                };
                counts.push(c);
                for i in 0..3 {
                    times[i].push(t[i]);
                }
            }
            assert!(counts.iter().all(|c| *c == counts[0]), "probe counts must be deterministic");
            let c = counts[0];
            let t = times.map(median);
            println!(
                "{name},{x},{n},{warm},{meas},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{:.4},{},{:.1},{:.1},{:.1}",
                c.ins, c.del, c.pos, c.neg, c.moves_per_op, c.rebuild_moves_per_op, c.rebuild_slots_per_op, c.rebuilds, t[0], t[1], t[2]
            );
            rows.push((vi, x, c, t));
        }
        x *= 2;
    }
    for (vi, name) in names.iter().enumerate() {
        let sel: Vec<_> = rows.iter().filter(|r| r.0 == vi).collect();
        let fit = |f: &dyn Fn(&LpCounts, &[f64; 3]) -> f64, lo: usize| {
            let pts: Vec<(f64, f64)> = sel.iter().filter(|r| r.1 >= lo).map(|r| ((r.1 as f64).log2(), f(&r.2, &r.3).log2())).collect();
            slope(&pts)
        };
        println!(
            "# fit {name}: log-log slope vs x (all x | x>=64): ins {:.2}|{:.2} pos {:.2}|{:.2} neg {:.2}|{:.2} ns/op {:.2}|{:.2}",
            fit(&|c, _| c.ins, 0),
            fit(&|c, _| c.ins, 64),
            fit(&|c, _| c.pos, 0),
            fit(&|c, _| c.pos, 64),
            fit(&|c, _| c.neg, 0),
            fit(&|c, _| c.neg, 64),
            fit(&|_, t| t[0], 0),
            fit(&|_, t| t[0], 64),
        );
    }
}

// ---------------------------------------------------------------- oa ----

trait Fill {
    fn put(&mut self, k: u64, v: u64);
    fn has(&mut self, k: u64) -> bool;
    fn stats(&self) -> Stats;
    fn extra(&self) -> u64;
    /// The paper's probe complexity of a stored key; for greedy tables it
    /// equals the query probes `q`.
    fn pc(&mut self, _k: u64, q: u64) -> u64 {
        q
    }
}

impl Fill for UniformProbing {
    fn put(&mut self, k: u64, v: u64) {
        self.insert(k, v);
    }
    fn has(&mut self, k: u64) -> bool {
        self.get(k).is_some()
    }
    fn stats(&self) -> Stats {
        self.stats
    }
    fn extra(&self) -> u64 {
        0
    }
}

impl Fill for Elastic {
    fn put(&mut self, k: u64, v: u64) {
        self.insert_new(k, v);
    }
    fn has(&mut self, k: u64) -> bool {
        self.get(k).is_some()
    }
    fn stats(&self) -> Stats {
        self.stats
    }
    /// Expensive-case (Case 3) insertions.
    fn extra(&self) -> u64 {
        self.cases.case3
    }
    fn pc(&mut self, k: u64, _q: u64) -> u64 {
        self.probe_complexity(k).unwrap() as u64
    }
}

impl Fill for Funnel {
    fn put(&mut self, k: u64, v: u64) {
        self.insert(k, v);
    }
    fn has(&mut self, k: u64) -> bool {
        self.get(k).is_some()
    }
    fn stats(&self) -> Stats {
        self.stats
    }
    /// Insertions that reached the special array, times 2^20, plus stash size.
    fn extra(&self) -> u64 {
        (self.special << 20) | self.stash_len() as u64
    }
}

#[derive(Default)]
struct Agg {
    win_ins: Vec<u64>,
    win_q: Vec<u64>,
    win_pc: Vec<u64>,
    win_cnt: Vec<u64>,
    win_lines_ins: Vec<u64>,
    win_lines_q: Vec<u64>,
    pc: u64,
    ins: u64,
    q: u64,
    lines_ins: u64,
    lines_q: u64,
    max_ins: u64,
    max_q: u64,
    neg: u64,
    negq: u64,
    ops: u64,
    extra: u64,
    /// ns per insert, query, negative query, insert in the last window,
    /// query of keys from the last window.
    ns: [Vec<f64>; 5],
}

fn fill_trial<T: Fill>(t: &mut T, m: usize, w: usize, nneg: usize, trial: u64, a: &mut Agg) {
    let base = trial << 40;
    if a.win_ins.is_empty() {
        let nw = m.div_ceil(w);
        a.win_ins = vec![0; nw];
        a.win_q = vec![0; nw];
        a.win_pc = vec![0; nw];
        a.win_cnt = vec![0; nw];
        a.win_lines_ins = vec![0; nw];
        a.win_lines_q = vec![0; nw];
    }
    let s0 = t.stats();
    let last = m - w.min(m);
    let start = Instant::now();
    let mut tail = start;
    for i in 0..m {
        if i == last {
            tail = Instant::now();
        }
        let (p, l) = (t.stats().probes, t.stats().lines);
        let k = key(base + i as u64);
        t.put(k, i as u64);
        let c = t.stats().probes - p;
        a.win_lines_ins[i / w] += t.stats().lines - l;
        a.win_ins[i / w] += c;
        a.win_cnt[i / w] += 1;
        a.max_ins = a.max_ins.max(c);
    }
    let ns_ins_last = tail.elapsed().as_nanos() as f64 / (m - last) as f64;
    let ns_ins = start.elapsed().as_nanos() as f64 / m as f64;
    let s1 = t.stats();
    let start = Instant::now();
    let mut qs = Vec::with_capacity(m);
    for i in 0..m {
        if i == last {
            tail = Instant::now();
        }
        let (p, l) = (t.stats().probes, t.stats().lines);
        assert!(black_box(t.has(key(base + i as u64))));
        qs.push((t.stats().probes - p, t.stats().lines - l));
    }
    let ns_q_last = tail.elapsed().as_nanos() as f64 / (m - last) as f64;
    let ns_q = start.elapsed().as_nanos() as f64 / m as f64;
    for (i, &(c, l)) in qs.iter().enumerate() {
        a.win_q[i / w] += c;
        a.win_lines_q[i / w] += l;
        a.max_q = a.max_q.max(c);
        let pc = t.pc(key(base + i as u64), c);
        a.win_pc[i / w] += pc;
        a.pc += pc;
    }
    let s2 = t.stats();
    let start = Instant::now();
    for i in 0..nneg {
        assert!(!black_box(t.has(neg_key(base + i as u64))));
    }
    let ns_neg = start.elapsed().as_nanos() as f64 / nneg as f64;
    let s3 = t.stats();
    a.ins += s1.probes - s0.probes;
    a.q += s2.probes - s1.probes;
    a.lines_ins += s1.lines - s0.lines;
    a.lines_q += s2.lines - s1.lines;
    a.neg += s3.probes - s2.probes;
    a.negq += nneg as u64;
    a.ops += m as u64;
    a.extra += t.extra();
    a.ns[0].push(ns_ins);
    a.ns[1].push(ns_q);
    a.ns[2].push(ns_neg);
    a.ns[3].push(ns_ins_last);
    a.ns[4].push(ns_q_last);
}

fn oa_sweep(log2n: u32, dmax: u32, trials: u64, c: f64) {
    let n = 1usize << log2n;
    println!("table,d,n,c,inserts,ins_mean,ins_worst_win,ins_max,q_mean,q_worst_win,q_max,pc_mean,pc_worst_win,neg_mean,lines_ins,lines_q,lines_ins_worst_win,lines_q_worst_win,ns_ins,ns_q,ns_neg,ns_ins_last_win,ns_q_last_win,extra");
    let names = ["uniform", "elastic", "funnel"];
    let mut rows: Vec<(usize, u32, [f64; 8])> = Vec::new();
    for d in 2..=dmax {
        let m = n - (n >> d);
        let w = ((n >> d) / 8).max(1);
        let nneg = ((n >> d) / 4).clamp(64, 16384);
        for (ti, name) in names.iter().enumerate() {
            let mut a = Agg::default();
            for trial in 0..trials {
                let seed = SEED ^ trial.wrapping_mul(0x9e37_79b9);
                match ti {
                    0 => fill_trial(&mut UniformProbing::new(n, seed), m, w, nneg, trial, &mut a),
                    1 => fill_trial(&mut Elastic::new(n, d, c, seed), m, w, nneg, trial, &mut a),
                    _ => fill_trial(&mut Funnel::new(n, d, seed), m, w, nneg, trial, &mut a),
                }
            }
            let worst = |v: &[u64]| v.iter().zip(&a.win_cnt).map(|(&s, &c)| s as f64 / c as f64).fold(0.0, f64::max);
            let ops = a.ops as f64;
            let ins_mean = a.ins as f64 / ops;
            let (wi, wq, wpc) = (worst(&a.win_ins), worst(&a.win_q), worst(&a.win_pc));
            let q_mean = a.q as f64 / ops;
            let pc_mean = a.pc as f64 / ops;
            let ns = a.ns.clone().map(median);
            let (wli, wlq) = (worst(&a.win_lines_ins), worst(&a.win_lines_q));
            println!(
                "{name},{d},{n},{c},{m},{ins_mean:.3},{wi:.2},{},{q_mean:.3},{wq:.2},{},{pc_mean:.3},{wpc:.2},{:.1},{:.3},{:.3},{wli:.2},{wlq:.2},{:.1},{:.1},{:.1},{:.1},{:.1},{}",
                a.max_ins,
                a.max_q,
                a.neg as f64 / a.negq as f64,
                a.lines_ins as f64 / ops,
                a.lines_q as f64 / ops,
                ns[0],
                ns[1],
                ns[2],
                ns[3],
                ns[4],
                a.extra
            );
            rows.push((ti, d, [wi, wq, ins_mean, q_mean, wpc, pc_mean, wli, ns[3]]));
        }
    }
    for (ti, name) in names.iter().enumerate() {
        let sel: Vec<_> = rows.iter().filter(|r| r.0 == ti).collect();
        let fit = |idx: usize, lo: u32, logx: bool| {
            let pts: Vec<(f64, f64)> = sel
                .iter()
                .filter(|r| r.1 >= lo)
                .map(|r| (if logx { (r.1 as f64).log2() } else { r.1 as f64 }, r.2[idx].log2()))
                .collect();
            slope(&pts)
        };
        println!(
            "# fit {name} (d>=6): worst ins: log2 per unit d {:.3}, log-log vs d {:.2}; worst q: per d {:.3}, vs d {:.2}; worst pc: per d {:.3}, vs d {:.2}; mean ins vs d {:.2}; mean q vs d {:.2}; mean pc vs d {:.2}; worst ins lines: per d {:.3}, vs d {:.2}; last-window ns/ins: per d {:.3}, vs d {:.2}",
            fit(0, 6, false),
            fit(0, 6, true),
            fit(1, 6, false),
            fit(1, 6, true),
            fit(4, 6, false),
            fit(4, 6, true),
            fit(2, 6, true),
            fit(3, 6, true),
            fit(5, 6, true),
            fit(6, 6, false),
            fit(6, 6, true),
            fit(7, 6, false),
            fit(7, 6, true),
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize, def: f64| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(def);
    match args.first().map(String::as_str) {
        Some("lp") => lp_sweep(arg(1, 24.0) as u32, arg(2, 1024.0) as usize),
        Some("oa") => oa_sweep(arg(1, 23.0) as u32, arg(2, 14.0) as u32, arg(3, 3.0) as u64, arg(4, 2.0)),
        _ => eprintln!("usage: oa_sweep lp [log2n] [xmax] | oa [log2n] [dmax] [trials] [c]"),
    }
}
