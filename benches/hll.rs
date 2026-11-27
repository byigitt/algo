//! HyperLogLog sketches: ns/insert over a growing stream, bytes per sketch
//! (final and peak), merge and estimate times.
//!
//! Before the Criterion groups, `main` streams `mix64(0..N)` (N up to
//! `HLL_MAX_N`, default 1e9) into every sketch at p = 12, 14, 16 and prints,
//! at each decade n = 1e3..N: cumulative ns/insert (hashing excluded), bytes
//! owned by the sketch (inline + live heap, from a counting allocator) at n
//! and the peak up to n (sampled every 4096 inserts), and the relative error.
//! `HLL_STATS_ONLY=1` skips Criterion; `HLL_P=14` limits p.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hash::{BuildHasher, Hasher};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use algo::hll::{Dense6, Hlll3, Hlll4, RefHll, Sketch, mix64};
use criterion::{BatchSize, Criterion, Throughput};
use hyperloglogplus::{HyperLogLog as _, HyperLogLogPlus};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards to `System` unchanged; only counts bytes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        LIVE.fetch_add(l.size(), Ordering::Relaxed);
        // SAFETY: caller upholds `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        LIVE.fetch_add(l.size(), Ordering::Relaxed);
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Ordering::Relaxed);
        // SAFETY: `p` came from this allocator with layout `l`.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        LIVE.fetch_add(new, Ordering::Relaxed);
        LIVE.fetch_sub(l.size(), Ordering::Relaxed);
        // SAFETY: caller upholds `GlobalAlloc::realloc`'s contract.
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Passes a pre-hashed `u64` through unchanged.
#[derive(Clone, Copy, Default)]
struct Pass;
struct PassHasher(u64);
impl Hasher for PassHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = x;
    }
}
impl BuildHasher for Pass {
    type Hasher = PassHasher;
    fn build_hasher(&self) -> PassHasher {
        PassHasher(0)
    }
}

type HllPlus = HyperLogLogPlus<u64, Pass>;
type Lockless = hyperloglockless::HyperLogLog<Pass>;

/// What the stats pass needs from a sketch.
trait Bench {
    fn make(p: u8) -> Self;
    fn feed(&mut self, hs: &[u64]);
    fn est(&mut self) -> f64;
}

/// Our sketches, one `insert_hash` call per item.
struct One<S>(S);
/// Our sketches through `insert_hashes`.
struct Batch<S>(S);

impl<S: Sketch> Bench for One<S> {
    fn make(p: u8) -> Self {
        One(S::new(p))
    }
    fn feed(&mut self, hs: &[u64]) {
        hs.iter().for_each(|&h| self.0.insert_hash(h));
    }
    fn est(&mut self) -> f64 {
        self.0.estimate()
    }
}

impl<S: Sketch> Bench for Batch<S> {
    fn make(p: u8) -> Self {
        Batch(S::new(p))
    }
    fn feed(&mut self, hs: &[u64]) {
        self.0.insert_hashes(hs);
    }
    fn est(&mut self) -> f64 {
        self.0.estimate()
    }
}

impl Bench for HllPlus {
    fn make(p: u8) -> Self {
        HyperLogLogPlus::new(p, Pass).unwrap()
    }
    fn feed(&mut self, hs: &[u64]) {
        hs.iter().for_each(|h| self.insert(h));
    }
    fn est(&mut self) -> f64 {
        HyperLogLogPlus::count(self)
    }
}

impl Bench for Lockless {
    fn make(p: u8) -> Self {
        Lockless::with_hasher(p, Pass)
    }
    fn feed(&mut self, hs: &[u64]) {
        hs.iter().for_each(|&h| self.insert_hash(h));
    }
    fn est(&mut self) -> f64 {
        self.raw_count()
    }
}

struct Point {
    ns: f64,
    /// ns/insert over the decade (n/10, n].
    seg: f64,
    bytes: usize,
    peak: usize,
    err: f64,
}

/// Streams `mix64(0..max_n)` into a fresh `B`, reporting at each decade.
fn run<B: Bench>(p: u8, max_n: u64) -> Vec<Point> {
    let mut buf = vec![0u64; 4096];
    let mut out = Vec::with_capacity(16);
    let live0 = LIVE.load(Ordering::Relaxed);
    let mut s = B::make(p);
    let size = |live: usize| size_of::<B>() + live - live0;
    let (mut x, mut t, mut peak) = (0u64, Duration::ZERO, 0);
    let (mut t_prev, mut x_prev) = (Duration::ZERO, 0u64);
    let mut cp = 1000u64;
    while cp <= max_n {
        while x < cp {
            let len = (cp - x).min(4096) as usize;
            for (i, h) in buf[..len].iter_mut().enumerate() {
                *h = mix64(x + i as u64);
            }
            let t0 = Instant::now();
            s.feed(&buf[..len]);
            t += t0.elapsed();
            x += len as u64;
            peak = peak.max(size(LIVE.load(Ordering::Relaxed)));
        }
        let bytes = size(LIVE.load(Ordering::Relaxed));
        let err = s.est() / cp as f64 - 1.0;
        let seg = (t - t_prev).as_nanos() as f64 / (cp - x_prev) as f64;
        (t_prev, x_prev) = (t, cp);
        out.push(Point { ns: t.as_nanos() as f64 / cp as f64, seg, bytes, peak, err });
        cp *= 10;
    }
    out
}

fn print_stats() {
    let max_n: u64 = std::env::var("HLL_MAX_N").ok().and_then(|v| v.parse::<f64>().ok()).map_or(1_000_000_000, |v| v as u64);
    let ps: Vec<u8> = match std::env::var("HLL_P") {
        Ok(v) => v.split(',').map(|x| x.parse().unwrap()).collect(),
        Err(_) => vec![12, 14, 16],
    };
    for p in ps {
        // Warm-up (page faults, frequency ramp) so the first column is fair.
        run::<One<RefHll>>(p, 1_000_000);
        let cols: Vec<(&str, Vec<Point>)> = vec![
            ("u8 ref", run::<One<RefHll>>(p, max_n)),
            ("u8 ref batch", run::<Batch<RefHll>>(p, max_n)),
            ("hyperloglockless", run::<Lockless>(p, max_n)),
            ("hyperloglogplus", run::<HllPlus>(p, max_n.min(100_000_000))),
            ("dense6", run::<One<Dense6>>(p, max_n)),
            ("dense6 batch", run::<Batch<Dense6>>(p, max_n)),
            ("hlll3", run::<One<Hlll3>>(p, max_n)),
            ("hlll3 batch", run::<Batch<Hlll3>>(p, max_n)),
            ("hlll4", run::<One<Hlll4>>(p, max_n)),
            ("hlll4 batch", run::<Batch<Hlll4>>(p, max_n)),
        ];
        let rows = cols.iter().map(|c| c.1.len()).max().unwrap();
        let cell = |c: &Vec<Point>, i: usize, f: &dyn Fn(&Point) -> String| c.get(i).map_or("–".into(), f);
        let header = |what: &str| {
            println!("\n### p = {p}: {what}\n");
            print!("| n |");
            cols.iter().for_each(|c| print!(" {} |", c.0));
            print!("\n|---|");
            cols.iter().for_each(|_| print!("---:|"));
            println!();
        };
        let table = |what: &str, f: &dyn Fn(&Point) -> String| {
            header(what);
            for i in 0..rows {
                print!("| 1e{} |", i + 3);
                cols.iter().for_each(|c| print!(" {} |", cell(&c.1, i, f)));
                println!();
            }
        };
        table("cumulative ns/insert", &|q| format!("{:.2}", q.ns));
        table("ns/insert within the decade (n/10, n]", &|q| format!("{:.2}", q.seg));
        table("bytes at n / peak bytes up to n", &|q| {
            if q.bytes == q.peak { format!("{}", q.bytes) } else { format!("{} / {}", q.bytes, q.peak) }
        });
        table("relative error of the estimate", &|q| format!("{:+.4}", q.err));
        println!("\n### p = {p}: HLLL state at n (exceptions, base, min)\n");
        println!("| n | hlll3 | hlll4 |\n|---|---|---|");
        let (a, b) = (hlll_state::<Hlll3>(p, max_n), hlll_state::<Hlll4>(p, max_n));
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            println!("| 1e{} | {x} | {y} |", i + 3);
        }
    }
}

trait State: Sketch {
    fn state(&self) -> String;
}
impl<const K: u32> State for algo::hll::Hlll<K> {
    fn state(&self) -> String {
        format!("{}, {}, {}", self.exceptions(), self.base(), self.min())
    }
}

/// Exceptions, base and min of an HLLL sketch at each decade.
fn hlll_state<S: State>(p: u8, max_n: u64) -> Vec<String> {
    let mut s = S::new(p);
    let mut out = Vec::new();
    let (mut x, mut cp) = (0u64, 1000u64);
    let mut buf = vec![0u64; 4096];
    while cp <= max_n {
        while x < cp {
            let len = (cp - x).min(4096) as usize;
            for (i, h) in buf[..len].iter_mut().enumerate() {
                *h = mix64(x + i as u64);
            }
            s.insert_hashes(&buf[..len]);
            x += len as u64;
        }
        out.push(s.state());
        cp *= 10;
    }
    out
}

/// Sketch warmed with `mix64(lo..lo + n)`.
fn warm<S: Sketch>(p: u8, lo: u64, n: u64) -> S {
    let mut s = S::new(p);
    let mut buf = vec![0u64; 4096];
    let mut x = lo;
    while x < lo + n {
        let len = (lo + n - x).min(4096) as usize;
        for (i, h) in buf[..len].iter_mut().enumerate() {
            *h = mix64(x + i as u64);
        }
        s.insert_hashes(&buf[..len]);
        x += len as u64;
    }
    s
}

fn bench_sketch<S: Sketch>(c: &mut Criterion, name: &str, p: u8, fresh: &[u64]) {
    let n = 10_000_000;
    let a: S = warm(p, 0, n);
    let b: S = warm(p, n, n);
    let small: S = warm(p, 2 * n, 100_000);
    let mut g = c.benchmark_group(format!("hll_p{p}"));
    g.throughput(Throughput::Elements(fresh.len() as u64));
    let mut s = a.clone();
    g.bench_function(format!("insert_warm/{name}"), |bch| bch.iter(|| fresh.iter().for_each(|&h| s.insert_hash(h))));
    let mut s = a.clone();
    g.bench_function(format!("insert_warm_batch/{name}"), |bch| bch.iter(|| s.insert_hashes(fresh)));
    g.throughput(Throughput::Elements(1 << p));
    g.bench_function(format!("merge/{name}"), |bch| {
        bch.iter_batched_ref(|| a.clone(), |x| x.merge(black_box(&b)), BatchSize::SmallInput)
    });
    g.bench_function(format!("merge_small/{name}"), |bch| {
        bch.iter_batched_ref(|| a.clone(), |x| x.merge(black_box(&small)), BatchSize::SmallInput)
    });
    g.bench_function(format!("clone/{name}"), |bch| bch.iter(|| black_box(a.clone())));
    g.bench_function(format!("estimate/{name}"), |bch| bch.iter(|| black_box(&a).estimate()));
    g.finish();
}

fn bench_crates(c: &mut Criterion, p: u8, fresh: &[u64]) {
    let n = 10_000_000u64;
    let fill = |lo: u64| {
        let mut s = Lockless::with_hasher(p, Pass);
        (lo..lo + n).for_each(|x| s.insert_hash(mix64(x)));
        s
    };
    let (a, b) = (fill(0), fill(n));
    let mut g = c.benchmark_group(format!("hll_p{p}"));
    g.throughput(Throughput::Elements(fresh.len() as u64));
    let mut s = a.clone();
    g.bench_function("insert_warm/hyperloglockless", |bch| bch.iter(|| fresh.iter().for_each(|&h| s.insert_hash(h))));
    g.throughput(Throughput::Elements(1 << p));
    g.bench_function("merge/hyperloglockless", |bch| {
        bch.iter_batched_ref(|| a.clone(), |x| x.union(black_box(&b)).unwrap(), BatchSize::SmallInput)
    });
    g.bench_function("estimate/hyperloglockless", |bch| bch.iter(|| black_box(&a).raw_count()));
    let fillp = |lo: u64| {
        let mut s = HllPlus::make(p);
        (lo..lo + n).for_each(|x| s.insert(&mix64(x)));
        s.count();
        s
    };
    let (a, b) = (fillp(0), fillp(n));
    let mut s = a.clone();
    g.throughput(Throughput::Elements(fresh.len() as u64));
    g.bench_function("insert_warm/hyperloglogplus", |bch| bch.iter(|| fresh.iter().for_each(|h| s.insert(h))));
    g.throughput(Throughput::Elements(1 << p));
    g.bench_function("merge/hyperloglogplus", |bch| {
        bch.iter_batched_ref(|| a.clone(), |x| x.merge(black_box(&b)).unwrap(), BatchSize::SmallInput)
    });
    g.bench_function("estimate/hyperloglogplus", |bch| {
        bch.iter_batched_ref(|| a.clone(), |x| x.count(), BatchSize::SmallInput)
    });
    g.finish();
}

fn main() {
    if std::env::var_os("HLL_BENCH_ONLY").is_none() {
        print_stats();
    }
    if std::env::var_os("HLL_STATS_ONLY").is_some() {
        return;
    }
    let mut c = Criterion::default()
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3))
        .configure_from_args();
    let fresh: Vec<u64> = (1u64 << 40..(1 << 40) + 65536).map(mix64).collect();
    for p in [12, 14, 16] {
        bench_sketch::<RefHll>(&mut c, "u8_ref", p, &fresh);
        bench_sketch::<Dense6>(&mut c, "dense6", p, &fresh);
        bench_sketch::<Hlll3>(&mut c, "hlll3", p, &fresh);
        bench_sketch::<Hlll4>(&mut c, "hlll4", p, &fresh);
        bench_crates(&mut c, p, &fresh);
    }
    c.final_summary();
}
