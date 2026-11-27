//! Bounded `u64 -> u64` caches: hit ratio, ns/op and heap bytes/entry.
//!
//! One op = "get; on a miss insert (key, key)" (our caches: the fused
//! `access`, plus a get+insert row). Before the Criterion groups run, `main`
//! prints a stats table per workload: hit ratio over the measured trace
//! (cache warmed by a separate prefix), heap bytes/entry from a counting
//! global allocator after warm-up, and ns/op (best of 3 passes).
//! `CACHE_STATS_ONLY=1` skips Criterion; `CACHE_FILTER=<substring>` limits
//! both parts to matching workloads (e.g. `zipf1.0/cap1e6`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use algo::cache::reference::RefS3Fifo;
use algo::cache::{FoldHash, S3Fifo, Sieve};
use criterion::{Criterion, Throughput};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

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
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        LIVE.fetch_add(n, Ordering::Relaxed);
        LIVE.fetch_sub(l.size(), Ordering::Relaxed);
        // SAFETY: as above.
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

// ---------------------------------------------------------------- caches

trait Policy {
    const NAME: &'static str;
    fn new(cap: usize) -> Self;
    fn access(&mut self, k: u64) -> bool;
    fn len(&self) -> usize;
    fn run(&mut self, keys: &[u64]) -> usize {
        keys.iter().map(|&k| self.access(k) as usize).sum()
    }
}

struct LruSip(lru::LruCache<u64, u64>);
impl Policy for LruSip {
    const NAME: &'static str = "lru (SipHash)";
    fn new(cap: usize) -> Self {
        LruSip(lru::LruCache::new(NonZeroUsize::new(cap).unwrap()))
    }
    #[inline]
    fn access(&mut self, k: u64) -> bool {
        if self.0.get(&k).is_some() {
            return true;
        }
        self.0.put(k, k);
        false
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

struct LruFold(lru::LruCache<u64, u64, FoldHash>);
impl Policy for LruFold {
    const NAME: &'static str = "lru (fold hash)";
    fn new(cap: usize) -> Self {
        LruFold(lru::LruCache::with_hasher(NonZeroUsize::new(cap).unwrap(), FoldHash))
    }
    #[inline]
    fn access(&mut self, k: u64) -> bool {
        if self.0.get(&k).is_some() {
            return true;
        }
        self.0.put(k, k);
        false
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

struct Quick(quick_cache::unsync::Cache<u64, u64>);
impl Policy for Quick {
    const NAME: &'static str = "quick_cache unsync";
    fn new(cap: usize) -> Self {
        Quick(quick_cache::unsync::Cache::new(cap))
    }
    #[inline]
    fn access(&mut self, k: u64) -> bool {
        if self.0.get(&k).is_some() {
            return true;
        }
        self.0.insert(k, k);
        false
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

struct SieveCrate(sieve_cache::SieveCache<u64, u64, FoldHash>);
impl Policy for SieveCrate {
    const NAME: &'static str = "sieve-cache (fold hash)";
    fn new(cap: usize) -> Self {
        SieveCrate(sieve_cache::SieveCache::new_with_hasher(cap, FoldHash).unwrap())
    }
    #[inline]
    fn access(&mut self, k: u64) -> bool {
        if self.0.get(&k).is_some() {
            return true;
        }
        self.0.insert(k, k);
        false
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

struct OursSieveGetInsert(Sieve);
impl Policy for OursSieveGetInsert {
    const NAME: &'static str = "ours SIEVE get+insert";
    fn new(cap: usize) -> Self {
        OursSieveGetInsert(Sieve::new(cap))
    }
    #[inline]
    fn access(&mut self, k: u64) -> bool {
        if self.0.get(k).is_some() {
            return true;
        }
        self.0.insert(k, k);
        false
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

struct OursSieve(Sieve);
impl Policy for OursSieve {
    const NAME: &'static str = "ours SIEVE access";
    fn new(cap: usize) -> Self {
        OursSieve(Sieve::new(cap))
    }
    #[inline]
    fn access(&mut self, k: u64) -> bool {
        self.0.access(k, k)
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

struct OursS3(S3Fifo);
impl Policy for OursS3 {
    const NAME: &'static str = "ours S3-FIFO access";
    fn new(cap: usize) -> Self {
        OursS3(S3Fifo::new(cap))
    }
    #[inline]
    fn access(&mut self, k: u64) -> bool {
        self.0.access(k, k)
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

/// Exact-key ghost reference: hit ratio only (shows the fingerprint cost).
struct RefS3Exact(RefS3Fifo);
impl Policy for RefS3Exact {
    const NAME: &'static str = "ref S3-FIFO exact-key ghost";
    fn new(cap: usize) -> Self {
        RefS3Exact(RefS3Fifo::exact(cap))
    }
    fn access(&mut self, k: u64) -> bool {
        self.0.access(k, k)
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

// ---------------------------------------------------------------- traces

/// Rejection-inversion Zipf sampler over ranks `1..=n` (Hörmann & Derflinger
/// 1996, as in Apache Commons' `RejectionInversionZipfSampler`).
struct Zipf {
    s: f64,
    n: f64,
    h_x1: f64,
    h_n: f64,
    s_const: f64,
}

impl Zipf {
    fn new(n: u64, s: f64) -> Self {
        let mut z = Zipf { s, n: n as f64, h_x1: 0.0, h_n: 0.0, s_const: 0.0 };
        z.h_x1 = z.hi(1.5) - 1.0;
        z.h_n = z.hi(n as f64 + 0.5);
        z.s_const = 2.0 - z.hi_inv(z.hi(2.5) - z.h(2.0));
        z
    }
    fn h(&self, x: f64) -> f64 {
        (-self.s * x.ln()).exp()
    }
    /// Antiderivative of `h`.
    fn hi(&self, x: f64) -> f64 {
        let lx = x.ln();
        let t = (1.0 - self.s) * lx;
        let e = if t.abs() > 1e-8 { t.exp_m1() / t } else { 1.0 + t / 2.0 };
        e * lx
    }
    fn hi_inv(&self, x: f64) -> f64 {
        let t = (x * (1.0 - self.s)).max(-1.0);
        let l = if t.abs() > 1e-8 { t.ln_1p() / t } else { 1.0 - t / 2.0 };
        (l * x).exp()
    }
    fn sample(&self, rng: &mut StdRng) -> u64 {
        loop {
            let u = self.h_n + rng.random::<f64>() * (self.h_x1 - self.h_n);
            let x = self.hi_inv(u);
            let k = (x + 0.5).floor().clamp(1.0, self.n);
            if k - x <= self.s_const || u >= self.hi(k + 0.5) - self.h(k) {
                return k as u64;
            }
        }
    }
}

/// Rank -> key bijection, so popularity is unrelated to key order.
fn key_of(rank: u64) -> u64 {
    rank.wrapping_mul(0xd6e8_feb8_6659_fd93) ^ 0x5851_f42d_4c95_7f2d
}

struct Workload {
    cap: usize,
    warm: Vec<u64>,
    trace: Vec<u64>,
}

const UNIVERSE: u64 = 10_000_000;

fn lens(cap: usize) -> (usize, usize) {
    // Warm-up fills the cache several times over; the measured trace is
    // what every row reports on.
    if cap >= 1_000_000 { (6_000_000, 4_000_000) } else { (2_000_000, 2_000_000) }
}

fn cap_name(cap: usize) -> &'static str {
    if cap == 1_000_000 { "1e6" } else { "1e5" }
}

fn zipf(alpha: f64, cap: usize) -> Workload {
    let z = Zipf::new(UNIVERSE, alpha);
    let mut rng = StdRng::seed_from_u64((alpha * 1000.0) as u64 ^ cap as u64);
    let (w, t) = lens(cap);
    let mut sample = |n| (0..n).map(|_| key_of(z.sample(&mut rng))).collect::<Vec<_>>();
    let warm = sample(w);
    Workload { cap, warm, trace: sample(t) }
}

fn scan(cap: usize) -> Workload {
    let lap = cap as u64 * 3 / 2;
    let (w, t) = lens(cap);
    let mut it = (0..lap).cycle().map(key_of);
    let warm = it.by_ref().take(w).collect();
    let trace = it.take(t).collect();
    Workload { cap, warm, trace }
}

type Make = Box<dyn Fn() -> Workload>;

/// Workloads whose name contains `CACHE_FILTER` (all if unset).
fn workloads() -> Vec<(String, Make)> {
    let filter = std::env::var("CACHE_FILTER").ok();
    let mut v: Vec<(String, Make)> = Vec::new();
    for cap in [100_000, 1_000_000] {
        for alpha in [0.8, 1.0, 1.2] {
            v.push((format!("zipf{alpha:.1}/cap{}", cap_name(cap)), Box::new(move || zipf(alpha, cap))));
        }
        v.push((format!("loop1.5x/cap{}", cap_name(cap)), Box::new(move || scan(cap))));
    }
    v.retain(|(n, _)| filter.as_ref().is_none_or(|f| n.contains(f.as_str())));
    v
}

// ---------------------------------------------------------------- stats

fn stats<P: Policy>(w: &Workload, timed: bool) {
    let before = LIVE.load(Ordering::Relaxed);
    let mut c = P::new(w.cap);
    c.run(&w.warm);
    let bytes = LIVE.load(Ordering::Relaxed) - before;
    let len = c.len();
    // Hit ratio of the first pass over the measured trace.
    let t0 = Instant::now();
    let hits = black_box(c.run(&w.trace));
    let mut best = t0.elapsed();
    if timed {
        for _ in 0..2 {
            let t0 = Instant::now();
            black_box(c.run(&w.trace));
            best = best.min(t0.elapsed());
        }
    }
    let ns = best.as_nanos() as f64 / w.trace.len() as f64;
    println!(
        "| {:<28} | {:>7.4} | {:>7} | {:>6.1} | {:>8} |",
        P::NAME,
        hits as f64 / w.trace.len() as f64,
        if timed { format!("{ns:.1}") } else { "-".into() },
        bytes as f64 / len as f64,
        len
    );
}

fn print_stats() {
    for (name, make) in workloads() {
        let w = make();
        println!("\n### {name} (cap {}, warm {}, measured {})\n", w.cap, w.warm.len(), w.trace.len());
        println!("| cache | hit ratio | ns/op | B/entry | len |\n|---|---:|---:|---:|---:|");
        stats::<LruSip>(&w, true);
        stats::<LruFold>(&w, true);
        stats::<Quick>(&w, true);
        stats::<SieveCrate>(&w, true);
        stats::<OursSieveGetInsert>(&w, true);
        stats::<OursSieve>(&w, true);
        stats::<OursS3>(&w, true);
        stats::<RefS3Exact>(&w, false);
    }
}

// ---------------------------------------------------------------- criterion

fn bench_one<P: Policy>(g: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>, w: &Workload) {
    let mut c = P::new(w.cap);
    c.run(&w.warm);
    g.bench_function(P::NAME, |b| b.iter(|| black_box(c.run(&w.trace))));
}

fn criterion_benches(c: &mut Criterion) {
    for (name, make) in workloads() {
        let w = make();
        let mut g = c.benchmark_group(format!("cache/{name}"));
        g.throughput(Throughput::Elements(w.trace.len() as u64));
        g.sample_size(10);
        bench_one::<LruSip>(&mut g, &w);
        bench_one::<LruFold>(&mut g, &w);
        bench_one::<Quick>(&mut g, &w);
        bench_one::<SieveCrate>(&mut g, &w);
        bench_one::<OursSieveGetInsert>(&mut g, &w);
        bench_one::<OursSieve>(&mut g, &w);
        bench_one::<OursS3>(&mut g, &w);
        g.finish();
    }
}

fn main() {
    print_stats();
    if std::env::var_os("CACHE_STATS_ONLY").is_some() {
        return;
    }
    let mut c = Criterion::default()
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3))
        .configure_from_args();
    criterion_benches(&mut c);
    c.final_summary();
}
