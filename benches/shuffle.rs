//! Fisher–Yates shuffle: rand 0.9 `SliceRandom::shuffle` vs batched
//! multiplication dice (Brackett-Rozinsky & Lemire 2024), same RNG type and
//! seed on both sides.
//!
//! Sweep size: `SHUFFLE_FULL=1` runs RNG {small, std} × element {u8, u32, u64,
//! b32} × n {1e2..1e7}; default (short) runs n {1e3, 1e5} × {u32, u64}.
//! `SHUFFLE_MEAS=<secs>` sets criterion's measurement time (default 1, full 3).
//! Criterion filters apply, e.g. `cargo bench --bench shuffle -- 'small/u64/'`.
//! Group: `shuffle/<rng>/<elem>/<n>`; functions: `rand`, `batched` (paper
//! schedule, up to 6 dice/word), `batched_k2` (≤ 2 dice/word), `k1`
//! (one die per word, Lemire 2019).
use algo::shuffle::{SCHEDULE_64, SCHEDULE_64_K1, SCHEDULE_64_K2, Schedule, shuffle_with};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::rngs::{SmallRng, StdRng};
use rand::seq::SliceRandom;
use rand::{RngCore, SeedableRng};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Duration;

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size(), Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// (allocation calls, bytes) made while `f` runs.
fn heap_during(f: impl FnOnce()) -> (usize, usize) {
    let (a, b) = (ALLOCS.load(Relaxed), BYTES.load(Relaxed));
    f();
    (ALLOCS.load(Relaxed) - a, BYTES.load(Relaxed) - b)
}

/// Counts the 32- and 64-bit words drawn through it.
struct Counted<R> {
    inner: R,
    w32: u64,
    w64: u64,
}

impl<R: RngCore> RngCore for Counted<R> {
    fn next_u32(&mut self) -> u32 {
        self.w32 += 1;
        self.inner.next_u32()
    }
    fn next_u64(&mut self) -> u64 {
        self.w64 += 1;
        self.inner.next_u64()
    }
    fn fill_bytes(&mut self, d: &mut [u8]) {
        self.inner.fill_bytes(d)
    }
}

trait Elem: Copy + Ord + Send + 'static {
    const NAME: &'static str;
    fn from_index(i: usize) -> Self;
}
impl Elem for u8 {
    const NAME: &'static str = "u8";
    fn from_index(i: usize) -> Self {
        i as u8
    }
}
impl Elem for u32 {
    const NAME: &'static str = "u32";
    fn from_index(i: usize) -> Self {
        i as u32
    }
}
impl Elem for u64 {
    const NAME: &'static str = "u64";
    fn from_index(i: usize) -> Self {
        i as u64
    }
}
impl Elem for [u8; 32] {
    const NAME: &'static str = "b32";
    fn from_index(i: usize) -> Self {
        let mut x = [0u8; 32];
        x[..8].copy_from_slice(&(i as u64).to_le_bytes());
        x
    }
}

const SEED: u64 = 0x5eed;

fn sanity<E: Elem, R: RngCore + SeedableRng>(rng_name: &str, n: usize) {
    let base: Vec<E> = (0..n).map(E::from_index).collect();
    // Permutation check + zero heap use, both sides.
    let mut a = base.clone();
    let mut r = R::seed_from_u64(SEED);
    let ha = heap_during(|| a.shuffle(&mut r));
    let mut b = base.clone();
    let mut r = R::seed_from_u64(SEED);
    let hb = heap_during(|| shuffle_with(&mut b, &SCHEDULE_64, || r.next_u64()));
    let mut sorted = b.clone();
    sorted.sort_unstable();
    let mut sorted_base = base.clone();
    sorted_base.sort_unstable();
    assert!(sorted == sorted_base, "batched output is not a permutation");
    // Words drawn per element (deterministic, hardware-independent).
    let mut cr = Counted { inner: R::seed_from_u64(SEED), w32: 0, w64: 0 };
    let mut c = base.clone();
    c.shuffle(&mut cr);
    let mut cb = Counted { inner: R::seed_from_u64(SEED), w32: 0, w64: 0 };
    let mut d = base.clone();
    shuffle_with(&mut d, &SCHEDULE_64, || cb.next_u64());
    eprintln!(
        "{rng_name}/{}/{n}: heap rand {ha:?} batched {hb:?} (calls, bytes); words/el rand next_u32 {:.4} next_u64 {:.4}; batched next_u64 {:.4}",
        E::NAME,
        cr.w32 as f64 / n as f64,
        cr.w64 as f64 / n as f64,
        cb.w64 as f64 / n as f64,
    );
}

fn bench_case<E: Elem, R: RngCore + SeedableRng>(c: &mut Criterion, rng_name: &str, n: usize, meas: Duration) {
    // Sanity + word counts; skipped for large non-u64 cases (filters do not
    // reach here, and the clones would cost up to 1.3 GB at 1e7 × 32 B).
    if n <= 100_000 || E::NAME == "u64" {
        sanity::<E, R>(rng_name, n);
    }
    let mut g = c.benchmark_group(format!("shuffle/{rng_name}/{}/{n}", E::NAME));
    g.throughput(Throughput::Elements(n as u64));
    g.warm_up_time(Duration::from_millis(500)).measurement_time(meas);
    g.sample_size(if n >= 1_000_000 { 10 } else { 30 });
    let mut v: Vec<E> = (0..n).map(E::from_index).collect();
    // Each iteration reshuffles the same buffer in place (no copy timed).
    let mut rng = R::seed_from_u64(SEED);
    g.bench_function(BenchmarkId::from_parameter("rand"), |b| b.iter(|| v.shuffle(&mut rng)));
    let variants: [(&str, &Schedule<u64>); 3] =
        [("batched", &SCHEDULE_64), ("batched_k2", &SCHEDULE_64_K2), ("k1", &SCHEDULE_64_K1)];
    for (name, sched) in variants {
        let mut rng = R::seed_from_u64(SEED);
        g.bench_function(BenchmarkId::from_parameter(name), |b| {
            b.iter(|| shuffle_with(&mut v, sched, || rng.next_u64()))
        });
    }
    g.finish();
}

fn benches(c: &mut Criterion) {
    let full = std::env::var("SHUFFLE_FULL").is_ok_and(|v| v == "1");
    let meas = std::env::var("SHUFFLE_MEAS")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(if full { 3.0 } else { 1.0 });
    let meas = Duration::from_secs_f64(meas);
    let sizes: &[usize] =
        if full { &[100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000] } else { &[1_000, 100_000] };
    macro_rules! elems {
        ($r:ty, $name:expr) => {
            for &n in sizes {
                if full {
                    bench_case::<u8, $r>(c, $name, n, meas);
                }
                bench_case::<u32, $r>(c, $name, n, meas);
                bench_case::<u64, $r>(c, $name, n, meas);
                if full {
                    bench_case::<[u8; 32], $r>(c, $name, n, meas);
                }
            }
        };
    }
    elems!(SmallRng, "small");
    elems!(StdRng, "std");
}

criterion_group!(shuffle_benches, benches);
criterion_main!(shuffle_benches);
