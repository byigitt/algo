//! Bounded-workspace stable sort vs std `sort` (driftsort) and glidesort
//! with the same scratch buffer.
//!
//! `cargo bench --bench stable -- <filter> --warm-up-time 1 --measurement-time 3`
//! runs criterion. `STABLE_GRID=1 cargo bench --bench stable` instead prints
//! the full grid (min of several runs, ns/element) plus the peak heap bytes
//! each variant allocates, measured with a counting global allocator.
//! `STABLE_GRID=<substring>` restricts the grid to matching row labels.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use algo::stable::{Tuning, sort_stable_bounded, sort_stable_bounded_by_key, sort_tuned, sqrt_scratch_len};
use criterion::{BatchSize, BenchmarkId, Criterion};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

struct Counting;
static CUR: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let now = CUR.fetch_add(l.size(), Relaxed) + l.size();
        PEAK.fetch_max(now, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        CUR.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Peak heap bytes allocated while `f` runs, above the level at entry.
fn peak_extra(f: impl FnOnce()) -> usize {
    let base = CUR.load(Relaxed);
    PEAK.store(base, Relaxed);
    f();
    PEAK.load(Relaxed) - base
}

type Rec = (u32, u32);

const DISTS: [&str; 6] = ["random", "few16", "few2047", "sorted", "reversed", "noise1"];

fn keys(dist: &str, n: usize, seed: u64) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut k: Vec<u64> = match dist {
        "few16" => (0..n).map(|_| rng.random_range(0..16)).collect(),
        "few2047" => (0..n).map(|_| rng.random_range(0..2047)).collect(),
        _ => (0..n).map(|_| rng.random::<u32>() as u64).collect(),
    };
    match dist {
        "sorted" => k.sort_unstable(),
        "reversed" => k.sort_unstable_by(|a, b| b.cmp(a)),
        "noise1" => {
            k.sort_unstable();
            for _ in 0..n / 100 {
                let i = rng.random_range(0..n);
                k[i] = rng.random::<u32>() as u64;
            }
        }
        _ => {}
    }
    k
}

/// u64 keys use the full 64-bit range for random data.
fn u64_data(dist: &str, n: usize) -> Vec<u64> {
    let k = keys(dist, n, 7);
    if dist == "random" { k.iter().map(|&x| x.wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect() } else { k }
}

fn rec_data(dist: &str, n: usize) -> Vec<Rec> {
    keys(dist, n, 11).iter().enumerate().map(|(i, &k)| (k as u32, i as u32)).collect()
}

#[derive(Clone, Copy)]
enum Algo {
    Std,
    Glide,
    Ours,
    /// Ours forcing internal-buffer mode off / on.
    OursExt,
    OursInt,
}

impl Algo {
    fn name(self) -> &'static str {
        match self {
            Algo::Std => "std",
            Algo::Glide => "glide",
            Algo::Ours => "ours",
            Algo::OursExt => "ours_ext",
            Algo::OursInt => "ours_int",
        }
    }
}

trait Item: Copy + Send + 'static {
    fn run(algo: Algo, v: &mut [Self], buf: &mut [MaybeUninit<Self>]);
}

impl Item for u64 {
    fn run(algo: Algo, v: &mut [u64], buf: &mut [MaybeUninit<u64>]) {
        match algo {
            Algo::Std => v.sort(),
            Algo::Glide => glidesort::sort_with_buffer(v, buf),
            Algo::Ours => sort_stable_bounded(v, buf),
            Algo::OursExt | Algo::OursInt => {
                let t = Tuning { internal: Some(matches!(algo, Algo::OursInt)), ..Tuning::default() };
                sort_tuned(v, buf, &mut |a: &u64, b: &u64| a < b, t)
            }
        }
    }
}

impl Item for Rec {
    fn run(algo: Algo, v: &mut [Rec], buf: &mut [MaybeUninit<Rec>]) {
        match algo {
            Algo::Std => v.sort_by_key(|r| r.0),
            Algo::Glide => glidesort::sort_with_buffer_by_key(v, buf, |r| r.0),
            Algo::Ours => sort_stable_bounded_by_key(v, buf, |r| r.0),
            Algo::OursExt | Algo::OursInt => {
                let t = Tuning { internal: Some(matches!(algo, Algo::OursInt)), ..Tuning::default() };
                sort_tuned(v, buf, &mut |a: &Rec, b: &Rec| a.0 < b.0, t)
            }
        }
    }
}

fn budgets(n: usize) -> [(&'static str, usize); 5] {
    [("0", 0), ("512", 512), ("sqrt", sqrt_scratch_len(n)), ("n/8", n / 8), ("n/2", n / 2)]
}

/// Min-of-`reps` ns/element for each `(algo, budget)`, interleaving the
/// variants within every repetition so load changes hit all of them alike.
fn time_all<T: Item>(variants: &[(Algo, usize)], data: &[T], reps: usize) -> Vec<f64> {
    let mut bufs: Vec<Vec<MaybeUninit<T>>> = variants.iter().map(|&(_, b)| vec![MaybeUninit::uninit(); b]).collect();
    let mut v = data.to_vec();
    let mut best = vec![f64::INFINITY; variants.len()];
    for _ in 0..reps {
        for (i, &(algo, _)) in variants.iter().enumerate() {
            v.copy_from_slice(data);
            let t = Instant::now();
            T::run(algo, black_box(&mut v), &mut bufs[i]);
            best[i] = best[i].min(t.elapsed().as_secs_f64());
            black_box(&v);
        }
    }
    best.iter().map(|s| s * 1e9 / data.len() as f64).collect()
}

fn grid_rows<T: Item>(ty: &str, make: fn(&str, usize) -> Vec<T>, filter: &str) {
    for n in [10_000usize, 1_000_000, 10_000_000] {
        let reps = match n {
            10_000 => 200,
            1_000_000 => 9,
            _ => 3,
        };
        for dist in DISTS {
            let label = format!("{ty} n={n} {dist}");
            if !label.contains(filter) {
                continue;
            }
            let data = make(dist, n);
            let mut variants = vec![(Algo::Std, 0)];
            for (_, b) in budgets(n) {
                variants.push((Algo::Ours, b));
                variants.push((Algo::Glide, b));
            }
            let t = time_all(&variants, &data, reps);
            let mut row = format!("| {ty} | {n} | {dist} | {:.2} |", t[0]);
            for pair in t[1..].chunks(2) {
                row += &format!(" {:.2} / {:.2} |", pair[0], pair[1]);
            }
            println!("{row}");
        }
    }
}

fn grid(filter: &str) {
    println!("Peak heap bytes during one sort of random u64 (buffer preallocated outside):");
    for n in [10_000usize, 1_000_000, 10_000_000] {
        let data = u64_data("random", n);
        let mut v = data.clone();
        let std_b = peak_extra(|| v.sort());
        let mut row = format!("n={n}: std {std_b} ({:.3} n el)", std_b as f64 / 8.0 / n as f64);
        for (name, b) in budgets(n) {
            let mut buf = vec![MaybeUninit::<u64>::uninit(); b];
            v.copy_from_slice(&data);
            let g = peak_extra(|| glidesort::sort_with_buffer(&mut v, &mut buf));
            v.copy_from_slice(&data);
            let o = peak_extra(|| sort_stable_bounded(&mut v, &mut buf));
            row += &format!("; {name}: ours {o} glide {g}");
        }
        println!("{row}");
    }
    println!("\n| type | n | dist | std | ours / glide @0 | @512 | @sqrt | @n/8 | @n/2 |");
    println!("|---|---:|---|---:|---:|---:|---:|---:|---:|");
    grid_rows::<u64>("u64", u64_data, filter);
    grid_rows::<Rec>("rec", rec_data, filter);
}

/// Time vs scratch size: ns/element of ours and glidesort for budgets from
/// 0 to n/2 (`STABLE_CURVE=1`).
fn curve() {
    println!("| workload | budget (elements) | ours | glide | std |");
    println!("|---|---:|---:|---:|---:|");
    for (ty, n, dist) in [("u64", 1_000_000usize, "random"), ("u64", 10_000_000, "random"), ("rec", 1_000_000, "few2047")] {
        let reps = if n > 1_000_000 { 3 } else { 7 };
        let mut budgets: Vec<usize> = vec![0, 16, 64, 256, 512, sqrt_scratch_len(n), 2 * sqrt_scratch_len(n), 8192, 32768];
        budgets.extend([n / 64, n / 16, n / 8, n / 4, n / 2]);
        for b in budgets {
            let variants = [(Algo::Ours, b), (Algo::Glide, b), (Algo::Std, 0)];
            let t = if ty == "u64" {
                time_all(&variants, &u64_data(dist, n), reps)
            } else {
                time_all(&variants, &rec_data(dist, n), reps)
            };
            println!("| {ty} {dist} {n} | {b} | {:.2} | {:.2} | {:.2} |", t[0], t[1], t[2]);
        }
    }
}

fn bench_type<T: Item>(c: &mut Criterion, ty: &str, make: fn(&str, usize) -> Vec<T>) {
    for n in [10_000usize, 1_000_000, 10_000_000] {
        for dist in DISTS {
            let mut g = c.benchmark_group(format!("stable/{ty}/{dist}/{n}"));
            if n >= 1_000_000 {
                g.sample_size(10);
            }
            let data = make(dist, n);
            let mut run = |algo: Algo, bname: &str, b: usize| {
                let mut buf = vec![MaybeUninit::<T>::uninit(); b];
                g.bench_function(BenchmarkId::new(algo.name(), bname), |bch| {
                    bch.iter_batched_ref(|| data.clone(), |v| T::run(algo, v, &mut buf), BatchSize::LargeInput)
                });
            };
            run(Algo::Std, "-", 0);
            for (bname, b) in budgets(n) {
                for algo in [Algo::Ours, Algo::Glide, Algo::OursExt, Algo::OursInt] {
                    run(algo, bname, b);
                }
            }
            g.finish();
        }
    }
}

#[cfg(target_os = "macos")]
fn prefer_performance_cores() {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos: u32, rel: i32) -> i32;
    }
    // QOS_CLASS_USER_INTERACTIVE: keeps the thread off the efficiency cores
    // while other benchmarks load the machine.
    unsafe { pthread_set_qos_class_self_np(0x21, 0) };
}

#[cfg(not(target_os = "macos"))]
fn prefer_performance_cores() {}

fn main() {
    // glidesort::sort_with_buffer with an empty buffer recurses deeply on
    // reversed n = 1e7 input and overflows the 8 MiB main-thread stack, so
    // everything runs on a thread with a 1 GiB stack.
    std::thread::Builder::new()
        .stack_size(1 << 30)
        .spawn(|| {
            prefer_performance_cores();
            if std::env::var("STABLE_CURVE").is_ok() {
                curve();
                return;
            }
            if let Ok(f) = std::env::var("STABLE_GRID") {
                grid(if f == "1" { "" } else { &f });
                return;
            }
            let mut c = Criterion::default().configure_from_args();
            bench_type::<u64>(&mut c, "u64", u64_data);
            bench_type::<Rec>(&mut c, "rec", rec_data);
            c.final_summary();
        })
        .unwrap()
        .join()
        .unwrap();
}
