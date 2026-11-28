//! Viterbi decoding: `bio::stats::hmm::viterbi` vs `algo::viterbi::{viterbi, viterbi_checkpointed}`.
//!
//! Prints one markdown table: for every (N states, T steps) case and variant, the median /
//! min / max wall time of `VITERBI_REPS` runs (default 3), ns per state pair per step
//! (`time / (T·N²)`), and the peak heap bytes allocated during one call (counting global
//! allocator, model construction excluded). Every variant's path and score bits are checked
//! against bio (or against `viterbi` where bio is skipped) before timing.
//!
//! - `VITERBI_SWEEP=short` (default): N ∈ {2, 16, 64}, T ∈ {1e3, 1e4}; a few seconds.
//! - `VITERBI_SWEEP=full`: N ∈ {2, 4, 16, 64, 256}, T ∈ {1e3, 1e4, 1e5, 1e6}. bio runs while
//!   `T·N² ≤ VITERBI_BIO_WORK` (default 2e9) and its two `T×N` tables fit in
//!   `VITERBI_BIO_BYTES` (default 4e9); our variants run while `T·N² ≤ VITERBI_WORK` (default 7e10).
//! - `VITERBI_FILTER=<substring>` keeps only cases whose label (`N=.. T=..`) contains it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use algo::viterbi::{Hmm, viterbi, viterbi_checkpointed};
use bio::stats::LogProb;
use bio::stats::hmm::discrete_emission::Model as BioModel;
use ndarray::{Array1, Array2};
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

/// Runs `f` once; returns its result and the peak heap bytes above the level at entry.
fn peak_extra<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let base = CUR.load(Relaxed);
    PEAK.store(base, Relaxed);
    let r = f();
    (r, PEAK.load(Relaxed) - base)
}

fn env_f64(key: &str, default: f64) -> f64 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn loadavg() -> String {
    let out = std::process::Command::new("sysctl").args(["-n", "vm.loadavg"]).output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        _ => std::fs::read_to_string("/proc/loadavg").unwrap_or_else(|_| "n/a".into()).trim().to_string(),
    }
}

/// Random HMM: probabilities with ~10 % zero transitions/emissions, `M = 8` symbols.
fn model(n: usize, m: usize, rng: &mut StdRng) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut row = |k: usize, zeros: bool| {
        let mut v: Vec<f64> =
            (0..k).map(|_| if zeros && rng.random_bool(0.1) { 0.0 } else { rng.random_range(0.01..1.0) }).collect();
        let s: f64 = v.iter().sum();
        if s == 0.0 {
            v[0] = 1.0;
        }
        let s: f64 = v.iter().sum();
        v.iter().map(|x| (x / s).ln()).collect::<Vec<f64>>()
    };
    let trans: Vec<f64> = (0..n).flat_map(|_| row(n, true)).collect();
    let emit: Vec<f64> = (0..n).flat_map(|_| row(m, true)).collect();
    let init = row(n, false);
    (trans, emit, init)
}

fn bio_model(n: usize, m: usize, trans: &[f64], emit: &[f64], init: &[f64]) -> BioModel {
    let lp = |v: &[f64]| v.iter().map(|&x| LogProb(x)).collect::<Vec<_>>();
    BioModel::new(
        Array2::from_shape_vec((n, n), lp(trans)).unwrap(),
        Array2::from_shape_vec((n, m), lp(emit)).unwrap(),
        Array1::from_vec(lp(init)),
    )
    .unwrap()
}

type Out = (Vec<usize>, u64);

/// Median, min, max seconds of `reps` runs (each output checked against `want`).
fn time(reps: usize, want: &Out, mut f: impl FnMut() -> Out) -> (f64, f64, f64) {
    let mut ts: Vec<f64> = (0..reps)
        .map(|_| {
            let t0 = Instant::now();
            let r = black_box(f());
            let dt = t0.elapsed().as_secs_f64();
            assert!(r == *want, "output mismatch");
            dt
        })
        .collect();
    ts.sort_by(f64::total_cmp);
    (ts[ts.len() / 2], ts[0], ts[ts.len() - 1])
}

fn main() {
    let full = std::env::var("VITERBI_SWEEP").is_ok_and(|v| v == "full");
    let filter = std::env::var("VITERBI_FILTER").unwrap_or_default();
    let reps = env_f64("VITERBI_REPS", 3.0) as usize;
    let bio_work = env_f64("VITERBI_BIO_WORK", 2e9);
    let bio_bytes = env_f64("VITERBI_BIO_BYTES", 4e9);
    let work = env_f64("VITERBI_WORK", 7e10);
    let (ns, ts): (&[usize], &[usize]) = if full {
        (&[2, 4, 16, 64, 256], &[1_000, 10_000, 100_000, 1_000_000])
    } else {
        (&[2, 16, 64], &[1_000, 10_000])
    };
    let m = 8;
    println!("# loadavg at start: {}; sweep {}; reps {reps}", loadavg(), if full { "full" } else { "short" });
    println!("| N | T | variant | median ms | min ms | max ms | ns/(T·N²) | peak heap B | speedup vs bio | memory reduction vs bio |");
    println!("|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|");
    for &n in ns {
        for &t in ts {
            let label = format!("N={n} T={t}");
            if !label.contains(&filter) {
                continue;
            }
            let cells = (t * n * n) as f64;
            let mut rng = StdRng::seed_from_u64((n * 1_000_003 + t) as u64);
            let (trans, emit, init) = model(n, m, &mut rng);
            let obs: Vec<usize> = (0..t).map(|_| rng.random_range(0..m)).collect();
            let hmm = Hmm::new(n, m, &trans, &emit, &init);
            let run_bio = cells <= bio_work && (16 * t * n) as f64 <= bio_bytes;
            if cells > work {
                println!("| {n} | {t} | (skipped: T·N² > VITERBI_WORK) | | | | | | | |");
                continue;
            }
            let ours = |r: (Vec<usize>, f64)| (r.0, r.1.to_bits());
            let (want, full_bytes) = peak_extra(|| ours(viterbi(&hmm, &obs)));
            let (ck_out, ck_bytes) = peak_extra(|| ours(viterbi_checkpointed(&hmm, &obs)));
            assert!(ck_out == want, "checkpointed != full at {label}");
            let mut base: Option<(f64, usize)> = None;
            let row = |name: &str, (med, lo, hi): (f64, f64, f64), bytes: usize, base: Option<(f64, usize)>| {
                let (tv, mv) = match base {
                    Some((bt, bb)) => (format!("{:.2}×", bt / med), format!("{:.1}×", bb as f64 / bytes as f64)),
                    None => ("—".into(), "—".into()),
                };
                println!(
                    "| {n} | {t} | {name} | {:.3} | {:.3} | {:.3} | {:.3} | {bytes} | {tv} | {mv} |",
                    med * 1e3,
                    lo * 1e3,
                    hi * 1e3,
                    med * 1e9 / cells
                );
            };
            if run_bio {
                let bm = bio_model(n, m, &trans, &emit, &init);
                let bio_run = || {
                    let (p, s) = bio::stats::hmm::viterbi(&bm, &obs);
                    (p.iter().map(|s| s.0).collect::<Vec<_>>(), s.0.to_bits())
                };
                let (bio_out, bio_bytes_used) = peak_extra(bio_run);
                assert!(bio_out == want, "viterbi != bio at {label}");
                let tm = time(reps, &want, bio_run);
                row("bio", tm, bio_bytes_used, None);
                base = Some((tm.0, bio_bytes_used));
            }
            let tm = time(reps, &want, || ours(viterbi(&hmm, &obs)));
            row("viterbi", tm, full_bytes, base);
            let tm = time(reps, &want, || ours(viterbi_checkpointed(&hmm, &obs)));
            row("checkpointed", tm, ck_bytes, base);
        }
    }
}
