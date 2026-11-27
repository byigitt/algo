use std::hint::black_box;

use algo::edit::*;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const N: usize = 100_000;
const QLENS: [usize; 4] = [8, 32, 64, 200];

/// Random printable ASCII targets with lengths in `m ± 10 %`.
fn ascii(m: usize, seed: u64) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut word = |n: usize| (0..n).map(|_| rng.random_range(b' '..=b'~')).collect::<Vec<u8>>();
    let q = word(m);
    let spread = (m / 10).max(1);
    let mut rng2 = StdRng::seed_from_u64(seed + 1);
    let ts = (0..N).map(|_| word(m - spread + rng2.random_range(0..=2 * spread))).collect();
    (q, ts)
}

/// DNA query; each target is the query with 10 % of positions mutated
/// (substitution, insertion or deletion, equally likely).
fn dna(m: usize, seed: u64) -> (Vec<u8>, Vec<Vec<u8>>) {
    const A: &[u8] = b"ACGT";
    let mut rng = StdRng::seed_from_u64(seed);
    let q: Vec<u8> = (0..m).map(|_| A[rng.random_range(0..4)]).collect();
    let ts = (0..N)
        .map(|_| {
            let mut t = Vec::with_capacity(m + 8);
            for &c in &q {
                if rng.random_bool(0.1) {
                    match rng.random_range(0..3) {
                        0 => t.push(A[rng.random_range(0..4)]),
                        1 => {
                            t.push(c);
                            t.push(A[rng.random_range(0..4)]);
                        }
                        _ => {}
                    }
                } else {
                    t.push(c);
                }
            }
            t
        })
        .collect();
    (q, ts)
}

/// `(name, query length, query, targets)`.
type Workload = (String, usize, Vec<u8>, Vec<Vec<u8>>);

fn workloads() -> Vec<Workload> {
    let mut w = Vec::new();
    for &m in &QLENS {
        let (q, t) = ascii(m, m as u64);
        w.push((format!("ascii/m{m}"), m, q, t));
        let (q, t) = dna(m, 1000 + m as u64);
        w.push((format!("dna/m{m}"), m, q, t));
    }
    w
}

fn bench_exact(c: &mut Criterion) {
    for (name, m, q, ts) in workloads() {
        let refs: Vec<&[u8]> = ts.iter().map(|t| &t[..]).collect();
        let cells: usize = refs.iter().map(|t| t.len() * m).sum();
        let want = distance_many(&q, &refs);
        let mean_d = want.iter().sum::<usize>() as f64 / N as f64;
        eprintln!("{name}: mean n = {:.1}, mean d = {mean_d:.1}, cells/pair = {:.0}", cells as f64 / N as f64 / m as f64, cells as f64 / N as f64);
        // Slow scalar baselines on a prefix (ns/pair stays comparable).
        let slow = if m >= 64 { N / 100 } else { N / 10 };
        let qs = std::str::from_utf8(&q).unwrap();
        let strs: Vec<&str> = refs.iter().map(|t| std::str::from_utf8(t).unwrap()).collect();
        let rf = rapidfuzz::distance::levenshtein::BatchComparator::new(q.iter().copied());
        for (i, t) in refs.iter().enumerate().take(2000) {
            assert_eq!(rf.distance(t.iter().copied()), want[i]);
            assert_eq!(strsim::levenshtein(qs, strs[i]), want[i]);
            assert_eq!(triple_accel::levenshtein(&q, t) as usize, want[i]);
        }
        let mut g = c.benchmark_group(format!("edit/{name}"));
        g.throughput(Throughput::Elements(slow as u64));
        g.bench_function("strsim", |b| {
            b.iter(|| strs[..slow].iter().map(|t| strsim::levenshtein(qs, t)).sum::<usize>())
        });
        g.bench_function("triple_accel", |b| {
            b.iter(|| refs[..slow].iter().map(|t| triple_accel::levenshtein(&q, t) as usize).sum::<usize>())
        });
        g.throughput(Throughput::Elements(N as u64));
        g.bench_function("rapidfuzz_batch", |b| {
            b.iter(|| refs.iter().map(|t| rf.distance(t.iter().copied())).sum::<usize>())
        });
        g.bench_function("rapidfuzz_pair", |b| {
            b.iter(|| {
                refs.iter().map(|t| rapidfuzz::distance::levenshtein::distance(q.iter().copied(), t.iter().copied())).sum::<usize>()
            })
        });
        g.bench_function("ours_pair", |b| b.iter(|| refs.iter().map(|t| levenshtein(&q, t)).sum::<usize>()));
        for s in [Strategy::Single, Strategy::Scalar4, Strategy::Scalar4Sorted, Strategy::Neon, Strategy::NeonSorted, Strategy::Auto] {
            // Long queries always sort; the sorted variants would repeat.
            if m > 64 && matches!(s, Strategy::Scalar4Sorted | Strategy::NeonSorted) {
                continue;
            }
            assert_eq!(distance_many_with(&q, &refs, None, s), want, "{name} {s:?}");
            g.bench_with_input(BenchmarkId::new("many", format!("{s:?}")), &s, |b, &s| {
                b.iter(|| distance_many_with(black_box(&q), &refs, None, s))
            });
        }
        g.finish();
    }
}

fn bench_bounded(c: &mut Criterion) {
    for (name, m, q, ts) in workloads() {
        let refs: Vec<&[u8]> = ts.iter().map(|t| &t[..]).collect();
        let k = (m / 8).max(1);
        let want = distance_many_bounded(&q, &refs, k);
        let hits = want.iter().filter(|d| d.is_some()).count();
        eprintln!("{name} k={k}: {hits} of {N} within");
        let rf = rapidfuzz::distance::levenshtein::BatchComparator::new(q.iter().copied());
        let args = rapidfuzz::distance::levenshtein::Args::default().score_cutoff(k);
        for (i, t) in refs.iter().enumerate().take(2000) {
            assert_eq!(rf.distance_with_args(t.iter().copied(), &args), want[i]);
        }
        let mut g = c.benchmark_group(format!("edit_k/{name}"));
        g.throughput(Throughput::Elements(N as u64));
        g.bench_function("rapidfuzz_batch", |b| {
            b.iter(|| refs.iter().filter_map(|t| rf.distance_with_args(t.iter().copied(), &args)).sum::<usize>())
        });
        g.bench_function("ours_pair", |b| {
            b.iter(|| refs.iter().filter_map(|t| levenshtein_bounded(&q, t, k)).sum::<usize>())
        });
        for s in [Strategy::Single, Strategy::Scalar4, Strategy::Neon, Strategy::NeonSorted, Strategy::Auto] {
            if m > 64 && !matches!(s, Strategy::Single | Strategy::Auto) {
                continue;
            }
            g.bench_with_input(BenchmarkId::new("many", format!("{s:?}")), &s, |b, &s| {
                b.iter(|| distance_many_with(black_box(&q), &refs, Some(k), s))
            });
        }
        g.finish();
    }
}

criterion_group!(benches, bench_exact, bench_bounded);

/// Rounds of the interleaved table harness.
const ROUNDS: usize = 7;

/// One timed variant: label, number of pairs it computes, the run.
type Run<'a> = (String, usize, Box<dyn Fn() -> usize + 'a>);

/// `EDIT_TABLE=1 cargo bench --bench edit`: every variant of a workload runs
/// once per round, rounds interleaved, best round kept. Under concurrent
/// load this is far more stable than consecutive criterion groups, because
/// all variants see the same load phases. Prints markdown rows.
fn table() {
    use rapidfuzz::distance::levenshtein as rl;
    use std::time::Instant;
    println!("| workload | variant | ns/pair | GCUPS | vs rapidfuzz batch |");
    println!("|---|---|---:|---:|---:|");
    for (name, m, q, ts) in workloads() {
        let refs: Vec<&[u8]> = ts.iter().map(|t| &t[..]).collect();
        let strs: Vec<&str> = refs.iter().map(|t| std::str::from_utf8(t).unwrap()).collect();
        let qs = std::str::from_utf8(&q).unwrap();
        let cells = refs.iter().map(|t| t.len() * m).sum::<usize>() as f64 / N as f64;
        let slow = if m >= 64 { N / 100 } else { N / 10 };
        let rf = rl::BatchComparator::new(q.iter().copied());
        let k = (m / 8).max(1);
        let args = rl::Args::default().score_cutoff(k);
        let (q, refs, strs, rf) = (&q, &refs, &strs, &rf);
        let args = &args;
        let many = |s: Strategy, max: Option<usize>| -> Box<dyn Fn() -> usize + '_> {
            Box::new(move || {
                let v = distance_many_with(black_box(q), refs, max, s);
                v.len() + v[7]
            })
        };
        let mut runs: Vec<Run> = vec![
            ("strsim".into(), slow, Box::new(move || strs[..slow].iter().map(|t| strsim::levenshtein(qs, t)).sum())),
            (
                "triple_accel".into(),
                slow,
                Box::new(move || refs[..slow].iter().map(|t| triple_accel::levenshtein(q, t) as usize).sum()),
            ),
            ("rapidfuzz batch".into(), N, Box::new(move || refs.iter().map(|t| rf.distance(t.iter().copied())).sum())),
            (
                "rapidfuzz pair".into(),
                N,
                Box::new(move || refs.iter().map(|t| rl::distance(q.iter().copied(), t.iter().copied())).sum()),
            ),
            ("ours pair".into(), N, Box::new(move || refs.iter().map(|t| levenshtein(q, t)).sum())),
        ];
        for s in [Strategy::Single, Strategy::Scalar4, Strategy::Scalar4Sorted, Strategy::Neon, Strategy::NeonSorted, Strategy::Auto] {
            if m <= 64 || !matches!(s, Strategy::Scalar4Sorted | Strategy::NeonSorted) {
                runs.push((format!("many {s:?}"), N, many(s, None)));
            }
        }
        let rf_k = runs.len();
        runs.push((
            format!("rapidfuzz batch, k={k}"),
            N,
            Box::new(move || refs.iter().filter_map(|t| rf.distance_with_args(t.iter().copied(), args)).sum()),
        ));
        runs.push((
            format!("rapidfuzz pair, k={k}"),
            N,
            Box::new(move || {
                refs.iter().filter_map(|t| rl::distance_with_args(q.iter().copied(), t.iter().copied(), args)).sum()
            }),
        ));
        runs.push((format!("ours pair, k={k}"), N, Box::new(move || refs.iter().filter_map(|t| levenshtein_bounded(q, t, k)).sum())));
        runs.push((format!("many Auto, k={k}"), N, many(Strategy::Auto, Some(k))));
        let mut best = vec![f64::MAX; runs.len()];
        for _ in 0..ROUNDS {
            for (i, (_, n, f)) in runs.iter().enumerate() {
                let t = Instant::now();
                black_box(f());
                best[i] = best[i].min(t.elapsed().as_secs_f64() * 1e9 / *n as f64);
            }
        }
        let rf_ns = best[2];
        let rf_k_ns = best[rf_k];
        for (i, (label, _, _)) in runs.iter().enumerate() {
            let base = if label.contains("k=") { rf_k_ns } else { rf_ns };
            println!("| {name} | {label} | {:.1} | {:.1} | {:.2}× |", best[i], cells / best[i], base / best[i]);
        }
    }
}

fn main() {
    if std::env::var_os("EDIT_TABLE").is_some() {
        table();
        return;
    }
    benches();
    Criterion::default().configure_from_args().final_summary();
}
