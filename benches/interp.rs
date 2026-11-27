//! In-place interpolation lower bound vs std `partition_point` and S+ tree.
//!
//! Groups `interp/<dist>-<type>/2^<log>`, ids `<mode>/<variant>`:
//! - `single`: independent queries (throughput; OoO overlaps queries).
//! - `latency`: each query xors in the previous answer's low bit (dependent).
//! - `batch` (S+ tree only): `lower_bound_batch`.
//!
//! Env filters: `INTERP_DISTS=uniform-u32,exp-u64`, `INTERP_LOGS=16,20`,
//! `INTERP_VARIANTS=std,gsip`, `INTERP_RADIX_SWEEP=0` to skip the k sweep,
//! `INTERP_ABLATE=1` adds block-width (W = 16) ablations, `INTERP_LATENCY=0`
//! skips the latency mode.
//! Paper variants (unbounded scans) are pre-timed on 2000 queries and
//! skipped from criterion if > 20x slower than std (reported on stderr).

use algo::interp::dist::{Dist, Sampler, sorted_keys};
use algo::interp::{GuardedSip, GuardedTip, Key, LogRadixSip, LowerBound, RadixSip, Sip, Std, Tip};
use algo::search::{self, STree};
use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Instant;

const QUERIES: usize = 100_000;

fn env_list(name: &str) -> Option<Vec<String>> {
    std::env::var(name).ok().map(|s| s.split(',').map(str::to_owned).collect())
}

fn wanted(filter: &Option<Vec<String>>, x: &str) -> bool {
    filter.as_ref().is_none_or(|f| f.iter().any(|y| y == x))
}

/// S+ tree adapter (u32 only).
struct Tree(STree<16>);

impl LowerBound<u32> for Tree {
    #[inline]
    fn lower_bound(&self, q: u32) -> usize {
        search::LowerBound::lower_bound(&self.0, q)
    }
    fn extra_bytes(&self) -> usize {
        search::LowerBound::heap_bytes(&self.0)
    }
}

fn pre_time<K: Key, T: LowerBound<K>>(v: &T, qs: &[K]) -> f64 {
    let t = Instant::now();
    let mut s = 0usize;
    for &q in qs {
        s = s.wrapping_add(v.lower_bound(black_box(q)));
    }
    black_box(s);
    t.elapsed().as_nanos() as f64 / qs.len() as f64
}

struct Ctx<'a, 'g, K> {
    g: &'a mut BenchmarkGroup<'g, WallTime>,
    keys: &'a [K],
    qs: &'a [K],
    want: &'a [usize],
    std_ns: f64,
    label: String,
}

impl<K: Key> Ctx<'_, '_, K> {
    fn run<T: LowerBound<K>>(&mut self, name: &str, v: &T, maybe_slow: bool) {
        for (i, &q) in self.qs.iter().enumerate().step_by(97) {
            assert_eq!(v.lower_bound(q), self.want[i], "{name} {} q={q:?}", self.label);
        }
        let extra = v.extra_bytes();
        let pct = 100.0 * extra as f64 / size_of_val(self.keys).max(1) as f64;
        eprintln!("mem {} {name}: extra {extra} B ({pct:.3}%)", self.label);
        if maybe_slow {
            let ns = pre_time(v, &self.qs[..2000]);
            if ns > 20.0 * self.std_ns {
                eprintln!("SKIP {} {name}: {ns:.0} ns/query on 2000 queries ({:.0}x std)", self.label, ns / self.std_ns);
                return;
            }
        }
        let qs = self.qs;
        self.g.bench_function(BenchmarkId::new("single", name), |b| {
            b.iter(|| {
                let mut s = 0usize;
                for &q in qs {
                    s = s.wrapping_add(v.lower_bound(black_box(q)));
                }
                s
            })
        });
        if std::env::var("INTERP_LATENCY").is_ok_and(|v| v == "0") {
            return;
        }
        self.g.bench_function(BenchmarkId::new("latency", name), |b| {
            b.iter(|| {
                let mut prev = 0usize;
                for &q in qs {
                    prev = v.lower_bound(K::from_u64(q.to_u64() ^ (prev as u64 & 1)));
                }
                prev
            })
        });
    }
}

/// S+ tree baseline only exists for `u32`.
trait BenchKey: Key {
    fn run_tree(cx: &mut Ctx<'_, '_, Self>);
}

impl BenchKey for u64 {
    fn run_tree(_: &mut Ctx<'_, '_, Self>) {}
}

impl BenchKey for u32 {
    fn run_tree(cx: &mut Ctx<'_, '_, u32>) {
        let t = Tree(STree::<16>::new(cx.keys));
        cx.run("stree16", &t, false);
        let qs = cx.qs;
        let mut out = vec![0usize; qs.len()];
        cx.g.bench_function(BenchmarkId::new("batch", "stree16"), |b| {
            b.iter(|| {
                search::LowerBound::lower_bound_batch(&t.0, black_box(qs), &mut out);
                black_box(&out);
            })
        });
    }
}

fn bench_type<K: BenchKey>(c: &mut Criterion, dist: Dist, variants: &Option<Vec<String>>) {
    let type_name = format!("u{}", K::BITS);
    let label = format!("{}-{type_name}", dist.name());
    if !wanted(&env_list("INTERP_DISTS"), &label) {
        return;
    }
    let logs = env_list("INTERP_LOGS");
    for log in [16u32, 20, 24] {
        if !wanted(&logs, &log.to_string()) {
            continue;
        }
        let n = 1usize << log;
        let keys: Vec<K> = sorted_keys(dist, n, 42);
        let qs: Vec<K> = Sampler::new(dist, K::BITS, 4242).take(QUERIES);
        let want: Vec<usize> = qs.iter().map(|&q| keys.partition_point(|&x| x < q)).collect();
        let std_ns = pre_time(&Std(&keys), &qs[..2000]);
        let mut g = c.benchmark_group(format!("interp/{label}/2^{log}"));
        // Each iteration is 1e5 queries (up to ~50 ms): 20 samples suffice.
        g.throughput(Throughput::Elements(QUERIES as u64)).sample_size(20);
        let mut cx = Ctx { g: &mut g, keys: &keys, qs: &qs, want: &want, std_ns, label: format!("{label}/2^{log}") };
        let w = |name: &str| wanted(variants, name);
        if w("std") {
            cx.run("std", &Std(&keys), false);
        }
        if w("sip") {
            cx.run("sip", &Sip::<K>::new(&keys), true);
        }
        if w("tip") {
            cx.run("tip", &Tip::<K>::new(&keys), true);
        }
        if w("gsip") {
            cx.run("gsip", &GuardedSip::<K>::new(&keys), false);
        }
        if std::env::var("INTERP_ABLATE").is_ok_and(|v| v == "1") {
            cx.run("gsip-w16", &GuardedSip::<K, 16>::new(&keys), false);
            cx.run("gtip-w16", &GuardedTip::<K, 16>::new(&keys), false);
            cx.run("radix-n/16-w16", &RadixSip::<K, 16>::with_max_entries(&keys, n / 16 + 2), false);
        }
        if w("gtip") {
            cx.run("gtip", &GuardedTip::<K>::new(&keys), false);
        }
        // Tables of <= n/16 + 2 entries: STree<16>'s extra memory (6.25%).
        if w("radix") {
            cx.run("radix-n/16", &RadixSip::<K>::with_max_entries(&keys, n / 16 + 2), false);
        }
        if w("logradix") {
            cx.run("logradix-n/16", &LogRadixSip::<K>::with_max_entries(&keys, n / 16 + 2), false);
        }
        if w("stree16") {
            K::run_tree(&mut cx);
        }
        g.finish();
    }
}

/// Table-size sweep at 2^20 u32 keys (single mode): memory vs speed for the
/// linear and the log (HDR) radix table.
fn radix_sweep(c: &mut Criterion) {
    if std::env::var("INTERP_RADIX_SWEEP").is_ok_and(|v| v == "0") {
        return;
    }
    let n = 1usize << 20;
    for dist in [Dist::Uniform, Dist::LogNormal, Dist::Zipf, Dist::Exp] {
        let keys: Vec<u32> = sorted_keys(dist, n, 42);
        let qs: Vec<u32> = Sampler::new(dist, 32, 4242).take(QUERIES);
        let mut g = c.benchmark_group(format!("interp-radix/{}-u32/2^20", dist.name()));
        g.throughput(Throughput::Elements(QUERIES as u64)).sample_size(20);
        for log_entries in [6u32, 10, 14, 18, 22] {
            let max = (1usize << log_entries) + 2;
            let lin = RadixSip::<u32>::with_max_entries(&keys, max);
            let hdr = LogRadixSip::<u32>::with_max_entries(&keys, max);
            sweep_one(&mut g, &format!("radix-2^{log_entries}"), &lin, &keys, &qs);
            sweep_one(&mut g, &format!("logradix-2^{log_entries}"), &hdr, &keys, &qs);
        }
        g.finish();
    }
}

fn sweep_one<T: LowerBound<u32>>(g: &mut BenchmarkGroup<WallTime>, name: &str, r: &T, keys: &[u32], qs: &[u32]) {
    for &q in qs.iter().step_by(97) {
        assert_eq!(r.lower_bound(q), keys.partition_point(|&x| x < q));
    }
    let pct = 100.0 * r.extra_bytes() as f64 / (4 * keys.len()) as f64;
    eprintln!("mem {name}: {} B ({pct:.3}% of keys)", r.extra_bytes());
    g.bench_function(BenchmarkId::new("single", name), |b| {
        b.iter(|| {
            let mut s = 0usize;
            for &q in qs {
                s = s.wrapping_add(r.lower_bound(black_box(q)));
            }
            s
        })
    });
}

fn bench(c: &mut Criterion) {
    let variants = env_list("INTERP_VARIANTS");
    for dist in Dist::ALL {
        bench_type::<u32>(c, dist, &variants);
    }
    for dist in [Dist::Uniform, Dist::Exp] {
        bench_type::<u64>(c, dist, &variants);
    }
    radix_sweep(c);
}

criterion_group!(benches, bench);
criterion_main!(benches);
