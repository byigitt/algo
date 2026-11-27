//! StreamVByte codec: whole-stream decode vs competitors (`svb`, `bitpacking`
//! BitPacker4x), two-pass decode-then-consume vs fused block consumers, skip
//! index successor queries and compressed ∩ plain intersection.
//!
//! Prints bytes/int and peak extra heap memory per strategy (counting global
//! allocator) before the timings.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use algo::codec::*;
use bitpacking::{BitPacker, BitPacker4x};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use svb::u32::U32Classic;

// ------------------------------------------------------- memory accounting

struct Counting;
static CUR: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards to `System`, only adds counters.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let c = CUR.fetch_add(l.size(), Relaxed) + l.size();
        PEAK.fetch_max(c, Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        CUR.fetch_sub(l.size(), Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// Peak heap bytes allocated by `f` beyond what was live before it.
fn peak_extra(f: impl FnOnce()) -> usize {
    let base = CUR.load(Relaxed);
    PEAK.store(base, Relaxed);
    f();
    PEAK.load(Relaxed) - base
}

// ------------------------------------------------------------------- data

fn log_uniform(n: usize, seed: u64) -> Vec<u32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n)
        .map(|_| {
            let bits = rng.random_range(0..=32u32);
            if bits == 0 { 0 } else { rng.random::<u32>() >> (32 - bits) }
        })
        .collect()
}

/// Strictly increasing, gaps uniform in `1..2 * gap` (mean `gap`).
fn posting(n: usize, gap: u32, seed: u64) -> Vec<u32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut x = 0u32;
    (0..n)
        .map(|_| {
            x = x.checked_add(rng.random_range(1..2 * gap)).expect("list exceeds u32");
            x
        })
        .collect()
}

/// Sorted lists: (gap, n). Gap 4096 with 1e7 values does not fit in u32, so
/// its large case is 1e6.
const SORTED: [(u32, usize); 6] = [(4, 100_000), (64, 100_000), (4096, 100_000), (4, 10_000_000), (64, 10_000_000), (4096, 1_000_000)];
const PLAIN: [usize; 2] = [100_000, 10_000_000];

fn label(gap: u32, n: usize) -> String {
    format!("gap{gap}/n{n}")
}

// ------------------------------------------------- bitpacking competitor

/// BitPacker4x sorted (delta) blocks of 128 with a per-block bit width; the
/// input is padded to a multiple of 128 by repeating the last value.
struct Bp {
    n: usize,
    bits: Vec<u8>,
    off: Vec<usize>,
    data: Vec<u8>,
}

impl Bp {
    fn new(v: &[u32], sorted: bool) -> Self {
        let bp = BitPacker4x::new();
        let mut p = v.to_vec();
        let pad = v.last().copied().unwrap_or(0);
        p.resize(v.len().div_ceil(128) * 128, pad);
        let (mut bits, mut off, mut data) = (Vec::new(), Vec::new(), Vec::new());
        let mut init = 0;
        let mut tmp = [0u8; 4 * 128];
        for c in p.as_chunks::<128>().0 {
            let b = if sorted { bp.num_bits_sorted(init, c) } else { bp.num_bits(c) };
            let k = if sorted { bp.compress_sorted(init, c, &mut tmp, b) } else { bp.compress(c, &mut tmp, b) };
            bits.push(b);
            off.push(data.len());
            data.extend_from_slice(&tmp[..k]);
            init = c[127];
        }
        data.shrink_to_fit();
        Self { n: v.len(), bits, off, data }
    }

    fn bytes(&self) -> usize {
        self.data.len() + self.bits.len()
    }

    /// Decodes into `out` (len padded to 128).
    fn decode(&self, out: &mut [u32], sorted: bool) {
        let bp = BitPacker4x::new();
        let mut init = 0;
        for (b, o) in out.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            let d = &self.data[self.off[b]..];
            if sorted {
                bp.decompress_sorted(init, d, o, self.bits[b]);
                init = o[127];
            } else {
                bp.decompress(d, o, self.bits[b]);
            }
        }
    }

    /// The same fusion as `SvbList::for_each_block`: 128-value stack buffer.
    fn for_each_block(&self, sorted: bool, mut f: impl FnMut(&[u32])) {
        let bp = BitPacker4x::new();
        let mut buf = [0u32; 128];
        let mut init = 0;
        let full = self.n / 128;
        for b in 0..self.bits.len() {
            let d = &self.data[self.off[b]..];
            if sorted {
                bp.decompress_sorted(init, d, &mut buf, self.bits[b]);
                init = buf[127];
            } else {
                bp.decompress(d, &mut buf, self.bits[b]);
            }
            f(if b < full { &buf } else { &buf[..self.n % 128] });
        }
    }

    fn padded(&self) -> usize {
        self.bits.len() * 128
    }
}

fn sum64(v: &[u32]) -> u64 {
    v.iter().map(|&x| u64::from(x)).sum()
}

// ------------------------------------------------------------- reporting

fn report() {
    eprintln!("# sizes (bytes/int, stream incl. control bytes; list adds skip index + 16 B pad)");
    let row = |name: &str, v: &[u32], sorted: bool| {
        let l = if sorted { SvbList::new_delta(v) } else { SvbList::new(v) };
        let bp = Bp::new(v, sorted);
        let n = v.len() as f64;
        eprintln!(
            "{name:>16} n={:>9}: svb {:.3}  list {:.3}  bitpacking4x {:.3}",
            v.len(),
            l.stream().len() as f64 / n,
            l.heap_bytes() as f64 / n,
            bp.bytes() as f64 / n
        );
    };
    for &n in &PLAIN {
        row("log-uniform", &log_uniform(n, 1), false);
    }
    for &(gap, n) in &SORTED {
        row(&format!("gap {gap}"), &posting(n, gap, 2), true);
    }

    eprintln!("# peak extra heap during sum (n = 1e7, gap 4)");
    let v = posting(10_000_000, 4, 2);
    let l = SvbList::new_delta(&v);
    let s = U32Classic.encode(&svb_deltas(&v));
    let want = sum64(&v);
    let m = peak_extra(|| {
        let mut out = U32Classic.decode(&s, v.len()).unwrap();
        algo::scan::prefix_sum(&mut out);
        assert_eq!(sum64(&out), want);
    });
    eprintln!("  svb decode + scan + sum: {m} B");
    let m = peak_extra(|| {
        let d = U32Classic.decode(&s, v.len()).unwrap();
        let out = svb::delta::decode(&d);
        assert_eq!(sum64(&out), want);
    });
    eprintln!("  svb decode + svb::delta + sum: {m} B");
    let m = peak_extra(|| assert_eq!(sum64(&l.to_vec()), want));
    eprintln!("  list.to_vec + sum: {m} B");
    let m = peak_extra(|| {
        let mut s = 0;
        l.for_each_block(|b| s += sum64(b));
        assert_eq!(s, want);
    });
    eprintln!("  for_each_block sum: {m} B (1 KiB stack buffer)");
    let m = peak_extra(|| assert_eq!(l.sum(), want));
    eprintln!("  fused sum: {m} B (registers only)");
}

fn svb_deltas(v: &[u32]) -> Vec<u32> {
    let mut p = 0u32;
    v.iter()
        .map(|&x| {
            let d = x.wrapping_sub(p);
            p = x;
            d
        })
        .collect()
}

// ---------------------------------------------------------------- benches

fn bench_encode(c: &mut Criterion) {
    report();
    let mut g = c.benchmark_group("codec_encode");
    for &n in &PLAIN {
        let v = log_uniform(n, 1);
        g.throughput(Throughput::Bytes(4 * n as u64));
        g.bench_function(BenchmarkId::new("svb", n), |b| b.iter(|| black_box(U32Classic.encode(black_box(&v)))));
        g.bench_function(BenchmarkId::new("scalar", n), |b| b.iter(|| black_box(encode_scalar(black_box(&v)))));
        g.bench_function(BenchmarkId::new("neon", n), |b| b.iter(|| black_box(encode(black_box(&v)))));
        g.bench_function(BenchmarkId::new("neon_delta", n), |b| {
            b.iter(|| black_box(encode_delta(black_box(&v), 0)))
        });
    }
    g.finish();
}

fn bench_plain(c: &mut Criterion) {
    let mut g = c.benchmark_group("codec_plain");
    for &n in &PLAIN {
        let v = log_uniform(n, 1);
        let s = encode(&v);
        let l = SvbList::new(&v);
        let bp = Bp::new(&v, false);
        let want = sum64(&v);
        g.throughput(Throughput::Bytes(4 * n as u64));
        let mut out = vec![0u32; bp.padded()];
        let mut vout: Vec<u32> = Vec::with_capacity(n);
        g.bench_function(BenchmarkId::new("decode/svb", n), |b| {
            b.iter(|| {
                vout.clear();
                U32Classic.decode_into(black_box(&s), n, &mut vout).unwrap();
                black_box(&vout);
            })
        });
        g.bench_function(BenchmarkId::new("decode/bitpacking4x", n), |b| {
            b.iter(|| {
                bp.decode(&mut out, false);
                black_box(&out);
            })
        });
        g.bench_function(BenchmarkId::new("decode/scalar", n), |b| {
            b.iter(|| black_box(decode_scalar(black_box(&s), &mut out[..n])))
        });
        #[cfg(target_arch = "aarch64")]
        g.bench_function(BenchmarkId::new("decode/neon_table", n), |b| {
            b.iter(|| black_box(neon::decode_table(black_box(&s), &mut out[..n])))
        });
        let decoder = if cfg!(target_arch = "aarch64") { "decode/neon" } else { "decode/dispatch" };
        g.bench_function(BenchmarkId::new(decoder, n), |b| {
            b.iter(|| black_box(decode(black_box(&s), &mut out[..n])))
        });
        g.bench_function(BenchmarkId::new("blocks/x1", n), |b| b.iter(|| l.for_each_block(|x| _ = black_box(x))));
        g.bench_function(BenchmarkId::new("blocks/x2", n), |b| b.iter(|| l.for_each_block_x2(|x| _ = black_box(x))));

        g.bench_function(BenchmarkId::new("sum/svb_vec", n), |b| {
            b.iter(|| {
                let d = U32Classic.decode(black_box(&s), n).unwrap();
                assert_eq!(sum64(&d), want);
            })
        });
        g.bench_function(BenchmarkId::new("sum/neon_vec", n), |b| {
            b.iter(|| {
                let mut d = vec![0; n];
                decode(black_box(&s), &mut d);
                assert_eq!(sum64(&d), want);
            })
        });
        g.bench_function(BenchmarkId::new("sum/bitpacking_blocks", n), |b| {
            b.iter(|| {
                let mut t = 0;
                bp.for_each_block(false, |x| t += sum64(x));
                assert_eq!(t, want);
            })
        });
        g.bench_function(BenchmarkId::new("sum/blocks_x1", n), |b| {
            b.iter(|| {
                let mut t = 0;
                l.for_each_block(|x| t += sum64(x));
                assert_eq!(t, want);
            })
        });
        g.bench_function(BenchmarkId::new("sum/blocks_x2", n), |b| {
            b.iter(|| {
                let mut t = 0;
                l.for_each_block_x2(|x| t += sum64(x));
                assert_eq!(t, want);
            })
        });
        g.bench_function(BenchmarkId::new("sum/fused", n), |b| b.iter(|| assert_eq!(l.sum(), want)));
    }
    g.finish();
}

fn bench_sorted(c: &mut Criterion) {
    let mut g = c.benchmark_group("codec_sorted");
    for &(gap, n) in &SORTED {
        let id = label(gap, n);
        let v = posting(n, gap, 2);
        let s = encode_delta(&v, 0);
        let l = SvbList::new_delta(&v);
        let bp = Bp::new(&v, true);
        let want = sum64(&v);
        g.throughput(Throughput::Bytes(4 * n as u64));
        let mut out = vec![0u32; bp.padded()];
        let mut tmp: Vec<u32> = Vec::with_capacity(n);
        let mut vout: Vec<u32> = Vec::with_capacity(n);
        g.bench_function(BenchmarkId::new("decode/svb+delta", &id), |b| {
            b.iter(|| {
                tmp.clear();
                vout.clear();
                U32Classic.decode_into(black_box(&s), n, &mut tmp).unwrap();
                svb::delta::decode_into(&tmp, &mut vout);
                black_box(&vout);
            })
        });
        g.bench_function(BenchmarkId::new("decode/svb+scan", &id), |b| {
            b.iter(|| {
                tmp.clear();
                U32Classic.decode_into(black_box(&s), n, &mut tmp).unwrap();
                algo::scan::prefix_sum(&mut tmp);
                black_box(&tmp);
            })
        });
        g.bench_function(BenchmarkId::new("decode/bitpacking4x", &id), |b| {
            b.iter(|| {
                bp.decode(&mut out, true);
                black_box(&out);
            })
        });
        g.bench_function(BenchmarkId::new("decode/scalar", &id), |b| {
            b.iter(|| black_box(decode_delta_scalar(black_box(&s), &mut out[..n], 0)))
        });
        let decoder = if cfg!(target_arch = "aarch64") { "decode/neon_fused" } else { "decode/dispatch_fused" };
        g.bench_function(BenchmarkId::new(decoder, &id), |b| {
            b.iter(|| black_box(decode_delta(black_box(&s), &mut out[..n], 0)))
        });
        g.bench_function(BenchmarkId::new("blocks/x1", &id), |b| b.iter(|| l.for_each_block(|x| _ = black_box(x))));
        g.bench_function(BenchmarkId::new("blocks/x2", &id), |b| b.iter(|| l.for_each_block_x2(|x| _ = black_box(x))));

        g.bench_function(BenchmarkId::new("sum/svb+scan_vec", &id), |b| {
            b.iter(|| {
                let mut d = U32Classic.decode(black_box(&s), n).unwrap();
                algo::scan::prefix_sum(&mut d);
                assert_eq!(sum64(&d), want);
            })
        });
        g.bench_function(BenchmarkId::new("sum/bitpacking_vec", &id), |b| {
            b.iter(|| {
                let mut d = vec![0; bp.padded()];
                bp.decode(&mut d, true);
                assert_eq!(sum64(&d[..n]), want);
            })
        });
        g.bench_function(BenchmarkId::new("sum/bitpacking_blocks", &id), |b| {
            b.iter(|| {
                let mut t = 0;
                bp.for_each_block(true, |x| t += sum64(x));
                assert_eq!(t, want);
            })
        });
        g.bench_function(BenchmarkId::new("sum/blocks_x1", &id), |b| {
            b.iter(|| {
                let mut t = 0;
                l.for_each_block(|x| t += sum64(x));
                assert_eq!(t, want);
            })
        });
        g.bench_function(BenchmarkId::new("sum/blocks_x2", &id), |b| {
            b.iter(|| {
                let mut t = 0;
                l.for_each_block_x2(|x| t += sum64(x));
                assert_eq!(t, want);
            })
        });
        g.bench_function(BenchmarkId::new("sum/fused", &id), |b| b.iter(|| assert_eq!(l.sum(), want)));
    }
    g.finish();
}

fn bench_successor(c: &mut Criterion) {
    let mut g = c.benchmark_group("codec_successor");
    const Q: usize = 10_000;
    for &(gap, n) in &SORTED {
        let id = label(gap, n);
        let v = posting(n, gap, 2);
        let l = SvbList::new_delta(&v);
        let mut rng = StdRng::seed_from_u64(5);
        let hi = *v.last().unwrap();
        let qs: Vec<u32> = (0..Q).map(|_| rng.random_range(0..=hi)).collect();
        let want: u64 = qs.iter().map(|&x| u64::from(v[v.partition_point(|&y| y < x)])).sum();
        g.throughput(Throughput::Elements(Q as u64));
        g.bench_function(BenchmarkId::new("plain_partition_point", &id), |b| {
            b.iter(|| {
                let s: u64 = qs.iter().map(|&x| u64::from(v[v.partition_point(|&y| y < x)])).sum();
                assert_eq!(s, want);
            })
        });
        g.bench_function(BenchmarkId::new("svb_list", &id), |b| {
            b.iter(|| {
                let s: u64 = qs.iter().map(|&x| u64::from(l.successor(x).unwrap())).sum();
                assert_eq!(s, want);
            })
        });
    }
    g.finish();
}

fn bench_intersect(c: &mut Criterion) {
    let mut g = c.benchmark_group("codec_intersect");
    for &(gap, n) in &SORTED {
        let v = posting(n, gap, 2);
        let l = SvbList::new_delta(&v);
        let s = encode_delta(&v, 0);
        let bp = Bp::new(&v, true);
        let hi = *v.last().unwrap();
        for ratio in [1usize, 100] {
            let id = format!("{}/ratio{ratio}", label(gap, n));
            // Other list: n / ratio values, half of them from `v`.
            let mut rng = StdRng::seed_from_u64(9);
            let m = n / ratio;
            let mut o: Vec<u32> = (0..m / 2).map(|_| v[rng.random_range(0..n)]).collect();
            o.extend((0..m / 2).map(|_| rng.random_range(0..=hi)));
            o.sort_unstable();
            o.dedup();
            let want = algo::sets::intersect_count(&v, &o);
            g.throughput(Throughput::Elements((n + o.len()) as u64));
            let mut out = vec![0u32; o.len()];
            g.bench_function(BenchmarkId::new("svb+scan_vec", &id), |b| {
                b.iter(|| {
                    let mut d = U32Classic.decode(black_box(&s), n).unwrap();
                    algo::scan::prefix_sum(&mut d);
                    assert_eq!(algo::sets::intersect(&d, &o, &mut out), want);
                })
            });
            g.bench_function(BenchmarkId::new("bitpacking_vec", &id), |b| {
                b.iter(|| {
                    let mut d = vec![0; bp.padded()];
                    bp.decode(&mut d, true);
                    assert_eq!(algo::sets::intersect(&d[..n], &o, &mut out), want);
                })
            });
            g.bench_function(BenchmarkId::new("plain_arrays", &id), |b| {
                b.iter(|| assert_eq!(algo::sets::intersect(black_box(&v), &o, &mut out), want))
            });
            g.bench_function(BenchmarkId::new("svb_list", &id), |b| {
                b.iter(|| assert_eq!(l.intersect(black_box(&o), &mut out), want))
            });
        }
    }
    g.finish();
}

criterion_group!(benches, bench_encode, bench_plain, bench_sorted, bench_successor, bench_intersect);
criterion_main!(benches);
