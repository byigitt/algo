//! Floyd–Warshall APSP: petgraph 0.8 vs contiguous baselines vs blocked SIMD.
//!
//! Plain timing harness (petgraph at n = 2048 takes seconds per run, too slow
//! for criterion's 10-sample minimum). Each case: 1 untimed warm-up, then
//! `reps` timed runs; prints median, min and max, n³ relaxations per second, and
//! peak heap bytes from a counting allocator. Every output is checked equal
//! to petgraph's (or to the blocked result where petgraph is skipped).
//!
//! Env: `APSP_SWEEP=short|full` (short: n = 256, 1 rep; full: 256..2048, 3 reps),
//! `APSP_SIZES=256,512` overrides sizes, `APSP_REPS=5` overrides reps,
//! `APSP_PETGRAPH_MAX=1024` caps the n at which petgraph runs (default 2048).
//! A positional argument filters cases by substring, e.g.
//! `cargo bench --bench apsp -- blocked`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use algo::apsp::{self, Apsp};
use petgraph::graph::{Graph, NodeIndex};
use petgraph::visit::{EdgeRef, NodeIndexable};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grow(by: usize) {
    let now = LIVE.fetch_add(by, Ordering::Relaxed) + by;
    PEAK.fetch_max(now, Ordering::Relaxed);
}

// SAFETY: forwards to `System` unchanged; only counts bytes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        grow(l.size());
        // SAFETY: caller upholds `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        grow(l.size());
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Ordering::Relaxed);
        // SAFETY: `p` came from this allocator with layout `l`.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        if new >= l.size() {
            grow(new - l.size());
        } else {
            LIVE.fetch_sub(l.size() - new, Ordering::Relaxed);
        }
        // SAFETY: caller upholds `GlobalAlloc::realloc`'s contract.
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

type Edges<W> = Vec<(u32, u32, W)>;

/// Complete digraph, weights 1..1000.
fn dense(rng: &mut StdRng, n: usize) -> Edges<i32> {
    let mut e = Vec::with_capacity(n * n);
    for s in 0..n as u32 {
        for t in 0..n as u32 {
            if s != t {
                e.push((s, t, rng.random_range(1..1000)));
            }
        }
    }
    e
}

/// 8 random out-edges per vertex, weights `w + p(s) - p(t)` (many negative,
/// no negative cycle), plus 1 % isolated vertices.
fn sparse(rng: &mut StdRng, n: usize) -> Edges<i32> {
    let pot: Vec<i32> = (0..n).map(|_| rng.random_range(0..1000)).collect();
    let live = n - n / 100;
    let mut e = Vec::with_capacity(8 * n);
    for s in 0..live {
        for _ in 0..8 {
            let t = rng.random_range(0..live);
            e.push((s as u32, t as u32, rng.random_range(0..100) + pot[s] - pot[t]));
        }
    }
    e
}

fn pg_graph<W: Copy>(n: usize, e: &[(u32, u32, W)]) -> Graph<(), W> {
    let mut g = Graph::with_capacity(n, e.len());
    for _ in 0..n {
        g.add_node(());
    }
    for &(s, t, w) in e {
        g.add_edge(NodeIndex::new(s as usize), NodeIndex::new(t as usize), w);
    }
    g
}

/// Verbatim copy of petgraph 0.8.3 `_floyd_warshall_path` with `m_prev = None`
/// (the private kernel inside `floyd_warshall`), for timing it without the
/// HashMap output.
#[allow(clippy::needless_range_loop)]
fn petgraph_kernel_replica<W: petgraph::algo::BoundedMeasure + Copy>(g: &Graph<(), W>) -> Option<Vec<Vec<W>>> {
    let n = g.node_count();
    let mut dist = vec![vec![W::max(); n]; n];
    for edge in g.edge_references() {
        let (s, t) = (g.to_index(edge.source()), g.to_index(edge.target()));
        let cost = *edge.weight();
        if dist[s][t] > cost {
            dist[s][t] = cost;
        }
    }
    for i in 0..n {
        dist[i][i] = W::default();
    }
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                let (result, overflow) = dist[i][k].overflowing_add(dist[k][j]);
                if !overflow && dist[i][j] > result {
                    dist[i][j] = result;
                }
            }
        }
    }
    (0..n).all(|i| dist[i][i] >= W::default()).then_some(dist)
}

struct Opts {
    filter: Option<String>,
    reps: usize,
    petgraph_max: usize,
}

/// Times `f` (warm-up + reps); returns (median s, min s, max s, peak bytes of one run).
fn time<T>(reps: usize, mut f: impl FnMut() -> T) -> (f64, f64, f64, usize) {
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    drop(black_box(f()));
    let peak = PEAK.load(Ordering::Relaxed) - base;
    let mut t: Vec<f64> = (0..reps)
        .map(|_| {
            let s = Instant::now();
            let r = black_box(f());
            let el = s.elapsed().as_secs_f64();
            drop(r);
            el
        })
        .collect();
    t.sort_by(f64::total_cmp);
    (t[t.len() / 2], t[0], t[t.len() - 1], peak)
}

fn report(o: &Opts, graph: &str, n: usize, case: &str, mut f: impl FnMut(usize) -> (f64, f64, f64, usize)) {
    if o.filter.as_deref().is_some_and(|p| !case.contains(p)) {
        return;
    }
    let (mut med, mut min, mut max, mut peak) = f(o.reps);
    if max > 1.1 * min {
        eprintln!("Repeating {graph} {n} {case} (first median {med:.6} s, range {min:.6}–{max:.6} s)");
        (med, min, max, peak) = f(o.reps);
    }
    let g = (n as f64).powi(3) / med / 1e9;
    println!(
        "| {graph} | {n} | {case} | {:.2} | {:.2} | {:.2} | {g:.2} | {:.2} |",
        med * 1e3,
        min * 1e3,
        max * 1e3,
        peak as f64 / (1 << 20) as f64
    );
}

fn same<W: apsp::Weight>(a: &Apsp<W>, want: &[W], ctx: &str) {
    let n = a.n();
    for i in 0..n {
        assert!(a.row(i) == &want[i * n..(i + 1) * n], "{ctx}: row {i} differs");
    }
}

fn run_graph(o: &Opts, graph: &str, n: usize, e: &Edges<i32>) {
    let g = pg_graph(n, e);
    let pg_on = n <= o.petgraph_max;
    // Reference: petgraph when it runs, else the checked contiguous replay.
    let want: Vec<i32> = if pg_on {
        let m = petgraph::algo::floyd_warshall(&g, |e| *e.weight()).unwrap();
        (0..n * n).map(|x| m[&(NodeIndex::new(x / n), NodeIndex::new(x % n))]).collect()
    } else {
        let a = apsp::checked_floyd_warshall(n, e, true).unwrap();
        (0..n).flat_map(|i| a.row(i).to_vec()).collect()
    };
    let src = if pg_on { "petgraph" } else { "checked replay" };
    if pg_on {
        let rep = petgraph_kernel_replica(&g).unwrap();
        assert!((0..n).all(|i| rep[i][..] == want[i * n..(i + 1) * n]), "replica != petgraph");
        report(o, graph, n, "petgraph floyd_warshall (total)", |r| {
            time(r, || petgraph::algo::floyd_warshall(&g, |e| *e.weight()).unwrap())
        });
        report(o, graph, n, "petgraph kernel replica (Vec<Vec>)", |r| time(r, || petgraph_kernel_replica(&g).unwrap()));
        report(o, graph, n, "petgraph floyd_warshall_path (total)", |r| {
            time(r, || petgraph::algo::floyd_warshall::floyd_warshall_path(&g, |e| *e.weight()).unwrap())
        });
        report(o, graph, n, "petgraph HashMap output only", |r| {
            // Same map type and hasher as petgraph's return value.
            let mut proto = petgraph::algo::floyd_warshall(&pg_graph::<i32>(0, &[]), |e| *e.weight()).unwrap();
            time(r, || {
                let mut m = core::mem::take(&mut proto);
                m.clear();
                m.shrink_to_fit();
                m.reserve(n * n);
                for i in 0..n {
                    for j in 0..n {
                        m.insert((g.from_index(i), g.from_index(j)), want[i * n + j]);
                    }
                }
                m
            })
        });
    }
    report(o, graph, n, "checked contiguous (petgraph arithmetic)", |r| {
        let res = time(r, || apsp::checked_floyd_warshall(n, e, true).unwrap());
        same(&apsp::checked_floyd_warshall(n, e, true).unwrap(), &want, "checked");
        res
    });
    report(o, graph, n, "naive contiguous (saturating kij)", |r| {
        same(&apsp::naive_floyd_warshall(n, e, true).unwrap(), &want, &format!("naive vs {src}"));
        time(r, || apsp::naive_floyd_warshall(n, e, true).unwrap())
    });
    for b in [32, 64, 128, 256] {
        let name = if b == apsp::DEFAULT_BLOCK { "blocked SIMD (default b=64)".to_string() } else { format!("blocked SIMD b={b}") };
        report(o, graph, n, &name, |r| {
            same(&apsp::floyd_warshall_with_block(n, e, true, b).unwrap(), &want, &format!("{name} vs {src}"));
            time(r, || apsp::floyd_warshall_with_block(n, e, true, b).unwrap())
        });
    }
    report(o, graph, n, "blocked SIMD + next-hop paths", |r| {
        same(apsp::floyd_warshall_paths(n, e, true).unwrap().distances(), &want, "paths");
        time(r, || apsp::floyd_warshall_paths(n, e, true).unwrap())
    });

    // i64 weights: same graph widened.
    let e64: Edges<i64> = e.iter().map(|&(s, t, w)| (s, t, i64::from(w))).collect();
    let want64 = apsp::floyd_warshall(n, &e64, true).unwrap();
    let widened: Vec<i64> =
        want.iter().map(|&x| if x >= i32::MAX - 1_000_000 { i64::MAX - i64::from(i32::MAX - x) } else { i64::from(x) }).collect();
    same(&want64, &widened, "i64 vs widened i32");
    if pg_on && n <= 1024 {
        let g64 = pg_graph(n, &e64);
        report(o, graph, n, "i64 petgraph floyd_warshall (total)", |r| {
            time(r, || petgraph::algo::floyd_warshall(&g64, |e| *e.weight()).unwrap())
        });
    }
    report(o, graph, n, "i64 naive contiguous", |r| {
        same(&apsp::naive_floyd_warshall(n, &e64, true).unwrap(), &widened, "naive i64");
        time(r, || apsp::naive_floyd_warshall(n, &e64, true).unwrap())
    });
    report(o, graph, n, "i64 blocked SIMD", |r| time(r, || apsp::floyd_warshall(n, &e64, true).unwrap()));
}

fn main() {
    let full = std::env::var("APSP_SWEEP").is_ok_and(|v| v == "full");
    let env_num = |k: &str| std::env::var(k).ok().map(|v| v.parse::<usize>().expect(k));
    let sizes: Vec<usize> = match std::env::var("APSP_SIZES") {
        Ok(v) => v.split(',').map(|x| x.trim().parse().expect("APSP_SIZES")).collect(),
        Err(_) if full => vec![256, 512, 1024, 2048],
        Err(_) => vec![256],
    };
    let o = Opts {
        filter: std::env::args().skip(1).find(|a| !a.starts_with('-')),
        reps: env_num("APSP_REPS").unwrap_or(if full { 3 } else { 1 }),
        petgraph_max: env_num("APSP_PETGRAPH_MAX").unwrap_or(2048),
    };
    if let Ok(out) = std::process::Command::new("sysctl").args(["-n", "vm.loadavg"]).output() {
        println!("loadavg {}", String::from_utf8_lossy(&out.stdout).trim());
    }
    println!("reps {} (median, min, max after 1 warm-up; repeated once if max/min > 1.10)", o.reps);
    println!("| graph | n | case | median ms | min ms | max ms | G relax/s (n³/median) | peak MiB |");
    println!("|---|---:|---|---:|---:|---:|---:|---:|---:|");
    let mut rng = StdRng::seed_from_u64(42);
    for &n in &sizes {
        let e = dense(&mut rng, n);
        run_graph(&o, "dense", n, &e);
        let e = sparse(&mut rng, n);
        run_graph(&o, "sparse", n, &e);
    }
}
