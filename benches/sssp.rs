use algo::sssp::{
    Csr, bench_support, dijkstra_binary_heap, dijkstra_dial, dijkstra_radix, shortest_paths,
};
use criterion::{Criterion, SamplingMode, Throughput, criterion_group, criterion_main};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::{hint::black_box, time::Instant};

const N: u32 = 1_000_000;
const SEED: u64 = 0x5353_5350;

fn sparse(max_weight: u32) -> Csr {
    let mut topology = StdRng::seed_from_u64(SEED);
    let mut weights = StdRng::seed_from_u64(SEED + 1);
    let edges: Vec<_> = (0..4 * N)
        .map(|_| {
            (
                topology.random_range(0..N),
                topology.random_range(0..N),
                weights.random_range(1..=max_weight),
            )
        })
        .collect();
    Csr::from_edges(N, &edges)
}

fn grid() -> Csr {
    let mut rng = StdRng::seed_from_u64(SEED + 2);
    let mut edges = Vec::with_capacity(3_996_000);
    for u in 0..N {
        for v in [
            (u % 1000 != 999).then_some(u + 1),
            (u + 1000 < N).then_some(u + 1000),
        ]
        .into_iter()
        .flatten()
        {
            edges.push((u, v, rng.random_range(1..=10)));
            edges.push((v, u, rng.random_range(1..=10)));
        }
    }
    Csr::from_edges(N, &edges)
}

fn bench(c: &mut Criterion) {
    // Optional short sweep on the same topology to calibrate the dispatcher.
    if std::env::var_os("SSSP_SWEEP").is_some() {
        for weight in [
            16, 1000, 4096, 16384, 65536, 131072, 262144, 524288, 1048576,
        ] {
            let graph = sparse(weight);
            for (name, solve) in bench_support::queue_runs().into_iter().skip(1) {
                let (_, bytes) = solve(&graph, 0);
                eprintln!("storage {weight} {name} {bytes}");
            }
            for pass in 0..5 {
                let mut variants = [
                    ("dial", dijkstra_dial as fn(&Csr, u32) -> Vec<u64>),
                    ("radix", dijkstra_radix),
                ];
                if pass % 2 != 0 {
                    variants.reverse();
                }
                for (name, solve) in variants {
                    let start = Instant::now();
                    black_box(solve(&graph, 0));
                    eprintln!(
                        "sweep {weight} {pass} {name} {:.2}",
                        start.elapsed().as_secs_f64() * 1e9 / graph.edge_count() as f64
                    );
                }
            }
        }
        return;
    }
    for (name, weight) in [
        ("sparse_16", 16),
        ("sparse_1000", 1000),
        ("sparse_1048576", 1 << 20),
        ("grid_10", 0),
    ] {
        let graph = if weight == 0 { grid() } else { sparse(weight) };
        let mut expected = None;
        for (variant, run) in bench_support::queue_runs() {
            let start = Instant::now();
            let (dist, bytes) = run(&graph, 0);
            eprintln!(
                "{name}/{variant}: {} edges, {bytes} queue bytes, {:?} preflight",
                graph.edge_count(),
                start.elapsed()
            );
            if let Some(reference) = &expected {
                assert_eq!(&dist, reference);
            } else {
                expected = Some(dist);
            }
        }
        drop(expected);
        let mut group = c.benchmark_group(name);
        group.sample_size(10).sampling_mode(SamplingMode::Flat);
        group.throughput(Throughput::Elements(graph.edge_count() as u64));
        for (label, solve) in [
            (
                "binary_heap",
                dijkstra_binary_heap as fn(&Csr, u32) -> Vec<u64>,
            ),
            ("dial", dijkstra_dial),
            ("radix", dijkstra_radix),
            ("auto", shortest_paths),
        ] {
            group.bench_function(label, |b| b.iter(|| solve(black_box(&graph), black_box(0))));
        }
        group.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
