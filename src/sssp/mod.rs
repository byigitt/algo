//! Single-source shortest paths on directed graphs with nonnegative integer weights.
//! Unreachable vertices have distance `u64::MAX`. A source outside the graph
//! returns an all-unreachable vector (empty for an empty graph).
pub mod baseline;
mod buckets;
pub mod csr;
pub mod dial;
pub mod radix;

pub use baseline::dijkstra_binary_heap;
pub use csr::Csr;
pub use dial::dijkstra_dial;
pub use radix::dijkstra_radix;

/// Largest sampled weight bound where Dial beat radix on both time and
/// queue storage in the million-vertex sparse sweep (see docs/results/sssp.md).
pub const DIAL_THRESHOLD: u32 = 65_536;

/// Uses circular Dial buckets through `DIAL_THRESHOLD`, then a monotone radix heap.
pub fn shortest_paths(graph: &Csr, src: u32) -> Vec<u64> {
    if graph.max_weight() <= DIAL_THRESHOLD {
        dijkstra_dial(graph, src)
    } else {
        dijkstra_radix(graph, src)
    }
}

/// Retained queue storage at its high-water mark, for the benchmark. All
/// buffers grow monotonically. Excludes graph, output, and allocator overhead.
#[doc(hidden)]
pub mod bench_support {
    use super::*;

    pub fn queue_runs() -> [(&'static str, QueueRun); 3] {
        [
            ("binary_heap", baseline::run),
            ("dial", dial::run),
            ("radix", radix::run),
        ]
    }
    pub type QueueRun = fn(&Csr, u32) -> (Vec<u64>, usize);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    fn check(graph: &Csr, src: u32) -> Vec<u64> {
        let expected = dijkstra_binary_heap(graph, src);
        assert_eq!(dijkstra_dial(graph, src), expected);
        assert_eq!(dijkstra_radix(graph, src), expected);
        assert_eq!(shortest_paths(graph, src), expected);
        expected
    }

    #[test]
    fn stale_zero_parallel_and_unreachable() {
        let graph = Csr::from_edges(
            5,
            &[
                (1, 2, 0),
                (0, 1, 12),
                (0, 0, 0),
                (0, 1, 1),
                (1, 3, 11),
                (2, 3, 2),
            ],
        );
        assert_eq!(check(&graph, 0), [0, 1, 1, 3, u64::MAX]);
        assert_eq!(check(&graph, 5), [u64::MAX; 5]);
        assert!(check(&Csr::from_edges(0, &[]), 0).is_empty());
    }

    #[test]
    fn crosses_u32_epochs_with_stale_keys() {
        let w = u32::MAX;
        let graph = Csr::from_edges(
            6,
            &[
                (0, 1, w - 1),
                (0, 2, w),
                (1, 3, w),
                (2, 3, 2),
                (3, 4, w),
                (4, 5, w),
            ],
        );
        let w = u64::from(w);
        assert_eq!(check(&graph, 0), [0, w - 1, w, w + 2, 2 * w + 2, 3 * w + 2]);
    }

    #[test]
    fn reuses_whole_and_partial_blocks_across_bucket_wraps() {
        // Multiple full blocks share one key, then take a zero-cost detour.
        // Later waves reuse those blocks after the circular index wraps.
        let mut edges = Vec::new();
        for wave in 0..4 {
            let hub = wave * 100;
            for i in 1..100 {
                edges.extend([(hub, hub + i, 16), (hub + i, hub + 100, 16)]);
            }
            edges.push((hub, hub + 1, 15));
            for i in 2..100 {
                edges.push((hub + 1, hub + i, 0));
            }
        }
        assert_eq!(check(&Csr::from_edges(401, &edges), 0)[400], 124);
    }

    #[test]
    fn weight_boundaries() {
        for w in [
            4096,
            4097,
            DIAL_THRESHOLD,
            DIAL_THRESHOLD + 1,
            1 << 20,
            (1 << 20) + 1,
        ] {
            let graph = Csr::from_edges(3, &[(0, 1, w), (1, 2, w)]);
            let w = u64::from(w);
            assert_eq!(check(&graph, 0), [0, w, 2 * w]);
        }
    }

    #[test]
    fn seeded_graphs() {
        let mut rng = StdRng::seed_from_u64(0x51_55_50);
        for n in [1, 2, 3, 5, 8, 13, 31, 64, 129, 257] {
            for max_w in [0, 1, 16, 255, 1024, 1025, 65535, u32::MAX] {
                for degree in [0, 1, 4, 12] {
                    let edges: Vec<_> = (0..n * degree)
                        .map(|_| {
                            (
                                rng.random_range(0..n),
                                rng.random_range(0..n),
                                rng.random_range(0..=max_w),
                            )
                        })
                        .collect();
                    let graph = Csr::from_edges(n, &edges);
                    for src in [0, n - 1] {
                        check(&graph, src);
                    }
                }
            }
        }
    }
}
