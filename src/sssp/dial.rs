use super::Csr;
use super::buckets::{Head, Pool};

const MAX_RING_WEIGHT: u32 = 1 << 20;

/// Circular Dial queue. Live and recycled entries share the same flat pool.
/// Above 2^20, use radix to bound ring allocation even for u32::MAX weights.
pub fn dijkstra_dial(graph: &Csr, src: u32) -> Vec<u64> {
    run(graph, src).0
}

pub(super) fn run(graph: &Csr, src: u32) -> (Vec<u64>, usize) {
    // Dense buckets amortize their links over runs of vertices. With a
    // wide ring many heads hold just one vertex, so use one slot per link.
    match graph.max_weight() {
        0..=4096 => ring::<32>(graph, src),
        4097..=MAX_RING_WEIGHT => ring::<1>(graph, src),
        _ => super::radix::run(graph, src),
    }
}

fn ring<const B: usize>(graph: &Csr, src: u32) -> (Vec<u64>, usize) {
    let mut dist = vec![u64::MAX; graph.node_count()];
    if src as usize >= dist.len() {
        return (dist, 0);
    }
    let width = graph.max_weight() as usize + 1;
    let mut heads = vec![Head::EMPTY; width];
    let mut pool = Pool::<u32, B>::new();
    let mut live = 1usize;
    let mut key = 0u64;
    let mut bucket = 0;
    pool.push(&mut heads[0], src);
    dist[src as usize] = 0;
    while live != 0 {
        let Some(vertex) = pool.pop(&mut heads[bucket]) else {
            key += 1;
            bucket += 1;
            if bucket == width {
                bucket = 0;
            }
            continue;
        };
        live -= 1;
        if dist[vertex as usize] != key {
            continue;
        }
        for (to, weight) in graph.neighbors(vertex) {
            let next = key + u64::from(weight);
            if next < dist[to as usize] {
                dist[to as usize] = next;
                // weight < width, so at most one wrap, including zero-weight
                // insertions into the bucket currently being drained.
                let mut index = bucket + weight as usize;
                if index >= width {
                    index -= width;
                }
                pool.push(&mut heads[index], to);
                live += 1;
            }
        }
    }
    let bytes = size_of_val(&heads)
        + heads.capacity() * size_of::<Head>()
        + size_of_val(&pool)
        + pool.storage_bytes();
    (dist, bytes)
}
