use super::Csr;
use std::{cmp::Reverse, collections::BinaryHeap, mem::size_of};

/// Lazy-deletion Dijkstra over the same CSR used by the integer queues.
pub fn dijkstra_binary_heap(graph: &Csr, src: u32) -> Vec<u64> {
    run(graph, src).0
}

pub(super) fn run(graph: &Csr, src: u32) -> (Vec<u64>, usize) {
    let mut dist = vec![u64::MAX; graph.node_count()];
    if src as usize >= dist.len() {
        return (dist, 0);
    }
    let mut queue = BinaryHeap::new();
    dist[src as usize] = 0;
    queue.push(Reverse((0, src)));
    while let Some(Reverse((key, vertex))) = queue.pop() {
        if key != dist[vertex as usize] {
            continue;
        }
        for (to, weight) in graph.neighbors(vertex) {
            let next = key + u64::from(weight);
            if next < dist[to as usize] {
                dist[to as usize] = next;
                queue.push(Reverse((next, to)));
            }
        }
    }
    let bytes = size_of_val(&queue) + queue.capacity() * size_of::<Reverse<(u64, u32)>>();
    (dist, bytes)
}
