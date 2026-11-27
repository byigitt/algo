use super::Csr;
use super::buckets::{Head, Pool};

#[derive(Clone, Copy)]
struct Entry {
    low: u32,
    vertex: u32,
}

impl Entry {
    // Every pending key lies in [last, last + u32::MAX]: each insertion
    // relaxed one u32-weight edge from a previously extracted minimum.
    // The low word therefore identifies the full u64 key uniquely.
    #[inline]
    fn key(self, last: u64) -> u64 {
        last + u64::from(self.low.wrapping_sub(last as u32))
    }
}

struct RadixHeap {
    buckets: [Head; 65],
    pool: Pool<Entry>,
    minima: [u64; 65],
    last: u64,
    occupied: u64, // bit i represents bucket i + 1
}

impl RadixHeap {
    fn new() -> Self {
        Self {
            buckets: [Head::EMPTY; 65],
            pool: Pool::new(),
            minima: [u64::MAX; 65],
            last: 0,
            occupied: 0,
        }
    }

    #[inline]
    fn push(&mut self, key: u64, vertex: u32) {
        let bucket = (u64::BITS - (key ^ self.last).leading_zeros()) as usize;
        self.pool.push(
            &mut self.buckets[bucket],
            Entry {
                low: key as u32,
                vertex,
            },
        );
        if bucket != 0 {
            self.minima[bucket] = self.minima[bucket].min(key);
            self.occupied |= 1 << (bucket - 1);
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<(u64, u32)> {
        if let Some(entry) = self.pool.pop(&mut self.buckets[0]) {
            return Some((self.last, entry.vertex));
        }
        if self.occupied == 0 {
            return None;
        }
        let bucket = self.occupied.trailing_zeros() as usize + 1;
        self.occupied &= self.occupied - 1;
        self.last = std::mem::replace(&mut self.minima[bucket], u64::MAX);
        if let Some(entry) = self.pool.pop_singleton(&mut self.buckets[bucket]) {
            return Some((self.last, entry.vertex));
        }
        if bucket == 1 {
            // Only bit zero differed. The whole bucket has the new minimum.
            self.buckets.swap(0, 1);
        } else {
            // Entries move strictly down. Recycle each source block before
            // filling destination buckets, keeping retained space near the frontier size.
            while let Some((entries, len)) = self.pool.take_block(&mut self.buckets[bucket]) {
                for &entry in &entries[..len] {
                    self.push(entry.key(self.last), entry.vertex);
                }
            }
        }
        self.pool
            .pop(&mut self.buckets[0])
            .map(|e| (self.last, e.vertex))
    }

    fn bytes(&self) -> usize {
        size_of_val(self) + self.pool.storage_bytes()
    }
}

/// Monotone u64 radix heap with 65 reusable buckets.
pub fn dijkstra_radix(graph: &Csr, src: u32) -> Vec<u64> {
    run(graph, src).0
}

pub(super) fn run(graph: &Csr, src: u32) -> (Vec<u64>, usize) {
    let mut dist = vec![u64::MAX; graph.node_count()];
    if src as usize >= dist.len() {
        return (dist, 0);
    }
    let mut queue = RadixHeap::new();
    dist[src as usize] = 0;
    queue.push(0, src);
    while let Some((key, vertex)) = queue.pop() {
        if key != dist[vertex as usize] {
            continue;
        }
        for (to, weight) in graph.neighbors(vertex) {
            let next = key + u64::from(weight);
            if next < dist[to as usize] {
                dist[to as usize] = next;
                queue.push(next, to);
            }
        }
    }
    (dist, queue.bytes())
}
