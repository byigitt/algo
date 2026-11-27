//! Compact single-threaded bounded caches, `u64 -> u64`, capacity in entries.
//!
//! - [`Sieve`]: SIEVE (Zhang et al., NSDI'24). FIFO insertion order, a
//!   visited bit per entry, and a hand that walks from the oldest entry
//!   towards the newest, clearing visited bits and evicting the first entry
//!   whose bit is clear. Hits never move anything.
//! - [`S3Fifo`]: S3-FIFO (Yang et al., SOSP'23), as in the authors'
//!   libCacheSim: a small FIFO (10 %), a main FIFO (90 %) with a 2-bit
//!   counter and reinsertion, and a ghost FIFO of fingerprints (90 % of the
//!   capacity) that routes re-requested keys straight into the main FIFO.
//!
//! Layout (both): `(key, value)` records (16 B) live in an arena that never
//! moves; an evicted record's slot is reused by the next insertion. Queue
//! order is a *singly* linked list of 24-bit arena indices in a separate
//! packed array (3 B/entry; SIEVE's hand only moves towards newer entries,
//! so it carries the older neighbour with it instead of a back pointer), and
//! the visited bit or 2-bit counter sits in the top bits of the link. The
//! index is a bucketized partial-key cuckoo table of `u32` slots
//! (`[tag | alt | idx]`, 16 per 64 B bucket, see `table.rs`) at load 0.85 with
//! no keys in it. The S3-FIFO ghost queue is a ring of `u32` fingerprints
//! whose slots are indexed by the same table, so one probe answers
//! "resident?" and "ghost?".
//!
//! Memory at capacity `c` (measured with a counting allocator in
//! `benches/cache.rs`): SIEVE `16 + 3 + 4/0.85 ≈ 23.7` B/entry; S3-FIFO
//! `16 + 3 + 4·1.9/0.85 + 4·0.9 + 0.9/8 ≈ 31.7` B/entry (ghost included).
//!
//! Semantics shared with the reference models in [`mod@reference`]:
//! `insert` of a resident key updates the value and counts as a hit
//! (visited / counter bump); S3-FIFO's ghost is consulted only on a miss,
//! ghost inserts of a fingerprint already in the ghost are no-ops, and the
//! ghost is a window over the last `⌊0.9 c⌋` ghost insertions.

mod table;

pub mod reference;
mod s3fifo;
mod sieve;

pub use s3fifo::S3Fifo;
pub use sieve::Sieve;

/// Fingerprint used for the home bucket, tag and ghost identity. One folded
/// 64×64→128 multiply (as in foldhash): the top half of the low product
/// word (a Fibonacci hash, which spreads consecutive keys evenly over the
/// home buckets) xor the low half of the high word (so keys differing only
/// in high bits still get distinct tags).
#[inline(always)]
pub fn fingerprint(key: u64) -> u32 {
    let p = (key ^ 0x243f_6a88_85a3_08d3) as u128 * 0x9e37_79b9_7f4a_7c15u128;
    ((p as u64 >> 32) ^ (p >> 64) as u64) as u32
}

/// A [`std::hash::BuildHasher`] with the same mixing, so `HashMap`-based
/// baselines can be measured with an equally cheap hash.
#[derive(Clone, Copy, Default)]
pub struct FoldHash;

/// Hasher state of [`FoldHash`]; only `write_u64` is meaningful.
#[derive(Default)]
pub struct FoldHasher(u64);

impl std::hash::Hasher for FoldHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let p = (self.0 ^ 0x243f_6a88_85a3_08d3) as u128 * 0x9e37_79b9_7f4a_7c15u128;
        p as u64 ^ (p >> 64) as u64
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ b as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        self.0 ^= x;
    }
}

impl std::hash::BuildHasher for FoldHash {
    type Hasher = FoldHasher;
    #[inline]
    fn build_hasher(&self) -> FoldHasher {
        FoldHasher(0)
    }
}

/// Software prefetch of the cache line holding `*p`. Never faults.
#[inline(always)]
fn prefetch_read<T>(p: *const T) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm` is a hint: it has no architectural side effects and
    // cannot fault, whatever the address.
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `prefetcht0` is a hint: it cannot fault and has no
    // architectural side effects.
    unsafe {
        core::arch::asm!("prefetcht0 [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}

/// Packed array of `n` 24-bit values, 3 B each. One trailing pad byte makes
/// every access a single unaligned 4-byte load (and store, which rewrites
/// the neighbour's byte with the value just read: fine single-threaded).
struct Links(Vec<u8>);

impl Links {
    fn new(n: usize) -> Self {
        Links(vec![0; 3 * n + 1])
    }

    fn heap_bytes(&self) -> usize {
        self.0.capacity()
    }

    #[inline(always)]
    fn word(&self, i: u32) -> u32 {
        let o = 3 * i as usize;
        u32::from_le_bytes(self.0[o..o + 4].try_into().unwrap())
    }

    #[inline(always)]
    fn get(&self, i: u32) -> u32 {
        self.word(i) & 0xff_ffff
    }

    #[inline(always)]
    fn set(&mut self, i: u32, v: u32) {
        debug_assert!(v <= 0xff_ffff);
        let w = (self.word(i) & 0xff00_0000) | v;
        let o = 3 * i as usize;
        self.0[o..o + 4].copy_from_slice(&w.to_le_bytes());
    }
}

/// Load factor of the index once the cache is full. Above ~0.85 kick walks
/// and second-bucket entries grow fast (sweep in `docs/results/cache.md`);
/// 0.85 is the highest load that keeps SIEVE under 24 B/entry with hits at
/// 1e6 entries on par with `lru`.
const ALPHA: f64 = 0.85;

/// Bucket-count growth after a failed kick walk.
fn grown(nb: u64) -> u64 {
    nb + nb / 16 + 1
}

#[cfg(test)]
mod tests;
