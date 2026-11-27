//! Open addressing at high load, `u64 -> u64`, fixed capacity `n` slots.
//! Every table counts its cost in [`Stats`]; write-up in `docs/asymptotic/oa.md`.
//!
//! With deletions (load `1 - 1/x`):
//! - [`lp::LinearProbing`]: classical linear probing. [`lp::Deletion::Tombstone`]
//!   rebuilds every `n/(2x)` insertions (the classical window);
//!   [`lp::Deletion::BackwardShift`] (Knuth's Algorithm R) keeps the table
//!   as if deleted keys were never inserted, so it is the insertion-only
//!   `Θ(x²)` table in steady state.
//! - [`olp::OrderedLinearProbing`]: ordered linear probing (runs sorted by
//!   home slot). [`olp::Policy::Tombstone`] rebuilds every `n/(2x)`
//!   insertions (BKK Theorem 1: `Θ̃(x^1.5)` amortized insertion);
//!   [`olp::Policy::Graveyard`] is graveyard hashing (BKK FOCS'21 §8):
//!   rebuild every `n/(4x)` operations, then place `n/(2x)` primitive
//!   tombstones with hashes `⌊2ix⌋`, giving `O(x)` expected per operation.
//!
//! Insertion only (load `1 - δ`):
//! - [`uniform::UniformProbing`]: greedy random probing, worst-case
//!   expected insertion `Θ(1/δ)`.
//! - [`elastic::Elastic`]: elastic hashing (Farach-Colton–Krapivin–Kuszmaul
//!   2025, Thm 1), non-greedy, `O(log 1/δ)` worst-case expected probes,
//!   `O(1)` amortized search probes.
//! - [`funnel::Funnel`]: funnel hashing (ibid., Thm 2), greedy,
//!   `O(log² 1/δ)` worst-case expected probes.
//!
//! Hash functions and their independence caveats: [`hash`].

pub mod elastic;
pub mod funnel;
pub mod hash;
pub mod lp;
pub mod olp;
pub mod uniform;

#[cfg(test)]
mod tests;

/// Cost counters. `probes` is the measure the theorems bound.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Slots examined by operations (rebuilds excluded).
    pub probes: u64,
    /// 64-byte lines of the key array touched (insertion-only tables).
    pub lines: u64,
    /// Entries moved by operations: ordered-insertion shifts, backward shifts.
    pub moves: u64,
    /// Entries relocated by rebuilds.
    pub rebuild_moves: u64,
    /// Slots scanned by rebuilds.
    pub rebuild_slots: u64,
    pub rebuilds: u64,
}

/// Lines of 8-byte keys spanned by slots `first..=last`.
#[inline]
fn span(first: usize, last: usize) -> u64 {
    (last / 8 - first / 8 + 1) as u64
}
