//! Classic algorithms re-engineered for speed and memory, each benchmarked
//! against the Rust standard library or the best-known crate.
#[cfg(target_arch = "x86_64")]
mod avx2;
pub mod search;
pub mod scan;
pub mod dp;
pub mod graph;
pub mod sssp;
pub mod sets;
pub mod dsu;
pub mod interp;
pub mod sort;
pub mod codec;
pub mod topk;
pub mod stable;
pub mod cache;
pub mod fenwick;
pub mod edit;
pub mod hll;
pub mod lcedit;
pub mod predict;
pub mod oa;
pub mod viterbi;
pub mod shuffle;
pub mod apsp;
pub mod scc;
pub mod dominators;
