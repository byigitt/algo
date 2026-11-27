//! Dynamic programming kernels.

pub mod subset_sum;

pub use subset_sum::{
    ByteSums, SumSet, max_reachable, max_reachable_bytes, max_reachable_naive, reachable,
    reachable_bytes, reachable_naive,
};

#[cfg(test)]
mod tests;
