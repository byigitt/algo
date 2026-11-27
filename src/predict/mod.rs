//! Learning-augmented search and sort: algorithms that take a predicted
//! position and pay comparisons only for the prediction's error.
//!
//! - [`search::lower_bound`]: lower bound from a predicted index `p`,
//!   exponential search outward then binary search:
//!   `<= 2 + 2 ceil(log2(1 + eta))` comparisons, `eta = |p - answer|`, and
//!   `2 log2 n + O(1)` for any `p`.
//! - [`sort::displacement_sort_by`]: Bai & Coester's Displacement Sort
//!   (NeurIPS 2023), `O(sum log(2 + eta_i))` comparisons for predicted
//!   ranks with displacement `eta_i`, `O(n log n)` worst case.
//! - [`model::RadixModel`]: comparison-free rank predictors (radix table +
//!   in-bucket interpolation, as in [`crate::interp::RadixSip`]), built from
//!   a sorted array, a sample, or one counting pass over all keys.
//!
//! Measurements and analysis: `docs/asymptotic/predict.md`; sweep:
//! `examples/predict_sweep.rs`.

pub mod model;
pub mod search;
pub mod sort;

#[cfg(test)]
mod tests;
