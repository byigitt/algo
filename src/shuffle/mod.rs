//! Fisher–Yates / Durstenfeld shuffle (Fisher & Yates 1938, Durstenfeld 1964,
//! CACM Algorithm 235) with batched, unbiased, multiplication-only dice rolls.
//!
//! Technique: N. Brackett-Rozinsky and D. Lemire, "Batched Ranged Random
//! Integer Generation", Software: Practice and Experience 2024
//! (arXiv:2408.06213), Theorem 1 and Algorithm 4. One `L`-bit word `r0` yields
//! `k` dice `a_j ∈ [0, b_j)` by the chain `(a_j, r_j) = b_j ⊗ r_{j-1}`
//! (full-width multiply: high word is the die, low word feeds the next die).
//! The batch is accepted iff `r_k ≥ 2^L mod Π b_j`; then the `a_j` are exactly
//! uniform and independent. A running upper bound `u ≥ Π b_j` skips the
//! division computing `2^L mod Π b_j` whenever `r_k ≥ u`.
//!
//! The baseline, rand 0.9 `SliceRandom::shuffle`, batches with *division*
//! (`IncreasingUniform`: one `u32` range draw, then `%`/`/` per die) and draws
//! through `next_u32`.
//!
//! The core is generic over the word width ([`Word`]: `u8`..`u64`) and the batch
//! [`Schedule`] so that the very code that runs in production at `L = 64` can
//! be checked exhaustively at `L = 8` and `L = 16` (see `tests.rs`).

#[cfg(test)]
mod tests;

/// An unsigned machine word used as the random word and as the dice
/// arithmetic type. `L = Self::BITS`.
pub trait Word: Copy + Ord + core::fmt::Debug {
    const BITS: u32;
    const MAX: Self;
    /// `x` must be `< 2^BITS` (checked in debug builds).
    fn from_usize(x: usize) -> Self;
    fn as_usize(self) -> usize;
    /// Full-width product `self · b = 2^L·hi + lo`, returned as `(hi, lo)`.
    fn wmul(self, b: Self) -> (Self, Self);
    /// Exact product; the caller guarantees it fits (checked in debug builds).
    fn mul(self, b: Self) -> Self;
    /// `2^L mod self` for `self > 0`.
    fn pow2_mod(self) -> Self;
}

macro_rules! word {
    ($t:ty, $wide:ty) => {
        impl Word for $t {
            const BITS: u32 = <$t>::BITS;
            const MAX: Self = <$t>::MAX;
            #[inline(always)]
            fn from_usize(x: usize) -> Self {
                debug_assert!(x as u128 <= <$t>::MAX as u128);
                x as $t
            }
            #[inline(always)]
            fn as_usize(self) -> usize {
                self as usize
            }
            #[inline(always)]
            fn wmul(self, b: Self) -> (Self, Self) {
                let p = self as $wide * b as $wide;
                ((p >> <$t>::BITS) as $t, p as $t)
            }
            #[inline(always)]
            fn mul(self, b: Self) -> Self {
                debug_assert!(self.checked_mul(b).is_some());
                self.wrapping_mul(b)
            }
            #[inline(always)]
            fn pow2_mod(self) -> Self {
                // 2^L − b ≡ 2^L (mod b)
                self.wrapping_neg() % self
            }
        }
    };
}
word!(u8, u16);
word!(u16, u32);
word!(u32, u64);
word!(u64, u128);

/// One batch stage: roll `k` dice per word while more than `stop` elements
/// remain unshuffled, starting from the bound `u0`.
///
/// Invariants (checked by `Schedule::validate`): `1 ≤ k ≤ 8`; `stop ≥ k − 1`
/// (every die is ≥ 1); `u0 ≥ upto·(upto−1)···(upto−k+1)`, where `upto` is the
/// previous stage's `stop` (or `usize::MAX` for the first stage), and that
/// falling factorial is `< 2^L`, so `u0` bounds every product of the stage.
#[derive(Clone, Copy, Debug)]
pub struct Stage<W> {
    pub k: usize,
    pub stop: usize,
    pub u0: W,
}

/// Stages in order of decreasing `stop`; after the last stage the
/// `stop_last ≤ 8` remaining elements are shuffled with one final batch of
/// `stop_last − 1` dice, bounded by `tail_u ≥ stop_last!`.
#[derive(Clone, Copy, Debug)]
pub struct Schedule<W: 'static> {
    pub stages: &'static [Stage<W>],
    pub tail_u: W,
}

/// The paper's `shuffle_6` schedule for `L = 64` (Appendix A): one die per
/// word above 2^30 elements, then batches of 2, 3, 4, 5, 6 below 2^30, 2^19,
/// 2^14, 2^11, 2^9, and a final batch for the last ≤ 6 elements.
pub const SCHEDULE_64: Schedule<u64> = Schedule {
    stages: &[
        Stage { k: 1, stop: 1 << 30, u0: u64::MAX },
        Stage { k: 2, stop: 1 << 19, u0: 1 << 60 },
        Stage { k: 3, stop: 1 << 14, u0: 1 << 57 },
        Stage { k: 4, stop: 1 << 11, u0: 1 << 56 },
        Stage { k: 5, stop: 1 << 9, u0: 1 << 55 },
        Stage { k: 6, stop: 6, u0: 1 << 54 },
    ],
    tail_u: 720,
};

/// The paper's `shuffle_2` schedule: batches of at most two dice.
pub const SCHEDULE_64_K2: Schedule<u64> = Schedule {
    stages: &[Stage { k: 1, stop: 1 << 30, u0: u64::MAX }, Stage { k: 2, stop: 2, u0: 1 << 60 }],
    tail_u: 2,
};

/// No batching (one die per word, Lemire 2019 nearly-divisionless).
pub const SCHEDULE_64_K1: Schedule<u64> = Schedule { stages: &[Stage { k: 1, stop: 1, u0: u64::MAX }], tail_u: 1 };

impl<W: Word> Schedule<W> {
    /// Checks the invariants that make every rolled batch exactly uniform.
    pub fn validate(&self) -> Result<(), String> {
        let mut upto = usize::MAX;
        for (idx, st) in self.stages.iter().enumerate() {
            if !(1..=8).contains(&st.k) {
                return Err(format!("stage {idx}: k = {} not in 1..=8", st.k));
            }
            if st.stop + 1 < st.k {
                return Err(format!("stage {idx}: stop {} < k − 1", st.stop));
            }
            if st.stop >= upto {
                return Err(format!("stage {idx}: stop not decreasing"));
            }
            // Largest product of the stage: the first batch at i = upto (or the
            // largest i that fits in a word for the unbounded first stage).
            let top = upto.min(W::MAX.as_usize());
            let mut p: u128 = 1;
            for j in 0..st.k {
                p *= (top - j) as u128;
            }
            if p > W::MAX.as_usize() as u128 || p > st.u0.as_usize() as u128 {
                return Err(format!("stage {idx}: product {p} exceeds u0 {:?} or 2^L", st.u0));
            }
            upto = st.stop;
        }
        if upto > 8 {
            return Err(format!("last stop {upto} > 8"));
        }
        let fact: u128 = (1..=upto as u128).product();
        if fact > self.tail_u.as_usize() as u128 {
            return Err(format!("tail_u {:?} < {upto}!", self.tail_u));
        }
        Ok(())
    }
}

/// Rolls the `K` dice `i, i−1, …, i−K+1` from one word (paper Algorithm 4,
/// lines 1–10). Returns the dice and the bound for the next batch.
#[inline(always)]
fn roll<W: Word, R: FnMut() -> W, const K: usize>(i: usize, u: W, rng: &mut R) -> ([usize; K], W) {
    let mut a = [0usize; K];
    let mut r = rng();
    for (j, aj) in a.iter_mut().enumerate() {
        let (hi, lo) = r.wmul(W::from_usize(i - j));
        *aj = hi.as_usize();
        r = lo;
    }
    if r < u {
        return roll_slow::<W, R, K>(i, r, a, rng);
    }
    (a, u)
}

/// `r_K < u`: compute the exact product `b` and its threshold `t = 2^L mod b`,
/// and redraw the whole batch while `r_K < t`. Returns `b` as the new bound.
#[cold]
#[inline(never)]
fn roll_slow<W: Word, R: FnMut() -> W, const K: usize>(
    i: usize,
    mut r: W,
    mut a: [usize; K],
    rng: &mut R,
) -> ([usize; K], W) {
    let mut b = W::from_usize(i);
    for j in 1..K {
        b = b.mul(W::from_usize(i - j));
    }
    let t = b.pow2_mod();
    while r < t {
        r = rng();
        for (j, aj) in a.iter_mut().enumerate() {
            let (hi, lo) = r.wmul(W::from_usize(i - j));
            *aj = hi.as_usize();
            r = lo;
        }
    }
    (a, b)
}

/// Runs one stage: batches of `K` while `i > stop`; returns the new `i`.
#[inline(always)]
fn stage<T, W: Word, R: FnMut() -> W, const K: usize>(
    s: &mut [T],
    mut i: usize,
    stop: usize,
    mut u: W,
    rng: &mut R,
) -> usize {
    debug_assert!(i <= s.len());
    while i > stop {
        let (a, nu) = roll::<W, R, K>(i, u, rng);
        u = nu;
        for (j, &aj) in a.iter().enumerate() {
            // Durstenfeld step for position i−1−j with a die in [0, i−j).
            s.swap(i - 1 - j, aj);
        }
        i -= K;
    }
    i
}

/// Runs a single batch of `k` dice at `i` (`1 ≤ k ≤ 8`).
#[inline(always)]
fn tail<T, W: Word, R: FnMut() -> W>(s: &mut [T], i: usize, k: usize, u: W, rng: &mut R) {
    // stop = i − k makes the stage loop run exactly once.
    let stop = i - k;
    match k {
        1 => stage::<T, W, R, 1>(s, i, stop, u, rng),
        2 => stage::<T, W, R, 2>(s, i, stop, u, rng),
        3 => stage::<T, W, R, 3>(s, i, stop, u, rng),
        4 => stage::<T, W, R, 4>(s, i, stop, u, rng),
        5 => stage::<T, W, R, 5>(s, i, stop, u, rng),
        6 => stage::<T, W, R, 6>(s, i, stop, u, rng),
        7 => stage::<T, W, R, 7>(s, i, stop, u, rng),
        8 => stage::<T, W, R, 8>(s, i, stop, u, rng),
        _ => unreachable!(),
    };
}

/// Shuffles `s` uniformly with word source `rng` and an explicit schedule.
///
/// Each word from `rng` must be uniform on `[0, 2^L)`. Every one of the `n!`
/// permutations then has probability exactly `1/n!` (no bias beyond the
/// generator's). Panics if the schedule is invalid (debug builds) or if
/// `s.len() ≥ 2^L` for the first stage's word type.
pub fn shuffle_with<T, W: Word, R: FnMut() -> W>(s: &mut [T], sched: &Schedule<W>, mut rng: R) {
    debug_assert_eq!(sched.validate(), Ok(()));
    let mut i = s.len();
    assert!(i <= W::MAX.as_usize(), "slice too long for the word type");
    for st in sched.stages {
        if i <= st.stop {
            continue;
        }
        i = match st.k {
            1 => stage::<T, W, R, 1>(s, i, st.stop, st.u0, &mut rng),
            2 => stage::<T, W, R, 2>(s, i, st.stop, st.u0, &mut rng),
            3 => stage::<T, W, R, 3>(s, i, st.stop, st.u0, &mut rng),
            4 => stage::<T, W, R, 4>(s, i, st.stop, st.u0, &mut rng),
            5 => stage::<T, W, R, 5>(s, i, st.stop, st.u0, &mut rng),
            6 => stage::<T, W, R, 6>(s, i, st.stop, st.u0, &mut rng),
            7 => stage::<T, W, R, 7>(s, i, st.stop, st.u0, &mut rng),
            8 => stage::<T, W, R, 8>(s, i, st.stop, st.u0, &mut rng),
            _ => unreachable!(),
        };
    }
    if i > 1 {
        tail(s, i, i - 1, sched.tail_u, &mut rng);
    }
}

/// Uniform shuffle of `s` drawing 64-bit words from `next_u64`
/// (e.g. `|| rng.next_u64()` for any `rand::RngCore`), paper schedule
/// [`SCHEDULE_64`]. In place, no allocation.
#[inline]
pub fn shuffle<T, R: FnMut() -> u64>(s: &mut [T], next_u64: R) {
    shuffle_with(s, &SCHEDULE_64, next_u64);
}
