use super::*;
use rand::rngs::{SmallRng, StdRng};
use rand::{Rng, RngCore, SeedableRng};
use std::collections::HashMap;

// ---------------------------------------------------------------- helpers

/// Rank of a permutation of 0..n (Lehmer code), in 0..n!.
fn perm_rank(p: &[u8]) -> usize {
    let n = p.len();
    let mut rank = 0;
    for i in 0..n {
        let smaller = p[i + 1..].iter().filter(|&&x| x < p[i]).count();
        rank = rank * (n - i) + smaller;
    }
    rank
}

fn fact(n: usize) -> usize {
    (1..=n).product()
}

/// Wilson–Hilferty upper quantile of chi-square with `df` degrees of freedom
/// at standard-normal z (z = 5.0 ≈ p 3e-7).
fn chi2_crit(df: f64, z: f64) -> f64 {
    let c = 2.0 / (9.0 * df);
    df * (1.0 - c + z * c.sqrt()).powi(3)
}

fn chi2(counts: &[u64], expected: f64) -> f64 {
    counts.iter().map(|&c| (c as f64 - expected).powi(2) / expected).sum()
}

// ---------------------------------------------------------------- schedules

/// L = 8 test schedule shaped like the paper's: 1, 2, 3, 4 dice per word.
const SCHEDULE_8: Schedule<u8> = Schedule {
    stages: &[
        Stage { k: 1, stop: 16, u0: u8::MAX },
        Stage { k: 2, stop: 7, u0: 240 },
        Stage { k: 3, stop: 5, u0: 210 },
        Stage { k: 4, stop: 4, u0: 120 },
    ],
    tail_u: 24,
};

/// L = 8, batches of two all the way down: several batches per stage, so the
/// bound `u` carried from batch to batch is exercised.
const SCHEDULE_8_K2: Schedule<u8> =
    Schedule { stages: &[Stage { k: 1, stop: 16, u0: u8::MAX }, Stage { k: 2, stop: 2, u0: 240 }], tail_u: 2 };

#[test]
fn schedules_valid() {
    assert_eq!(SCHEDULE_64.validate(), Ok(()));
    assert_eq!(SCHEDULE_64_K2.validate(), Ok(()));
    assert_eq!(SCHEDULE_64_K1.validate(), Ok(()));
    assert_eq!(SCHEDULE_8.validate(), Ok(()));
    assert_eq!(SCHEDULE_8_K2.validate(), Ok(()));
    // The validator rejects a bound below the largest product of a stage.
    const BAD: Schedule<u64> = Schedule {
        stages: &[Stage { k: 1, stop: 1 << 30, u0: u64::MAX }, Stage { k: 2, stop: 2, u0: 1 << 59 }],
        tail_u: 2,
    };
    assert!(BAD.validate().is_err());
}

// ------------------------------------------- (1a) per-batch exhaustive, L = 16

/// For every batch (i, K) whose product b < 2^16 and every one of the 2^16
/// first words, runs the production `roll` and records whether the word was
/// accepted and which dice tuple it gave. Exact uniformity of one batch means:
/// exactly t = 2^16 mod b words are rejected and every one of the b tuples is
/// produced by exactly (2^16 − t)/b accepted words. Also checks that the
/// accept set does not depend on the bound `u` (any u ≥ b).
fn batch_exhaustive_16<const K: usize>(max_i: usize) {
    for i in K.max(1)..=max_i {
        let b: u64 = (0..K).map(|j| (i - j) as u64).product();
        if b >= 1 << 16 || b == 0 {
            continue;
        }
        let t = (1u64 << 16) % b;
        let mut reference: Option<Vec<bool>> = None;
        for u in [u16::MAX, b as u16, (b as u16).saturating_add(17)] {
            let mut hist = vec![0u32; b as usize];
            let mut accepted = vec![false; 1 << 16];
            let mut rejected = 0u64;
            for w in 0..=u16::MAX {
                let mut calls = 0u32;
                // After the first word, feed words that are always accepted
                // only if needed; we just record whether a redraw happened.
                let mut rng = || {
                    calls += 1;
                    if calls == 1 { w } else { u16::MAX } // r_K of MAX·b ≥ 2^16 − b ≥ t
                };
                let (a, nu) = roll::<u16, _, K>(i, u, &mut rng);
                assert!(nu as u64 >= b);
                if calls == 1 {
                    accepted[w as usize] = true;
                    let mut idx = 0u64;
                    for (j, &aj) in a.iter().enumerate() {
                        assert!(aj < i - j);
                        idx = idx * (i - j) as u64 + aj as u64;
                    }
                    hist[idx as usize] += 1;
                } else {
                    rejected += 1;
                }
            }
            assert_eq!(rejected, t, "i={i} K={K}");
            let per = ((1u64 << 16) - t) / b;
            assert!(hist.iter().all(|&c| c as u64 == per), "i={i} K={K} u={u}");
            match &reference {
                None => reference = Some(accepted),
                Some(r) => assert_eq!(r, &accepted, "accept set depends on u: i={i} K={K}"),
            }
        }
    }
}

#[test]
fn batch_exact_l16() {
    batch_exhaustive_16::<1>(300);
    batch_exhaustive_16::<2>(256);
    batch_exhaustive_16::<3>(41);
    batch_exhaustive_16::<4>(16);
    batch_exhaustive_16::<5>(11);
    batch_exhaustive_16::<6>(9);
    batch_exhaustive_16::<7>(8);
    batch_exhaustive_16::<8>(8);
}

// --------------------------------------- (1b) end-to-end exhaustive, L = 8

/// Enumerates every sequence of 8-bit words, depth-first, running the real
/// `shuffle_with` on 0..n for each prefix. A prefix that the shuffle reads past
/// is extended by all 256 words; a prefix the shuffle consumes exactly is a
/// leaf. `counts[m][π]` = number of length-m word sequences that produce π
/// consuming exactly m words; `open` = prefixes of length `depth` still
/// unresolved. Probability of π is Σ_m counts[m][π]·256^−m (+ unresolved mass).
struct Enum {
    n: usize,
    depth: usize,
    counts: Vec<Vec<u64>>,
    open: u64,
}

impl Enum {
    fn run(n: usize, sched: &Schedule<u8>, depth: usize) -> Enum {
        let mut e = Enum { n, depth, counts: vec![vec![0; fact(n)]; depth + 1], open: 0 };
        let mut prefix = Vec::with_capacity(depth);
        e.dfs(sched, &mut prefix);
        e
    }

    fn dfs(&mut self, sched: &Schedule<u8>, prefix: &mut Vec<u8>) {
        let mut v: Vec<u8> = (0..self.n as u8).collect();
        let mut pos = 0usize;
        let mut over = false;
        shuffle_with(&mut v, sched, || {
            pos += 1;
            match prefix.get(pos - 1) {
                Some(&w) => w,
                None => {
                    over = true;
                    // Any value lets the run finish (it is discarded); MAX is
                    // always accepted (r_K = 2^8 − b ≥ t), so no redraw loop.
                    u8::MAX
                }
            }
        });
        if !over {
            assert_eq!(pos, prefix.len());
            self.counts[pos][perm_rank(&v)] += 1;
        } else if prefix.len() == self.depth {
            self.open += 1;
        } else {
            for w in 0..=u8::MAX {
                prefix.push(w);
                self.dfs(sched, prefix);
                prefix.pop();
            }
        }
    }

    /// Every permutation has the same count at every length m, and the
    /// probability mass adds up exactly: Σ_m n!·N_m·256^(D−m) + open = 256^D.
    fn check(&self) -> Vec<u64> {
        let mut per_m = Vec::new();
        let mut mass: u128 = self.open as u128;
        for (m, c) in self.counts.iter().enumerate() {
            let first = c[0];
            assert!(c.iter().all(|&x| x == first), "n={} m={m}: counts differ: {:?}", self.n, &c[..c.len().min(8)]);
            mass += c.iter().map(|&x| x as u128).sum::<u128>() << (8 * (self.depth - m));
            per_m.push(first);
        }
        assert_eq!(mass, 1u128 << (8 * self.depth));
        per_m
    }
}

#[test]
fn exhaustive_l8_small_n() {
    // n: (minimum words, depth explored). Depth m_min + 2 covers two
    // rejections, including a redraw that is itself rejected.
    for (n, depth) in [(0, 0), (1, 0), (2, 3), (3, 3), (4, 3), (5, 3), (6, 4)] {
        let e = Enum::run(n, &SCHEDULE_8, depth);
        let per_m = e.check();
        assert!(per_m.iter().any(|&c| c > 0) || n <= 1, "n={n}: no leaves");
    }
}

#[test]
fn exhaustive_l8_n7_n8() {
    // n = 7: 2 words minimum, depth 3 (one rejection anywhere).
    let e = Enum::run(7, &SCHEDULE_8, 3);
    let per_m = e.check();
    // 2 words: batches (7,6,5) b=210, t=46 and (4,3,2) b=24, t=16:
    // accepted words per tuple: (256−46)/210 = 1 and (256−16)/24 = 10.
    assert_eq!(per_m[2], 10);
    // n = 8: 3 words minimum ((8,7), (6,5,4), (3,2)), all 2^24 sequences.
    let e = Enum::run(8, &SCHEDULE_8, 3);
    let per_m = e.check();
    assert_eq!(per_m[3], ((256 - 32) / 56) * ((256 - 16) / 120) * ((256 - 4) / 6));
}

#[test]
fn exhaustive_l8_carried_bound() {
    // Batches of two down to 1: n = 5 → (5,4), (3,2); n = 6 → (6,5), (4,3), (2).
    let e = Enum::run(5, &SCHEDULE_8_K2, 4);
    e.check();
    let e = Enum::run(6, &SCHEDULE_8_K2, 3);
    e.check();
}

/// Negative control: the same enumeration detects bias when the rejection
/// step is disabled (bound 0 means `r_K < u` never holds, so no batch is
/// ever redrawn and t words per batch map to over-represented tuples). Release
/// only: debug builds reject the invalid schedule up front.
#[cfg(not(debug_assertions))]
#[test]
fn exhaustive_l8_detects_missing_rejection() {
    const NO_REJECT: Schedule<u8> = Schedule {
        stages: &[Stage { k: 1, stop: 16, u0: 0 }, Stage { k: 2, stop: 7, u0: 0 }, Stage { k: 3, stop: 5, u0: 0 }],
        tail_u: 0,
    };
    for n in [3, 6, 7] {
        let e = Enum::run(n, &NO_REJECT, 2);
        let m = e.counts.iter().position(|c| c.iter().any(|&x| x > 0)).unwrap();
        let c = &e.counts[m];
        assert!(c.iter().any(|&x| x != c[0]), "n={n}: bias not detected");
    }
}

/// n = 8 including one rejection (~8e8 shuffles; ~1 min in release).
#[test]
#[ignore]
fn exhaustive_l8_n8_depth4() {
    let e = Enum::run(8, &SCHEDULE_8, 4);
    e.check();
}

// ------------------------------------------ L = 64: Theorem 1 identity

/// Independent u128 reference: the batch dice are the mixed-radix digits of
/// ⌊b·w / 2^64⌋ in base (i, i−1, …), and the batch is accepted iff
/// b·w mod 2^64 ≥ 2^64 mod b (Lemire's criterion on the product).
fn reference_batch(i: usize, k: usize, w: u64) -> (Vec<usize>, bool) {
    let bs: Vec<u128> = (0..k).map(|j| (i - j) as u128).collect();
    let b: u128 = bs.iter().product();
    assert!(b <= 1 << 64);
    let p = b * w as u128; // < 2^128
    let mut a = p >> 64;
    let lo = p as u64 as u128;
    let t = (1u128 << 64) % b;
    let mut digits = vec![0usize; k];
    for j in (0..k).rev() {
        digits[j] = (a % bs[j]) as usize;
        a /= bs[j];
    }
    (digits, lo >= t)
}

fn check_roll64<const K: usize>(i: usize, rng: &mut SmallRng) {
    for trial in 0..2000 {
        let w = match trial {
            0 => 0,
            1 => u64::MAX,
            _ => rng.next_u64(),
        };
        // Redraws come from fresh random words; the reference replays them.
        let words: Vec<u64> = std::iter::once(w).chain((0..64).map(|_| rng.next_u64())).collect();
        let mut calls = 0;
        let mut src = || {
            calls += 1;
            words[calls - 1]
        };
        let (a, _) = roll::<u64, _, K>(i, u64::MAX, &mut src);
        let (want, used) = words
            .iter()
            .enumerate()
            .find_map(|(c, &x)| {
                let (d, ok) = reference_batch(i, K, x);
                ok.then_some((d, c + 1))
            })
            .unwrap();
        assert_eq!(calls, used, "i={i} K={K} w={w:#x}");
        assert_eq!(a.to_vec(), want, "i={i} K={K} w={w:#x}");
    }
}

#[test]
fn roll_matches_reference_l64() {
    let mut rng = SmallRng::seed_from_u64(7);
    for st in SCHEDULE_64.stages {
        // Batches at the top of the stage (largest products) and small ones.
        let upto = SCHEDULE_64
            .stages
            .iter()
            .take_while(|s| s.stop > st.stop)
            .last()
            .map_or(1usize << 40, |s| s.stop);
        for i in [upto, upto - 1, st.stop + 1, st.stop + st.k] {
            match st.k {
                1 => check_roll64::<1>(i, &mut rng),
                2 => check_roll64::<2>(i, &mut rng),
                3 => check_roll64::<3>(i, &mut rng),
                4 => check_roll64::<4>(i, &mut rng),
                5 => check_roll64::<5>(i, &mut rng),
                6 => check_roll64::<6>(i, &mut rng),
                _ => unreachable!(),
            }
        }
    }
    // Rejection is reachable at L = 64: w = 0 gives r_K = 0 < t for b = 6!.
    let (_, ok) = reference_batch(6, 5, 0);
    assert!(!ok);
}

// ------------------------------------------------- (2) chi-square, u64

fn chi2_perms(sched: &Schedule<u64>, n: usize, reps: usize, seed: u64) {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut counts = vec![0u64; fact(n)];
    let mut v: Vec<u8> = (0..n as u8).collect();
    for _ in 0..reps {
        v.iter_mut().enumerate().for_each(|(i, x)| *x = i as u8);
        shuffle_with(&mut v, sched, || rng.next_u64());
        counts[perm_rank(&v)] += 1;
    }
    let df = (counts.len() - 1) as f64;
    let x = chi2(&counts, reps as f64 / counts.len() as f64);
    assert!(x < chi2_crit(df, 5.0), "n={n}: chi2 {x} df {df}");
}

#[test]
fn chi2_all_permutations() {
    for (n, reps) in [(3, 60_000), (4, 240_000), (5, 1_200_000), (6, 1_440_000), (7, 2_016_000)] {
        chi2_perms(&SCHEDULE_64, n, reps, n as u64);
    }
    chi2_perms(&SCHEDULE_64_K2, 5, 1_200_000, 99);
    chi2_perms(&SCHEDULE_64_K1, 5, 1_200_000, 98);
}

/// Position histogram: element bucket × position bucket (100 × 100 cells),
/// over sizes that cross every stage boundary of `SCHEDULE_64` below 2^30.
fn chi2_positions<R: RngCore>(n: usize, reps: usize, rng: &mut R) {
    const B: usize = 100;
    let mut counts = vec![0u64; B * B];
    let mut v: Vec<u32> = (0..n as u32).collect();
    for _ in 0..reps {
        v.iter_mut().enumerate().for_each(|(i, x)| *x = i as u32);
        shuffle(&mut v, || rng.next_u64());
        for (pos, &e) in v.iter().enumerate() {
            counts[(e as usize * B / n) * B + pos * B / n] += 1;
        }
    }
    // With n divisible by B every cell has (n/B)^2 · reps / n expected.
    assert_eq!(n % B, 0);
    let exp = (n / B) as f64 * (n / B) as f64 * reps as f64 / n as f64;
    let x = chi2(&counts, exp);
    let df = ((B - 1) * (B - 1)) as f64;
    assert!(x < chi2_crit(df, 5.0), "n={n}: chi2 {x} df {df}");
}

#[test]
fn chi2_positions_large() {
    let mut s = SmallRng::seed_from_u64(1);
    let mut c = StdRng::seed_from_u64(2);
    chi2_positions(100, 100_000, &mut s);
    chi2_positions(1000, 10_000, &mut c);
    chi2_positions(20_000, 1000, &mut s);
    chi2_positions(600_000, 60, &mut c);
}

// ----------------------------------------- (3) determinism and edge cases

#[test]
fn same_rng_same_output() {
    for n in [0usize, 1, 2, 7, 100, 513, 2049, 16_385, 524_289] {
        let base: Vec<u64> = (0..n as u64).collect();
        let mut a = base.clone();
        let mut b = base.clone();
        let mut r1 = SmallRng::seed_from_u64(n as u64);
        let mut r2 = SmallRng::seed_from_u64(n as u64);
        shuffle(&mut a, || r1.next_u64());
        shuffle(&mut b, || r2.next_u64());
        assert_eq!(a, b);
        assert_eq!(r1.next_u64(), r2.next_u64(), "same number of words consumed");
        let mut c = base.clone();
        let mut r3 = StdRng::seed_from_u64(n as u64);
        let mut r4 = StdRng::seed_from_u64(n as u64);
        shuffle(&mut c, || r3.next_u64());
        let mut d = base.clone();
        shuffle(&mut d, || r4.next_u64());
        assert_eq!(c, d);
        let mut sorted = c.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, base, "is a permutation");
    }
}

/// The swaps are exactly Durstenfeld's: replaying the dice the shuffle drew
/// (recovered from the words via the reference) through textbook
/// Fisher–Yates gives the same permutation.
#[test]
fn equals_textbook_durstenfeld_on_same_dice() {
    let mut rng = SmallRng::seed_from_u64(3);
    for n in [2usize, 3, 6, 7, 30, 600, 3000] {
        let words: Vec<u64> = (0..4 * n + 16).map(|_| rng.next_u64()).collect();
        let mut v: Vec<usize> = (0..n).collect();
        let mut it = words.iter();
        shuffle(&mut v, || *it.next().unwrap());
        // Replay: same schedule walk, dice from `reference_batch`.
        let mut want: Vec<usize> = (0..n).collect();
        let mut it = words.iter();
        let mut i = n;
        let mut batches: Vec<usize> = Vec::new();
        for st in SCHEDULE_64.stages {
            while i > st.stop {
                batches.push(st.k);
                i -= st.k;
            }
        }
        if i > 1 {
            batches.push(i - 1);
        }
        let mut i = n;
        for k in batches {
            let dice = loop {
                let (d, ok) = reference_batch(i, k, *it.next().unwrap());
                if ok {
                    break d;
                }
            };
            for (j, &a) in dice.iter().enumerate() {
                want.swap(i - 1 - j, a);
            }
            i -= k;
        }
        assert_eq!(v, want, "n={n}");
    }
}

#[test]
fn element_types() {
    let mut rng = StdRng::seed_from_u64(5);
    let mut z = vec![(); 1000];
    shuffle(&mut z, || rng.next_u64());
    let mut big: Vec<[u8; 32]> = (0..1000u32).map(|i| [i as u8; 32]).collect();
    for (i, x) in big.iter_mut().enumerate() {
        x[..4].copy_from_slice(&(i as u32).to_le_bytes());
    }
    shuffle(&mut big, || rng.next_u64());
    let mut ids: Vec<u32> = big.iter().map(|x| u32::from_le_bytes(x[..4].try_into().unwrap())).collect();
    ids.sort_unstable();
    assert!(ids.iter().enumerate().all(|(i, &x)| x as usize == i));
    let mut s: Vec<String> = (0..100).map(|i| i.to_string()).collect();
    shuffle(&mut s, || rng.random());
    s.sort_by_key(|x| x.parse::<u32>().unwrap());
    assert!(s.iter().enumerate().all(|(i, x)| *x == i.to_string()));
}

#[test]
fn u32_words_work_too() {
    // The same generic code with 32-bit words (schedule: one die per word).
    const S32: Schedule<u32> = Schedule {
        stages: &[Stage { k: 1, stop: 1 << 12, u0: u32::MAX }, Stage { k: 2, stop: 2, u0: 1 << 24 }],
        tail_u: 2,
    };
    assert_eq!(S32.validate(), Ok(()));
    let mut rng = SmallRng::seed_from_u64(11);
    let mut counts: HashMap<usize, u64> = HashMap::new();
    for _ in 0..240_000 {
        let mut v = [0u8, 1, 2, 3];
        shuffle_with(&mut v, &S32, || rng.next_u32());
        *counts.entry(perm_rank(&v)).or_default() += 1;
    }
    let c: Vec<u64> = (0..24).map(|r| counts.get(&r).copied().unwrap_or(0)).collect();
    assert!(chi2(&c, 10_000.0) < chi2_crit(23.0, 5.0));
}
