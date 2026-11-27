//! Distribution-adaptive front ends shared by both sorts (all in place):
//!
//! - [`heavy`]: a spread sample finds keys covering most of the input
//!   (few distinct values, Zipf heads). One pass counts those keys through a
//!   collision-free multiplicative hash table and compacts the others to the
//!   front; the remainder is sorted by the caller's sort; a backward merge
//!   then writes the heavy runs between the sorted remainder keys.
//! - [`counting`]: counting sort for dense ranges (`max - min` small).

use super::RadixKey;

/// Keys sampled to look for heavy keys (fewer for short inputs: n / 16).
const SAMPLE: usize = 256;
/// A value is heavy if it fills at least 1/64 of the sample (>= 1.6%),
/// and at least two sample slots.
const HEAVY_SHARE: usize = 64;
/// Most heavy keys tracked (indices fit below `LIGHT`).
const MAX_HEAVY: usize = 64;
/// The heavy path runs when heavy keys cover at least this share of the
/// sample (in 1/256): the counting pass then saves more than it costs.
const MIN_COVER: usize = 128;
/// Below this length the sample says too little.
pub const HEAVY_MIN_LEN: usize = 512;
/// Below this length skewed (not few-valued) inputs go to `sort_unstable`.
pub const SKEW_MAX: usize = 2048;

/// Whether 8 spread keys of `v` (len >= 8) contain an equal pair: a cheap
/// duplicate test for inputs too short for the full sample.
fn repeats<T: RadixKey>(v: &[T]) -> bool {
    let n = v.len();
    let s: [T; 8] = std::array::from_fn(|i| v[i * n / 8 + n / 16]);
    let mut eq = false;
    for i in 0..8 {
        for j in i + 1..8 {
            eq |= s[i] == s[j];
        }
    }
    eq
}

/// `i`-th spread sample position in `0..n` (golden-ratio sequence: resonates
/// with no period of the data).
#[inline]
fn spread(i: usize, n: usize) -> usize {
    ((((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) * n as u64) >> 32) as usize
}

/// Index of light keys in the counter lanes.
const LIGHT: u8 = u8::MAX;

/// Collision-free multiplicative hash of the heavy keys into `16 * k`
/// (power of two, >= 64) slots: about k / 32 expected collisions per
/// multiplier, so the first few tries succeed.
struct Table<T> {
    keys: Vec<T>,
    idx: Vec<u8>,
    mul: u64,
    shift: u32,
}

impl<T: RadixKey> Table<T> {
    fn build(heavy: &[T]) -> Option<Self> {
        let bits = (heavy.len() * 16).next_power_of_two().max(64).trailing_zeros();
        let shift = 64 - bits;
        let mut used = vec![0u64; (1usize << bits).div_ceil(64)];
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..64 {
            // xorshift for the next odd multiplier.
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let mul = seed | 1;
            // Collision check on a bitmap before building the table.
            used.fill(0);
            let mut ok = true;
            for &k in heavy {
                let h = (k.wide().wrapping_mul(mul) >> shift) as usize;
                let (w, b) = (h / 64, 1u64 << (h % 64));
                if used[w] & b != 0 {
                    ok = false;
                    break;
                }
                used[w] |= b;
            }
            if !ok {
                continue;
            }
            // Empty slots hold heavy[0]: it hashes to its own (other) slot, so
            // no key ever matches an empty slot.
            let mut t = Self { keys: vec![heavy[0]; 1 << bits], idx: vec![LIGHT; 1 << bits], mul, shift };
            for (i, &k) in heavy.iter().enumerate() {
                let h = t.slot(k);
                t.keys[h] = k;
                t.idx[h] = i as u8;
            }
            return Some(t);
        }
        None
    }

    #[inline(always)]
    fn slot(&self, k: T) -> usize {
        (k.wide().wrapping_mul(self.mul) >> self.shift) as usize
    }

    /// Heavy index of `k`, or `LIGHT`. `BRANCHLESS`: a mask instead of a
    /// branch (light keys mispredict a branch; all-heavy inputs predict it).
    #[inline(always)]
    fn index<const BRANCHLESS: bool>(&self, k: T) -> u8 {
        let h = self.slot(k);
        if BRANCHLESS {
            // Match: idx | 0; mismatch: idx | 0xFF == LIGHT.
            self.idx[h] | ((self.keys[h] == k) as u8).wrapping_sub(1)
        } else if self.keys[h] == k {
            self.idx[h]
        } else {
            LIGHT
        }
    }
}

/// Heavy keys of a spread sample, ascending, if they cover at least
/// `MIN_COVER / 256` of it.
fn heavy_keys<T: RadixKey>(v: &[T]) -> Option<(Vec<T>, bool)> {
    let n = v.len();
    let size = (n / 16).clamp(32, SAMPLE);
    let hits = (size / HEAVY_SHARE).max(2);
    let mut buf = [v[0]; SAMPLE];
    let s = &mut buf[..size];
    for (i, x) in s.iter_mut().enumerate() {
        *x = v[spread(i, n)];
    }
    s.sort_unstable();
    // Runs of equal sampled values, as (value, count).
    let runs = || s.chunk_by(|a, b| a == b).map(|r| (r[0], r.len()));
    // Few distinct values: take them all, singletons included, and expect no
    // light keys when the singletons (Good-Turing estimate of the unseen
    // mass) are at most 1/16 of the sample.
    let (distinct, singles) = runs().fold((0, 0), |(d, s1), (_, c)| (d + 1, s1 + (c == 1) as usize));
    if distinct <= MAX_HEAVY && singles * 16 <= size {
        return Some((runs().map(|r| r.0).collect(), true));
    }
    let mut heavy = Vec::new();
    let mut cover = 0;
    for (x, c) in runs() {
        if c >= hits && heavy.len() < MAX_HEAVY {
            heavy.push(x);
            cover += c;
        }
    }
    (cover * 256 >= MIN_COVER * size).then_some((heavy, cover == size))
}

/// Counts heavy keys per index (four lanes, so runs of one heavy key do not
/// serialize on a counter) and, if `COMPACT`, moves light keys to the front;
/// returns the light count and the lanes.
fn count_compact<T: RadixKey, const BRANCHLESS: bool, const COMPACT: bool>(
    v: &mut [T],
    tab: &Table<T>,
) -> (usize, [[u32; 256]; 4]) {
    let n = v.len();
    let mut cnt = [[0u32; 256]; 4];
    let mut w = 0;
    let mut p = 0;
    while p + 4 <= n {
        // Loads and lookups first, then counts and compaction stores, so the
        // four keys proceed in parallel.
        let x = [v[p], v[p + 1], v[p + 2], v[p + 3]];
        let i = x.map(|x| tab.index::<BRANCHLESS>(x));
        for lane in 0..4 {
            cnt[lane][i[lane] as usize] += 1;
        }
        if COMPACT {
            // Branchless compaction of light keys (w <= p).
            for lane in 0..4 {
                v[w] = x[lane];
                w += (i[lane] == LIGHT) as usize;
            }
        }
        p += 4;
    }
    for p in p..n {
        let x = v[p];
        let i = tab.index::<BRANCHLESS>(x);
        cnt[0][i as usize] += 1;
        if COMPACT {
            v[w] = x;
            w += (i == LIGHT) as usize;
        }
    }
    if !COMPACT {
        w = cnt.iter().map(|c| c[LIGHT as usize] as usize).sum();
    }
    (w, cnt)
}

/// Heavy-key path. Returns `false` (input untouched) if the sample shows no
/// heavy keys; otherwise sorts `v`, calling `rest` on the light keys.
///
/// Short skewed inputs go to `sort_unstable` (ipnsort's equal-key
/// partitioning beats both the counting setup and a radix sort whose digits
/// the outliers stretch): below `HEAVY_MIN_LEN` when 8 spread keys repeat,
/// below `SKEW_MAX` when the sample shows repeats but not few values.
pub fn heavy<T: RadixKey>(v: &mut [T], rest: impl FnOnce(&mut [T])) -> bool {
    let n = v.len();
    let skew = |v: &mut [T]| {
        v.sort_unstable();
        true
    };
    if n < HEAVY_MIN_LEN {
        return repeats(v) && skew(v);
    }
    // Counter lanes are u32.
    if n > u32::MAX as usize {
        return false;
    }
    let (hk, all_heavy) = match heavy_keys(v) {
        Some((_, false)) if n < SKEW_MAX => return skew(v),
        Some(h) => h,
        None => return n < SKEW_MAX && repeats(v) && skew(v),
    };
    let Some(tab) = Table::build(&hk) else { return false };
    let k = hk.len();
    // All sampled keys heavy: count only (predictable branch, no stores);
    // redo with compaction if a light key shows up after all.
    let mut pass = None;
    if all_heavy {
        let (light, cnt) = count_compact::<T, false, false>(v, &tab);
        if light == 0 {
            pass = Some((0, cnt));
        }
    }
    let (w, cnt) = match pass {
        Some(p) => p,
        None => count_compact::<T, true, true>(v, &tab),
    };
    let counts: Vec<usize> = (0..k).map(|i| (cnt[0][i] + cnt[1][i] + cnt[2][i] + cnt[3][i]) as usize).collect();
    rest(&mut v[..w]);
    // Backward merge: write position stays >= the remainder read position.
    let mut r = w;
    let mut out = n;
    for (i, &key) in hk.iter().enumerate().rev() {
        while r > 0 && v[r - 1] > key {
            out -= 1;
            r -= 1;
            v[out] = v[r];
        }
        let c = counts[i];
        v[out - c..out].fill(key);
        out -= c;
    }
    debug_assert_eq!(out, r);
    true
}

/// Ranges up to this many values count in four lanes.
const LANED_RANGE: usize = 1 << 12;

/// Counting sort when `max - min < limit` (counters: `limit` words).
/// Returns `false` (input untouched) otherwise.
pub fn counting<T: RadixKey>(v: &mut [T], min: u64, max: u64, limit: usize) -> bool {
    let range = max - min;
    if range >= limit as u64 {
        return false;
    }
    if v.len() > u32::MAX as usize {
        return false;
    }
    let r = range as usize + 1;
    let mut c = vec![0u32; r];
    if r <= LANED_RANGE {
        // Four counter lanes: runs of one key do not serialize on a counter.
        let mut l = vec![0u32; 4 * r];
        let (l0, rest) = l.split_at_mut(r);
        let (l1, rest) = rest.split_at_mut(r);
        let (l2, l3) = rest.split_at_mut(r);
        let (q, q_rest) = v.as_chunks::<4>();
        for x in q {
            l0[(x[0].wide() - min) as usize] += 1;
            l1[(x[1].wide() - min) as usize] += 1;
            l2[(x[2].wide() - min) as usize] += 1;
            l3[(x[3].wide() - min) as usize] += 1;
        }
        for &x in q_rest {
            l0[(x.wide() - min) as usize] += 1;
        }
        for (i, o) in c.iter_mut().enumerate() {
            *o = l0[i] + l1[i] + l2[i] + l3[i];
        }
    } else {
        for &x in v.iter() {
            c[(x.wide() - min) as usize] += 1;
        }
    }
    let mut out = 0;
    for (d, &k) in c.iter().enumerate() {
        let k = k as usize;
        if k != 0 {
            fill_run(v, out, k, T::from_wide(min + d as u64));
            out += k;
        }
    }
    true
}

/// Writes `c` copies of `x` from `start`. Short runs use whole 16-key block
/// stores (no length-dependent loop); the copies past the run are
/// overwritten by the following runs, which are written later in order.
#[inline(always)]
fn fill_run<T: Copy>(v: &mut [T], start: usize, c: usize, x: T) {
    let end = start + c;
    if c <= 64 && end + 16 <= v.len() {
        let block = [x; 16];
        let mut p = start;
        while p < end {
            v[p..p + 16].copy_from_slice(&block);
            p += 16;
        }
    } else {
        v[start..end].fill(x);
    }
}
