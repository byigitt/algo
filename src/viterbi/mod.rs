//! Viterbi decoding (Viterbi 1967) for dense discrete-emission HMMs in log space, as a
//! drop-in for `bio::stats::hmm::viterbi` with `bio::stats::hmm::discrete_emission::Model`.
//!
//! Both entry points return the same path and the bit-identical score that bio returns, for
//! every input bio accepts without panicking:
//!
//! - Arithmetic order is bio's: `init[s] + emit[s][o0]`, then `(prev[a] + trans[a][j]) + emit[j][o]`.
//! - Predecessor choice is bio's `Iterator::max_by` fold: a state whose previous score is `-inf`
//!   ("zero" in bio) loses to every live state, even one whose sum `prev + trans` is `-inf`;
//!   among live states the largest sum wins and ties go to the later index; if no state is live
//!   the predecessor is `N - 1`.
//! - The final state is bio's `max_by_key(OrderedFloat)`: largest score, ties to the later index.
//! - `T = 0` gives `(vec![], -inf)`.
//!
//! [`viterbi`] keeps two score rows and a `T × N` predecessor table of the narrowest integer
//! type that holds `N` states (`u8`, `u16`, `u32`) instead of bio's two `T × N` tables of 8-byte
//! values. [`viterbi_checkpointed`] keeps one score row every `S` steps and recomputes one segment
//! at a time during the traceback: `O(N·T/S + N·S + T)` memory, two forward passes.

#[cfg(test)]
mod tests;

/// Dense HMM in log space: `trans[a * n + b] = ln P(b | a)`, `emit[s * m + o] = ln P(o | s)`,
/// `init[s] = ln P(s)` (the layout of bio's `discrete_emission::Model`).
pub struct Hmm {
    n: usize,
    m: usize,
    /// `n × n`, row = source state.
    trans: Vec<f64>,
    /// `m × n`, row = observation symbol: the emission column a step reads is contiguous.
    emit_by_obs: Vec<f64>,
    init: Vec<f64>,
}

impl Hmm {
    /// Builds a model from log-probabilities. Panics on inconsistent lengths, `n == 0`,
    /// `n > u32::MAX`, or any `NaN` / `+inf` value (with those bio either panics or
    /// produces `NaN` scores, so they are outside the drop-in contract).
    pub fn new(n: usize, m: usize, trans: &[f64], emit: &[f64], init: &[f64]) -> Self {
        assert!(n >= 1 && n <= u32::MAX as usize, "need 1 <= n <= u32::MAX states");
        assert_eq!(trans.len(), n * n, "trans must be n × n");
        assert_eq!(emit.len(), n * m, "emit must be n × m");
        assert_eq!(init.len(), n, "init must have n entries");
        let ok = |x: &f64| !x.is_nan() && *x != f64::INFINITY;
        assert!(
            trans.iter().all(ok) && emit.iter().all(ok) && init.iter().all(ok),
            "log-probabilities must not be NaN or +inf"
        );
        let mut emit_by_obs = vec![0.0; m * n];
        for s in 0..n {
            for o in 0..m {
                emit_by_obs[o * n + s] = emit[s * m + o];
            }
        }
        Self { n, m, trans: trans.to_vec(), emit_by_obs, init: init.to_vec() }
    }

    pub fn num_states(&self) -> usize {
        self.n
    }

    pub fn num_symbols(&self) -> usize {
        self.m
    }

    #[inline]
    fn emit_row(&self, o: usize) -> &[f64] {
        assert!(o < self.m, "observation symbol out of range");
        &self.emit_by_obs[o * self.n..(o + 1) * self.n]
    }
}

/// Predecessor storage: the narrowest unsigned integer that holds a state index.
trait Pred: Copy + Default {
    fn from_index(i: usize) -> Self;
    fn index(self) -> usize;
}

macro_rules! pred_impl {
    ($($t:ty),*) => {$(
        impl Pred for $t {
            #[inline(always)]
            fn from_index(i: usize) -> Self {
                i as $t
            }
            #[inline(always)]
            fn index(self) -> usize {
                self as usize
            }
        }
    )*};
}
pred_impl!(u8, u16, u32);

/// Bytes per predecessor entry for `n` states.
pub fn pred_width(n: usize) -> usize {
    if n <= 1 << 8 {
        1
    } else if n <= 1 << 16 {
        2
    } else {
        4
    }
}

/// Row 0: `init[s] + emit[s][o0]`.
#[inline]
fn first_row(hmm: &Hmm, o: usize, row: &mut [f64]) {
    let e = hmm.emit_row(o);
    for ((r, &i), &e) in row.iter_mut().zip(&hmm.init).zip(e) {
        *r = i + e;
    }
}

/// One Viterbi step `prev -> cur` for observation `o`; with `TRACK`, writes each state's
/// predecessor into `pred` (via the `n`-entry scratch `best`).
///
/// Loop order is source-outer: each live source state `a` updates the running best of every
/// target `j` with `s >= best[j]` ("later index wins ties"). Sources with `prev[a] == -inf` are
/// skipped; `best` starts at `(-inf, n - 1)`. This reproduces bio's fold exactly:
/// - some live sum `> -inf`: the last maximal live sum wins (dead sources could only tie at
///   `-inf`, never at the maximum);
/// - all live sums `-inf`: every live source passes `-inf >= -inf`, so the last live one wins,
///   as in bio where a live state beats a dead one regardless of its sum;
/// - no live source: `(-inf, n - 1)`, and bio's value `-inf + trans + emit` is `-inf` too.
///
/// The stored best value is the winner's own sum, so `cur[j] = sum + emit` matches bio's
/// `(prev + trans) + emit` bit for bit.
#[inline(always)]
fn step<P: Pred, const TRACK: bool>(
    hmm: &Hmm,
    o: usize,
    prev: &[f64],
    cur: &mut [f64],
    best: &mut [u64],
    pred: &mut [P],
) {
    let n = hmm.n;
    let cur = &mut cur[..n];
    let best = &mut best[..n];
    cur.fill(f64::NEG_INFINITY);
    if TRACK {
        best.fill((n - 1) as u64);
    }
    for (a, &p) in prev[..n].iter().enumerate() {
        if p == f64::NEG_INFINITY {
            continue;
        }
        let row = &hmm.trans[a * n..(a + 1) * n];
        if TRACK {
            let a = a as u64;
            for ((c, b), &t) in cur.iter_mut().zip(best.iter_mut()).zip(row) {
                let s = p + t;
                let take = s >= *c;
                *c = if take { s } else { *c };
                *b = if take { a } else { *b };
            }
        } else {
            for (c, &t) in cur.iter_mut().zip(row) {
                let s = p + t;
                *c = if s >= *c { s } else { *c };
            }
        }
    }
    for (c, &e) in cur.iter_mut().zip(hmm.emit_row(o)) {
        *c += e;
    }
    if TRACK {
        for (d, &b) in pred[..n].iter_mut().zip(best.iter()) {
            *d = P::from_index(b as usize);
        }
    }
}

/// bio's `max_by_key(OrderedFloat)`: largest score, ties to the later index.
#[inline]
fn final_state(row: &[f64]) -> (usize, f64) {
    let mut best = (0, row[0]);
    for (s, &v) in row.iter().enumerate().skip(1) {
        if v >= best.1 {
            best = (s, v);
        }
    }
    best
}

/// Viterbi path and its log-probability; same result as `bio::stats::hmm::viterbi`.
///
/// Memory: two score rows, an `n`-entry scratch, `(T − 1) × n` predecessors of
/// [`pred_width`]`(n)` bytes, and the `T`-entry path.
pub fn viterbi(hmm: &Hmm, obs: &[usize]) -> (Vec<usize>, f64) {
    match pred_width(hmm.n) {
        1 => full::<u8>(hmm, obs),
        2 => full::<u16>(hmm, obs),
        _ => full::<u32>(hmm, obs),
    }
}

fn full<P: Pred>(hmm: &Hmm, obs: &[usize]) -> (Vec<usize>, f64) {
    let (n, t_len) = (hmm.n, obs.len());
    if t_len == 0 {
        return (Vec::new(), f64::NEG_INFINITY);
    }
    let mut pred = vec![P::default(); (t_len - 1) * n];
    let mut prev = vec![0.0; n];
    let mut cur = vec![0.0; n];
    let mut best = vec![0u64; n];
    first_row(hmm, obs[0], &mut prev);
    for (t, &o) in obs.iter().enumerate().skip(1) {
        step::<P, true>(hmm, o, &prev, &mut cur, &mut best, &mut pred[(t - 1) * n..t * n]);
        std::mem::swap(&mut prev, &mut cur);
    }
    let (mut s, score) = final_state(&prev);
    let mut path = vec![0usize; t_len];
    path[t_len - 1] = s;
    for t in (1..t_len).rev() {
        s = pred[(t - 1) * n + s].index();
        path[t - 1] = s;
    }
    (path, score)
}

/// Segment length minimising `8·n·⌈T/S⌉` checkpoint bytes plus `w·n·S` predecessor bytes:
/// `S = ⌈√(8T / w)⌉`.
pub fn default_segment(n: usize, t_len: usize) -> usize {
    let w = pred_width(n) as f64;
    ((8.0 * t_len as f64 / w).sqrt().ceil() as usize).max(1)
}

/// [`viterbi`] in `O(n·(T/S + S) + T)` memory with `S =` [`default_segment`]: same path and
/// bit-identical score, about twice the forward work.
pub fn viterbi_checkpointed(hmm: &Hmm, obs: &[usize]) -> (Vec<usize>, f64) {
    viterbi_checkpointed_with(hmm, obs, default_segment(hmm.n, obs.len()))
}

/// [`viterbi_checkpointed`] with an explicit segment length `seg >= 1` (score row kept every
/// `seg` steps; `seg` predecessor rows live at a time).
pub fn viterbi_checkpointed_with(hmm: &Hmm, obs: &[usize], seg: usize) -> (Vec<usize>, f64) {
    assert!(seg >= 1, "segment length must be at least 1");
    match pred_width(hmm.n) {
        1 => checkpointed::<u8>(hmm, obs, seg),
        2 => checkpointed::<u16>(hmm, obs, seg),
        _ => checkpointed::<u32>(hmm, obs, seg),
    }
}

fn checkpointed<P: Pred>(hmm: &Hmm, obs: &[usize], seg: usize) -> (Vec<usize>, f64) {
    let (n, t_len) = (hmm.n, obs.len());
    if t_len == 0 {
        return (Vec::new(), f64::NEG_INFINITY);
    }
    let seg = seg.min(t_len);
    // Checkpoint k is the score row at t = k·seg.
    let n_ck = t_len.div_ceil(seg);
    let mut ck = vec![0.0; n_ck * n];
    let mut prev = vec![0.0; n];
    let mut cur = vec![0.0; n];
    let mut best = vec![0u64; n];
    first_row(hmm, obs[0], &mut prev);
    ck[..n].copy_from_slice(&prev);
    // Pass 1: scores only; `best`/`pred` are untouched when `TRACK` is false.
    for (t, &o) in obs.iter().enumerate().skip(1) {
        step::<P, false>(hmm, o, &prev, &mut cur, &mut best, &mut []);
        std::mem::swap(&mut prev, &mut cur);
        if t % seg == 0 {
            ck[(t / seg) * n..(t / seg + 1) * n].copy_from_slice(&prev);
        }
    }
    let (s, score) = final_state(&prev);
    let mut path = vec![0usize; t_len];
    path[t_len - 1] = s;
    // Pass 2: segment k recomputes the predecessors of t in (t0, min(t0 + seg, T − 1)] from
    // checkpoint k (the same `step`, so the same bits), then walks them back.
    let mut seg_pred = vec![P::default(); seg * n];
    for k in (0..n_ck).rev() {
        let t0 = k * seg;
        let t_end = (t0 + seg).min(t_len - 1);
        if t_end <= t0 {
            continue;
        }
        prev.copy_from_slice(&ck[k * n..(k + 1) * n]);
        for (rows, &o) in seg_pred.chunks_exact_mut(n).zip(&obs[t0 + 1..=t_end]) {
            step::<P, true>(hmm, o, &prev, &mut cur, &mut best, rows);
            std::mem::swap(&mut prev, &mut cur);
        }
        let mut s = path[t_end];
        for t in (t0 + 1..=t_end).rev() {
            s = seg_pred[(t - t0 - 1) * n + s].index();
            path[t - 1] = s;
        }
    }
    (path, score)
}
