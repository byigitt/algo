# Output-sensitive edit distance: Landau–Vishkin with LCE oracles

Module `src/lcedit/`, sweep `examples/lcedit_sweep.rs`. Exact unit-cost Levenshtein distance
of byte strings `a` (length `n`) and `b` (length `m`) when the distance `d` is small.

## Theorems

| Algorithm | Bound | Source |
|---|---|---|
| Wagner–Fischer DP | `Θ(nm)` cells | Wagner & Fischer, JACM 1974 |
| Ukkonen band (only diagonals `\|j−i\| ≤ k`) | `O(nk)` cells, exact when `d ≤ k`; `O(nd)` with doubling `k` | Ukkonen, *Inf. Control* 64, 1985 |
| Myers bit vectors, Hyyrö blocks | `O(n⌈m/W⌉)` words (`W = 64`); banded `O(n⌈d/W⌉)` | Myers, JACM 46(3) 1999; Hyyrö, *Nordic J. Comput.* 2003 |
| Diagonal transition + LCE | `O(d²)` LCE queries; `O(n + d²)` with an `O(1)` LCE oracle built in `O(n)` | Ukkonen 1985; Myers, *Algorithmica* 1 1986; Landau & Vishkin, *J. Algorithms* 10(2) 1989 |
| Diagonal transition, no index (greedy slide) | `O((n+m)·d)` worst case; expected `O(n + d²)` for random strings | Myers 1986 |
| LCE oracle: suffix array + LCP + RMQ | `O(n)` build (SA-IS + Kasai + RMQ), `O(1)` query | Nong, Zhang & Chan, DCC 2009; Kasai et al., CPM 2001 |
| LCE oracle: Karp–Rabin + exponential search | `O(n)` build, `O(log ℓ)` query, Monte Carlo | Karp & Rabin 1987; both oracles evaluated (in parallel) by Ding, Dong, Gu, Liu & Sun, [arXiv 2306.17461](https://arxiv.org/abs/2306.17461) |
| Optimal LCE on packed strings | `O(n / log_σ n)` build, `O(1)` query ⇒ edit distance `O(n/log_σ n + d²)` | Kempa & Kociumaka, STOC 2019 (string synchronizing sets) |
| Lower bound | no `O(n^{2−ε})` for `d = Θ(n)` under SETH, so the `d²` term cannot be improved to `d^{2−ε}` | Backurs & Indyk, STOC 2015 |

## Implementation

- `landau_vishkin(n, m, &mut impl Lce, max, &mut stats)`: for `e = 0, 1, …` it keeps
  `L_e[δ]` = furthest row on diagonal `δ = j − i` reachable with `e` edits:
  `L_e[δ] = slide(max(L_{e−1}[δ] + 1, L_{e−1}[δ+1] + 1, L_{e−1}[δ−1]))`, clamped to the end of
  the diagonal, for `δ ∈ [−e, e] ∩ [−n, m]`. It stops at the first `e` with `L_e[m−n] = n`.
  This is incremental in `e`, so it needs no doubling on `k`: an unbounded run costs
  `Σ_{e≤d}(2e+1) = (d+1)²` LCE calls. The sweep confirms `calls = (d+1)²` exactly on random
  input at every point (fewer on the adversarial input, where diagonals hit their ends).
  The row arrays grow by doubling, so memory is `O(d)`, not `O(max(n, m))`.
- Oracles (`src/lcedit/lce.rs`, `sa.rs`), each with a counter in its own cost unit:
  - `DirectLce`: byte compare, `1 + ℓ` steps.
  - `WordLce`: 8-byte `u64` xor + `ctz`, `1 + ⌊ℓ/8⌋` words.
  - `KarpRabinLce`: prefix hashes mod `2^61 − 1`, base from a seed, exponential then binary
    search, `O(log ℓ)` hash compares; one char compare first, so mismatching calls cost one step.
  - `SaLce`: SA-IS (AtCoder formulation) of `a · # · b` over `u32` symbols (`#` = 0 occurs once,
    so no common prefix of an `a`-suffix and a `b`-suffix crosses it), Kasai LCP, RMQ with a sparse
    table over 32-wide block minima plus a 32-bit in-block min-stack mask per position (query:
    two masked `ctz` loads plus two table loads). Build `O(n)`, query `O(1)`, ≈ 5 `u32` per char
    during build, 2 per char after (`rank` + `lcp`, plus masks).
  - `HybridLce`: `WordLce` until the slide words (words beyond the first per query) exceed
    `128 · (n + m)`, then builds `SaLce` and answers the remaining queries from it (see
    "Possible new bound").
- Baselines: `band_dp` (Ukkonen band, in-place diagonal array, cells counted),
  `band_dp_doubling` (`k = max(|n−m|, 1), 2k, …`), `myers_full` (Hyyrö blocks over the full
  column, `⌈m/64⌉` words per text char, counted), and the engineered `crate::edit::levenshtein`
  (prefix/suffix strip, Myers ≤ 64, Hyyrö blocks in a doubling Ukkonen band; time only, since its
  internals are another module's).

Correctness (`cargo test --release --lib -- lcedit::`, 8 tests): all 9 distance routines
(4 LV oracles, hybrid with default and with a 3-word budget that forces the switch, band DP,
full Myers, `edit::levenshtein`) equal a Wagner–Fischer reference on 3000 random pairs of length
0–40 over σ ∈ {2, 4, 26, 255} (half unrelated, half ≤ 5 edits apart), 60 pairs of length
100–1500 with up to 80 edits, periodic strings (period 1–4), and edge cases: both empty, one
empty, `k = 0`, `d = max(n, m)`, unequal lengths, bytes 0/255. Bounded variants
(`landau_vishkin(.., Some(k))`, `band_dp`) return `None` exactly when `d > k`. Every oracle agrees
with `DirectLce` on all `(i, j)` pairs (step 7) including the unary string. SA-IS equals a naive
sort and the LCP equals direct comparison on 300 random strings; RMQ equals a scan. The sweep
asserts that all algorithms agree at every point (they did: no Karp–Rabin error observed).

Karp–Rabin error: an equality test of two different strings of length `L` passes with
probability `≤ (L−1)/p`, `p = 2^61 − 1` (the difference polynomial has at most `L − 1` roots).
The largest run (n = 1e7, d = 1e4) makes `1.4·10⁸` tests of length `≤ 10⁷`, so a union bound
gives error probability `≤ 1.4e8 · 1e7 / 2.3e18 ≈ 6·10⁻⁴` for the whole run (`6·10⁻⁵` at n = 1e6).

## Sweeps

Input: `a` uniform over `ACGT` (σ = 4), `b` = `a` with `k` edits at distinct random positions,
each a substitution (to a different base), deletion or insertion (uniform). `d` is the true
distance (always ≤ k). The adversarial input uses `a = "AAAA…"` with the same edits: every
diagonal then has long runs. Times are medians of 3 runs on the shared M4 (other agents were
benchmarking at the same time; SA build time at n = 1e6 varied 140–870 ms between runs).
Count columns are exact. `LV-hybrid` does the same work as `LV-word` whenever it does not switch,
so their difference measures bookkeeping plus noise (5–50 % at large d).

### n sweep, k = 10

| n | d | LV-SA | LV-KR | LV-word | LV-hybrid | LV-byte | edit (banded Myers) | band DP | Myers full |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 10 | 127 µs | 14.2 µs | 959 ns | 1 µs | 1.42 µs | 4.92 µs | 243 µs | 57.7 µs |
| 3e3 | 10 | 257 µs | 40 µs | 1.25 µs | 1.21 µs | 2.46 µs | 11.5 µs | 729 µs | 575 µs |
| 1e4 | 10 | 947 µs | 129 µs | 1.71 µs | 1.92 µs | 5.17 µs | 40.9 µs | 1.65 ms | 6.84 ms |
| 3e4 | 10 | 3.19 ms | 383 µs | 3.79 µs | 3.71 µs | 13 µs | 134 µs | 7.53 ms | 61.1 ms |
| 1e5 | 10 | 11.4 ms | 1.27 ms | 9.58 µs | 9.46 µs | 40.3 µs | 577 µs | 16.8 ms | 722 ms |
| 3e5 | 10 | 40.3 ms | 4.13 ms | 26.4 µs | 26.4 µs | 119 µs | 1.16 ms | 81.1 ms | 6.85 s |
| 1e6 | 10 | 175 ms | 14.5 ms | 133 µs | 134 µs | 521 µs | 7.14 ms | 315 ms | 73.4 s |
| 3e6 | 10 | 643 ms | 42.5 ms | 282 µs | 281 µs | 1.3 ms | 21.1 ms | 952 ms | — |
| 1e7 | 10 | 3.31 s | 151 ms | 942 µs | 948 µs | 4.87 ms | 83.1 ms | 2.85 s | — |

| n | SA build | KR build | LCE calls | slide S | word steps | KR hash cmps | band cells | Myers full words |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e3 | 125 µs | 12.6 µs | 121 | 1020 | 239 | 253 | 6.36e4 | 1.6e4 |
| 1e4 | 944 µs | 127 µs | 121 | 1e4 | 1366 | 352 | 4.5e5 | 1.57e6 |
| 1e5 | 11.4 ms | 1.26 ms | 121 | 1e5 | 1.26e4 | 431 | 4.5e6 | 1.56e8 |
| 1e6 | 175 ms | 14.4 ms | 121 | 1e6 | 1.25e5 | 501 | 6.4e7 | 1.56e10 |
| 1e7 | 3.31 s | 151 ms | 121 | 1e7 | 1.25e6 | 560 | 6.4e8 | — |

Log-log slopes vs n (fit over n ≥ 1e5; over all n in parentheses):

| | time | cost measure |
|---|---:|---:|
| LV-SA | 1.23 (1.12), all build | RMQ queries 0.00 (121 = (d+1)²) |
| LV-KR | 1.03 (1.01), all build | hash compares 0.06 (grows as log n: the d+1 main-diagonal calls have ℓ ≈ n/d) |
| LV-word | 1.00 (0.79) | words 1.00 (= n/8 + calls) |
| LV-byte | 1.04 (0.91) | bytes 1.00 |
| edit (banded Myers) | 1.12 (1.07) | — |
| band DP | 1.11 (1.04) | cells 1.06 (1.01); 64n with doubling 1,2,…,16 vs 21n for exact k |
| Myers full | 2.01 (2.04) | words 2.00 |

The `O(n)` SA-IS build fits 1.23 above 1e5: the random accesses of induced sorting leave
cache (≈ 60 ns/char at 1e5, 165 ns/char at 1e7 for the 2n-symbol text). The RAM-model `O(n)`
holds in operation count, not in time.

### k sweep, n = 1e6

| k | d | LV-SA | LV-KR | LV-word | LV-hybrid | LV-byte | edit (banded Myers) | band DP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 170 ms | 14.2 ms | 109 µs | 94.2 µs | 443 µs | 732 µs | 17.4 ms |
| 3 | 3 | 165 ms | 14.6 ms | 94.5 µs | 137 µs | 432 µs | 5.48 ms | 65.4 ms |
| 10 | 10 | 203 ms | 15.5 ms | 95 µs | 94.8 µs | 475 µs | 7.62 ms | 314 ms |
| 30 | 30 | 181 ms | 15.1 ms | 100 µs | 102 µs | 482 µs | 8.09 ms | 1.21 s |
| 100 | 100 | 212 ms | 15.4 ms | 142 µs | 149 µs | 500 µs | 29.5 ms | 3.83 s |
| 300 | 300 | 180 ms | 15.7 ms | 708 µs | 803 µs | 1.53 ms | 49.3 ms | 14.9 s |
| 1e3 | 1000 | 372 ms | 37.2 ms | 6.76 ms | 10.4 ms | 11.2 ms | 210 ms | 44.5 s |
| 3e3 | 2995 | 2.51 s | 556 ms | 162 ms | 273 ms | 395 ms | 783 ms | — |
| 1e4 | 9961 | 19.7 s | 5.01 s | 783 ms | 815 ms | 964 ms | 1.47 s | — |
| 2e4 | 19824 | — | — | 2.41 s | 2.77 s | — | 2.71 s | — |
| 5e4 | 48899 | — | — | 12.8 s | 14.8 s | — | 3.94 s | — |

| k | LCE calls | slide S | (S − n)/d² | word steps | KR hash cmps | band cells |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 1.00e6 | — | 1.25e5 | 75 | 3e6 |
| 10 | 121 | 1.00e6 | 0.19 | 1.25e5 | 502 | 6.7e7 |
| 100 | 1.02e4 | 1.00e6 | 0.329 | 1.35e5 | 1.66e4 | 5.18e8 |
| 1e3 | 1.00e6 | 1.33e6 | 0.334 | 1.13e6 | 1.4e6 | 4.79e9 |
| 1e4 | 9.92e7 | 3.40e7 | 0.333 | 9.94e7 | 1.37e8 | — |
| 5e4 | 2.39e9 | 7.98e8 | 0.333 | 2.39e9 | — | — |

Slopes vs d:

| range | LV-SA | LV-KR | LV-word | edit | band DP |
|---|---:|---:|---:|---:|---:|
| d ≤ 100, time | 0.05 | 0.02 | 0.05 | 0.67 | 1.19 (cells 1.10) |
| d ≥ 1000, time | 1.73 (to 1e4) | 2.13 (to 1e4) | 1.85 | 0.74 | — |
| d ≥ 1000, calls / cost | 2.00 / 2.00 | 2.00 / 1.99 | 2.00 / 1.97 | — | — |

`O(n + d²)` is visible: flat in d while `n/8 > d²`, slope 2 after. Band DP is `Θ(nd)` (slope ≈ 1;
the n·d product made d > 1000 infeasible). `edit`'s banded Myers is `O(nd/64)`; its slope is
below 1 because it switches strategy (one-word band up to 31 rows, then blocks) and its doubling
restarts are coarse.

### Adversarial: a = "AAAA…", n = 1e6

| k | d | LV-SA | LV-KR | LV-word | LV-hybrid | LV-byte | edit (banded Myers) | band DP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 43 ms | 15.5 ms | 183 µs | 201 µs | 797 µs | 867 µs | 17.6 ms |
| 10 | 5 | 36.5 ms | 14.5 ms | 288 µs | 205 µs | 1.06 ms | 782 µs | 78.3 ms |
| 30 | 19 | 38.1 ms | 14.3 ms | 755 µs | 751 µs | 5.13 ms | 8.57 ms | 395 ms |
| 100 | 59 | 37.9 ms | 14.7 ms | 2.45 ms | 3.41 ms | 11.6 ms | 18 ms | 1.67 s |
| 300 | 186 | 40.7 ms | 17.4 ms | 8.2 ms | 10.1 ms | 43.6 ms | 49.3 ms | 7.24 s |
| 1e3 | 604 | 87.2 ms | 41.2 ms | 34.6 ms | 32.9 ms | — | 102 ms | 34.9 s |
| 3e3 | 1743 | 87.5 ms | 167 ms | 98.9 ms | 101 ms | — | 129 ms | — |
| 1e4 | 5854 | 453 ms | 1.37 s | 450 ms | 503 ms (switched) | — | 551 ms | — |

| d | LCE calls | slide S | S/(n·d) | word steps | KR hash cmps |
|---:|---:|---:|---:|---:|---:|
| 19 | 400 | 8.12e6 | 0.43 | 1.02e6 | 6388 |
| 186 | 3.5e4 | 8.93e7 | 0.48 | 1.12e7 | 4.39e5 |
| 604 | 3.66e5 | 3.02e8 | 0.50 | 3.81e7 | 3.98e6 |
| 1743 | 3.04e6 | 8.66e8 | 0.50 | 1.11e8 | 2.83e7 |
| 5854 | 3.42e7 | 2.92e9 | 0.50 | 3.92e8 | 2.61e8 |

Slopes vs d (186 ≤ d ≤ 5854): LV-word time 1.15, words 1.03; LV-SA time 0.64 (build-dominated),
RMQ queries 2.00; LV-KR time 1.27, hash compares 1.85 (`log ℓ` per call with ℓ up to n);
edit 0.66. Here the total slide is `S ≈ n·d/2`, so every index-free oracle is `Θ(nd)`.

### Spot check at n = 1e7 (`lcedit_sweep spot`)

| d | LV-SA (build) | LV-KR | LV-word | LV-byte | edit (banded Myers) |
|---:|---:|---:|---:|---:|---:|
| 2998 | 3.11 s (2.63 s) | 319 ms | 54.3 ms | 83.3 ms | 2.27 s |
| 9994 | 10.7 s (2.53 s) | 2.52 s | 750 ms | 1.03 s | 10.6 s |

SA queries cost 82 ns each here (`rank` lookups and RMQ loads all miss cache).

## Crossovers

- **LV-word vs banded Myers (random input).** Word ops: LV `≈ n/8 + (1 + 1/(8(σ−1)))·d²`,
  banded Myers `≈ n·⌈(2d+1)/64⌉` (times ≤ 2 for doubling). Equal at `d ≈ n/32` in word count;
  with measured costs (6 ns per LV call, 2.6 ns per Myers band word including restarts) the
  prediction is `d* ≈ 2.6/6 · n/32 ≈ 1.4·10⁴` at n = 1e6. Measured: LV-word wins at every d up to
  `2·10⁴` (2.41 s vs 2.71 s), loses at `4.9·10⁴` (12.8 s vs 3.94 s); log-interpolated crossover
  `d* ≈ 2.2·10⁴ ≈ n/46`. At n = 1e7 and d = 1e4 (well below n/46) LV-word is 14× faster, and 42×
  at d = 3000. Below d ≈ 64 LV-word also wins, by 5–90× (5× at n = 1e3), because it touches n/8 words where
  Myers touches at least n.
- **LV-SA vs banded Myers (random input).** The theorem's `O(n + d²)` holds in counts, but the
  constants are ≈ 85–435 ns per text symbol for the build (2n symbols; noisy) and 40–190 ns per RMQ query,
  against ≈ 3 ns per Myers word. The gain `c_w·n·d/32 − c_b·2n − c_q·d²` is maximized at
  `d = c_w·n/(64 c_q)`; with the n = 1e7 constants it peaks near d ≈ 6500 at ≈ 1.15×. Measured:
  LV-SA loses everywhere at n = 1e6 and ties at n = 1e7, d = 1e4 (10.7 s vs 10.6 s). No feasible
  size gives it a clear win.
- **LV-SA vs LV-word (adversarial input).** Word work grows as `n·d/16` words, SA as
  `build + c_q d²`. They cross near d ≈ 1700–5900 at n = 1e6 (87.5 vs 98.9 ms at d = 1743;
  453 vs 450 ms at 5854, a tie within noise). LV-word still beats banded Myers at every
  measured adversarial d (450 vs 551 ms at d = 5854), though Myers does half as many words
  (`nd/32`).
- **LV-KR** builds 12× faster than SA and its queries are cheaper (random input: most calls stop
  at the first char compare), so it beats LV-SA everywhere on random input and is 4–7× faster
  than banded Myers at n = 1e7. It is never faster than LV-word.

## Verdict

The asymptotic improvement is real and visible. At fixed d, every LV variant is linear in n
while full Myers is quadratic (slope 2.00); at fixed n, LV is flat in d until `d² ≈ n/8`, then
`Θ(d²)` (calls are exactly `(d+1)²`), against `Θ(nd)` for band DP and `Θ(nd/64)` for banded
Myers. The variant that wins in practice is not the theorem's. The deterministic `O(n + d²)`
algorithm with a suffix-array oracle has a constant ≈ 40× larger on n than banded Myers
(3.31 s vs 83 ms at n = 1e7, d = 10). It never wins clearly at n ≤ 1e7. The index-free
word-LCE variant wins on random input. Against the engineered banded Myers at n = 1e6 it is 7×
faster at d = 1, 58–210× for 3 ≤ d ≤ 300, 31× at d = 1000, 4.8× at d = 3000 and 1.9× at d = 1e4.
At n = 1e7 it is 42× faster at d ≈ 3000 and 14× at d ≈ 1e4. The crossover is `d ≈ n/46`
(n = 1e6). Its worst case is `Θ(nd/8)`, which the
adversarial sweep reproduces (`S/(nd) = 0.50`). Even there it beats banded Myers up to
d ≈ 6000 at n = 1e6: Myers' band covers 64 rows per word but costs more per word.

## Possible new bound

Notation: `S` = total slide (sum of LCE answers), `w` = characters per word (8 here).

**Lemma (disjoint slides).** On each diagonal δ the slides of successive rounds are disjoint: the
slide of round e starts at `≥ L_{e−1}[δ] + 1`, past where round e−1's slide ended. So
`S ≤ Σ_δ |diagonal δ| ≤ (2d+1)·min(n, m)`. *Proof:* `L_e[δ] ≥ L_{e−1}[δ] + 1` by the
substitution move, and round e−1's slide ended at `L_{e−1}[δ]`. ∎

**1. Word-packed LCE alone: no new worst-case bound.** LV with `WordLce` costs
`Θ(#calls + S/w) = O(d² + nd/w)`, and the bound is tight: `a = Aⁿ` gives `S ≈ nd/2` (measured
0.50·n·d). `O(d² + nd/w)` with w = 8 bytes is never better than banded Myers' `O(nd/W)` with
W = 64 bits = 64 characters. It loses to LV-SA's `O(n + d²)` once `d > w`. The question in the
assignment ("O(n/w + k²) when strings differ at k positions?") has answer **no in the worst case**:
k differing positions can still create Θ(nk) total slide, as in the periodic example.

**2. Hybrid oracle (proved, elementary): `O(d² + min(S/w, n + m))`.** `HybridLce` charges each
query its words beyond the first, i.e. `⌊ℓ/w⌋`. When the charge exceeds `β(n+m)` (β = 128) it
builds the suffix-array oracle and serves all later queries from it. *Proof:* before the switch,
time is `#calls + charged ≤ (d+1)² + min(S/w, β(n+m) + n/w)`, where the `n/w` is one query's
overshoot. The switch happens only if `S/w > β(n+m)`. It costs `O(n+m)` for the build, and then
`O(1)` per remaining call. So the total is `O(d² + min(S/w, n+m))`. ∎ This bound is never worse
than LV-SA (`O(n + d²)`) or LV-word (`O(d² + S/w)`). On inputs with `S = O(n)` (random, below)
it is `O(d² + n/w)`, with no index ever built. **It is not a new bound in the worst-case sense.**
Kempa–Kociumaka's packed LCE gives `O(n/log_σ n + d²)` deterministically, and that is at least as
good for every S (`S/w ≥ n/w` because the main path alone slides ≈ n). The hybrid matches it only
when S = O(n). What the hybrid buys is an instance-adaptive bound with trivial code. Measured:
on the adversarial input it switched at d = 5854 (503 ms vs 450 word / 453 SA). On random input
it never switched. Constant overhead when it does not switch: 0–50 % at large d (per-call
bookkeeping plus noise).

**3. Random model: `O(n/w + d²)` with high probability (sketch, not fully proved).** Model:
`a` uniform over `Σⁿ`, `b` obtained by `k` edits whose positions and inserted symbols are
independent of `a`. Then `b` is a concatenation of ≤ 2k+1 segments, each a copy of a block of
`a` at a fixed shift, or fresh symbols.
- Split every slide into *stretches* at segment boundaries. An *aligned* stretch compares
  `a[x]` with its own copy (shift equals the diagonal). Each position of `b` is aligned on exactly
  one diagonal, and slides on a diagonal are disjoint, so aligned stretches total ≤ m.
- A slide crosses a given boundary at most once per diagonal (disjointness). So the number of
  stretches is ≤ #calls + (2k+1)(2d+1) = O(k²).
- A misaligned stretch lies inside one segment, so it compares `a[x..x+ℓ)` with `a[y..y+ℓ)` at a
  fixed shift `y ≠ x`, or with fresh symbols. Both happen with probability `σ^{−ℓ}` (a fixed
  shift forces a period, leaving ℓ symbols determined). A union bound over the `O(kn)` possible
  (diagonal, start) pairs shows that w.p. `1 − n^{−2}` every misaligned stretch is shorter than
  `L = O(log_σ n)`. This bound holds against the algorithm's adaptive choice of starts, which is
  why we state it whp and not in expectation.
- Hence whp `S ≤ m + O(k² log_σ n)`, and time is `O(k² + n/w + k²·⌈log_σ n / w⌉)`, which is
  `O(n/w + k²)` when a word holds ≥ log_σ n characters. Here σ = 4 and log_4 1e7 ≈ 11.6 > w = 8,
  so the extra term is `≤ 2·O(k²)`. With 2-bit packing (32 bases per word) it vanishes.

Unproven parts: we have not written out the boundary-crossing count when an edit lies inside a
slide's first word, or the case where inserted symbols are adversarial but fixed. The
expectation form `E[S] ≤ m + k²/(σ−1)` is a heuristic: it is exact if every misaligned start were
independent of the symbols. The data match that heuristic to three digits: `(S − n)/d²` =
0.329, 0.334, 0.333, 0.333, 0.333 for d = 100 … 5·10⁴, and `1/(σ−1) = 1/3` (table above).
This is the packed-word version of Myers' 1986 expected `O(N + D²)` result, and its form equals
the known worst-case `O(n/log_σ n + d²)` (Kempa–Kociumaka). It is a cheaper route to a known
bound on random inputs, not a new bound.

The README tactics only change constants:
- NEON 16-byte compares give w = 16.
- Interleaving the independent LCE calls of one round (all diagonals of round e are independent
  given round e−1) and prefetching `rank` would hide the 40–190 ns SA query misses.
- Work skipping is already what LV does.

None of these changes an exponent.

## Reproduce

```sh
cargo test --release --lib -- lcedit::
cargo run --release --example lcedit_sweep -- all    # n, k, adv sweeps, ≈ 12 min on the shared M4
cargo run --release --example lcedit_sweep -- spot   # n = 1e7, d ≈ 3e3 and 1e4, ≈ 2 min
```
