# Viterbi decoding — results

Module: `src/viterbi/` (`mod.rs`, `tests.rs`). Bench: `benches/viterbi.rs`. Library line: `pub mod viterbi;`.

Viterbi's algorithm (A. J. Viterbi, ["Error bounds for convolutional codes and an asymptotically
optimum decoding algorithm"](https://doi.org/10.1109/TIT.1967.1054010),
*IEEE Transactions on Information Theory* 13(2):260–269, 1967) finds the most probable state
path of an HMM. The checkpointing method is described by J. Alicia Grice, Richard Hughey and
Don Speck, ["Reduced space sequence alignment"](https://doi.org/10.1093/bioinformatics/13.1.45),
*Computer Applications in the Biosciences* 13(1):45–53, 1997, including its applicability to
forward–backward HMM training. C. Tarnas and R. Hughey,
["Reduced space hidden Markov model training"](https://doi.org/10.1093/bioinformatics/14.5.401),
*Bioinformatics* 14(5):401–406, 1998, implement and evaluate checkpointing in SAM.

For an explicit description of checkpointed Viterbi decoding, see Rastislav Šrámek,
Broňa Brejová and Tomáš Vinař, ["On-Line Viterbi Algorithm for Analysis of Long Biological
Sequences"](https://doi.org/10.1007/978-3-540-74126-8_23), *Algorithms in Bioinformatics*
(WABI 2007), LNCS 4645:240–251, 2007, §1. The method keeps every S-th dynamic-programming
score row and recomputes one segment at a time. Choosing S proportional to √T gives
O(N√T) auxiliary space, excluding the model and the O(T) returned path, at approximately
twice the forward computation.

## Baseline

The baseline is `bio` 4.2.2, `bio::stats::hmm::viterbi` with `discrete_emission::Model`. This is
the Rust HMM implementation people actually use. It works with log-probabilities (`LogProb`, a
newtype over `f64`) and discrete emissions (`usize` symbols). For each target state `j` at step
`i`, it runs `max_by` over all sources. The comparator calls `transition_prob_idx` twice per
comparison through ndarray indexing. The function allocates two `T × N` tables, `Array2<LogProb>`
and `Array2<usize>`, plus a path that grows by `push`. So it needs 16·T·N bytes plus the path.

### Exact semantics reproduced

These come from reading `bio-4.2.2/src/stats/hmm/mod.rs`, lines 283–356.

- **Arithmetic order.** Row 0 is `init[s] + emit[s][o0]`. Every later cell is
  `(prev[a*] + trans[a*][j]) + emit[j][o]`, a left-associative `f64` add.
- **Predecessor fold.** This is `Iterator::max_by`: the running best is replaced unless it compares
  `Greater`, so ties go to the later index. The comparator treats a source whose previous score is
  `-inf` (`is_zero`) as smaller than every live source, even a live source whose sum
  `prev + trans` is itself `-inf`. Two dead sources compare `Equal`. Two live sources compare by
  their sums.
  - If no source is live, the predecessor is `N − 1`.
  - If every live source has sum `-inf`, the predecessor is the last live source, not the last
    index overall.
- **Final state.** This is `max_by_key(OrderedFloat)`: the largest score wins, and ties go to the
  later index. If every final score is `-inf`, the final state is `N − 1`.
- **`T = 0`.** The result is an empty path with score `-inf`. `N = 0` panics in bio, and
  `Hmm::new` rejects it.
- **Out of contract.** `NaN` or `+inf` inputs make bio panic (`partial_cmp().unwrap()`) or return
  `NaN`. `Hmm::new` rejects them. Every other `f64`, positive values included, is accepted.
- **Not covered.** bio's `Model` trait also allows position-dependent `transition_prob_idx` and
  continuous emissions. This module covers the dense discrete model only, which is the
  `discrete_emission::Model` case.

## Technique

**Loop order.** The step loop puts the source outer and the target inner. For each live source
`a`, it computes `s = prev[a] + trans[a][j]` over all targets `j`. It replaces `best[j]` when
`s >= best[j]`. `best` starts at `(-inf, N − 1)`. Sources with `prev[a] == -inf` are skipped.

**Why this equals bio's fold, case by case:**

- If some live sum is greater than `-inf`, the last maximal live sum wins. A dead source could
  only tie at `-inf`, which is never the maximum.
- If every live sum is `-inf`, each live source passes `-inf >= -inf`, so the last live source
  wins. This matches bio, where a live source beats a dead one.
- If no source is live, `best` stays at `(-inf, N − 1)`. bio's value
  `-inf + trans + emit` is also `-inf`.

The stored best is the winner's own sum, so `cur[j] = best + emit[j]` repeats bio's additions bit
for bit, signed zeros included. The inner loop has no data-dependent branch. Dead states are
skipped, which saves work in sparse HMMs.

**`viterbi`.** It keeps two rolling score rows, one `N`-entry index scratch, and a
`(T − 1) × N` predecessor table. The table uses the narrowest unsigned integer that holds a state
index: `u8` for `N ≤ 256`, `u16` for `N ≤ 65 536`, and `u32` otherwise.

**`viterbi_checkpointed`.** It works in two passes.

1. Pass 1 computes scores only and stores the score row at every `t ≡ 0 (mod S)`.
2. The traceback walks the segments from last to first. For each segment, it restores the
   checkpoint, recomputes the predecessors of `t ∈ (t0, min(t0 + S, T − 1)]` into a buffer of
   `S × N` entries, and traces back through them.

The recomputation calls the same `step`, so it produces the same bits. Memory is
`8·N·⌈T/S⌉ + w·N·S + 8·T + O(N)`. `S = ⌈√(8T/w)⌉` minimises the first two terms. The total
forward work is about twice that of `viterbi`.

**Output type.** The output path is `Vec<usize>`, like bio's `Vec<State(usize)>`, so 8·T bytes of
both peaks are the result itself.

## Correctness evidence

`cargo test --release --lib -- viterbi::` passes 5 tests. Every comparison checks the exact path
and the score bits (`to_bits`) against `bio::stats::hmm::viterbi` on the same `LogProb` values.

- **`randomized_vs_bio`**: 3000 random HMMs.
  - Sizes: N ∈ {1, 2, 3, 4, 5, 8, 13, 31}, M ∈ 1..5, T ∈ {0, 1, 2, 3..200}.
  - Four value styles:
    - multiples of 0.5, so sums are exact and ties are frequent;
    - `ln` of random probabilities;
    - all values equal, so every comparison ties;
    - arbitrary reals in [−30, 3), including positive values.
  - `-inf` (zero-probability) rates: 0, 10, 40 and 80 %.
  - The checkpointed variant runs with segment lengths 1, 2, 3, 7, T, T + 5 and the default.
- **`wide_states_u16_vs_bio`**: N = 300, which uses the `u16` predecessor path.
- **`edge_cases_vs_bio`**:
  - bio's documented example;
  - an all-impossible model, where every row is dead and the path falls back to N − 1;
  - live states whose transitions are all `-inf`, where a live state must beat a dead one;
  - one observation symbol that is impossible in every state, mid-sequence;
  - signed-zero ties.
- **`pred_widths_agree`**: `u8`, `u16` and `u32` tables give identical results for N up to 256.
  N > 65 536 cannot be compared against bio in a test, because bio would need N² transition
  lookups per step.
- **`long_sequence_checkpointed_matches_full`**: T = 20 000 with several segment lengths, plus a
  3000-step check against bio.

**Mutation checks**, each run once and then reverted:

- Turning `>=` into `>` (ties go to the earlier index) fails 4 of the 5 tests.
- Removing the dead-source skip fails `randomized_vs_bio` and `edge_cases_vs_bio`.

**Other checks.** `cargo clippy --release --all-targets` reports nothing in the viterbi files.
`cargo check --target x86_64-apple-darwin --all-targets` passes. The code is safe Rust with no
`unsafe` and no SIMD intrinsics. It relies on auto-vectorisation of the branch-free inner loop,
so it is portable to x86_64.

## Memory (peak heap bytes during one call, model excluded)

These numbers are exact. Every buffer has a size fixed by `(N, T)`, and bio's path grows through
`push`: its last reallocation briefly holds 8·(C/2 + C) bytes, where C is the final capacity.
The formulas are:

- bio: `16·T·N + 12·C`, with C the smallest power of two ≥ max(T, 4).
- `viterbi`: `w·N·(T − 1) + 8·T + 24·N`.
- `viterbi_checkpointed`: `8·N·⌈T/S⌉ + w·N·S + 8·T + 24·N`.

The counting allocator in the bench measured every short-sweep row (table below). Each
measurement equals these formulas to the byte. For example, at N = 64, T = 1e4: bio 10 436 608,
`viterbi` 721 472, checkpointed 118 080. The full grid below is computed from the formulas. The
full bench prints the measured value of every row it runs.

| N | T | bio | `viterbi` | checkpointed | bio ÷ viterbi | bio ÷ checkpointed | viterbi ÷ checkpointed, excl. 8·T output path |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1e3 | 44.3 KB | 10 KB | 8.42 KB | 4.4× | 5× | 5× |
| 2 | 1e6 | 44.6 MB | 10 MB | 8.01 MB | 4.5× | 6× | 176× |
| 16 | 1e4 | 2.76 MB | 240 KB | 89.5 KB | 11.5× | 31× | 17× |
| 16 | 1e6 | 269 MB | 24 MB | 8.09 MB | 11.2× | 33× | 176× |
| 64 | 1e4 | 10.4 MB | 721 KB | 118 KB | 14.5× | 88× | 17× |
| 64 | 1e5 | 104 MB | 7.2 MB | 916 KB | 14.4× | 113× | 55× |
| 64 | 1e6 | 1.04 GB | 72 MB | 8.36 MB | 14.4× | 124× | 176× |
| 256 | 1e4 | 41.2 MB | 2.65 MB | 232 KB | 15.6× | 177× | 17× |
| 256 | 1e5 | 411 MB | 26.4 MB | 1.26 MB | 15.6× | 325× | 55× |
| 256 | 1e6 | 4.11 GB | 264 MB | 9.46 MB | 15.6× | 435× | 176× |

At N = 256, `viterbi` approaches 16× (8 + 8 bytes per cell against 1). The checkpointed variant
is then dominated by its own `Vec<usize>` output: 8 MB of its 9.46 MB at T = 1e6. At N = 2 every
variant is dominated by the path, so the reduction stops at about 5–6×.

## Time

Windows 11 (build 26200), Intel Core Ultra 9 275HX (8 P-cores, 16 E-cores), rustc 1.100.0, `x86_64-pc-windows-gnu`, release profile. The launching process was pinned to logical CPU 12 (P-core, CPUID leaf 0x1A type 0x40).
Mean CPU use in the five one-second samples before launch (machine / CPU 12) was 6.9% / 6.9%.
Full sweep, three timed runs per variant following an untimed memory and correctness run. Times are median [min–max] in ms. A dash marks bio cases above the default work limit (2 billion state pairs).

| N | T | bio ms | viterbi ms | checkpointed ms | speedup vs bio (viterbi / checkpointed) | checkpointed ÷ viterbi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1k | 0.011 [0.010–0.014] | 0.011 [0.010–0.012] | 0.021 [0.020–0.022] | 1.04× / 0.54× | 1.91× |
| 2 | 10k | 0.327 [0.323–0.333] | 0.153 [0.150–0.153] | 0.241 [0.239–0.244] | 2.14× / 1.35× | 1.58× |
| 2 | 100k | 2.731 [2.676–2.800] | 1.067 [0.984–1.178] | 2.022 [1.867–2.030] | 2.56× / 1.35× | 1.90× |
| 2 | 1M | 25.396 [24.715–26.640] | 11.855 [11.208–13.286] | 20.223 [19.739–21.561] | 2.14× / 1.26× | 1.71× |
| 4 | 1k | 0.055 [0.054–0.060] | 0.024 [0.023–0.026] | 0.036 [0.034–0.041] | 2.29× / 1.56× | 1.47× |
| 4 | 10k | 0.572 [0.570–0.615] | 0.288 [0.285–0.342] | 0.407 [0.400–0.410] | 1.99× / 1.40× | 1.42× |
| 4 | 100k | 5.679 [5.319–6.182] | 2.466 [2.372–2.485] | 3.919 [3.761–3.943] | 2.30× / 1.45× | 1.59× |
| 4 | 1M | 56.343 [56.078–58.753] | 25.931 [24.327–26.463] | 40.463 [39.442–42.583] | 2.17× / 1.39× | 1.56× |
| 16 | 1k | 0.485 [0.476–0.501] | 0.178 [0.168–0.238] | 0.231 [0.219–0.287] | 2.72× / 2.10× | 1.29× |
| 16 | 10k | 4.699 [4.682–4.700] | 1.576 [1.564–4.327] | 2.234 [2.174–2.276] | 2.98× / 2.10× | 1.42× |
| 16 | 100k | 53.059 [52.407–55.248] | 18.144 [17.528–18.996] | 24.085 [23.838–26.260] | 2.92× / 2.20× | 1.33× |
| 16 | 1M | 493.798 [493.748–496.078] | 158.606 [158.558–159.527] | 220.024 [219.898–220.360] | 3.11× / 2.24× | 1.39× |
| 64 | 1k | 7.001 [6.967–7.027] | 2.365 [2.323–2.521] | 3.015 [2.976–3.151] | 2.96× / 2.32× | 1.27× |
| 64 | 10k | 71.974 [71.534–72.298] | 24.666 [24.506–24.951] | 31.708 [31.544–31.721] | 2.92× / 2.27× | 1.29× |
| 64 | 100k | 718.422 [710.697–726.026] | 237.097 [236.823–237.224] | 306.178 [305.877–307.195] | 3.03× / 2.35× | 1.29× |
| 64 | 1M | — | 2,494.203 [2,491.839–2,495.975] | 3,189.564 [3,189.537–3,205.322] | — / — | 1.28× |
| 256 | 1k | 101.621 [101.238–102.078] | 23.868 [23.730–24.367] | 33.340 [33.224–34.068] | 4.26× / 3.05× | 1.40× |
| 256 | 10k | 1,024.266 [1,017.742–1,028.100] | 245.038 [244.798–249.844] | 345.059 [344.108–358.782] | 4.18× / 2.97× | 1.41× |
| 256 | 100k | — | 2,411.857 [2,392.920–2,413.883] | 3,415.971 [3,398.148–3,459.914] | — / — | 1.42× |
| 256 | 1M | — | 23,741.636 [23,324.540–23,888.558] | 33,129.868 [32,932.655–33,232.091] | — / — | 1.40× |

**x86 verdict.** At two states and 1,000 steps, bio and viterbi had overlapping ranges, and checkpointing took nearly twice as long as bio. At N ≥ 4, viterbi was 1.99–4.26× faster than bio wherever both ran. Checkpointing cost 27–91% in time relative to viterbi across the grid. At 256 states and one million steps it cut measured peak heap from 264.01 MB to 9.46 MB, with median time rising from 23.74 s to 33.13 s.

The earlier timings below come from the short smoke run on the M4. That run was in Low Power Mode,
with other agents' jobs running and a load average of 3.75 / 5.13 / 4.39. It used 3 repetitions
with the median reported. These numbers are not trustworthy and show only that the bench works:

| N | T | bio ms | `viterbi` ms (speedup) | checkpointed ms (speedup) | checkpointed ÷ viterbi time |
|---:|---:|---:|---:|---:|---:|
| 2 | 1e4 | 0.232 | 0.251 (0.93×) | 0.435 (0.53×) | 1.73 |
| 16 | 1e4 | 8.70 | 2.93 (2.97×) | 4.38 (1.99×) | 1.50 |
| 64 | 1e4 | 120.4 | 37.1 (3.24×) | 50.6 (2.38×) | 1.36 |

Provisional reading:

- At N = 2 there is no speedup, and checkpointing costs about 1.7×, because the per-step overhead
  dominates.
- From N = 16 the drop-in is about 3× faster, mostly from removing bio's per-comparison trait
  calls and double transition lookups.
- Checkpointing then costs 1.4–1.5×. The extra pass skips predecessor tracking, so it is cheaper
  than a full step.

## How to reproduce

```sh
cargo test --release --lib -- viterbi::
# short smoke sweep (N ∈ {2,16,64}, T ∈ {1e3,1e4}; ~2–5 s of benchmarking)
VITERBI_SWEEP=short cargo bench --bench viterbi
# full sweep (N ∈ {2,4,16,64,256}, T ∈ {1e3,1e4,1e5,1e6}), 3 runs per case, median/min/max
VITERBI_SWEEP=full VITERBI_REPS=3 cargo bench --bench viterbi
# one slice, e.g. all T for N=64 (filter is a substring of "N=.. T=..")
VITERBI_SWEEP=full VITERBI_FILTER="N=64 " cargo bench --bench viterbi
```

**Bench limits.** bio runs only while T·N² ≤ `VITERBI_BIO_WORK` (default 2e9) and 16·T·N ≤
`VITERBI_BIO_BYTES` (default 4e9). The drop-ins run while T·N² ≤ `VITERBI_WORK` (default 7e10).
Raise these limits to include bio at T = 1e6 with N ≥ 64, which needs about 1–4 GB and minutes per
run. Before timing, the bench asserts that each variant's path and score bits equal bio's
(or `viterbi`'s, where bio is skipped). It prints the load average when it starts. On Windows it
prints `n/a`; record the load separately.

## What worked, what did not, limits

**What worked:**

- The source-outer, branch-free update reproduces bio's comparator, including its dead-state rule,
  with no special-case branches inside the loop.
- Narrow predecessors and two rolling rows cut memory 4–16×.
- Checkpointing reaches 435× at N = 256, T = 1e6.

**Limits:**

- **No SIMD tuning.** The inner loop is plain Rust that LLVM is expected to vectorise.
  `[INFERENCE]` The assembly was not inspected. Timing could not be tuned on a throttled machine.
  An explicit NEON or AVX2 kernel, or a target-outer layout with lane reduction, may help at
  large N.
- **Small N.** At N = 2 the drop-in is not faster than bio in the smoke run.
- **Scope.** Position-dependent transitions (`transition_prob_idx`), continuous emissions and bio's
  `end_prob` models are not covered.
- **Output path.** It stays `Vec<usize>` for drop-in compatibility. A narrow path type would cut
  the checkpointed peak at small N by a further 8×.
