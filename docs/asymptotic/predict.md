# Prediction-augmented search and sort

Module `src/predict/` (`search`, `sort`, `model`), sweep `examples/predict_sweep.rs`,
tests `cargo test --release --lib -- predict::`. Apple M4, shared machine: comparison
counts are exact and deterministic; times are medians of 3 and drift ±30 % between runs
(the `std` search baseline measured 179 ns in one run and 465 ns in another at the same
size), so only same-run ratios are meaningful.

Reproduce: `cargo run --release --example predict_sweep -- <search-eta|search-n|sort-eta|sort-n|sort-model|sort-sample>`
(≈ 4 min in total).

## Theorems

- **Search from a predicted position.** Exponential (galloping) search from `p`, then
  binary search in the bracket (Bentley–Yao 1976 unbounded search, used as the standard
  learning-augmented search in Mitzenmacher–Vassilvitskii, *Algorithms with Predictions*,
  2020). With `η = |p − answer|`: at most `2 + 2⌈log2(1+η)⌉` comparisons, and
  `2 log2 n + O(1)` for any `p`. (Dinitz et al., [arXiv 2411.16030](https://arxiv.org/abs/2411.16030),
  study *distributional* predictions; we only implement point predictions.)
- **Displacement Sort** (Bai & Coester, *Sorting with Predictions*, NeurIPS 2023,
  [arXiv 2311.00749](https://arxiv.org/abs/2311.00749), Theorem 1.3, Algorithm 2; C++
  reference `algorithms/LIS.cpp` in github.com/xingjian-bai/Sorting-with-Predictions).
  Bucket sort the items by predicted rank `p̂(i)`, insert them in that order into a finger
  search tree whose finger is the last inserted item. `O(Σ log(η_i + 2))` comparisons and
  time, `η_i = |p̂(i) − p(i)|`; optimal for this error measure (Theorem 1.5). It is
  Mannila's local insertion sort (1985) run on the predicted order. Their Double-Hoover
  Sort (Theorem 1.4, one-sided errors) is **not** implemented here.

## Implementation

- `search::lower_bound_by(keys, p, below)`: probe `p`, then `p ± 1, 2, 4, …` until the
  answer is bracketed, then `partition_point` on the bracket. Generic over the predicate,
  so the sweep counts comparisons through the closure with no change to the timed code.
- `sort::FingerTree`: level-linked B+-tree (leaves ≤ 64 keys, fan-out ≤ 16, every node
  linked to both neighbours on its level, Huddleston–Mehlhorn style). Insert walks up from
  the finger leaf checking the current node and one neighbour per level (≤ 2 comparisons
  per level); if both miss, the whole neighbour lies between finger and key, so reaching
  level `h` implies distance `≥ 8^(h−1)·32`. Down: binary search per inner node, gallop
  in the leaf if the walk never left level 0. Equal keys go after existing ones, which
  makes every non-leftmost node's minimum immutable, so separators never need updating.
  Amortized `O(log(2+d))` comparisons and `O(log(2+d) + 64)` time per insert. (The
  reference C++ walks parent pointers of a scapegoat tree, which costs `Θ(log n)` when the
  finger and the key straddle a high subtree boundary; level links remove that.)
- `sort::local_insertion_sort_by`: the same finger search on a sorted `Vec`; identical
  comparisons, time `O(n + inversions)`, and inversions `≤ Σ η_i` (Diaconis–Graham).
- `sort::displacement_sort_by` (the default): `Vec` until `64·n` keys have been shifted,
  then bulk-loads the `Vec` into a `FingerTree` (no comparisons, finger kept) and
  continues. Same comparisons as the tree, `O(n log n)` worst-case time.
- `model::RadixModel<LOG>`: comparison-free rank predictor: a table of predicted ranks at
  bucket boundaries, linear interpolation inside a bucket. Bucketing is exactly that of
  `crate::interp::RadixSip` (`LOG = false`: top bits of `x − min`) and `LogRadixSip`
  (`LOG = true`: exponent + top mantissa bits), re-implemented because those types do not
  expose their prediction. Built `from_sorted` (search), `from_sample` (counts of `s`
  random keys scaled to `n`; `s ≥ n` = one exact counting pass), optional
  `mix_uniform(1, 2)` (half sample CDF, half uniform over buckets; see the last section).
  Predictions use word arithmetic only; they cost no key comparisons, which is also why
  comparisons are the wrong currency against radix sort and time decides there.
- `crate::interp` searchers were instrumented with a `Counted(u64)` key type implementing
  `interp::Key` (scalar compares counted in `Ord`, each 32-key SIMD block count separately).

Correctness: `search` matches `partition_point` for every `p ∈ [0, n+2] ∪ {usize::MAX}`
(this covers correct, constant, reversed and arbitrary wrong predictions) on random arrays
with heavy duplicates; all three sorts match `sort_unstable` for exact, ±4, ±100, constant
0, constant `n−1`, reversed, shifted by `n/2`, uniformly random, `usize::MAX` and
`rank^1` predictions, `n ∈ {0, 1, 2, 3, 10, 63, 64, 65, 200, 1000, 5000}`, key spans 1 to
2^64; a test forces the `Vec → tree` switch; the bulk-loaded tree is tested separately;
`search` comparisons are asserted `≤ 2 + 2⌈log2(1+η)⌉` and `≤ 2 log2 n + 3`.

## Search

### Comparisons and time vs η (n = 2^22 uniform u64, 2^18 random queries, `p = rank ± η`)

| η | log2(1+η) | cmp predicted | cmp `partition_point` | ns predicted | ns `partition_point` |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 2.00 | 23 | 5.1 | 179 |
| 1 | 1 | 2.50 | 23 | 11.0 | 179 |
| 16 | 4.09 | 11.0 | 23 | 27.0 | 179 |
| 256 | 8.01 | 19.0 | 23 | 64.4 | 179 |
| 1024 | 10.0 | 23.0 | 23 | 108 | 179 |
| 4096 | 12.0 | 27.0 | 23 | 164 | 179 |
| 8192 | 13.0 | 29.0 | 23 | 195 | 179 |
| 65536 | 16.0 | 34.9 | 23 | 288 | 179 |
| 2^20 | 19.6 | 41.9 | 23 | 423 | 179 |
| 2^22 (= n) | 20.6 | 43.2 | 23 | 409 | 179 |

Fit over η ∈ [4, 2^18]: **comparisons = 2.03 · log2(1+η) + 2.6** (theory: slope 2).
Time ≈ 29.5 ns per bit of log2(1+η) for η ≥ 64. Comparison crossover at η = 2^10 =
√n (where `2 log2 η = log2 n`); time crossover later, η ≈ 2^12–2^13, because the outward
probes near `p` hit the same cache lines and pages while binary search misses on every
level. Worst case 43 comparisons = `2 log2 n − 1`: the price of robustness is 2× binary
search.

### Real predictors, n = 2^16 … 2^26 (tables n/16+2 entries = 4 B·n/16 ≤ 6.25 % of the data)

Comparisons per query (rsip/lrsip = `crate::interp::RadixSip` / `LogRadixSip`: scalar
compares + 32-key SIMD blocks) and mean η of our two predictors:

| dist | n | η lin | η log | std | pred lin | pred log | RadixSip | LogRadixSip |
|---|---:|---:|---:|---:|---:|---:|---|---|
| uniform | 2^16 | 1.3 | 5.4 | 17 | 2.97 | 6.30 | 2 + 1.0 blk | 4.0 + 1.0 blk |
| uniform | 2^26 | 1.3 | 5.5 | 27 | 2.97 | 6.29 | 2 + 1.0 blk | 4.0 + 1.0 blk |
| normal | 2^26 | 2.6 | 10.4 | 27 | 4.41 | 8.19 | 3.7 + 1.0 blk | 4.3 + 1.0 blk |
| lognormal | 2^16 | 5840 | 3.0 | 17 | 23.3 | 4.78 | 13.9 + 0.5 blk | 3.8 + 1.0 blk |
| lognormal | 2^26 | 3116 | 3.1 | 27 | 18.8 | 4.84 | 5.7 + 1.0 blk | 3.8 + 1.0 blk |
| exp | 2^16 | 2.1e4 | 1.2 | 17 | 25.9 | 2.86 | 17.4 + 0.2 blk | 2.1 + 0.9 blk |
| exp | 2^26 | 1.3e7 | 0.95 | 27 | 36.3 | 2.71 | 21.4 + 0.3 blk | 2.4 + 0.8 blk |

Slopes of comparisons per log2 n: `partition_point` 1.000 on all four; predicted search
with the matching table (linear for uniform/normal, log for lognormal/exp) −0.015 … 0.04,
i.e. **O(1)**; linear table on exp data 1.05 (η ∝ n, so `2 log2 η` grows like `log n`:
a bad predictor makes it worse than binary search, bounded by 2×).

ns per query, same run:

| dist | n | std | pred lin | pred log | RadixSip | LogRadixSip |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 2^16 | 29.7 | 23.5 | 29.2 | 7.4 | 11.2 |
| uniform | 2^22 | 208 | 38.1 | 51.2 | 32.7 | 37.1 |
| uniform | 2^26 | 453 | 48.1 | 62.2 | 55.0 | 57.2 |
| normal | 2^26 | 442 | 47.6 | 61.7 | 53.6 | 59.1 |
| lognormal | 2^26 | 425 | 189 | 50.9 | 89.1 | 52.3 |
| exp | 2^26 | 421 | 578 | 38.5 | 342 | 43.2 |

log2(time) slope per log2 n: std 0.43–0.46, predicted search with the right table
0.09–0.12, interp with its matching table 0.30–0.33. At 2^26 the predicted search is
8.3–11× faster than `partition_point` and ties `crate::interp` (48 vs 55 ns uniform,
38.5 vs 43.2 ns exp); at 2^16–2^20 `crate::interp` is ≈ 3× faster (one SIMD block replaces the ~3–6 dependent
scalar probes). Same predictor, same table: the gallop and the guarded block probe are
two ways to spend `O(log η)`, and the asymptotics are equal.

## Sort

### Comparisons and time vs displacement (n = 10^6 uniform u64, `p̂ = rank + U[−e, e]`)

`Σlog` = `(1/n) Σ log2(2 + η_i)`, the theorem's quantity. hyb = `displacement_sort_by`,
tree = `FingerTree` only. `sort_unstable`: 20.55 comparisons/key, 15.5 ns/key;
`crate::sort::sort_fast` (radix): 3.6 ns/key.

| e | Σlog | cmp hyb | cmp tree | ns hyb | ns tree |
|---:|---:|---:|---:|---:|---:|
| 0 | 1.00 | 1.00 | 2.00 | 7.8 | 15.2 |
| 1 | 1.39 | 1.52 | 2.52 | 10.8 | 18.6 |
| 4 | 2.00 | 2.84 | 3.84 | 17.1 | 26.1 |
| 16 | 3.15 | 5.96 | 6.96 | 26.4 | 36.4 |
| 256 | 6.63 | 13.7 | 13.1 | 56.3 | 66.2 |
| 4096 | 10.6 | 19.2 | 19.1 | 78.4 | 72.4 |
| 8192 | 11.6 | 20.4 | 20.3 | 85.6 | 76.5 |
| 16384 | 12.6 | 22.6 | 22.5 | 99.0 | 92.8 |
| 2^20 | 17.8 | 31.0 | 30.8 | 163 | 159 |
| random | 17.8 | 31.1 | 31.0 | 169 | 157 |
| constant 0 | 18.5 | 31.1 | 30.9 | 166 | 160 |
| reversed | 18.5 | 1.99 | 2.00 | 23.5 | 17.1 |
| shifted by n/2 | 18.9 | 2.50 | 3.00 | 21.7 | 14.5 |
| monotone `r/2` | 17.5 | 1.50 | 2.50 | 7.9 | 14.1 |
| monotone, groups of 1024 | 8.57 | 14.2 | 13.7 | 68.4 | 65.3 |

Fit for e ∈ [8, 2^18]: **comparisons/key = 1.72 · Σlog + 1.14** (tree 1.66 · Σlog +
1.71); against log2 e the slope is 1.64. So the theorem's `O(Σ log(2+η))` holds with
constant ≈ 1.7 (the gallop's factor 2, less the cases that end early). Comparison
crossover with `sort_unstable` at e ≈ 8192 = n^0.65. Worst case (random/constant
predictions) 31 = 1.5 × `sort_unstable`.

The reversed, shifted and monotone rows have the *largest* Σlog yet cost 1.5–3
comparisons/key: the finger only pays for the distance between consecutive arrivals,
not for absolute displacement (see "Possible new bound").

### Comparisons and time vs n (uniform u64)

| n | e | cmp hyb | cmp std | ns hyb | ns tree | ns std | ns radix |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10^3 | 16 | 6.05 | 10.3 | 14.4 | 21.6 | 5.6 | 2.5 |
| 10^5 | 16 | 5.95 | 17.2 | 20.8 | 26.9 | 10.5 | 2.7 |
| 10^7 | 16 | 5.96 | 23.9 | 34.7 | 43.7 | 14.8 | 4.2 |
| 10^3 | 1024 | 13.6 | 10.3 | 40.8 | 40.7 | 5.6 | 2.5 |
| 10^7 | 1024 | 15.5 | 23.9 | 89.6 | 79.2 | 14.8 | 4.2 |
| 10^3 | 0 | 1.00 | 10.3 | 3.6 | 9.9 | 5.6 | 2.5 |
| 10^5 | 0 | 1.00 | 17.2 | 5.2 | 9.9 | 10.5 | 2.7 |
| 10^6 | 0 | 1.00 | 20.6 | 5.8 | 11.5 | 13.1 | 3.1 |
| 10^7 | 0 | 1.00 | 23.9 | 17.5 | 20.7 | 14.8 | 4.2 |
| 10^7 | n | 37.3 | 23.9 | 481 | 590 | 14.8 | 4.2 |

Slopes of comparisons/key per log2 n: fixed e (0, 16): 0.000 (total comparisons Θ(n));
`sort_unstable` 1.02 (Θ(n log n)); e = n 1.79 (Θ(n log n), 1.75× std's slope). The
separation in comparisons is exactly the theorem's. Time is not: log-log slopes of total
time are 1.09 (hyb, e = 16), 1.11 (std) and 1.04 (radix) — every curve is near-linear
over 10^3…10^7, because at these sizes `log n` comparisons cost less than the cache
misses of the bucket-by-prediction scatter and of the tree. Fitted ns/key at e = 16
grows like n^0.095, std like n^0.105: parallel lines, ratio 2.0–2.6×, **no time crossover
at any feasible n**. Only near-perfect predictions (e ≤ 2, or monotone) beat
`sort_unstable`, up to 10^6 (e = 0: 5.8 vs 13.1 ns/key; e = 2: 13.8 vs 15.5); at 10^7 the
scatter alone is slower than `sort_unstable`. Radix sort is 1.4–115× faster in every row.

### Learned predictors on real data (`LogRadixSip` bucketing; ns include model + predictions)

| dist | n | model | mean η | Σlog | cmp | cmp std | ns total | ns std | ns radix |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| uniform | 10^7 | sample √n | 36 874 | 14.5 | 1.72 | 23.9 | 21.7 | 15.3 | 4.3 |
| uniform | 10^7 | sample √n + mix | 2.4e6 | 20.7 | 1.74 | 23.9 | 23.3 | 19.5 | 5.4 |
| uniform | 10^7 | count all | 1.5 | 1.68 | 1.40 | 23.9 | 23.7 | 15.3 | 4.3 |
| normal | 10^7 | sample √n | 53 190 | 15.2 | 1.53 | 23.9 | 19.8 | 15.9 | 4.2 |
| lognormal | 10^6 | sample √n | 5 115 | 11.7 | 2.21 | 20.6 | 19.1 | 17.1 | 13.0 |
| lognormal | 10^7 | sample √n + mix | 1.6e6 | 19.9 | 1.69 | 23.9 | 21.3 | 19.8 | 13.5 |
| exp | 10^6 | sample √n | 19 106 | 13.8 | 6.85 | 19.2 | 42.6 | 14.1 | 11.8 |
| exp | 10^6 | sample √n + mix | 21 592 | 14.1 | 1.38 | 19.2 | 13.1 | 16.4 | 13.1 |
| exp | 10^7 | sample √n + mix | 1.8e5 | 17.2 | 1.34 | 21.7 | 23.5 | 17.7 | 11.5 |
| exp | 10^7 | count all | 2 480 | 3.00 | 1.14 | 21.7 | 31.6 | 16.5 | 10.7 |

(Rows with "mix" come from a later, noisier run; compare times within a row group only.)
A √n-sample predictor sorts with 1.3–1.8 comparisons per key on every distribution once
it is mixed, against 20–24 for `sort_unstable`, although its η is in the tens of
thousands to millions and Σlog is *above* `½ log2 n`. Time: at 10^5–10^6 the best model
per row ties or beats `sort_unstable` by up to 1.25× (exp 10^6: 13.1 vs 16.4 ns/key,
also ≈ radix 13.1 on this skewed input); at 10^7 it is 1.1–1.4× slower; on uniform keys
radix is 4–5.5× faster.

### Sample size (uniform, linear buckets, table ≤ s entries), comparisons per key

| s | n=2^16 plain | mix | n=2^20 plain | mix | n=2^24 plain | mix | η plain (2^24) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 7.99 | 4.97 | 11.2 | 5.35 | 12.8 | 9.07 | 1.2e6 |
| 256 | 5.87 | 1.72 | 8.34 | 1.60 | 11.0 | 2.77 | 2.3e5 |
| 4096 | 3.05 | 1.50 | 3.17 | 1.48 | 8.33 | 1.53 | 8.3e4 |
| 2^16 | 1.27 (s=n) | 1.33 | 2.97 | 1.50 | 3.21 | 1.48 | 1.5e4 |
| n | 1.27 | 1.33 | 1.18 | 1.27 | 1.18 | 1.27 | 0.2 |
| `sort_unstable` | 16.7 | | 20.7 | | 24.7 | | |

Plain sample models degrade erratically (a bucket the sample missed becomes one huge tie
group); the uniform mixture makes the cost flat in both `s` (≥ 256) and `n`. The residual
growth at s = 16 is the end groups: keys outside the sample's `[min, max]` clamp to one
prediction (expected `2n/(s+1)` of them).

## Verdict

- **Search: bound confirmed, useful.** Comparisons follow `2.03 log2(1+η) + 2.6`
  exactly; with a radix-table predictor they are flat in n (slope 0 vs 1.000 for binary
  search) and the time is 8.3–11× better than `partition_point` at 2^26. It is not better
  than `crate::interp` (same predictor, same `O(log η)`): a tie at 2^26, ≈ 3× slower
  at 2^16–2^20.
- **Sort: bound confirmed in comparisons, not in time.** Comparisons/key are constant in n
  for fixed displacement and follow `1.72 · Σ log2(2+η)/n`. Time never crosses
  `sort_unstable` except for near-exact predictions (e ≤ 2) at n ≤ 10^6, and never
  crosses radix sort: the advantage lives in the comparison model, and integer keys are
  not in it. It pays where a comparison is expensive (strings, remote calls, human
  judgement), which these benches do not model.
- **The η measure is the wrong lens for learned predictors.** Reversed, shifted and
  monotone predictions cost 1.5–3 comparisons/key at maximal η; the sample-built CDF
  models cost 1.3–2 at η ≈ n/√s.

## Possible new bound

Question: does a predictor built from an O(s)-size sample (our radix-sort sample front
end) give expected η bounds that make Displacement Sort `O(n log log n)` or `O(n)` on
smooth inputs (cf. PCF Learned Sort, Sato & Matsui,
[arXiv 2405.07122](https://arxiv.org/abs/2405.07122): `O(n log log n)` expected for
`0 < σ1 ≤ f ≤ σ2` on a compact domain)?

**Through η: no (proof sketch).** Let keys be i.i.d. continuous with CDF F, and let p̂
depend on a key x and on an s-key sample S (s ≤ n/2), not on the other keys. The true rank
of x is `r = |S ∩ (−∞, x)| + B` with `B ~ Bin(n − s − 1, F(x))` independent of
(x, S). A binomial with variance `v` puts mass `O(1/√v)` on each integer (local CLT), so
for any p̂, `P(|p̂ − r| ≤ ε√v) = O(ε)`. Hence `E log2(2 + η) ≥ ½ log2((n − s)F(1−F)) −
O(1)`, and averaging over x, **`E Σ log2(2+η_i) ≥ (n/2) log2 n − O(n)`**. No
sample-only predictor lets Theorem 1.3 certify better than about half of `n log2 n`.
Measured Σlog/key for s = √n: 10.4, 13.9, 14.5 at n = 10^5, 10^6, 10^7, against
½ log2 n = 8.3, 10.0, 11.6. (Unproven details: a uniform local-CLT constant, and keys
with F(x) near 0 or 1, which contribute less but are a vanishing fraction.)

**Through the local measure: yes, O(n), for monotone predictors.** The proof of Theorem
1.3 only uses `d_i ≤ |p(i) − p(i−1)| + 1`, the distance between consecutive arrivals.

*Proposition M (proved).* If p̂ is non-decreasing in the key, Displacement Sort with any
finger structure inserting at distance d in `O(log(2+d))` comparisons uses
`O(n + Σ_g c_g log(2 + c_g))` comparisons, where `c_g = |{i : p̂(i) = g}|`,
independently of η.
*Proof.* Monotonicity gives `p̂(a) < p̂(b) ⇒ a ≤ b`, so every key of group g is ≥ every
key of earlier groups, and equal keys are inserted after existing ones; group g therefore
occupies the top of the structure while it is being inserted. Its first key lands after
all previous keys, at distance ≤ `c_{g'} + 1` from the finger (g' the previous non-empty
group); each later key lands within g's block, distance ≤ `c_g`. Summing:
`Σ_g [O(log(2 + c_{g'})) + c_g · O(log(2 + c_g))]`. ∎
Measured: monotone `r/2` (η ≈ n/4, Σlog 17.5) costs 1.50/key; groups of 1024 cost
14.2/key ≈ 1.4 log2 1024.

*Corollary L (sketch).* Keys i.i.d. with density `f ≤ σ2` on `[a, b]` (no lower bound
σ1). p̂ = `⌊n F̂⌋` with `F̂ = ½ F_hist + ½ U`, where `F_hist` is any sample histogram CDF
over `[min S, max S]` and `U` is the uniform CDF on the same interval
(`RadixModel::from_sample(..).mix_uniform(1, 2)`), and `s ≥ log2 n` sample keys. Then
**`E[comparisons] = O(n log(2 + σ2 (b − a)))`, i.e. O(n)**, the worst case stays
`O(n log n)`, and expected time is also O(n) (counting sort by p̂ plus amortized finger
inserts).
*Sketch.* On `[min S, max S]`, `F̂' ≥ 1/(4(b − a))` (the uniform half spreads over whole
power-of-two buckets, at most twice the sample range), so `F̂(X)` has density
`≤ K = 4σ2(b − a)` and a group (a cell of width 1/n in F̂-space) has mass ≤ K/n. For a
fixed key, its group's other members follow `Bin(n − 1, ≤ K/n)`, so by Jensen
`E log2(2 + c_{g(i)}) ≤ log2(3 + K)`, and Proposition M gives `O(n log(3 + K))`. The two
end groups (keys outside the sample range) hold `Bin(n, 2/(s+1))` keys in expectation and
cost `O((n/s) log n) = O(n)` for `s ≥ log2 n`. Conditioning on S leaves the other n − s
keys i.i.d., and the s sample keys add at most `O(s log n)`. With `LOG` bucketing the same
argument applies to the density of the bucket coordinate (exponent + mantissa of
`x − min`), which covers the exp and log-normal inputs above.
Measured: 1.3–1.8 comparisons/key for all four distributions at n up to 10^7 with
s = √n, and flat in s (≥ 256 for n ≤ 2^20, ≥ 1024 at 2^24).

**What is new and what is not.**
- Against Bai–Coester: Proposition M is a one-line strengthening of their proof (it is
  Mannila's Loc bound for local insertion sort, specialised to monotone predictors), but
  combined with the η lower bound it shows their error measure cannot explain learned-CDF
  predictors.
- Against PCF Learned Sort: Corollary L gives O(n) instead of `O(n log log n)` and drops
  `σ1 > 0`, at the same robustness (`O(n log n)` worst case). Their `log log n` comes
  from recursing on `n^d`-size buckets, not from the problem.
- Against classical distributive sorting: **not new**. Equal-width bucket sort with n
  buckets is expected linear for any density with `∫ f² < ∞` on a compact support
  (Devroye & Klincsek 1981; Devroye, *Lecture Notes on Bucket Algorithms*, 1986), which
  includes bounded densities. With an `O(c log c)` in-bucket cost (our finger insertion),
  the condition should relax to `∫ f log(1 + f) < ∞`: the heuristic is that `c_g` is
  locally `≈ Poisson(f(x)(b − a))`. **Unproven here**, and Devroye's book may already
  contain it; we could not check.
- Search: the same reasoning gives `E cmp ≤ 2 log2(1 + E η) + O(1)` with `E η =
  O(√(n/M))` for a radix table of M buckets on bounded densities (in-bucket order
  statistics). O(1) at M = n/16 (measured 2.97 flat), `O(log log n)` at `M = n / log n`
  with `o(n)` memory. That is the RadixSpline/learned-index bound; constants only.

So the sample tactic gives **no** better bound through the paper's η, and **O(n)
expected comparisons and time** through the local measure, but that bound is the
classical bucket-sort bound wearing a learned predictor; only the robustness pairing and
the possible `∫ f log f` condition go beyond it, and the latter is unproven.
