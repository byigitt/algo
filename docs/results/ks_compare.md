# Kolmogorov identity testing: paper rule at its batch size (~L⁴ words) vs prefix rule (~L³ words)

Real-stream, head-to-head test of the two decision rules from
`docs/asymptotic/open_ks_memory.md`. Code: `examples/ks_compare.rs`.

## Setup

* $D^*=U[0,1)$. $L=\lg(1/\varepsilon)+2$, so $\varepsilon=2^{-(L-2)}$. $n=C/\varepsilon^2$ samples per trial.
* Alternatives sit at Kolmogorov distance exactly $\varepsilon$. They are the shapes from `ks_memory_sim`:
  * `trail` is the Lemma 5 hard case: a log-cusp centred at a run-free $y$, so every dyadic
    bucket moves by only $O(\varepsilon/L)$.
  * `tent` is $(\varepsilon-|u-y|)_+$ at a random $y$.
  * `global` is $2\varepsilon(\min(2u,1)-u)$.
* Counting follows the paper's schedule (arXiv 2410.22123 §3) with $c=C$. Level $j\in[L]$ has
  $2^j$ buckets. They are counted $\min(2^j,B)$ at a time, each batch for
  $t_j=n\min(1,B/2^j)$ samples, and all levels run in parallel on the same samples.
* Each trial draws **one** stream and feeds every sample to two counter structures, one with
  $B_2=2^{\lceil\lg L^2\rceil}$ and one with $B_3=2^{\lceil\lg L^3\rceil}$. Both rules are evaluated
  on each structure, so all four configurations see identical samples.
  * **paper rule**: $\max_v|e_v|/(\varepsilon\max(1/j^2,1/(\lg(1/\varepsilon)+3)))$. The paper
    rejects above $1/20$.
  * **prefix rule**: $\max_k|\sum_{v\in\mathcal C(k)}e_v|/\varepsilon$, computed online with
    pending (max, min) pairs.
* Configurations:
  1. paper rule at $B_3$, the paper's own memory;
  2. prefix rule at $B_2$;
  3. paper rule at $B_2$ and prefix rule at $B_3$, the equal-memory controls.
* Thresholds come from the null runs. Even-indexed null trials set the 95% quantile, and
  odd-indexed null trials give the **held-out** FPR. Power is the fraction of alternative trials
  above the threshold.
* **words** is the measured peak. For the paper rule it counts live counters. For the prefix rule
  it counts counters plus the peak number of pending values.
* The streaming prefix statistic was checked against brute force over all $2^L$ prefixes
  ($L\le8$, 24 runs): the maximum difference is $0$.
* Hardware: M4, 10 threads across trials. The run is `--release`.

**Timing.** "joint s/trial" is the mean wall time of one trial, measured inside the 10-thread pool.
One trial covers sampling plus both counter structures. "isolated s/trial" is one configuration
alone on a `tent` stream, with sampling included; the five timing runs (four configurations plus
sampler-only) ran at the same time. The isolated numbers barely differ between configurations,
so the extra work of the prefix DP does not show up. The cost is the $L$ counter updates per
sample plus inverse-CDF sampling, and the timings are memory-bound under contention. A single
uncontended null trial at $L=12$, $C=16$ took 0.98 s for both structures together.

## Results, C = 4

Trials (null / per alternative): $L=8$: 2000/600; $L=10$: 1000/400; $L=12$: 400/200;
$L=14$: 60/30, cut down to fit the time budget. At $L=14$ each power value has a standard error
of about 0.08, and the threshold comes from only 30 null runs.

**L = 8** (ε = 2⁻⁶, n = 2¹⁴, B₂ = 64, B₃ = 512 ≥ 2^L, so config 1 is unbatched). Joint 0.02 s/trial.

| config | B | words | thr (×ε) | held-out FPR | trail | tent | global | isolated s/trial |
|---|---|---|---|---|---|---|---|---|
| 1. paper rule | 512 | 510 | 4.078 | 0.044 | 0.637 | 1.000 | 0.558 | 0.01 |
| 2. prefix rule | 64 | 446 | 0.703 | 0.071 | 0.918 | 0.853 | 0.950 | 0.01 |
| 3a. paper rule (eq-mem) | 64 | 254 | 4.078 | 0.044 | 0.637 | 1.000 | 0.558 | 0.01 |
| 3b. prefix rule (eq-mem) | 512 | 766 | 0.652 | 0.068 | 0.940 | 0.905 | 0.947 | 0.01 |

**L = 10** (ε = 2⁻⁸, n = 2¹⁸, B₂ = 128, B₃ = 1024 = 2^L, so config 1 is unbatched). Joint 0.11 s/trial.

| config | B | words | thr (×ε) | held-out FPR | trail | tent | global | isolated s/trial |
|---|---|---|---|---|---|---|---|---|
| 1. paper rule | 1024 | 2046 | 4.232 | 0.040 | 0.403 | 1.000 | 0.568 | 0.07 |
| 2. prefix rule | 128 | 1150 | 0.719 | 0.062 | 0.887 | 0.818 | 0.965 | 0.07 |
| 3a. paper rule (eq-mem) | 128 | 638 | 4.232 | 0.040 | 0.403 | 1.000 | 0.568 | 0.07 |
| 3b. prefix rule (eq-mem) | 1024 | 3070 | 0.661 | 0.050 | 0.930 | 0.858 | 0.958 | 0.06 |

**L = 12** (ε = 2⁻¹⁰, n = 2²², B₂ = 256, B₃ = 2048). Joint 1.29 s/trial.

| config | B | words | thr (×ε) | held-out FPR | trail | tent | global | isolated s/trial |
|---|---|---|---|---|---|---|---|---|
| 1. paper rule | 2048 | 6142 | 4.764 | 0.020 | 0.210 | 1.000 | 0.485 | 0.76 |
| 2. prefix rule | 256 | 2814 | 0.719 | 0.095 | 0.840 | 0.850 | 0.980 | 0.79 |
| 3a. paper rule (eq-mem) | 256 | 1534 | 4.764 | 0.020 | 0.210 | 1.000 | 0.485 | 0.75 |
| 3b. prefix rule (eq-mem) | 2048 | 10238 | 0.645 | 0.105 | 0.925 | 0.920 | 0.985 | 0.76 |

**L = 14** (ε = 2⁻¹², n = 2²⁶, B₂ = 256, B₃ = 4096). Joint 22.6 s/trial. Few trials.

| config | B | words | thr (×ε) | held-out FPR | trail | tent | global | isolated s/trial |
|---|---|---|---|---|---|---|---|---|
| 1. paper rule | 4096 | 16382 | 5.539 | 0.067 | 0.100 | 1.000 | 0.333 | 12.7 |
| 2. prefix rule | 256 | 3838 | 0.813 | 0.033 | 0.800 | 0.667 | 0.933 | 12.7 |
| 3a. paper rule (eq-mem) | 256 | 2046 | 5.539 | 0.067 | 0.100 | 1.000 | 0.333 | 12.7 |
| 3b. prefix rule (eq-mem) | 4096 | 28670 | 0.679 | 0.033 | 0.867 | 0.800 | 0.933 | 12.6 |

## Results, C = 16 (L = 14 dropped: about 90 s per trial)

Trials (null / per alternative): $L=8$: 1000/400; $L=10$: 600/300; $L=12$: 200/100.

| L | config | B | words | thr (×ε) | held-out FPR | trail | tent | global | joint s/trial | isolated s/trial |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 1. paper rule | 512 | 510 | 2.030 | 0.066 | 1.000 | 1.000 | 1.000 | 0.03 | 0.02 |
| 8 | 2. prefix rule | 64 | 446 | 0.358 | 0.052 | 1.000 | 1.000 | 1.000 | | 0.02 |
| 8 | 3a. paper (eq-mem) | 64 | 254 | 2.030 | 0.066 | 1.000 | 1.000 | 1.000 | | 0.03 |
| 8 | 3b. prefix (eq-mem) | 512 | 766 | 0.331 | 0.054 | 1.000 | 1.000 | 1.000 | | 0.03 |
| 10 | 1. paper rule | 1024 | 2046 | 2.041 | 0.063 | 1.000 | 1.000 | 0.993 | 0.36 | 0.20 |
| 10 | 2. prefix rule | 128 | 1150 | 0.363 | 0.050 | 1.000 | 1.000 | 1.000 | | 0.21 |
| 10 | 3a. paper (eq-mem) | 128 | 638 | 2.041 | 0.063 | 1.000 | 1.000 | 0.993 | | 0.20 |
| 10 | 3b. prefix (eq-mem) | 1024 | 3070 | 0.319 | 0.070 | 1.000 | 1.000 | 1.000 | | 0.20 |
| 12 | 1. paper rule | 2048 | 6142 | 2.359 | 0.020 | 1.000 | 1.000 | 0.990 | 5.75 | 3.31 |
| 12 | 2. prefix rule | 256 | 2814 | 0.349 | 0.100 | 1.000 | 1.000 | 1.000 | | 3.42 |
| 12 | 3a. paper (eq-mem) | 256 | 1534 | 2.359 | 0.020 | 1.000 | 1.000 | 0.990 | | 3.31 |
| 12 | 3b. prefix (eq-mem) | 2048 | 10238 | 0.318 | 0.080 | 1.000 | 1.000 | 1.000 | | 3.30 |

At $C=16$, every configuration detects every alternative, so this run cannot tell the rules apart.
The comparison that matters is $C=4$.

## Verdict

**Memory actually used.** The paper rule at $B_3$ uses 510 / 2046 / 6142 / 16382 words for
$L$ = 8 / 10 / 12 / 14. That is $0.12$–$0.43\,L^4$: only levels $j>\lg B$ are batched, and at
$L\le10$, $B_3\ge2^L$, so configuration 1 is just the full unbatched histogram. The prefix rule at
$B_2$ uses 446 / 1150 / 2814 / 3838 words, about $0.9$–$1.6\,L^3$. That is fewer words than
configuration 1 at every $L$, and about 4× fewer at $L=14$.

**Prefix rule at ~L³ vs paper rule at ~L⁴ (C = 4):**

* **`trail`: the prefix rule wins clearly.** Power is 0.92 / 0.89 / 0.84 / 0.80 against
  0.64 / 0.40 / 0.21 / 0.10. The paper rule's power falls steadily with $L$, as Lemma 5 predicts.
  The prefix rule's power also drifts down slightly; the $L=14$ value is noisy (±0.08).
* **`global`: the prefix rule wins clearly.** Power is 0.95–0.98 against 0.33–0.57.
* **`tent`: the paper rule wins.** It has power 1.00 at every $L$, against 0.82–0.85 for the
  prefix rule (0.67 at $L=14$). A single-scale bump moves a few buckets by $\Theta(\varepsilon)$,
  which is exactly what a per-bucket max detects, while the prefix statistic pays for a union over
  $2^L$ prefixes. So "matches or beats" holds for `trail` and `global` but **not** for `tent`.

**Equal memory.** The paper rule's statistic came out *identical* at $B_2$ and $B_3$, to four
decimals in the threshold and in every power value, at every $L$ and both $C$. Giving the paper
rule $L^3$ batches instead of $L^2$ changed nothing.

* [INFERENCE] The likely reason is that the per-bucket maximum is always attained at a coarse level
  $j\le\lg B_2$. Levels that shallow have identical counters in both structures. With the
  weight $\max(1/j^2,1/(L+1))$, the normalized null noise $j^2\sqrt{2^{-j}/C}$ peaks around
  $j\approx3$–$5$, so fine levels never set the maximum.
* So in this experiment the paper rule's extra memory is inert. Its weakness on `trail` and
  `global` comes from its statistic and weights, not from batch noise. The data therefore do
  **not** confirm the write-up's mechanism ("the per-bucket rule needs $B\sim L^3$ at the fine
  levels"). They show a better statistic, and memory plays no part in the paper rule's result.
* The prefix rule gains a little from $B_3$. At $L=12$, power goes from 0.84 / 0.85 / 0.98 to
  0.93 / 0.92 / 0.99 for 3.6× the words. Even at $B_3$ it still trails the paper rule on `tent`.

**Caveats.**

* Held-out FPRs scatter around 5%. The prefix rule reads 0.095 and 0.105 at $L=12$, $C=4$, with
  200 held-out runs, so its power there may be inflated by a few points. The paper rule reads
  0.02, which makes it conservative there.
* Each $L=14$ row rests on 30 calibration nulls and 30 runs per alternative.
* The thresholds are calibrated, so the paper's constant ($1/20$, which presumes a huge $c$) is
  not tested. At $C=4$ the calibrated per-bucket threshold is 4.1–5.5 in units of
  $\varepsilon\max(1/j^2,1/(L+1))$, about 80–110× the paper's $\Delta$.
* These are finite sizes with $C\le16$. They do not test the asymptotic $L^3$ vs $L^4$ scaling,
  which needs larger $L$. For that, see the Gaussian-surrogate Part 3 in `open_ks_memory.md`.

## Reproduce

```
cargo build --release --example ks_compare
./target/release/examples/ks_compare --c 4 --plan 8:2000:600,10:1000:400,12:400:200,14:60:30    # ~8.7 min on 10 threads
./target/release/examples/ks_compare --c 16 --plan 8:1000:400,10:600:300,12:200:100             # ~6 min
```

Plan entries are `L:null_trials:alt_trials`, and `--c` must be a power of two. Seeds are fixed
per (L, alternative, trial), so reruns give the same results.
