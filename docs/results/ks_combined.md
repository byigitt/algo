# Combining the per-bucket and prefix KS tests

**The joint B₂ rule recovered every tent, with a measurable cost on trail.** At L=14 it raised tent detections from 1,063 to 1,500 on the same 1,500 streams. Trail detections fell from 1,217 to 1,112, and global detections fell from 1,429 to 1,385. It used 3,839 peak words, one more than prefix alone. On buffered leaves the AVX2 implementation processed both statistics in 0.432 ns/sample at this depth, versus 1.013 for the scalar deepest feed and 7.669 for the per-level feed.

## Experiment

Each trial uses ε = 2⁻⁽ᴸ⁻²⁾ and n = 4/ε². The simulator draws one leaf at a time from the replication's dyadic-grid inverse CDF. The null is uniform. Trail is a log-cusp at a run-free center, tent is a single triangular bump at a random center, and global is a broad triangular CDF shift. Each alternative has Kolmogorov distance ε before discretization. Each (L, law, trial) has its own xoroshiro128++ stream, using trial offset 2³³ to keep this cohort disjoint from the earlier replication. All four rules at a given L see exactly the same trials. [Replication and generator](ks_replicate_x86.md) · [Earlier head-to-head comparison](ks_compare.md)

For B₂ and B₃, round L² and L³ respectively up to powers of two. At level j, a window of min(B, 2ʲ) buckets counts τⱼ = n min(1, B/2ʲ) samples. The tester increments the deepest active bucket and propagates its count upward at closure. If a bucket counted X samples, its signed integer error is a = X(n/τⱼ) − n/2ʲ. The paper score keeps the maximum of |a| min(j², L+1). The prefix score keeps the largest absolute sum of a left-sibling chain, combining pending subtree minima and maxima in place. The joint and Bonferroni decisions read both scores from a single B₂ structure. A separate B₃ structure computes the paper control.

Even-indexed nulls calibrate each rule. Odd-indexed nulls estimate its false-positive rate. The singles take their own nearest-rank 95th percentile. Bonferroni uses the 97.5th percentile of each B₂ score. For joint calibration, sort each B₂ marginal separately, take both order statistics at rank r, and count paired nulls satisfying paper > t₁ **or** prefix > t₂. The union count decreases with r. Binary search finds the two ranks bracketing 5%, selects the closer empirical rate, and resolves an equal distance on the conservative side. Strict comparison accepts ties. Calibration uses only nulls.

The tables count one 64-bit word per counter, one per pending extremum at the observed stack high-water mark, and one for each rule that maintains a paper maximum. The earlier reports omitted the paper maximum from the paper-only total. The B₂ counter and pending contributions are 638 + 512, 1,534 + 1,280, and 2,046 + 1,792. In each case joint testing adds one word to prefix-only. Both contributions are O(B₂L), giving O(L³) tester state. The totals exclude O(L) schedule metadata, constant bookkeeping and vector temporaries. The input buffer, the simulator's CDF and the separate control tester are outside the memory cost of an individual rule.

| L | n per trial | B₂ / B₃ | Calibration nulls | Held-out nulls | Trials per alternative | Wall s |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 262,144 | 128 / 1,024 | 4,000 | 4,000 | 2,500 | 0.83 |
| 12 | 4,194,304 | 256 / 2,048 | 3,000 | 3,000 | 2,000 | 14.83 |
| 14 | 67,108,864 | 256 / 4,096 | 2,000 | 2,000 | 1,500 | 205.77 |

## False positives and power

Entries are percentages with two-sided 95% Wilson intervals in brackets. Each interval is conditional on the fitted thresholds and covers one cell. The Monte Carlo trial pools took 221.4 s in total.

| L | Rule | Peak words | Held-out FPR | Trail power | Tent power | Global power |
|---:|---|---:|---|---|---|---|
| 10 | Paper B₃ | 2,047 | 5.12 [4.48, 5.85] | 39.44 [37.54, 41.37] | 100.00 [99.85, 100.00] | 54.12 [52.16, 56.07] |
| 10 | Prefix B₂ | 1,150 | 5.03 [4.39, 5.75] | 87.96 [86.63, 89.18] | 82.12 [80.57, 83.57] | 96.44 [95.64, 97.10] |
| 10 | Joint B₂ | 1,151 | 5.45 [4.79, 6.20] | 85.48 [84.04, 86.81] | 100.00 [99.85, 100.00] | 94.12 [93.13, 94.98] |
| 10 | Bonferroni B₂ | 1,151 | 5.30 [4.65, 6.04] | 84.84 [83.38, 86.19] | 100.00 [99.85, 100.00] | 93.96 [92.96, 94.83] |
| 12 | Paper B₃ | 6,143 | 6.20 [5.39, 7.12] | 25.05 [23.20, 27.00] | 100.00 [99.81, 100.00] | 49.15 [46.96, 51.34] |
| 12 | Prefix B₂ | 2,814 | 6.07 [5.27, 6.98] | 86.70 [85.14, 88.12] | 80.05 [78.24, 81.74] | 96.05 [95.10, 96.82] |
| 12 | Joint B₂ | 2,815 | 7.10 [6.23, 8.07] | 82.30 [80.57, 83.91] | 100.00 [99.81, 100.00] | 94.25 [93.14, 95.19] |
| 12 | Bonferroni B₂ | 2,815 | 6.93 [6.08, 7.90] | 81.70 [79.95, 83.33] | 100.00 [99.81, 100.00] | 93.95 [92.82, 94.91] |
| 14 | Paper B₃ | 16,383 | 6.05 [5.09, 7.18] | 14.13 [12.46, 15.99] | 100.00 [99.74, 100.00] | 37.47 [35.05, 39.95] |
| 14 | Prefix B₂ | 3,838 | 3.45 [2.74, 4.34] | 81.13 [79.07, 83.03] | 70.87 [68.52, 73.11] | 95.27 [94.07, 96.23] |
| 14 | Joint B₂ | 3,839 | 4.35 [3.54, 5.33] | 74.13 [71.86, 76.29] | 100.00 [99.74, 100.00] | 92.33 [90.88, 93.57] |
| 14 | Bonferroni B₂ | 3,839 | 4.30 [3.50, 5.28] | 73.27 [70.97, 75.44] | 100.00 [99.74, 100.00] | 92.07 [90.59, 93.33] |

### Calibration

Thresholds below are exact integers. Divide by nε = 2ᴸ to recover the score units of the earlier reports. Both B₂ cutoffs in each column use the same rank. The last two columns give the observed calibration union counts.

| L | Joint q | Joint (paper, prefix) | Bonferroni (paper, prefix) | Single paper B₃ / prefix B₂ cutoffs | Joint cal | Bonferroni cal |
|---:|---:|---|---|---|---:|---:|
| 10 | 97.225% | 4,581 / 808 | 4,608 / 815 | 4,347 / 753 | 200/4,000 (5.00%) | 179/4,000 (4.475%) |
| 12 | 97.333% | 20,163 / 3,244 | 20,228 / 3,259 | 18,954 / 3,059 | 150/3,000 (5.00%) | 140/3,000 (4.67%) |
| 14 | 97.450% | 93,840 / 14,272 | 94,065 / 14,384 | 87,735 / 13,231 | 99/2,000 (4.95%) | 97/2,000 (4.85%) |

The joint rule detected 6,000/6,000 tents across the three depths. Its global power stayed within 1.80–2.94 percentage points of prefix alone. Its trail deficit grew from 2.48 to 4.40 to 7.00 points. At L=14 the joint rule gained 17 trails that prefix missed and lost 122 that prefix detected. The corresponding global counts were 2 gained and 46 lost. Joint calibration recovered up to 0.87 points of trail power over Bonferroni.

The joint calibration union reached exactly 5% at L=10 and 12. At L=14, discrete ranks and strict thresholds gave 99/2,000 (4.95%) as the selected closest rate. The held-out joint FPR ranged from 4.35% to 7.10%. At L=12 even the lower Wilson bound was 6.23%. The power comparisons therefore describe the fitted rules, whose realized FPRs differ. The combined rule preserves the observed tent advantage and most global power at O(L³) memory. The seven-point trail cost at the largest depth matters if trails are the primary alternative.

## Tester-only throughput

The machine was an Intel Core Ultra 9 275HX with 8 P-cores, 16 E-cores, 24 logical processors and AVX2, running Windows 11 Home build 26200. The release binary used rustc 1.100.0, LLVM 23.1.5, target `x86_64-pc-windows-gnu` and the crate's fat-LTO release profile. The Monte Carlo run used 24 trial workers. The throughput run used one thread pinned to logical CPU 0, verified after pinning by Intel hybrid CPUID leaf 1Ah (core type 40h).

For each L, all feeds replay the same pre-generated n uniform `u16` leaves at B₂. The per-level reference preserves the `ks_compare` sink-counter update at every level and its floating-point closure, specialized to dyadic leaf input with both scores enabled. The scalar deepest feed uses the replication's level lookup and integer closure. Each timing includes input reads, counter updates, all window closures and final scores. Allocation of the tester before feeding, random generation and equality checks are outside the timer. All implementations get a full warm-up. Three rounds rotate the implementation order. One measurement replays the full stream 64, 4 or 1 times at L = 10, 12 or 14 respectively, with fresh tester state each replay. The input sizes are 0.5, 8 and 128 MiB. The numbers describe throughput with buffered input.

All four feed columns give median ns/sample.

| L | Per-level, both | Deepest, prefix | Deepest, both | AVX2 combined | Speedup vs per-level | Speedup vs scalar both |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 5.513 | 1.080 | 1.031 | 0.322 | 17.1× | 3.2× |
| 12 | 6.527 | 1.094 | 0.996 | 0.317 | 20.6× | 3.1× |
| 14 | 7.669 | 1.079 | 1.013 | 0.432 | 17.7× | 2.3× |

The final vector feed took 0.317–0.432 ns/sample. Against the same scalar combined statistic this was a 3.2×, 3.1× and 2.3× speedup. Against the per-level feed it was 17.1×, 20.6× and 17.7×. The three L=14 vector runs were 0.4974, 0.4323 and 0.3967 ns/sample. Comparisons of differences of a few hundredths of a nanosecond are sensitive to run variability.

### Which changes helped

These are medians in ns/sample from the same three-round optimization run, before removing the slower candidates. All rows compute both statistics. The scalar lookup already hoists window phase and closure out of the sample loop.

| Combined feed | L=10 | L=12 | L=14 |
|---|---:|---:|---:|
| Scalar level lookup, 64-bit counters | 0.987 | 0.979 | 0.984 |
| Scalar level lookup, 32-bit counters | 1.005 | 1.004 | 1.011 |
| Scalar arithmetic index, 64-bit counters | 1.595 | 1.590 | 1.569 |
| Scalar arithmetic index, 32-bit counters | 1.583 | 1.587 | 1.582 |
| AVX2 arithmetic index, 32-bit counters | 0.309 | 0.324 | 0.422 |
| AVX2 arithmetic index, 64-bit counters | 0.338 | 0.313 | 0.384 |

The scalar arithmetic index cost about 60% more time than the scalar level lookup. Computing eight indices together made the arithmetic version faster at every depth. The vector kernel obtains the highest differing bit from a floating-point exponent. Every operand is a positive integer small enough for exact conversion to binary32. All reachable levels have width B, so shifting one level upward subtracts B from the counter base. The kernel applies the eight increments individually to handle duplicate indices correctly. The close routine and its integer arithmetic stay common to both feeds.

A 32-bit counter fits because each counter, including a partially aggregated parent, counts a subset of at most n ≤ 2²⁶ samples here. Narrowing counters brought mixed timing results. The final feed keeps 64-bit counters and uses AVX2 when available, with scalar lookup for tails and other CPUs. Release assertions compare both integer maxima exactly against the straightforward feed. A second check converts the independent per-level reference's floating-point scores back to integer units. The 156 small cases cover random, constant and ordered streams, every power-of-two batch from 2 through 2ᴸ⁺¹ at L=3…8, and windows split into 13-leaf slices to exercise the vector tails. Every full-size throughput replay also checks its scores. Separately, a cross-check against the untouched ks_replicate source compared all three raw scores (paper B₂, prefix B₂ and paper B₃) on trial IDs 2³³ and 2³³+1 for each of the four laws and three depths. All 72 integer comparisons matched. [Example source](../../examples/ks_combined.rs)

## Reproduce on Windows

```powershell
$env:PATH = "$HOME\.cargo\bin;$env:PATH"
$t = [System.IO.Path]::GetTempPath()
$mingwBin = Join-Path (rustc --print sysroot) 'lib/rustlib/x86_64-pc-windows-gnu/bin/self-contained'
Set-Content (Join-Path $t 'sssp-dlltool.cmd') '@zig dlltool %*' -Encoding ascii
$env:Path = "$t;$mingwBin;$env:Path"
$env:RUSTFLAGS = '-C dlltool=sssp-dlltool.cmd'

cargo build --release --example ks_combined
.\target\release\examples\ks_combined.exe --bench
.\target\release\examples\ks_combined.exe
cargo clippy --release --all-targets
```
