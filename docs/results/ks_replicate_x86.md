# Replicating the dyadic Kolmogorov test on Intel x86-64

**The memory saving and all three power rankings replicated.** At L=14 the small-batch prefix rule used 23.4% of the large-batch paper rule's words. It detected 787 versus 142 of 1,000 trails, 957 versus 407 global shifts, and 693 versus 1,000 tents. The fixed-seed replay reproduced the M4 tables' statistical entries to their published precision. Changing the paper batch size changed 4,712 independent trial scores and one held-out decision.

On 28 November 2026 I repeated the M4 experiment at revision `8c60663` on an Intel Core Ultra 9 275HX (24 cores, 24 logical processors), Windows 11 Home build 26200. Both release binaries used rustc 1.100.0, LLVM 23.1.5, target `x86_64-pc-windows-gnu`, and the requested Zig 0.16.0 dlltool wrapper. The Intel runs used 24 trial workers. The M4 reference used 10. I wrote the second example from the mathematical descriptions and kept both earlier example sources unopened. The M4 report identifies the machine but does not name its implementing model. [M4 experiment](ks_compare.md) · [Algorithm and alternatives](../asymptotic/open_ks_memory.md) · [Lebeda and Tětek, §3](https://arxiv.org/pdf/2410.22123)

## Fixed-seed replay

The replay used these PowerShell commands in order. The two batch sizes are B₂ = next power of two ≥ L² and B₃ = next power of two ≥ L³. The paper specifies an order of growth for its batch size. B₃ is the M4 experiment's concrete choice. “Paper B₂” and “prefix B₃” are the shared-batch controls. The prefix rule stores extra values even at the same B. [Lebeda and Tětek, §3](https://arxiv.org/pdf/2410.22123)

```powershell
$env:PATH = "$HOME\.cargo\bin;$env:PATH"
$t = [System.IO.Path]::GetTempPath()
$mingwBin = Join-Path (rustc --print sysroot) 'lib/rustlib/x86_64-pc-windows-gnu/bin/self-contained'
Set-Content (Join-Path $t 'sssp-dlltool.cmd') '@zig dlltool %*' -Encoding ascii
$env:Path = "$t;$mingwBin;$env:Path"
$env:RUSTFLAGS = '-C dlltool=sssp-dlltool.cmd'

cargo build --release --example ks_compare
./target/release/examples/ks_compare --c 4 --plan 8:2000:600,10:1000:400,12:400:200,14:60:30
./target/release/examples/ks_compare --c 16 --plan 8:1000:400,10:600:300,12:200:100
```

The Intel build took 11.37 s. Whole-command wall times were **208.00 s at C=4** (M4 approximately 522 s) and **118.21 s at C=16** (M4 approximately 360 s). Both replay commands reported zero prefix error in their self-checks. The timings below include different hardware and worker counts. The machines' scheduling and contention can change these wall times without changing which trials contribute to each rejection count.

| C | L | Null / per alt | Joint s/trial M4 / Intel | Intel trial pool s | Intel sampler-only s |
|---:|---:|---:|---:|---:|---:|
| 4 | 8 | 2000 / 600 | 0.02 / 0.02 | 2.9 | 0.01 |
| 4 | 10 | 1000 / 400 | 0.11 / 0.07 | 6.7 | 0.02 |
| 4 | 12 | 400 / 200 | 1.29 / 0.93 | 39.3 | 0.19 |
| 4 | 14 | 60 / 30 | 22.6 / 21.32 | 141.0 | 2.66 |
| 16 | 8 | 1000 / 400 | 0.03 / 0.03 | 3.2 | 0.01 |
| 16 | 10 | 600 / 300 | 0.36 / 0.30 | 18.8 | 0.05 |
| 16 | 12 | 200 / 100 | 5.75 / 4.28 | 91.4 | 0.50 |

All 28 rows agree on B, peak words and the four rejection rates. At the stated denominators the displayed rates uniquely identify their integer rejection counts. All 28 thresholds agree within the precision of the M4 tables (largest difference between printed decimals 0.0005). The M4 report publishes three decimal places and the binary prints four. Recovering the underlying floating-point bit patterns or individual M4 trials from that report is impossible. There is no observed statistical discrepancy to attribute to floating point, RNG or thread scheduling.

A single entry below gives the common M4 and Intel value. Paired columns give M4 first. Of the 28 isolated times, seven agree at displayed precision. Intel minus M4 ranges from −0.05 to +3.97 s/trial. Two of seven joint times agree at displayed precision. The largest joint difference is −1.47 s/trial at C=16, L=12. At C=16 the paper's global power is 0.993 and 0.990 at L=10 and 12 on both machines, despite the M4 narrative describing complete detection.

| C | L | Rule | B | Words | Threshold M4 / Intel | FPR | Trail | Tent | Global | Isolated s M4 / Intel |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8 | paper B₃ | 512 | 510 | 4.078 / 4.0781 | 0.044 | 0.637 | 1.000 | 0.558 | 0.01 / 0.01 |
| 4 | 8 | prefix B₂ | 64 | 446 | 0.703 / 0.7031 | 0.071 | 0.918 | 0.853 | 0.950 | 0.01 / 0.01 |
| 4 | 8 | paper B₂ | 64 | 254 | 4.078 / 4.0781 | 0.044 | 0.637 | 1.000 | 0.558 | 0.01 / 0.01 |
| 4 | 8 | prefix B₃ | 512 | 766 | 0.652 / 0.6523 | 0.068 | 0.940 | 0.905 | 0.947 | 0.01 / 0.02 |
| 4 | 10 | paper B₃ | 1024 | 2046 | 4.232 / 4.2324 | 0.040 | 0.403 | 1.000 | 0.568 | 0.07 / 0.07 |
| 4 | 10 | prefix B₂ | 128 | 1150 | 0.719 / 0.7188 | 0.062 | 0.887 | 0.818 | 0.965 | 0.07 / 0.07 |
| 4 | 10 | paper B₂ | 128 | 638 | 4.232 / 4.2324 | 0.040 | 0.403 | 1.000 | 0.568 | 0.07 / 0.07 |
| 4 | 10 | prefix B₃ | 1024 | 3070 | 0.661 / 0.6611 | 0.050 | 0.930 | 0.858 | 0.958 | 0.06 / 0.07 |
| 4 | 12 | paper B₃ | 2048 | 6142 | 4.764 / 4.7639 | 0.020 | 0.210 | 1.000 | 0.485 | 0.76 / 1.08 |
| 4 | 12 | prefix B₂ | 256 | 2814 | 0.719 / 0.7192 | 0.095 | 0.840 | 0.850 | 0.980 | 0.79 / 1.09 |
| 4 | 12 | paper B₂ | 256 | 1534 | 4.764 / 4.7639 | 0.020 | 0.210 | 1.000 | 0.485 | 0.75 / 1.06 |
| 4 | 12 | prefix B₃ | 2048 | 10238 | 0.645 / 0.6453 | 0.105 | 0.925 | 0.920 | 0.985 | 0.76 / 1.06 |
| 4 | 14 | paper B₃ | 4096 | 16382 | 5.539 / 5.5389 | 0.067 | 0.100 | 1.000 | 0.333 | 12.7 / 16.65 |
| 4 | 14 | prefix B₂ | 256 | 3838 | 0.813 / 0.8128 | 0.033 | 0.800 | 0.667 | 0.933 | 12.7 / 16.67 |
| 4 | 14 | paper B₂ | 256 | 2046 | 5.539 / 5.5389 | 0.067 | 0.100 | 1.000 | 0.333 | 12.7 / 16.40 |
| 4 | 14 | prefix B₃ | 4096 | 28670 | 0.679 / 0.6785 | 0.033 | 0.867 | 0.800 | 0.933 | 12.6 / 16.53 |
| 16 | 8 | paper B₃ | 512 | 510 | 2.030 / 2.0303 | 0.066 | 1.000 | 1.000 | 1.000 | 0.02 / 0.03 |
| 16 | 8 | prefix B₂ | 64 | 446 | 0.358 / 0.3584 | 0.052 | 1.000 | 1.000 | 1.000 | 0.02 / 0.02 |
| 16 | 8 | paper B₂ | 64 | 254 | 2.030 / 2.0303 | 0.066 | 1.000 | 1.000 | 1.000 | 0.03 / 0.02 |
| 16 | 8 | prefix B₃ | 512 | 766 | 0.331 / 0.3311 | 0.054 | 1.000 | 1.000 | 1.000 | 0.03 / 0.02 |
| 16 | 10 | paper B₃ | 1024 | 2046 | 2.041 / 2.0413 | 0.063 | 1.000 | 1.000 | 0.993 | 0.20 / 0.16 |
| 16 | 10 | prefix B₂ | 128 | 1150 | 0.363 / 0.3625 | 0.050 | 1.000 | 1.000 | 1.000 | 0.21 / 0.17 |
| 16 | 10 | paper B₂ | 128 | 638 | 2.041 / 2.0413 | 0.063 | 1.000 | 1.000 | 0.993 | 0.20 / 0.15 |
| 16 | 10 | prefix B₃ | 1024 | 3070 | 0.319 / 0.3193 | 0.070 | 1.000 | 1.000 | 1.000 | 0.20 / 0.22 |
| 16 | 12 | paper B₃ | 2048 | 6142 | 2.359 / 2.3589 | 0.020 | 1.000 | 1.000 | 0.990 | 3.31 / 3.98 |
| 16 | 12 | prefix B₂ | 256 | 2814 | 0.349 / 0.3485 | 0.100 | 1.000 | 1.000 | 1.000 | 3.42 / 3.93 |
| 16 | 12 | paper B₂ | 256 | 1534 | 2.359 / 2.3589 | 0.020 | 1.000 | 1.000 | 0.990 | 3.31 / 3.90 |
| 16 | 12 | prefix B₃ | 2048 | 10238 | 0.318 / 0.3183 | 0.080 | 1.000 | 1.000 | 1.000 | 3.30 / 4.13 |

## Independent implementation

Each trial draws one stream and feeds both schedules the same leaf ID for each sample. A level-j window lasts τ = n min(1, B/2ʲ) draws. Its active spatial window contains the active windows below it. The implementation increments the deepest matching counter on arrival, then passes counts to its parent as each window closes. This gives each active ancestor its count by the time its estimate is needed. Each parent closes after its children. [Independent Rust example](../../examples/ks_replicate.rs)

The score arithmetic is exact on an integer lattice. Each bucket contributes n eᵥ = Xᵥ(n/τ) − n/2ʲ. For the paper score, multiply its absolute value by min(j², L+1), the reciprocal of the specified weight. For the prefix score, a stack holds the smallest and largest prefix sum inside each pending subtree. A parent compares its left child's range with its right child's range shifted by the left bucket error. Children are overwritten in place. Dividing the two integer maxima by nε gives the thresholds' units in the tables.

Peak words use the M4 counting convention. The paper rule counts the reserved counters at all levels. The prefix rule adds two words per live stack entry at the measured high-water mark. A 64-bit count or signed extremum takes one word here. The stack reserves at most min(B,2ᴸ)(1 + max(0,L−lg B))/2 pairs. The table excludes O(L) level metadata, constant bookkeeping, the simulator's CDF table and storage for Monte Carlo results. It measures each configuration's statistic state, even though both rules share the same counters in the paired run.

The generator uses xoroshiro128++ with independently chosen tuple-based seeds mixed by the SplitMix64 finalizer. For each draw it inverts the alternative CDF at dyadic grid edges using a fresh 53-bit uniform variate. This samples individual observations at exactly the resolution the tester uses. The null has F(u)=u. For trail, 26 independent binary pairs 01/10 choose the center, R=1/4, and bisection selects the smaller root of d ln(R/d)=ε. The CDF adds the log-cusp of Lemma 5. For tent I chose a center uniform on [1/4,3/4] since §6 says only “random”. The bump always fits inside [0,1]. Global adds 2ε min(u,1−u). CDF edges are rounded onto the generator's 53-bit grid. [Alternatives, Lemma 5 and §6](../asymptotic/open_ks_memory.md)

The exhaustive check sweeps L=3…8, all power-of-two batch sizes from 2 through 2ᴸ⁺¹, and four small streams per setting. A separate oracle counts each bucket directly on the prescribed subsequence, then enumerates all 2ᴸ prefix sums from those counts. Every finalized counter and every online prefix maximum agreed exactly in 156 cases, including unbatched and multibatch schedules. The oracle also checks the weighted paper score by floating-point division to absolute tolerance 10⁻¹² before the final rerun.

For each configuration the even null trials set the nearest-rank 95th percentile. Rejection begins one integer lattice unit above it, so ties at the quantile are accepted. Odd null trials estimate the held-out FPR. Power estimates use fresh trial seeds. Each table cell's interval is a two-sided 95% Wilson score interval conditional on the calibrated threshold. The intervals omit calibration uncertainty and simultaneous coverage across cells. The configurations are paired within a trial.

```powershell
cargo build --release --example ks_replicate
./target/release/examples/ks_replicate
```

## Confirmation at n = 4/ε²

The 24-worker confirmation took **167.97 s**. A repeat from the final source took 174.57 s and reproduced every reported non-timing number. Pilot, confirmation and verification together took 375.27 s. Thresholds were fixed independently for each rule and batch size. The same trials underlie all four rows at each L.

| L | ε | Samples per trial | Calibration null | Held-out null | Per alternative | Intel wall s |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1/256 | 262,144 | 4,000 | 4,000 | 2,500 | 0.952 |
| 12 | 1/1024 | 4,194,304 | 3,000 | 3,000 | 2,000 | 18.414 |
| 14 | 1/4096 | 67,108,864 | 1,200 | 1,200 | 1,000 | 148.507 |

Probability cells show M4 / **independent Intel** [Intel 95% CI]. B and peak words coincide on both machines. At L=10 the paper trail powers round to the same three decimals. Their exact rejection counts are 939 and 940.

| L | Rule | B | Peak words | Threshold M4 / Intel | Held-out FPR | Trail | Tent | Global |
|---:|---|---:|---:|---:|---|---|---|---|
| 10 | paper B₃ | 1024 | 2046 | 4.232 / 4.28711 | 0.040 / **0.044** [0.038, 0.050] | 0.403 / **0.376** [0.357, 0.395] | 1.000 / **1.000** [0.998, 1.000] | 0.568 / **0.522** [0.502, 0.542] |
| 10 | prefix B₂ | 128 | 1150 | 0.719 / 0.74316 | 0.062 / **0.050** [0.043, 0.057] | 0.887 / **0.872** [0.858, 0.884] | 0.818 / **0.816** [0.800, 0.831] | 0.965 / **0.959** [0.951, 0.966] |
| 10 | paper B₂ | 128 | 638 | 4.232 / 4.28711 | 0.040 / **0.044** [0.038, 0.050] | 0.403 / **0.376** [0.357, 0.395] | 1.000 / **1.000** [0.998, 1.000] | 0.568 / **0.522** [0.502, 0.542] |
| 10 | prefix B₃ | 1024 | 3070 | 0.661 / 0.67188 | 0.050 / **0.047** [0.041, 0.054] | 0.930 / **0.916** [0.904, 0.926] | 0.858 / **0.895** [0.883, 0.907] | 0.958 / **0.960** [0.952, 0.967] |
| 12 | paper B₃ | 2048 | 6142 | 4.764 / 4.62549 | 0.020 / **0.059** [0.051, 0.068] | 0.210 / **0.235** [0.217, 0.254] | 1.000 / **1.000** [0.998, 1.000] | 0.485 / **0.492** [0.470, 0.513] |
| 12 | prefix B₂ | 256 | 2814 | 0.719 / 0.75391 | 0.095 / **0.045** [0.038, 0.053] | 0.840 / **0.852** [0.836, 0.867] | 0.850 / **0.796** [0.778, 0.813] | 0.980 / **0.947** [0.936, 0.956] |
| 12 | paper B₂ | 256 | 1534 | 4.764 / 4.62549 | 0.020 / **0.059** [0.051, 0.068] | 0.210 / **0.235** [0.217, 0.254] | 1.000 / **1.000** [0.998, 1.000] | 0.485 / **0.492** [0.470, 0.513] |
| 12 | prefix B₃ | 2048 | 10238 | 0.645 / 0.67920 | 0.105 / **0.046** [0.039, 0.054] | 0.925 / **0.917** [0.904, 0.928] | 0.920 / **0.883** [0.868, 0.896] | 0.985 / **0.947** [0.936, 0.956] |
| 14 | paper B₃ | 4096 | 16382 | 5.539 / 5.29639 | 0.067 / **0.063** [0.051, 0.079] | 0.100 / **0.142** [0.122, 0.165] | 1.000 / **1.000** [0.996, 1.000] | 0.333 / **0.407** [0.377, 0.438] |
| 14 | prefix B₂ | 256 | 3838 | 0.813 / 0.81586 | 0.033 / **0.048** [0.038, 0.062] | 0.800 / **0.787** [0.761, 0.811] | 0.667 / **0.693** [0.664, 0.721] | 0.933 / **0.957** [0.943, 0.968] |
| 14 | paper B₂ | 256 | 2046 | 5.539 / 5.29639 | 0.067 / **0.063** [0.051, 0.079] | 0.100 / **0.142** [0.122, 0.165] | 1.000 / **1.000** [0.996, 1.000] | 0.333 / **0.407** [0.377, 0.438] |
| 14 | prefix B₃ | 4096 | 28670 | 0.679 / 0.69086 | 0.033 / **0.055** [0.043, 0.069] | 0.867 / **0.914** [0.895, 0.930] | 0.800 / **0.874** [0.852, 0.893] | 0.933 / **0.959** [0.945, 0.970] |

### Does the paper score stay identical?

The table counts paired streams with unequal paper scores in exact integer arithmetic. “Null” includes calibration and held-out runs. The final column counts disagreements in the calibrated decisions on held-out null / trail / tent / global. The maximum absolute difference uses the normalized paper-score units of the threshold column.

| L | Paired streams | Unequal null | Unequal trail | Unequal tent | Unequal global | Max absolute difference | Decision disagreements |
|---:|---:|---:|---:|---:|---:|---:|---|
| 10 | 15500 | 119 | 80 | 1519 | 0 | 1.4824 | 0 / 1 / 0 / 0 |
| 12 | 12000 | 1 | 195 | 1704 | 0 | 1.8440 | 0 / 0 / 0 / 0 |
| 14 | 5400 | 4 | 116 | 973 | 1 | 1.7780 | 0 / 0 / 0 / 0 |

The two paper thresholds agreed exactly at every L. **4,712 of 32,900** paired streams had different scores. On tent, 4,196 of 5,500 differed, yet every paper configuration rejected every tent. Both schedules count coarse buckets identically, so unequal maxima require a contributing bucket at a level where the schedules differ. At L=10 the paper rule rejected **939/2,500 at B₃ and 940/2,500 at B₂** on trail. This was the only discordant decision in 24,700 held-out null and alternative streams.

## Verdict

The prefix rule at B₂ used **43.8%, 54.2% and 76.6% fewer words** than the paper rule at B₃ for L=10, 12 and 14. The trail and global gains and the tent loss replicated at all three sizes. At L=14 the prefix rule used 3,838 words against 16,382, with trail power 78.7% against 14.2%, global power 95.7% against 40.7%, and tent power 69.3% against 100%. The paper B₂ control itself uses fewer words than prefix B₂. The comparison therefore depends on both the statistic and the stated batch size.

The fixed-seed M4 aggregate tables reproduced on Intel. The independent seeds show that the paper score can change substantially between batch sizes, and an occasional rejection can also change. The claim of bit identity fails at the individual-score level and, in the larger experiment, at the exact rejection-count level. Batch size had little practical effect on paper power in these runs.

Calibration also varied across cohorts. At L=12 the M4 prefix B₂ held-out FPR was 9.5%, versus 4.5% here. At L=14 the M4 power estimates used only 30 trials per alternative, versus 1,000 here. These finite-size experiments compare data-calibrated thresholds at C=4. They do not establish the asymptotic memory exponents or evaluate the paper's constant 1/20 at its theoretically sufficient sample size. [M4 experiment](ks_compare.md) · [Lebeda and Tětek, §3](https://arxiv.org/pdf/2410.22123)

## Pilot and choice of confirmation sample size

The initial independent plan completed in 32.72 s. At L=14 the paper rule rejected 19/160 held-out nulls (11.9%) with a threshold from only 160 calibration draws. With runtime to spare, I fixed a larger confirmation plan before running any of its trials and used a disjoint seed range. Both cohorts are reported separately. The default command reproduces the confirmation. Add `--pilot` to reproduce these initial rejection counts. Each cell gives held-out null / trail / tent / global. Half the nulls were held out.

| L | Null / per alt | Wall s | Paper B₃ | Prefix B₂ | Paper B₂ | Prefix B₃ |
|---:|---:|---:|---|---|---|---|
| 10 | 1200 / 600 | 0.204 | 37 / 244 / 600 / 363 | 28 / 528 / 486 / 571 | 37 / 244 / 600 / 363 | 33 / 553 / 533 / 571 |
| 12 | 800 / 400 | 2.383 | 26 / 95 / 400 / 217 | 29 / 352 / 316 / 389 | 26 / 95 / 400 / 217 | 33 / 371 / 355 / 386 |
| 14 | 320 / 160 | 30.011 | 19 / 45 / 160 / 81 | 8 / 135 / 132 / 159 | 19 / 45 / 160 / 81 | 11 / 152 / 151 / 159 |

Pilot paper-score disagreements across B₂ and B₃ were 403/3000, 381/2000 and 167/800 at L=10, 12 and 14. Both batch sizes produced the same calibrated thresholds and the same decisions on every held-out null and alternative in the pilot.
