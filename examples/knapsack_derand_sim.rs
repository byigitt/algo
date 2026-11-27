//! Simulation backing `docs/asymptotic/open_knapsack_derand.md`.
//!
//! Question (Chan 2026, §4): derandomize Bringmann–Dürr–Polak's randomized
//! O~(n + t sqrt(p_max)) 0-1 knapsack. The only randomized step not already derandomized
//! (by Chan's halvers / Jin–Park–Saha–Xu's deterministic monotone max-plus convolution)
//! is the random partition of a ratio-balanced item set into 2^q groups, merged by a
//! binary tree of windowed max-plus convolutions.
//!
//! Experiments:
//!  E1  Lipschitz lemma: for items with ratio p/w <= rho_max, the profile
//!      P_J[k] = max{p(S) : S ⊆ J, w(S) <= k} satisfies P_J[k+d] - P_J[k] <= rho_max (d + w_max).
//!      (Consequence: profit windows are implied by weight windows.)
//!  E2  Exhaustive (n <= 16): for every relevant breakpoint k near t, the best *equivalent*
//!      Pareto witness (same weight and profit) — how far from balanced is it in each
//!      splitter's tree? Splitters: random (BDP), round-robin in ratio order, round-robin in
//!      weight order, Chan-style canonical halver (value-dyadic intervals, exact-(i, y)
//!      P-MAX pieces, weighted conditional-expectation coloring).
//!  E3  Adversarial local search against the deterministic round-robin splitters.
//!  E4  End-to-end windowed tree algorithm with weight-derived profit windows (no profit
//!      balancing), checked against Bellman; minimal window constant c and convolution cost
//!      (sum L * sqrt(M)) per splitter, versus the full-window (relative-error 1) baseline.
//!
//! Run: `cargo run --release --example knapsack_derand_sim`

const NEG: i64 = i64::MIN / 4;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Clone)]
struct Inst {
    w: Vec<usize>,
    p: Vec<i64>,
}

impl Inst {
    fn n(&self) -> usize {
        self.w.len()
    }
    fn wmax(&self) -> usize {
        *self.w.iter().max().unwrap()
    }
    fn rho_max(&self) -> f64 {
        (0..self.n()).map(|i| self.p[i] as f64 / self.w[i] as f64).fold(0.0, f64::max)
    }
    fn rho_min(&self) -> f64 {
        (0..self.n()).map(|i| self.p[i] as f64 / self.w[i] as f64).fold(f64::INFINITY, f64::min)
    }
    fn pmax(&self) -> i64 {
        *self.p.iter().max().unwrap()
    }
}

/// Ratio-balanced instance: p_i / w_i in [scale, 4 * scale). `scale` large => generic
/// (unique Pareto witnesses), small => many ties.
fn gen_inst(rng: &mut Rng, n: usize, wmax: usize, scale: f64) -> Inst {
    let mut w = Vec::with_capacity(n);
    let mut p = Vec::with_capacity(n);
    for _ in 0..n {
        let wi = 1 + rng.below(wmax);
        let r = 1.0 + 3.0 * rng.f64();
        w.push(wi);
        p.push(((r * wi as f64 * scale).round() as i64).max(1));
    }
    Inst { w, p }
}

/// Bellman: P[k] = max profit with weight <= k over `items`, k in 0..=cap.
fn bellman(inst: &Inst, items: &[usize], cap: usize) -> Vec<i64> {
    let mut f = vec![0i64; cap + 1];
    for &i in items {
        let wi = inst.w[i];
        if wi > cap {
            continue;
        }
        for k in (wi..=cap).rev() {
            let c = f[k - wi] + inst.p[i];
            if c > f[k] {
                f[k] = c;
            }
        }
    }
    f
}

// ---------------------------------------------------------------- splitters

fn bitrev(x: usize, q: u32) -> usize {
    if q == 0 { 0 } else { x.reverse_bits() >> (usize::BITS - q) }
}

fn split_random(n: usize, q: u32, rng: &mut Rng) -> Vec<usize> {
    (0..n).map(|_| rng.below(1 << q)).collect()
}

fn split_round_robin(order: &[usize], q: u32) -> Vec<usize> {
    let mut leaf = vec![0; order.len()];
    for (pos, &i) in order.iter().enumerate() {
        leaf[i] = bitrev(pos % (1 << q), q);
    }
    leaf
}

fn ratio_order(inst: &Inst) -> Vec<usize> {
    let mut ord: Vec<usize> = (0..inst.n()).collect();
    ord.sort_by(|&a, &b| {
        (inst.p[b] as i128 * inst.w[a] as i128).cmp(&(inst.p[a] as i128 * inst.w[b] as i128)).then(a.cmp(&b))
    });
    ord
}

fn weight_order(inst: &Inst) -> Vec<usize> {
    let mut ord: Vec<usize> = (0..inst.n()).collect();
    ord.sort_by_key(|&i| (inst.w[i], i));
    ord
}

/// Chan-style canonical family on `items`: weight classes (2^{a-1}, 2^a], value-dyadic
/// intervals inside each class, and for every interval I, cardinality 1 <= i <= b and
/// exact weight y, one max-profit i-subset of the items of I with weight y. For a single
/// weight value, also the aligned dyadic blocks of size <= b of the profit-rank order
/// (O(n_c) sets of total size O(n_c log b); doc Lemma 3).
fn canonical_family(inst: &Inst, items: &[usize], b: usize, ranks: bool) -> Vec<Vec<usize>> {
    let mut fam: Vec<Vec<usize>> = Vec::new();
    let wmax = items.iter().map(|&i| inst.w[i]).max().unwrap_or(1);
    let mut a = 0u32;
    while (1usize << a) / 2 < wmax {
        let lo = if a == 0 { 1 } else { (1usize << (a - 1)) + 1 };
        let hi = 1usize << a;
        let mut stack = vec![(lo, hi)];
        while let Some((l, r)) = stack.pop() {
            let mem: Vec<usize> = items.iter().copied().filter(|&i| inst.w[i] >= l && inst.w[i] <= r).collect();
            if mem.is_empty() {
                continue;
            }
            let bb = b.min(mem.len());
            let ymax = bb * r;
            // best[i][y] = (profit, set)
            let mut best: Vec<Vec<Option<(i64, Vec<usize>)>>> = vec![vec![None; ymax + 1]; bb + 1];
            best[0][0] = Some((0, Vec::new()));
            for &it in &mem {
                let wi = inst.w[it];
                for i in (1..=bb).rev() {
                    for y in (wi..=ymax).rev() {
                        if let Some((pv, set)) = &best[i - 1][y - wi] {
                            let c = pv + inst.p[it];
                            if best[i][y].as_ref().is_none_or(|(q, _)| c > *q) {
                                let mut s = set.clone();
                                s.push(it);
                                best[i][y] = Some((c, s));
                            }
                        }
                    }
                }
            }
            for row in best.into_iter().skip(1) {
                for (_, s) in row.into_iter().flatten() {
                    fam.push(s);
                }
            }
            if l < r {
                let m = (l + r) / 2;
                stack.push((l, m));
                stack.push((m + 1, r));
            } else if ranks {
                let mut ranked = mem.clone();
                ranked.sort_by_key(|&i| (std::cmp::Reverse(inst.p[i]), i));
                let mut s = 1;
                while s <= b {
                    for blk in ranked.chunks(s) {
                        fam.push(blk.to_vec());
                    }
                    s *= 2;
                }
            }
        }
        a += 1;
    }
    fam.sort();
    fam.dedup();
    fam
}

/// Weighted discrepancy by conditional expectations (pessimistic estimator
/// sum_S 2 cosh(lambda_S D_S) prod_{uncolored j in S} cosh(lambda_S w_j)).
/// Returns side[i] for i in items (true = left).
fn color(inst: &Inst, items: &[usize], fam: &[Vec<usize>]) -> Vec<bool> {
    let n = inst.n();
    let mut member: Vec<Vec<usize>> = vec![Vec::new(); n];
    let lnc = (2.0 * fam.len().max(1) as f64).ln();
    let mut lam = Vec::with_capacity(fam.len());
    let mut dev = vec![0.0f64; fam.len()];
    let mut logr = vec![0.0f64; fam.len()];
    for (s, set) in fam.iter().enumerate() {
        let sq: f64 = set.iter().map(|&i| (inst.w[i] * inst.w[i]) as f64).sum();
        let l = (2.0 * lnc / sq).sqrt();
        lam.push(l);
        for &i in set {
            member[i].push(s);
            logr[s] += (l * inst.w[i] as f64).cosh().ln();
        }
    }
    let mut side = vec![false; n];
    let mut ord = items.to_vec();
    ord.sort_by_key(|&i| std::cmp::Reverse(inst.w[i]));
    for (pos, &i) in ord.iter().enumerate() {
        let wi = inst.w[i] as f64;
        let mut terms = [Vec::new(), Vec::new()];
        for &s in &member[i] {
            let rest = logr[s] - (lam[s] * wi).cosh().ln();
            terms[0].push((lam[s] * (dev[s] + wi)).cosh().ln() + rest);
            terms[1].push((lam[s] * (dev[s] - wi)).cosh().ln() + rest);
        }
        let lse = |v: &Vec<f64>| {
            let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if m.is_infinite() { m } else { m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln() }
        };
        let (l0, l1) = (lse(&terms[0]), lse(&terms[1]));
        // tie (item in no set): alternate to keep halves similar in size
        let left = if member[i].is_empty() || (l0 - l1).abs() < 1e-12 { pos % 2 == 0 } else { l0 < l1 };
        side[i] = left;
        let sg = if left { 1.0 } else { -1.0 };
        for &s in &member[i] {
            dev[s] += sg * wi;
            logr[s] -= (lam[s] * wi).cosh().ln();
        }
    }
    side
}

fn split_chan(inst: &Inst, q: u32, b: usize) -> Vec<usize> {
    let mut leaf = vec![0usize; inst.n()];
    fn rec(inst: &Inst, items: Vec<usize>, depth: u32, q: u32, b: usize, label: usize, leaf: &mut [usize]) {
        if depth == q {
            for i in items {
                leaf[i] = label;
            }
            return;
        }
        let fam = canonical_family(inst, &items, b, true);
        let side = color(inst, &items, &fam);
        let (l, r): (Vec<usize>, Vec<usize>) = items.iter().partition(|&&i| side[i]);
        rec(inst, l, depth + 1, q, b, label << 1, leaf);
        rec(inst, r, depth + 1, q, b, (label << 1) | 1, leaf);
    }
    rec(inst, (0..inst.n()).collect(), 0, q, b, 0, &mut leaf);
    leaf
}

// ---------------------------------------------------------------- E2 / E3 exhaustive

struct Exh {
    ws: Vec<u32>,
    ps: Vec<i64>,
}

fn exhaust(inst: &Inst) -> Exh {
    let n = inst.n();
    let mut ws = vec![0u32; 1 << n];
    let mut ps = vec![0i64; 1 << n];
    for m in 1usize..(1 << n) {
        let lb = m.trailing_zeros() as usize;
        let r = m & (m - 1);
        ws[m] = ws[r] + inst.w[lb] as u32;
        ps[m] = ps[r] + inst.p[lb];
    }
    Exh { ws, ps }
}

/// Relevant breakpoints k in [lo, hi] with their equivalence classes (all masks with
/// weight k and profit P[k]).
fn classes(e: &Exh, lo: usize, hi: usize) -> Vec<(usize, Vec<usize>)> {
    let tot = *e.ws.iter().max().unwrap() as usize;
    let mut exact = vec![NEG; tot + 1];
    for m in 0..e.ws.len() {
        let y = e.ws[m] as usize;
        exact[y] = exact[y].max(e.ps[m]);
    }
    let mut pk = vec![NEG; tot + 1];
    let mut run = NEG;
    for y in 0..=tot {
        run = run.max(exact[y]);
        pk[y] = run;
    }
    let mut out: Vec<(usize, Vec<usize>)> = Vec::new();
    for k in lo..=hi.min(tot) {
        if k > 0 && pk[k] == pk[k - 1] {
            continue;
        }
        out.push((k, Vec::new()));
    }
    let idx: std::collections::HashMap<usize, usize> = out.iter().enumerate().map(|(j, (k, _))| (*k, j)).collect();
    for m in 0..e.ws.len() {
        let y = e.ws[m] as usize;
        if let Some(&j) = idx.get(&y)
            && e.ps[m] == pk[y]
        {
            out[j].1.push(m);
        }
    }
    out
}

/// max over levels 1..=q and nodes of |w(x ∩ node) - k / 2^l| / sqrt((k / 2^l) * wmax)
fn score(inst: &Inst, leaf: &[usize], q: u32, mask: usize, k: usize) -> f64 {
    let mut sums = vec![0f64; 1 << q];
    for i in 0..inst.n() {
        if mask >> i & 1 == 1 {
            sums[leaf[i]] += inst.w[i] as f64;
        }
    }
    let wmax = inst.wmax() as f64;
    let mut worst: f64 = 0.0;
    let mut lvl = sums;
    for l in (1..=q).rev() {
        let m = k as f64 / (1u64 << l) as f64;
        for &s in &lvl {
            worst = worst.max((s - m).abs() / (m * wmax).sqrt());
        }
        lvl = lvl.chunks(2).map(|c| c[0] + c[1]).collect();
    }
    worst
}

/// (max over relevant k of best-equivalent score, max over k of first-witness score)
fn eval_split(inst: &Inst, cls: &[(usize, Vec<usize>)], leaf: &[usize], q: u32) -> (f64, f64) {
    let mut best_eq: f64 = 0.0;
    let mut first: f64 = 0.0;
    for (k, masks) in cls {
        let s: Vec<f64> = masks.iter().map(|&m| score(inst, leaf, q, m, *k)).collect();
        best_eq = best_eq.max(s.iter().copied().fold(f64::INFINITY, f64::min));
        first = first.max(s[0]);
    }
    (best_eq, first)
}

fn relevant_range(inst: &Inst) -> (usize, usize, usize) {
    let tot: usize = inst.w.iter().sum();
    let t = tot / 2;
    let d = ((t * inst.wmax()) as f64).sqrt() as usize;
    (t, t.saturating_sub(2 * d), t + d)
}

fn e2(rng: &mut Rng) {
    println!("E2  exhaustive best-equivalent imbalance (normalized by sqrt(m*wmax)); max over relevant breakpoints");
    println!("    n  wmax scale q | random(med/max of 32) | rr-ratio | rr-weight | chan b=2 | chan b=3 | (first-witness: random-med, rr-ratio)");
    for &(n, wmax, scale) in &[(14usize, 8usize, 1.0f64), (14, 8, 1000.0), (16, 16, 1.0), (16, 16, 1000.0), (16, 4, 1000.0)] {
        let q = 2;
        let trials = 6;
        let mut agg = vec![0f64; 7];
        for _ in 0..trials {
            let inst = gen_inst(rng, n, wmax, scale);
            let e = exhaust(&inst);
            let (_, lo, hi) = relevant_range(&inst);
            let cls = classes(&e, lo, hi);
            let mut rs: Vec<(f64, f64)> = (0..32).map(|_| eval_split(&inst, &cls, &split_random(n, q, rng), q)).collect();
            rs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let rmed = rs[16].0;
            let rmax = rs[31].0;
            let mut rf: Vec<f64> = rs.iter().map(|x| x.1).collect();
            rf.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let rr = eval_split(&inst, &cls, &split_round_robin(&ratio_order(&inst), q), q);
            let rw = eval_split(&inst, &cls, &split_round_robin(&weight_order(&inst), q), q);
            let c2 = eval_split(&inst, &cls, &split_chan(&inst, q, 2), q);
            let c3 = eval_split(&inst, &cls, &split_chan(&inst, q, 3), q);
            for (j, v) in [rmed, rmax, rr.0, rw.0, c2.0, c3.0, rf[16]].iter().enumerate() {
                agg[j] = agg[j].max(*v);
            }
            let _ = rr.1;
        }
        println!(
            "   {n:>2} {wmax:>5} {scale:>5} {q} |   {:>5.2} / {:>5.2}       |  {:>5.2}   |  {:>5.2}    |  {:>5.2}   |  {:>5.2}   | {:>5.2}",
            agg[0], agg[1], agg[2], agg[3], agg[4], agg[5], agg[6]
        );
    }
    println!("    (each cell: max over {} random instances)", 6);
}

// ---------------------------------------------------------------- E3 adversarial search

fn e3(rng: &mut Rng) {
    println!("\nE3  local search maximizing the best-equivalent imbalance of a deterministic splitter (n=14, wmax=16, generic profits, q=1)");
    let n = 14;
    let q = 1;
    for target in ["rr-ratio", "rr-weight"] {
        let split = |inst: &Inst| match target {
            "rr-ratio" => split_round_robin(&ratio_order(inst), q),
            _ => split_round_robin(&weight_order(inst), q),
        };
        let obj = |inst: &Inst| {
            let e = exhaust(inst);
            let (_, lo, hi) = relevant_range(inst);
            let cls = classes(&e, lo, hi);
            (eval_split(inst, &cls, &split(inst), q).0, cls)
        };
        let mut inst = gen_inst(rng, n, 16, 1000.0);
        let (mut cur, _) = obj(&inst);
        for _ in 0..1500 {
            let mut cand = inst.clone();
            let i = rng.below(n);
            let wi = 1 + rng.below(16);
            let r = 1.0 + 3.0 * rng.f64();
            cand.w[i] = wi;
            cand.p[i] = (r * wi as f64 * 1000.0).round() as i64;
            let (v, _) = obj(&cand);
            if v >= cur {
                cur = v;
                inst = cand;
            }
        }
        let (v, cls) = obj(&inst);
        let mut rs: Vec<f64> = (0..64).map(|_| eval_split(&inst, &cls, &split_random(n, q, rng), q).0).collect();
        rs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let c2 = eval_split(&inst, &cls, &split_chan(&inst, q, 2), q).0;
        let c3 = eval_split(&inst, &cls, &split_chan(&inst, q, 3), q).0;
        let other = if target == "rr-ratio" {
            eval_split(&inst, &cls, &split_round_robin(&weight_order(&inst), q), q).0
        } else {
            eval_split(&inst, &cls, &split_round_robin(&ratio_order(&inst), q), q).0
        };
        println!(
            "    attacked {target:<9}: {v:>5.2} | random med {:.2} p90 {:.2} | other-rr {:.2} | chan b=2 {:.2} b=3 {:.2} | #relevant k = {}",
            rs[32],
            rs[57],
            other,
            c2,
            c3,
            cls.len()
        );
        let mut items: Vec<(usize, i64)> = (0..n).map(|i| (inst.w[i], inst.p[i])).collect();
        items.sort_by(|a, b| (b.1 as f64 / b.0 as f64).partial_cmp(&(a.1 as f64 / a.0 as f64)).unwrap());
        println!("      instance (w, p/1000 ratio-sorted): {:?}", items.iter().map(|&(w, p)| (w, p / 1000)).collect::<Vec<_>>());
    }
}

// ---------------------------------------------------------------- E1 / E4 windowed algorithm

/// Windowed profile: entry j is the computed profit for weight <= lo + j (NEG = absent).
struct Prof {
    lo: usize,
    v: Vec<i64>,
}

/// Restrict to index window [a, b], then drop entries below v[last] - mcap (monotone => prefix).
fn clip(p: Prof, a: usize, b: usize, mcap: i64) -> Prof {
    let lo = p.lo.max(a);
    let hi = (p.lo + p.v.len()).saturating_sub(1).min(b);
    if p.v.is_empty() || lo > hi {
        return Prof { lo: a, v: Vec::new() };
    }
    let mut v: Vec<i64> = p.v[lo - p.lo..=hi - p.lo].to_vec();
    let top = *v.last().unwrap();
    for x in v.iter_mut() {
        if *x < top - mcap {
            *x = NEG;
        }
    }
    Prof { lo, v }
}

struct Cost {
    lsqrtm: f64,
    naive: f64,
}

fn maxconv(x: &Prof, y: &Prof, cost: &mut Cost) -> Prof {
    if x.v.is_empty() || y.v.is_empty() {
        return Prof { lo: 0, v: Vec::new() };
    }
    let len = x.v.len() + y.v.len() - 1;
    let mut v = vec![NEG; len];
    for (i, &a) in x.v.iter().enumerate() {
        if a == NEG {
            continue;
        }
        for (j, &b) in y.v.iter().enumerate() {
            if b != NEG && a + b > v[i + j] {
                v[i + j] = a + b;
            }
        }
    }
    // prefix max keeps "weight <= k" semantics (sound: still a feasible profit)
    for k in 1..len {
        v[k] = v[k].max(v[k - 1]);
    }
    let range = |p: &Prof| {
        let f: Vec<i64> = p.v.iter().copied().filter(|&z| z != NEG).collect();
        (f.iter().max().unwrap() - f.iter().min().unwrap()) as f64
    };
    let l = x.v.len().max(y.v.len()) as f64;
    cost.lsqrtm += l * (range(x).max(range(y)) + 1.0).sqrt();
    cost.naive += (x.v.len() * y.v.len()) as f64;
    Prof { lo: x.lo + y.lo, v }
}

/// Windowed BDP tree with weight-only windows. `c = None` => full windows [0, 2m].
/// `extra` = root deviation allowance (the reduction's +-7 w' capacity range), halved per
/// level; the answer is checked on [t - check, t + check].
fn windowed(
    inst: &Inst,
    leaf: &[usize],
    q: u32,
    t: usize,
    c: Option<f64>,
    extra: f64,
    check: usize,
    exact: &[i64],
) -> (bool, Cost) {
    let wmax = inst.wmax();
    let rho = inst.rho_max();
    let win = |l: u32| -> (usize, usize, i64) {
        let m = t as f64 / (1u64 << l) as f64;
        let e = extra / (1u64 << l) as f64;
        let (a, b) = match c {
            Some(c) => {
                let d = c * (m * wmax as f64).sqrt() + wmax as f64 + e;
                ((m - d).max(0.0) as usize, (m + d).ceil() as usize)
            }
            None => (0, (2.0 * m + e).ceil() as usize + wmax),
        };
        let mcap = (rho * ((b - a) as f64 + wmax as f64)).ceil() as i64;
        (a, b, mcap)
    };
    let mut cost = Cost { lsqrtm: 0.0, naive: 0.0 };
    let (_, bq, mq) = win(q);
    let (aq, _, _) = win(q);
    let mut level: Vec<Prof> = (0..1usize << q)
        .map(|g| {
            let items: Vec<usize> = (0..inst.n()).filter(|&i| leaf[i] == g).collect();
            let f = bellman(inst, &items, bq);
            clip(Prof { lo: 0, v: f }, aq, bq, mq)
        })
        .collect();
    for l in (0..q).rev() {
        let (a, b, m) = win(l);
        level = level.chunks(2).map(|pr| clip(maxconv(&pr[0], &pr[1], &mut cost), a, b, m)).collect();
    }
    let root = &level[0];
    let ok = (t.saturating_sub(check)..=t + check)
        .all(|k| k >= root.lo && k < root.lo + root.v.len() && root.v[k - root.lo] == exact[k]);
    (ok, cost)
}

fn e1_e4(rng: &mut Rng) {
    println!("\nE1  Lipschitz lemma  max_k,d (P[k+d]-P[k]) / (rho_max (d + wmax))  (must be <= 1)");
    for &(n, wmax) in &[(200usize, 32usize), (400, 64), (300, 128)] {
        let inst = gen_inst(rng, n, wmax, 3.0);
        let tot: usize = inst.w.iter().sum();
        let f = bellman(&inst, &(0..n).collect::<Vec<_>>(), tot);
        let rho = inst.rho_max();
        let mut worst: f64 = 0.0;
        for _ in 0..200_000 {
            let k = rng.below(tot);
            // half the samples use the full range of d, half the short range d <= 4 wmax
            let span = if rng.below(2) == 0 { tot - k } else { (tot - k).min(4 * wmax) };
            let d = 1 + rng.below(span);
            worst = worst.max((f[k + d] - f[k]) as f64 / (rho * (d + wmax) as f64));
        }
        println!("    n={n} wmax={wmax}: {worst:.3}");
    }

    println!("\nE4  windowed tree, weight-derived profit windows; c* = least c in grid with all of T exact");
    println!("    window_l = c*sqrt(m_l*wmax)+wmax.  cost = sum L*sqrt(M) at c*, full = same with windows [0,2m]");
    let grid = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0];
    for &(n, wmax, adversarial) in &[(400usize, 64usize, false), (800, 64, false), (400, 64, true)] {
        let inst = if adversarial {
            // in ratio order weights alternate wmax / 1: rr-ratio puts all heavy items on one side.
            let mut w = Vec::new();
            let mut p = Vec::new();
            for i in 0..n {
                let wi = if i % 2 == 0 { wmax } else { 1 };
                let r = 4.0 - 3.0 * i as f64 / n as f64;
                w.push(wi);
                p.push((r * wi as f64 * 50.0).round() as i64);
            }
            Inst { w, p }
        } else {
            gen_inst(rng, n, wmax, 50.0)
        };
        let tot: usize = inst.w.iter().sum();
        let t = tot / 2;
        let kappa = t as f64 / wmax as f64;
        let q = ((kappa / 4.0).log2().floor() as u32).max(1);
        let exact = bellman(&inst, &(0..n).collect::<Vec<_>>(), 2 * t);
        let check = ((t * wmax) as f64).sqrt() as usize;
        println!(
            "  n={n} wmax={wmax} t={t} kappa={kappa:.0} q={q} pmax={} rho_max/rho_min={:.2}{}",
            inst.pmax(),
            inst.rho_max() / inst.rho_min(),
            if adversarial { " [adversarial for rr-ratio]" } else { "" }
        );
        let run = |name: &str, leaf: &[usize]| {
            let mut cstar = None;
            for &c in &grid {
                let (ok, cost) = windowed(&inst, leaf, q, t, Some(c), 0.0, check, &exact);
                if ok {
                    cstar = Some((c, cost.lsqrtm));
                    break;
                }
            }
            let (okf, full) = windowed(&inst, leaf, q, t, None, 0.0, check, &exact);
            match cstar {
                Some((c, cost)) => println!(
                    "    {name:<14} c* = {c:<5} cost {cost:>10.3e}   full {:>10.3e} (ok={okf})  ratio {:.1}",
                    full.lsqrtm,
                    full.lsqrtm / cost
                ),
                None => println!("    {name:<14} c* > {}   full {:>10.3e} (ok={okf})", grid[grid.len() - 1], full.lsqrtm),
            }
        };
        for s in 0..3 {
            run(&format!("random#{s}"), &split_random(n, q, rng));
        }
        run("rr-ratio", &split_round_robin(&ratio_order(&inst), q));
        run("rr-weight", &split_round_robin(&weight_order(&inst), q));
        if n <= 400 {
            run("chan b=2", &split_chan(&inst, q, 2));
        }
    }
}

/// Bellman with a take-table, reconstructing one Pareto witness per breakpoint.
fn witnesses(inst: &Inst, lo: usize, hi: usize) -> Vec<Vec<usize>> {
    let n = inst.n();
    let mut f = vec![0i64; hi + 1];
    let mut take = vec![vec![false; hi + 1]; n];
    for i in 0..n {
        let wi = inst.w[i];
        for k in (wi..=hi).rev() {
            let c = f[k - wi] + inst.p[i];
            if c > f[k] {
                f[k] = c;
                take[i][k] = true;
            }
        }
    }
    let mut out = Vec::new();
    for k in lo.max(1)..=hi {
        if f[k] == f[k - 1] {
            continue;
        }
        let (mut r, mut x) = (k, Vec::new());
        for i in (0..n).rev() {
            if take[i][r] {
                x.push(i);
                r -= inst.w[i];
            }
        }
        out.push(x);
    }
    out
}

fn e5(rng: &mut Rng) {
    println!("\nE5  one halver level: max over breakpoints k in T of |w(x_k ∩ L) - w(x_k)/2| / sqrt(w(x_k)/2 * wmax)");
    println!("    (x_k = Bellman witness, an upper bound on the best equivalent);  |C| = canonical family size");
    for &(n, wmax, adversarial) in &[(400usize, 64usize, false), (400, 64, true), (300, 16, false)] {
        let inst = if adversarial {
            let (mut w, mut p) = (Vec::new(), Vec::new());
            for i in 0..n {
                let wi = if i % 2 == 0 { wmax } else { 1 };
                w.push(wi);
                p.push(((4.0 - 3.0 * i as f64 / n as f64) * wi as f64 * 50.0).round() as i64);
            }
            Inst { w, p }
        } else {
            gen_inst(rng, n, wmax, 50.0)
        };
        let tot: usize = inst.w.iter().sum();
        let t = tot / 2;
        let d = ((t * wmax) as f64).sqrt() as usize;
        let xs = witnesses(&inst, t - d, t + d);
        let imb = |side: &dyn Fn(usize) -> bool| {
            xs.iter()
                .map(|x| {
                    let w: f64 = x.iter().map(|&i| inst.w[i] as f64).sum();
                    let l: f64 = x.iter().filter(|&&i| side(i)).map(|&i| inst.w[i] as f64).sum();
                    (l - w / 2.0).abs() / (w / 2.0 * wmax as f64).sqrt()
                })
                .fold(0.0, f64::max)
        };
        let mut line = format!("  n={n} wmax={wmax}{} #k={}:", if adversarial { " adv" } else { "" }, xs.len());
        for s in 0..3 {
            let leaf = split_random(n, 1, rng);
            line += &format!(" rand#{s} {:.2}", imb(&|i| leaf[i] == 0));
        }
        let rr = split_round_robin(&ratio_order(&inst), 1);
        let rw = split_round_robin(&weight_order(&inst), 1);
        line += &format!(" | rr-ratio {:.2} rr-weight {:.2}", imb(&|i| rr[i] == 0), imb(&|i| rw[i] == 0));
        println!("{line}");
        let items: Vec<usize> = (0..n).collect();
        for b in 1..=3 {
            let fam = canonical_family(&inst, &items, b, true);
            let cells = canonical_family(&inst, &items, b, false).len();
            let side = color(&inst, &items, &fam);
            let size: usize = fam.iter().map(|s| s.len()).sum();
            println!(
                "    chan b={b}: {:.2}   |C| = {:>5} ((I,i,y) cells {:>5}, b^2*wmax = {:>4}; rest = rank blocks)  total size {:>6}",
                imb(&|i| side[i]),
                fam.len(),
                cells,
                b * b * wmax,
                size
            );
        }
    }
}

/// Bellman with a take-table; returns (profile, one optimal set for capacity `cap`).
fn bellman_opt(inst: &Inst, items: &[usize], cap: usize) -> (Vec<i64>, Vec<usize>) {
    let mut f = vec![0i64; cap + 1];
    let mut take = vec![vec![false; cap + 1]; items.len()];
    for (j, &i) in items.iter().enumerate() {
        let wi = inst.w[i];
        for k in (wi..=cap).rev() {
            let c = f[k - wi] + inst.p[i];
            if c > f[k] {
                f[k] = c;
                take[j][k] = true;
            }
        }
    }
    let (mut r, mut z) = (cap, Vec::new());
    for j in (0..items.len()).rev() {
        if take[j][r] {
            z.push(items[j]);
            r -= inst.w[items[j]];
        }
    }
    (f, z)
}

/// Doc §3 / Lemma 0: with rho = ratio of the greedy break item and w' = max weight over
/// G ∪ M, (a) no optimum contains a bad item heavier than 2w', (b) |w(Z∩M) - w(P∩M)| < 7 w',
/// (c) the medium-only windowed tree with root allowance 7w' + w* is exact on t' ± 7w'.
/// Every instance also contains one bad item of weight ~t/2 (BDP's original-w_max window
/// would then be ±11 * t/2).
fn e6(rng: &mut Rng) {
    println!("\nE6  reduction window: rho = break-item ratio, w' = max weight over G∪M, w* = max weight over M");
    println!("    trial  w*   w'  t'     dev  dev/w*  dev/w'  heavy-bad-in-opt  tree(t'±7w') least c");
    let s = 50.0;
    for trial in 0..10 {
        let (mut w, mut p) = (Vec::new(), Vec::new());
        let mut push = |wi: usize, r: f64| {
            w.push(wi);
            p.push(((r * wi as f64 * s).round() as i64).max(1));
        };
        for _ in 0..600 {
            push(1 + rng.below(8), 1.0 + rng.f64()); // medium
        }
        for _ in 0..20 {
            push(20 + rng.below(100), 4.5 + 1.5 * rng.f64()); // heavy good
        }
        for _ in 0..30 {
            push(1 + rng.below(8), 4.5 + 1.5 * rng.f64()); // light good
            push(1 + rng.below(8), 0.05 + 0.4 * rng.f64()); // light bad
        }
        for _ in 0..8 {
            push(20 + rng.below(400), 0.05 + 0.4 * rng.f64()); // heavy bad
        }
        let tot: usize = w.iter().sum();
        let t = tot * (3 + rng.below(5)) / 10;
        w.push(t / 2); // the reviewer's case: a bad item of weight t/2
        p.push(((0.01 * (t / 2) as f64 * s).round() as i64).max(1));
        let inst = Inst { w, p };
        let n = inst.n();
        let ord = ratio_order(&inst);
        let (mut acc, mut brk) = (0usize, None);
        for &i in &ord {
            if acc + inst.w[i] > t {
                brk = Some(i);
                break;
            }
            acc += inst.w[i];
        }
        let Some(brk) = brk else { continue };
        let rho = inst.p[brk] as f64 / inst.w[brk] as f64;
        let ratio = |i: usize| inst.p[i] as f64 / inst.w[i] as f64;
        let in_p: Vec<bool> = {
            let mut v = vec![false; n];
            for &i in ord.iter().take_while(|&&i| i != brk) {
                v[i] = true;
            }
            v
        };
        let is_m = |i: usize| ratio(i) >= rho / 2.0 && ratio(i) <= 2.0 * rho;
        let is_b = |i: usize| ratio(i) < rho / 2.0;
        let wprime = (0..n).filter(|&i| !is_b(i)).map(|i| inst.w[i]).max().unwrap();
        let mid: Vec<usize> = (0..n).filter(|&i| is_m(i)).collect();
        let wstar = mid.iter().map(|&i| inst.w[i]).max().unwrap();
        let all: Vec<usize> = (0..n).collect();
        let (f, z) = bellman_opt(&inst, &all, t);
        let opt = f[t];
        let wzm: usize = z.iter().filter(|&&i| is_m(i)).map(|&i| inst.w[i]).sum();
        let tp: usize = mid.iter().filter(|&&i| in_p[i]).map(|&i| inst.w[i]).sum();
        let dev = wzm.abs_diff(tp);
        let mut viol = 0;
        for b in (0..n).filter(|&i| is_b(i) && inst.w[i] > 2 * wprime && inst.w[i] <= t) {
            let rest: Vec<usize> = (0..n).filter(|&i| i != b).collect();
            let g = bellman(&inst, &rest, t - inst.w[b]);
            if g[t - inst.w[b]] + inst.p[b] >= opt {
                viol += 1;
            }
        }
        let minst = Inst { w: mid.iter().map(|&i| inst.w[i]).collect(), p: mid.iter().map(|&i| inst.p[i]).collect() };
        let extra = (7 * wprime + wstar) as f64;
        let check = 7 * wprime;
        let exact = bellman(&minst, &(0..minst.n()).collect::<Vec<_>>(), 2 * tp + 50 * wprime);
        let q = (((tp as f64) / (4.0 * wstar as f64)).log2().floor() as u32).max(1);
        let leaf = split_random(minst.n(), q, rng);
        let ok = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
            .into_iter()
            .find(|&c| windowed(&minst, &leaf, q, tp, Some(c), extra, check, &exact).0)
            .map_or("none".to_string(), |c| format!("c*={c}"));
        let in_z: Vec<bool> = {
            let mut v = vec![false; n];
            for &i in &z {
                v[i] = true;
            }
            v
        };
        let is_g = |i: usize| ratio(i) > 2.0 * rho;
        let dg_w: usize = (0..n).filter(|&i| is_g(i) && !in_z[i]).map(|i| inst.w[i]).sum();
        let dg_p: i64 = (0..n).filter(|&i| is_g(i) && !in_z[i]).map(|i| inst.p[i]).sum();
        let db_w: usize = (0..n).filter(|&i| is_b(i) && in_z[i]).map(|i| inst.w[i]).sum();
        println!(
            "    {trial:>5} {wstar:>3} {wprime:>4} {tp:>5} {dev:>6} {:>7.2} {:>7.2}  {viol:>16}  {ok:<5}  | w(dG)/w' {:.2} (<4)  w(dB)/w' {:.2} (<=2)  p(dG)/pmax {:.2} (<8)",
            dev as f64 / wstar as f64,
            dev as f64 / wprime as f64,
            dg_w as f64 / wprime as f64,
            db_w as f64 / wprime as f64,
            dg_p as f64 / inst.pmax() as f64
        );
    }
}

fn main() {
    let mut rng = Rng(0x5eed_2026);
    e2(&mut rng);
    e3(&mut rng);
    e1_e4(&mut rng);
    e5(&mut rng);
    e6(&mut rng);
}
