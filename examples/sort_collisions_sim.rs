//! Simulation backing `docs/asymptotic/open_sort_collisions.md`.
//!
//! Online sorting with predicted indices that may collide (Olson, arXiv 2610.39105, §4).
//! Comparator: the predicted solution orders items by (predicted index, arrival time); its cost
//! is `c_hat`. `D` = prefix-count discrepancy of the labels, max_x |#{t : î_t <= x} - x|.
//!
//! Experiments:
//! - E1a: exact minimax ratio of the online-sorting game on a value grid with value-determined
//!   labels (labels carry no information, and c_hat = c_opt). Permutation labels give 1.
//! - E1b: exact minimax consistency of the game in which the adversary picks labels and values
//!   subject to discrepancy <= D (the algorithm knows D).
//! - E2: deterministic version of the Theorem B adversary (fillers, then rounds of a value grid
//!   with value-determined labels inside a window of s labels) against several algorithms.
//! - E3: the hierarchical overflow algorithm `Hier(D)` against `OlsonSpill` and `Ignore`
//!   on structured collision patterns: consistency `cost/c_hat`, robustness `cost/c_opt`.
//! - E4: exhaustive check (all label sequences, n <= 7) that hierarchical routing never gets
//!   stuck and fills every pool, and that D equals the max label-to-rank displacement.
//!
//! `Alg0` (prediction-oblivious O(sqrt N)-competitive subroutine) is the known-range bucket
//! algorithm with recursion on leftover cells. In E3 each instance gets its own final range from
//! an oracle (routing is value-independent, so it is computed in a first pass), standing in for
//! the unknown-range algorithm of Abrahamsen et al.; in E2 every instance is told range [0,1].
//!
//! Run: `cargo run --release --example sort_collisions_sim`
//! Options: `--quick` (smaller E1/E3/E4).

use std::collections::HashMap;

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
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

// ---------------------------------------------------------------- costs and parameters

fn array_cost(a: &[f64]) -> f64 {
    a.windows(2).map(|w| (w[1] - w[0]).abs()).sum()
}

/// Cost of the predicted solution: items ordered by (label, arrival time).
fn pred_cost(labels: &[usize], vals: &[f64]) -> f64 {
    let mut idx: Vec<usize> = (0..labels.len()).collect();
    idx.sort_by_key(|&t| (labels[t], t));
    idx.windows(2).map(|w| (vals[w[1]] - vals[w[0]]).abs()).sum()
}

fn c_opt(vals: &[f64]) -> f64 {
    let lo = vals.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    hi - lo
}

/// Prefix-count discrepancy D = max_x |F(x) - x|, labels in 1..=n.
fn discrepancy(labels: &[usize], n: usize) -> usize {
    let mut cnt = vec![0i64; n + 1];
    for &l in labels {
        cnt[l] += 1;
    }
    let (mut f, mut d) = (0i64, 0i64);
    for (x, &c) in cnt.iter().enumerate().skip(1) {
        f += c;
        d = d.max((f - x as i64).abs());
    }
    d as usize
}

/// Max displacement between a label and its rank in the (label, time) order.
fn displacement(labels: &[usize]) -> usize {
    let mut idx: Vec<usize> = (0..labels.len()).collect();
    idx.sort_by_key(|&t| (labels[t], t));
    idx.iter()
        .enumerate()
        .map(|(p, &t)| (labels[t] as i64 - (p as i64 + 1)).unsigned_abs() as usize)
        .max()
        .unwrap_or(0)
}

// ---------------------------------------------------------------- Alg0

/// Known-range bucket algorithm on a virtual array `cells`: blocks of ceil(sqrt N) cells,
/// max(1, floor(sqrt N / 4)) value buckets; a bucket fills its current block left to right and
/// opens a fresh block when that one is full; when no fresh block is left, the remaining empty
/// cells (at most ~N/4 of them) become a virtual array handled recursively.
struct Alg0 {
    cells: Vec<usize>,
    lo: f64,
    w: f64,
    q: usize,
    bsz: usize,
    nblocks: usize,
    used: usize,
    fill: Vec<usize>,
    cur: Vec<Option<usize>>,
    child: Option<Box<Alg0>>,
}

impl Alg0 {
    fn new(cells: Vec<usize>, lo: f64, hi: f64) -> Self {
        let n = cells.len();
        let s = (n as f64).sqrt();
        let bsz = (s.ceil() as usize).max(1);
        let nblocks = n.div_ceil(bsz);
        let q = ((s / 4.0).floor() as usize).max(1);
        let w = if hi > lo { (hi - lo) / q as f64 } else { 0.0 };
        Alg0 {
            cells,
            lo,
            w,
            q,
            bsz,
            nblocks,
            used: 0,
            fill: vec![0; nblocks],
            cur: vec![None; q],
            child: None,
        }
    }
    fn block_len(&self, b: usize) -> usize {
        (self.cells.len() - b * self.bsz).min(self.bsz)
    }
    fn place(&mut self, x: f64) -> usize {
        if let Some(c) = self.child.as_mut() {
            return c.place(x);
        }
        let bk = if self.w > 0.0 {
            (((x - self.lo) / self.w).floor().max(0.0) as usize).min(self.q - 1)
        } else {
            0
        };
        if let Some(b) = self.cur[bk]
            && self.fill[b] < self.block_len(b)
        {
            let c = self.cells[b * self.bsz + self.fill[b]];
            self.fill[b] += 1;
            return c;
        }
        if self.used < self.nblocks {
            let b = self.used;
            self.used += 1;
            self.cur[bk] = Some(b);
            self.fill[b] = 1;
            return self.cells[b * self.bsz];
        }
        let mut rest = Vec::new();
        for b in 0..self.nblocks {
            for o in self.fill[b]..self.block_len(b) {
                rest.push(self.cells[b * self.bsz + o]);
            }
        }
        assert!(!rest.is_empty(), "Alg0 overfull");
        let hi = self.lo + self.w * self.q as f64;
        self.child = Some(Box::new(Alg0::new(rest, self.lo, hi)));
        self.child.as_mut().unwrap().place(x)
    }
}

// ---------------------------------------------------------------- algorithms

trait OnlineAlg {
    fn place(&mut self, label: usize, x: f64) -> usize;
}

/// Hierarchical overflow routing (Theorem C). Label space is cut into blocks of `m` labels;
/// a b-ary tree sits over the blocks. Non-root node v has capacity (cells(I_v) - 2D)^+, the
/// root has capacity n; pool(v) = cap(v) - sum of child capacities (a leaf's pool is its core).
/// Region of v = children regions in order, then pool(v). An item with label in block j goes to
/// the first non-full pool on the path from leaf j to the root.
struct Hier {
    parent: Vec<Option<usize>>,
    pool: Vec<usize>,
    used: Vec<usize>,
    leaf_m: usize,
    alg: Vec<Alg0>,
}

struct HierLayout {
    parent: Vec<Option<usize>>,
    pool: Vec<usize>,
    pool_start: Vec<usize>,
    m: usize,
}

fn hier_layout(n: usize, m: usize, b: usize, d: usize) -> HierLayout {
    let k = n.div_ceil(m);
    let mut parent: Vec<Option<usize>> = Vec::new();
    let mut children: Vec<Vec<usize>> = Vec::new();
    let mut cells: Vec<usize> = Vec::new();
    let mut level: Vec<usize> = Vec::new();
    for j in 0..k {
        let len = (n - j * m).min(m);
        parent.push(None);
        children.push(Vec::new());
        cells.push(len);
        level.push(j);
    }
    while level.len() > 1 {
        let mut next = Vec::new();
        for g in level.chunks(b) {
            let id = parent.len();
            parent.push(None);
            children.push(g.to_vec());
            cells.push(g.iter().map(|&c| cells[c]).sum());
            for &c in g {
                parent[c] = Some(id);
            }
            next.push(id);
        }
        level = next;
    }
    let root = level[0];
    let cnt = parent.len();
    let mut cap = vec![0usize; cnt];
    for v in 0..cnt {
        cap[v] = if v == root { n } else { cells[v].saturating_sub(2 * d) };
    }
    let mut pool = vec![0usize; cnt];
    for v in 0..cnt {
        let sub: usize = children[v].iter().map(|&c| cap[c]).sum();
        pool[v] = cap[v] - sub;
    }
    let mut pool_start = vec![0usize; cnt];
    fn assign(
        v: usize,
        pos: usize,
        ch: &[Vec<usize>],
        cap: &[usize],
        ps: &mut [usize],
    ) {
        let mut p = pos;
        for &c in &ch[v] {
            assign(c, p, ch, cap, ps);
            p += cap[c];
        }
        ps[v] = p;
    }
    assign(root, 0, &children, &cap, &mut pool_start);
    HierLayout { parent, pool, pool_start, m }
}

/// Value-independent routing; Err(t) if item t finds every pool on its path full.
fn hier_route(lay: &HierLayout, labels: &[usize]) -> Result<Vec<usize>, usize> {
    let mut used = vec![0usize; lay.pool.len()];
    let mut out = Vec::with_capacity(labels.len());
    for (t, &l) in labels.iter().enumerate() {
        let mut v = (l - 1) / lay.m;
        loop {
            if used[v] < lay.pool[v] {
                used[v] += 1;
                out.push(v);
                break;
            }
            match lay.parent[v] {
                Some(p) => v = p,
                None => return Err(t),
            }
        }
    }
    Ok(out)
}

impl Hier {
    fn new(lay: HierLayout, ranges: &[(f64, f64)]) -> Self {
        let alg = (0..lay.pool.len())
            .map(|v| {
                let cells = (lay.pool_start[v]..lay.pool_start[v] + lay.pool[v]).collect();
                Alg0::new(cells, ranges[v].0, ranges[v].1)
            })
            .collect();
        Hier {
            used: vec![0; lay.pool.len()],
            parent: lay.parent,
            pool: lay.pool,
            leaf_m: lay.m,
            alg,
        }
    }
}

impl OnlineAlg for Hier {
    fn place(&mut self, label: usize, x: f64) -> usize {
        let mut v = (label - 1) / self.leaf_m;
        while self.used[v] >= self.pool[v] {
            v = self.parent[v].expect("hierarchical routing stuck");
        }
        self.used[v] += 1;
        self.alg[v].place(x)
    }
}

/// Olson's block routing with naive spill: label block j, else the nearest non-full block.
struct OlsonSpill {
    m: usize,
    used: Vec<usize>,
    len: Vec<usize>,
    alg: Vec<Alg0>,
}

fn spill_route(n: usize, m: usize, labels: &[usize]) -> Vec<usize> {
    let k = n.div_ceil(m);
    let len: Vec<usize> = (0..k).map(|j| (n - j * m).min(m)).collect();
    let mut used = vec![0; k];
    labels.iter().map(|&l| spill_pick((l - 1) / m, &mut used, &len)).collect()
}

fn spill_pick(j: usize, used: &mut [usize], len: &[usize]) -> usize {
    let k = len.len();
    for dist in 0..k {
        for c in [j.wrapping_sub(dist), j + dist] {
            if c < k && used[c] < len[c] {
                used[c] += 1;
                return c;
            }
        }
    }
    panic!("array full");
}

impl OlsonSpill {
    fn new(n: usize, m: usize, ranges: &[(f64, f64)]) -> Self {
        let k = n.div_ceil(m);
        let len: Vec<usize> = (0..k).map(|j| (n - j * m).min(m)).collect();
        let alg = (0..k)
            .map(|j| Alg0::new((j * m..j * m + len[j]).collect(), ranges[j].0, ranges[j].1))
            .collect();
        OlsonSpill { m, used: vec![0; k], len, alg }
    }
}

impl OnlineAlg for OlsonSpill {
    fn place(&mut self, label: usize, x: f64) -> usize {
        let j = spill_pick((label - 1) / self.m, &mut self.used, &self.len);
        self.alg[j].place(x)
    }
}

/// Ignore the predictions: one Alg0 on the whole array.
struct Ignore(Alg0);

impl OnlineAlg for Ignore {
    fn place(&mut self, _label: usize, x: f64) -> usize {
        self.0.place(x)
    }
}

fn run(alg: &mut dyn OnlineAlg, n: usize, labels: &[usize], vals: &[f64]) -> f64 {
    let mut a: Vec<Option<f64>> = vec![None; n];
    for t in 0..labels.len() {
        let c = alg.place(labels[t], vals[t]);
        assert!(a[c].is_none(), "cell reused");
        a[c] = Some(vals[t]);
    }
    let full: Vec<f64> = a.into_iter().map(|v| v.expect("cell left empty")).collect();
    array_cost(&full)
}

fn ranges_of(groups: &[usize], vals: &[f64], cnt: usize) -> Vec<(f64, f64)> {
    let mut r = vec![(f64::INFINITY, f64::NEG_INFINITY); cnt];
    for (t, &g) in groups.iter().enumerate() {
        r[g].0 = r[g].0.min(vals[t]);
        r[g].1 = r[g].1.max(vals[t]);
    }
    r.into_iter()
        .map(|(a, b)| if a > b { (0.0, 0.0) } else { (a, b) })
        .collect()
}

/// Block size used by Hier(D) for robustness target r: m = max((n/r)^2, 2D, 1).
fn hier_m(n: usize, r: f64, d: usize) -> usize {
    let base = ((n as f64 / r).powi(2)).round() as usize;
    base.max(2 * d).max(1).min(n)
}

fn olson_m(n: usize, r: f64) -> usize {
    (((n as f64 / r).powi(2)).round() as usize).clamp(1, n)
}

// ---------------------------------------------------------------- E1: exhaustive games

/// E1a: value-determined labels, values 0..v-1. Minimax of cost / (max - min).
fn game_pure(n: usize, v: usize) -> f64 {
    fn rec(a: &mut Vec<u8>, v: usize, memo: &mut HashMap<Vec<u8>, f64>) -> f64 {
        if let Some(&x) = memo.get(a) {
            return x;
        }
        let res = if a.iter().all(|&c| c != 0) {
            let vals: Vec<f64> = a.iter().map(|&c| (c - 1) as f64).collect();
            let opt = c_opt(&vals);
            if opt == 0.0 { 1.0 } else { array_cost(&vals) / opt }
        } else {
            let mut best_adv = 0.0f64;
            for val in 1..=v as u8 {
                let mut best_alg = f64::INFINITY;
                for i in 0..a.len() {
                    if a[i] == 0 {
                        a[i] = val;
                        best_alg = best_alg.min(rec(a, v, memo));
                        a[i] = 0;
                    }
                }
                best_adv = best_adv.max(best_alg);
            }
            best_adv
        };
        memo.insert(a.clone(), res);
        res
    }
    rec(&mut vec![0u8; n], v, &mut HashMap::new())
}

/// Can label counts `cnt` (t placed so far) be completed to n labels with discrepancy <= d?
fn completable(cnt: &[u8], n: usize, d: i64) -> bool {
    let t: i64 = cnt.iter().map(|&c| c as i64).sum();
    let rem = n as i64 - t;
    let (mut c, mut need) = (0i64, 0i64);
    for x in 1..=n {
        c += cnt[x] as i64;
        let lo = x as i64 - d - c;
        let hi = x as i64 + d - c;
        need = need.max(lo).max(0);
        if need > hi || need > rem {
            return false;
        }
    }
    true
}

/// E1b: adversary picks (label, value), labels in 1..=n with final discrepancy <= d, values
/// 0..v-1. Minimax of cost / c_hat (ratio 1 when c_hat = 0, which forces cost 0).
fn game_disc(n: usize, v: usize, d: usize) -> f64 {
    struct G {
        n: usize,
        v: usize,
        d: i64,
        memo: HashMap<u64, f64>,
    }
    fn key(a: &[u8], pi: &[(u8, u8)]) -> u64 {
        let mut k = 0u64;
        for &c in a {
            k = k * 8 + c as u64;
        }
        k = k * 8 + pi.len() as u64;
        for &(l, x) in pi {
            k = k * 64 + (l as u64) * 8 + x as u64;
        }
        k
    }
    fn rec(g: &mut G, a: &mut Vec<u8>, pi: &mut Vec<(u8, u8)>, cnt: &mut Vec<u8>) -> f64 {
        let k = key(a, pi);
        if let Some(&x) = g.memo.get(&k) {
            return x;
        }
        let res = if pi.len() == g.n {
            let vals: Vec<f64> = a.iter().map(|&c| (c - 1) as f64).collect();
            let ch: f64 = pi.windows(2).map(|w| (w[1].1 as f64 - w[0].1 as f64).abs()).sum();
            let cost = array_cost(&vals);
            if ch == 0.0 { 1.0 } else { cost / ch }
        } else {
            let mut best_adv = f64::NEG_INFINITY;
            for l in 1..=g.n as u8 {
                cnt[l as usize] += 1;
                if completable(cnt, g.n, g.d) {
                    // insert after all entries with label <= l (time tie-break)
                    let pos = pi.iter().position(|&(pl, _)| pl > l).unwrap_or(pi.len());
                    for val in 1..=g.v as u8 {
                        pi.insert(pos, (l, val - 1));
                        let mut best_alg = f64::INFINITY;
                        for i in 0..a.len() {
                            if a[i] == 0 {
                                a[i] = val;
                                best_alg = best_alg.min(rec(g, a, pi, cnt));
                                a[i] = 0;
                            }
                        }
                        pi.remove(pos);
                        best_adv = best_adv.max(best_alg);
                    }
                }
                cnt[l as usize] -= 1;
            }
            best_adv
        };
        g.memo.insert(k, res);
        res
    }
    let mut g = G { n, v, d: d as i64, memo: HashMap::new() };
    rec(&mut g, &mut vec![0u8; n], &mut Vec::new(), &mut vec![0u8; n + 1])
}

// ---------------------------------------------------------------- E2: Theorem B adversary

struct AdvOut {
    cost: f64,
    c_hat: f64,
    d: usize,
    switched: bool,
}

/// Fillers (value 1/2, exact labels s+1..n) arrive first; then rounds of rho values
/// i/(rho-1), labels 1 + i*floor(s/rho). After a round, if >= rho/3 transitions exist, every
/// remaining item is 0 (if the transition neighbours average >= 1/2) or 1.
fn theorem_b_adversary(alg: &mut dyn OnlineAlg, n: usize, s: usize) -> AdvOut {
    let rho = ((s as f64).sqrt().round() as usize).max(2);
    let rounds = s / rho;
    let step = s / rho;
    let mut a: Vec<Option<f64>> = vec![None; n];
    let (mut labels, mut vals) = (Vec::new(), Vec::new());
    let mut put = |alg: &mut dyn OnlineAlg, a: &mut Vec<Option<f64>>, l: usize, x: f64| {
        let c = alg.place(l, x);
        assert!(a[c].is_none());
        a[c] = Some(x);
        labels.push(l);
        vals.push(x);
    };
    for l in s + 1..=n {
        put(alg, &mut a, l, 0.5);
    }
    let mut switched = false;
    let mut placed = 0;
    'outer: for _ in 0..rounds {
        // transitions before the round
        let (mut tr, mut ysum) = (0usize, 0.0f64);
        for i in 0..n - 1 {
            match (a[i], a[i + 1]) {
                (None, Some(v)) | (Some(v), None) => {
                    tr += 1;
                    ysum += v;
                }
                _ => {}
            }
        }
        if 3 * tr >= rho {
            let x = if ysum >= tr as f64 / 2.0 { 0.0 } else { 1.0 };
            let lab = if x == 0.0 { 1 } else { 1 + (rho - 1) * step };
            while placed < s {
                put(alg, &mut a, lab, x);
                placed += 1;
            }
            switched = true;
            break 'outer;
        }
        for i in 0..rho {
            put(alg, &mut a, 1 + i * step, i as f64 / (rho - 1) as f64);
            placed += 1;
        }
    }
    while placed < s {
        // s not a multiple of rho: pad with value 1
        put(alg, &mut a, 1 + (rho - 1) * step, 1.0);
        placed += 1;
    }
    let full: Vec<f64> = a.into_iter().map(|v| v.unwrap()).collect();
    AdvOut {
        cost: array_cost(&full),
        c_hat: pred_cost(&labels, &vals),
        d: discrepancy(&labels, n),
        switched,
    }
}

// ---------------------------------------------------------------- E3: instance families

/// Labels per arrival for a family. Ranks p (1..=n) are a random arrival permutation; the
/// `farpile` family fixes its own arrival order. `ms` = OlsonSpill block size for this r.
fn make_labels(n: usize, kind: &str, d: usize, ms: usize, rng: &mut Rng) -> Option<Vec<usize>> {
    let mut p: Vec<usize> = (1..=n).collect();
    rng.shuffle(&mut p);
    let f = |x: usize, rng: &mut Rng| match kind {
        "perm" => x,
        // collisions in aligned groups of d labels
        "bucket" => d * ((x - 1) / d) + 1,
        // global shift: every label d too small (d+1 items share label 1)
        "shift" => x.saturating_sub(d).max(1),
        // independent noise in [-d, d]
        "noise" => {
            let z = x as i64 + rng.below(2 * d + 1) as i64 - d as i64;
            z.clamp(1, n as i64) as usize
        }
        _ => unreachable!(),
    };
    if kind != "farpile" {
        return Some(p.iter().map(|&x| f(x, rng)).collect());
    }
    // Spill killer: block 1 gets m+d labels; d blocks spaced two apart at the right end get
    // m-1 each. Blocks 2..k arrive first (random order), block 1 last, so its d overflow items
    // land one per far deficit block, each isolated among much larger values.
    let k = n.div_ceil(ms);
    if 2 * d + 2 > k || n % ms != 0 {
        return None;
    }
    let mut first = Vec::new();
    for j in 1..k {
        let deficit = j % 2 == k % 2 && j >= k - 2 * d;
        let cnt = if deficit { ms - 1 } else { ms };
        first.extend((0..cnt).map(|i| j * ms + 1 + i));
    }
    rng.shuffle(&mut first);
    let mut blk1: Vec<usize> = (0..=d).map(|_| 1).chain(2..=ms).collect();
    rng.shuffle(&mut blk1);
    first.extend(blk1);
    Some(first)
}

/// Values making the predicted order perfect: value = rank in the (label, time) order, / n.
fn perfect_values(labels: &[usize]) -> Vec<f64> {
    let n = labels.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by_key(|&t| (labels[t], t));
    let mut v = vec![0.0; n];
    for (rank, &t) in idx.iter().enumerate() {
        v[t] = rank as f64 / n as f64;
    }
    v
}

fn e3(n: usize, rng: &mut Rng) {
    println!("\n== E3: n = {n}; consistency cost/c_hat with perfect predicted order (c_hat = c_opt),");
    println!("   robustness cost/c_opt with random values and the same labels");
    println!(
        "{:>7} {:>7} {:>5} {:>5} | {:>8} {:>8} {:>8} | {:>8} {:>8} | {:>9}",
        "family", "r", "D", "Dact", "Hier/ĉ", "Spill/ĉ", "Ign/ĉ", "Hier/opt", "Spil/opt", "n/r+√D·lg"
    );
    let rs = [(n as f64).sqrt(), (n as f64).powf(0.75), n as f64];
    for kind in ["perm", "bucket", "shift", "noise", "farpile"] {
        for &d in &[0usize, 16, 256, 4096] {
            if (kind == "perm") != (d == 0) {
                continue;
            }
            for &r in &rs {
                let Some(labels) = make_labels(n, kind, d, olson_m(n, r), rng) else {
                    continue;
                };
                let dact = discrepancy(&labels, n);
                let vals = perfect_values(&labels);
                let (hc, sc, ic) = run_three(n, r, dact, &labels, &vals);
                let ch = pred_cost(&labels, &vals);
                // random values, labels unrelated to values: robustness
                let vals2: Vec<f64> = (0..n).map(|_| rng.f64()).collect();
                let (hr, sr, _) = run_three(n, r, dact, &labels, &vals2);
                let co = c_opt(&vals2);
                let bound = n as f64 / r
                    + (dact as f64).sqrt() * (1.0 + (n as f64 / (dact as f64 + 1.0)).log2());
                println!(
                    "{:>7} {:>7.0} {:>5} {:>5} | {:>8.2} {:>8.2} {:>8.2} | {:>8.2} {:>8.2} | {:>9.1}",
                    kind, r, d, dact, hc / ch, sc / ch, ic / ch, hr / co, sr / co, bound
                );
            }
        }
    }
}

fn run_three(n: usize, r: f64, d: usize, labels: &[usize], vals: &[f64]) -> (f64, f64, f64) {
    let m = hier_m(n, r, d);
    let lay = hier_layout(n, m, 2, d);
    let route = hier_route(&lay, labels).expect("stuck");
    let ranges = ranges_of(&route, vals, lay.pool.len());
    let mut h = Hier::new(lay, &ranges);
    let hc = run(&mut h, n, labels, vals);

    let ms = olson_m(n, r);
    let sroute = spill_route(n, ms, labels);
    let sranges = ranges_of(&sroute, vals, n.div_ceil(ms));
    let mut sp = OlsonSpill::new(n, ms, &sranges);
    let sc = run(&mut sp, n, labels, vals);

    let lo = vals.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut ig = Ignore(Alg0::new((0..n).collect(), lo, hi));
    let ic = run(&mut ig, n, labels, vals);
    (hc, sc, ic)
}

// ---------------------------------------------------------------- E4: exhaustive routing

fn e4(nmax: usize) {
    println!("\n== E4: exhaustive routing check over all label sequences in [n]^n");
    for n in 1..=nmax {
        let total = n.pow(n as u32);
        let mut labels = vec![1usize; n];
        let mut checked = 0u64;
        let mut by_d = vec![0u64; n + 1];
        for code in 0..total {
            let mut c = code;
            for l in labels.iter_mut() {
                *l = c % n + 1;
                c /= n;
            }
            let d = discrepancy(&labels, n);
            assert_eq!(d, displacement(&labels), "D != displacement for {labels:?}");
            by_d[d] += 1;
            for m in (2 * d).max(1)..=n {
                for b in [2usize, 3] {
                    let lay = hier_layout(n, m, b, d);
                    let route = hier_route(&lay, &labels)
                        .unwrap_or_else(|t| panic!("stuck n={n} m={m} b={b} D={d} t={t} {labels:?}"));
                    let mut used = vec![0usize; lay.pool.len()];
                    for &v in &route {
                        used[v] += 1;
                    }
                    assert_eq!(used, lay.pool, "pool not filled");
                    checked += 1;
                }
            }
        }
        println!("n={n}: {total} sequences, {checked} (sequence, m, b) routings OK; count by D = {by_d:?}");
    }
}

// ---------------------------------------------------------------- main

fn main() {
    let quick = std::env::args().any(|a| a == "--quick");
    let mut rng = Rng(0x5eed_c011);

    println!("== E1a: minimax cost/c_hat, value-determined labels (c_hat = c_opt), values 0..v-1");
    println!("   (permutation labels: following them gives exactly 1)");
    for v in [3usize, 4] {
        let nmax = if quick { 6 } else if v == 3 { 10 } else { 8 };
        let row: Vec<String> = (2..=nmax).map(|n| format!("n={n}:{:.3}", game_pure(n, v))).collect();
        println!("v={v}: {}", row.join("  "));
    }

    println!("\n== E1b: minimax consistency, adversary picks labels with discrepancy <= D, values 0..2");
    let nmax = if quick { 4 } else { 5 };
    for n in 2..=nmax {
        let row: Vec<String> = (0..n).map(|d| format!("D={d}:{:.3}", game_disc(n, 3, d))).collect();
        println!("n={n}: {}", row.join("  "));
    }

    println!("\n== E2: Theorem B adversary (window of s colliding labels, fillers 1/2), n = 2^16");
    println!("{:>6} {:>5} | {:>22} {:>22} {:>22}", "s", "D", "Hier(D=s,r=n) ĉ/√s", "Spill(r=n) ĉ/√s", "Ignore ĉ/√s");
    let n = 1usize << 16;
    for &s in &[64usize, 256, 1024, 4096, 16384, 65536] {
        let mut cells = Vec::new();
        let lay = hier_layout(n, hier_m(n, n as f64, s), 2, s);
        let ranges = vec![(0.0, 1.0); lay.pool.len()];
        let mut h = Hier::new(lay, &ranges);
        let o = theorem_b_adversary(&mut h, n, s);
        cells.push(o);
        let ms = olson_m(n, n as f64);
        let mut sp = OlsonSpill::new(n, ms, &vec![(0.0, 1.0); n.div_ceil(ms)]);
        cells.push(theorem_b_adversary(&mut sp, n, s));
        let mut ig = Ignore(Alg0::new((0..n).collect(), 0.0, 1.0));
        cells.push(theorem_b_adversary(&mut ig, n, s));
        let f = |o: &AdvOut| {
            format!(
                "{:>7.1} {:>6.2}{}",
                o.cost / o.c_hat,
                o.cost / o.c_hat / (s as f64).sqrt(),
                if o.switched { "*" } else { " " }
            )
        };
        println!("{:>6} {:>5} | {:>22} {:>22} {:>22}", s, cells[0].d, f(&cells[0]), f(&cells[1]), f(&cells[2]));
    }
    println!("(* = adversary switched to all-0/all-1 after detecting >= rho/3 transitions)");

    e3(if quick { 1 << 12 } else { 1 << 16 }, &mut rng);
    e4(if quick { 6 } else { 7 });
}
