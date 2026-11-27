//! Simulation backing `docs/asymptotic/theory.md` (Tower-Hoover sort).
//!
//! Sorting with positional predictions (Bai–Coester, NeurIPS'23): the input is already
//! bucket-sorted by predicted position, so item `i` sits at index `i`. With
//! `eta_l(i) = #{j < i : a_j > a_i}` and `eta_r(i) = #{j > i : a_j < a_i}`, the
//! target bound is `S = sum_i log2(min(eta_l, eta_r) + 2)`.
//!
//! The simulated algorithm ("Tower-Hoover"): every item gets an i.i.d. geometric height
//! `h` (`P[h >= k] = 2^-k`), revealed only when the item is inserted. Round `k`:
//! forward pass over unassigned items in index order — accept `i` into `L` iff `a_i`
//! exceeds every already-inserted `L` item of smaller index and height `>= k`; backward
//! pass does the mirror image for `R`. The boundary is found from a per-item anchor
//! (last round's boundary) with the monotone-sweep cache of the write-up (§5). Insertion
//! here is a skip-list search started at the boundary; the write-up's time proof instead
//! uses a level-linked (2,4)-tree finger search, so the search column is measured, not
//! proved. The skip list's level `k-1` also contains nodes inserted during round `k`;
//! the sweep never meets them, because they lie below the previous anchor (Lemma 5).
//!
//! Brute-force checks (always on for n = 1500; `--check` adds n = 10^4): every boundary
//! computed from anchor + sweep equals `max{a_x : x in L, x < i, h(x) >= k}` (Lemma 4),
//! anchors are non-decreasing within a pass (Lemma 5), and every L node at or below the
//! anchor has a smaller index (Lemma 3).
//!
//! Run: `cargo run --release --example theory_sim`

use std::time::Instant;

const LO: u32 = 0;
const HI: u32 = 1;
const MAXH: u8 = 63;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn height(&mut self) -> u8 {
        (self.next().trailing_ones() as u8).min(MAXH - 1)
    }
    fn gauss(&mut self) -> f64 {
        let u = self.unit().max(1e-300);
        let v = self.unit();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

#[derive(Default, Clone, Copy)]
struct Stats {
    visits: u64,
    sweep: u64,
    search: u64,
    build: u64,
    cmps: u64,
}

/// One side (`L`, or `R` with negated keys and reversed index order) as a skip list.
struct Side {
    val: Vec<f64>,
    h: Vec<u8>,
    pos: Vec<u32>,
    nxt: Vec<Vec<u32>>,
    prv: Vec<Vec<u32>>,
    at_least: Vec<u64>, // at_least[l] = #nodes with height >= l
}

impl Side {
    fn new() -> Self {
        let top = MAXH as usize + 1;
        Side {
            val: vec![f64::NEG_INFINITY, f64::INFINITY],
            h: vec![MAXH, MAXH],
            pos: vec![u32::MAX, u32::MAX],
            nxt: vec![vec![HI; top], vec![u32::MAX; top]],
            prv: vec![vec![u32::MAX; top], vec![LO; top]],
            at_least: vec![0; top],
        }
    }

    fn link(&mut self, preds: &[u32], v: f64, hgt: u8, pos: u32) -> u32 {
        let id = self.val.len() as u32;
        self.val.push(v);
        self.h.push(hgt);
        self.pos.push(pos);
        let mut nx = Vec::with_capacity(hgt as usize + 1);
        let mut pv = Vec::with_capacity(hgt as usize + 1);
        for (l, &p) in preds.iter().enumerate() {
            let q = self.nxt[p as usize][l];
            nx.push(q);
            pv.push(p);
            self.nxt[p as usize][l] = id;
            self.prv[q as usize][l] = id;
        }
        self.nxt.push(nx);
        self.prv.push(pv);
        for l in 0..=hgt as usize {
            self.at_least[l] += 1;
        }
        id
    }

    /// Visit an unassigned item with key `v` at order position `pos` in round `k`.
    /// `anchor` is its boundary from round `k-1`; `cache` = (previous anchor, its boundary).
    /// Returns true if the item was inserted.
    #[allow(clippy::too_many_arguments)]
    fn visit(
        &mut self,
        v: f64,
        pos: u32,
        k: u8,
        anchor: &mut u32,
        cache: &mut Option<(u32, u32)>,
        rng: &mut Rng,
        st: &mut Stats,
        check: bool,
    ) -> bool {
        st.visits += 1;
        let b = if k == 0 {
            self.prv[HI as usize][0]
        } else {
            let lp = *anchor;
            debug_assert!(self.h[lp as usize] + 1 >= k);
            if let Some((lc, _)) = *cache {
                assert!(self.val[lp as usize] >= self.val[lc as usize], "anchors not monotone");
            }
            let mut x = lp;
            let b = loop {
                if self.h[x as usize] >= k {
                    break x;
                }
                if let Some((lc, bc)) = *cache {
                    if x == lc {
                        break bc;
                    }
                }
                x = self.prv[x as usize][k as usize - 1];
                st.sweep += 1;
            };
            *cache = Some((lp, b));
            b
        };
        if check && k >= 1 {
            let lv = self.val[*anchor as usize];
            assert!(
                (2..self.val.len()).all(|y| self.val[y] > lv || self.pos[y] < pos),
                "clean-region lemma violated k={k} pos={pos}"
            );
        }
        if check {
            let brute = (2..self.val.len())
                .filter(|&y| self.pos[y] < pos && self.h[y] >= k)
                .map(|y| self.val[y])
                .fold(f64::NEG_INFINITY, f64::max);
            assert_eq!(brute, self.val[b as usize], "boundary mismatch k={k} pos={pos}");
        }
        st.cmps += 1;
        if v > self.val[b as usize] {
            let hgt = rng.height();
            let top = k.saturating_sub(1);
            let mut preds = vec![LO; hgt as usize + 1];
            let mut cur = b;
            for l in (0..=top as usize).rev() {
                loop {
                    let nx = self.nxt[cur as usize][l];
                    st.cmps += 1;
                    if self.val[nx as usize] < v {
                        cur = nx;
                        st.search += 1;
                    } else {
                        break;
                    }
                }
                if l <= hgt as usize {
                    preds[l] = cur;
                }
            }
            for l in (top as usize + 1)..=hgt as usize {
                let mut p = preds[l - 1];
                while (self.h[p as usize] as usize) < l {
                    p = self.prv[p as usize][l - 1];
                    st.search += 1;
                }
                preds[l] = p;
            }
            let id = self.link(&preds, v, hgt, pos);
            if k >= 1 && hgt >= k {
                if let Some((lc, _)) = *cache {
                    *cache = Some((lc, id));
                }
            }
            true
        } else {
            *anchor = b;
            false
        }
    }

    fn keys(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.val.len() - 2);
        let mut x = self.nxt[LO as usize][0];
        while x != HI {
            out.push(self.val[x as usize]);
            x = self.nxt[x as usize][0];
        }
        out
    }
}

struct Run {
    st: Stats,
    rounds: u8,
}

fn tower_hoover(a: &[f64], seed: u64, check: bool) -> Run {
    let n = a.len();
    let mut rng = Rng(seed);
    let (mut l, mut r) = (Side::new(), Side::new());
    let mut alive: Vec<usize> = (0..n).collect();
    let mut lam = vec![LO; n];
    let mut rho = vec![LO; n];
    let mut st = Stats::default();
    let mut k: u8 = 0;
    while !alive.is_empty() {
        if k >= 1 {
            st.build += l.at_least[k as usize - 1] + r.at_least[k as usize - 1];
        }
        let mut cache = None;
        let mut rest = Vec::with_capacity(alive.len());
        for &i in &alive {
            if !l.visit(a[i], i as u32, k, &mut lam[i], &mut cache, &mut rng, &mut st, check) {
                rest.push(i);
            }
        }
        let mut cache = None;
        let mut next = Vec::with_capacity(rest.len());
        for &i in rest.iter().rev() {
            let p = (n - 1 - i) as u32;
            if !r.visit(-a[i], p, k, &mut rho[i], &mut cache, &mut rng, &mut st, check) {
                next.push(i);
            }
        }
        next.reverse();
        alive = next;
        k += 1;
    }
    let lk = l.keys();
    let rk: Vec<f64> = r.keys().into_iter().rev().map(|x| -x).collect();
    assert!(lk.windows(2).all(|w| w[0] < w[1]) && rk.windows(2).all(|w| w[0] < w[1]));
    // Linear merge of L and R.
    let mut out = Vec::with_capacity(n);
    let (mut p, mut q) = (0, 0);
    while p < lk.len() || q < rk.len() {
        if q == rk.len() || (p < lk.len() && lk[p] < rk[q]) {
            out.push(lk[p]);
            p += 1;
        } else {
            out.push(rk[q]);
            q += 1;
        }
    }
    let mut want = a.to_vec();
    want.sort_by(f64::total_cmp);
    assert_eq!(out, want, "output not sorted");
    Run { st, rounds: k }
}

struct Bounds {
    s_min: f64,
    s_left: f64,
    s_right: f64,
    s_disp: f64,
}

fn bounds(a: &[f64]) -> Bounds {
    let n = a.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| a[x].total_cmp(&a[y]));
    let mut rank = vec![0usize; n];
    for (r, &i) in order.iter().enumerate() {
        rank[i] = r;
    }
    let mut bit = vec![0u32; n + 1];
    let (mut s_min, mut s_left, mut s_right, mut s_disp) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let mut s = 0u64;
        let mut p = rank[i];
        while p > 0 {
            s += bit[p] as u64;
            p &= p - 1;
        }
        let earlier_smaller = s as usize;
        let el = i - earlier_smaller;
        let er = rank[i] - earlier_smaller;
        let mut p = rank[i] + 1;
        while p <= n {
            bit[p] += 1;
            p += p & p.wrapping_neg();
        }
        s_min += ((el.min(er) + 2) as f64).log2();
        s_left += ((el + 2) as f64).log2();
        s_right += ((er + 2) as f64).log2();
        s_disp += ((i.abs_diff(rank[i]) + 2) as f64).log2();
    }
    Bounds { s_min, s_left, s_right, s_disp }
}

fn workload(kind: &str, n: usize, rng: &mut Rng) -> Vec<f64> {
    let mut a: Vec<f64> = match kind {
        "random" => {
            let mut v: Vec<f64> = (0..n).map(|i| i as f64).collect();
            for i in (1..n).rev() {
                v.swap(i, rng.below(i + 1));
            }
            v
        }
        "sorted" => (0..n).map(|i| i as f64).collect(),
        "noise16" => (0..n).map(|i| i as f64 + 16.0 * rng.gauss()).collect(),
        "noise1024" => (0..n).map(|i| i as f64 + 1024.0 * rng.gauss()).collect(),
        "class64" => {
            // class predictions: true order random inside blocks of 64
            let mut v: Vec<f64> = (0..n).map(|i| i as f64).collect();
            for blk in v.chunks_mut(64) {
                for i in (1..blk.len()).rev() {
                    blk.swap(i, rng.below(i + 1));
                }
            }
            v
        }
        "blockswap" => (0..n).map(|i| ((i + n / 2) % n) as f64).collect(),
        "interleave" => (0..n)
            .map(|i| if i % 2 == 0 { (i / 2) as f64 } else { (n + i / 2) as f64 })
            .collect(),
        "outliers" => {
            let mut v: Vec<f64> = (0..n).map(|i| i as f64).collect();
            let m = (n as f64).sqrt() as usize;
            for _ in 0..m {
                let (x, y) = (rng.below(n), rng.below(n));
                v.swap(x, y);
            }
            v
        }
        "zigzag" => (0..n)
            .map(|i| if i % 2 == 0 { -1.0 } else { 1.0 } / (i as f64 + 1.0))
            .collect(),
        "sawtooth" => {
            let b = (n as f64).sqrt() as usize;
            (0..n).map(|i| ((i % b) * n) as f64 - i as f64).collect()
        }
        _ => unreachable!("{kind}"),
    };
    // break ties deterministically
    for (i, x) in a.iter_mut().enumerate() {
        *x += i as f64 * 1e-12 * x.abs().max(1.0);
    }
    a
}

fn main() {
    let check_all = std::env::args().any(|s| s == "--check");
    let kinds = [
        "random",
        "sorted",
        "noise16",
        "noise1024",
        "class64",
        "blockswap",
        "interleave",
        "outliers",
        "zigzag",
        "sawtooth",
    ];
    // Correctness: brute-force boundary checks on small inputs.
    for kind in kinds {
        for seed in 0..5u64 {
            let mut rng = Rng(seed * 7 + 1);
            let a = workload(kind, 1500, &mut rng);
            tower_hoover(&a, seed + 100, true);
        }
    }
    println!("brute-force boundary checks passed (n=1500, 5 seeds x {} workloads)", kinds.len());
    println!(
        "{:<11} {:>8} {:>6} | {:>7} {:>7} {:>7} {:>7} {:>6} | {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} | {:>6}",
        "workload", "n", "rounds", "Smin/n", "Sl/n", "Sr/n", "Sdsp/n", "lg n",
        "cost/S", "cmp/S", "visit/S", "sweep/S", "srch/S", "build/S", "ms"
    );
    for kind in kinds {
        for n in [10_000usize, 100_000, 1_000_000] {
            let mut rng = Rng(n as u64 ^ 0xA5A5);
            let a = workload(kind, n, &mut rng);
            let b = bounds(&a);
            let t = Instant::now();
            let run = tower_hoover(&a, 42, check_all && n <= 10_000);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let s = run.st;
            let cost = s.visits + s.sweep + s.search + s.build + 2 * n as u64;
            let nf = n as f64;
            println!(
                "{:<11} {:>8} {:>6} | {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>6.1} | {:>8.2} {:>8.2} {:>8.2} {:>8.3} {:>8.2} {:>8.3} | {:>6.0}",
                kind,
                n,
                run.rounds,
                b.s_min / nf,
                b.s_left / nf,
                b.s_right / nf,
                b.s_disp / nf,
                nf.log2(),
                cost as f64 / b.s_min,
                s.cmps as f64 / b.s_min,
                s.visits as f64 / b.s_min,
                s.sweep as f64 / b.s_min,
                s.search as f64 / b.s_min,
                s.build as f64 / b.s_min,
                ms
            );
        }
    }
}
