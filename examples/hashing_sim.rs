//! Simulation backing `docs/asymptotic/theory_hashing.md` (graveyard tombstones in
//! quotient-filter layouts).
//!
//! A quotient filter stores fingerprint (q, r) at the slot layout of *ordered linear
//! probing* keyed by the quotient q in [n]; the remainder never affects positions. So the
//! slot-level state is simulated with quotients only. Slots: EMPTY, element(q), tomb(q).
//!
//! Policies (hovering workload at load 1 - 1/x: alternate delete-random / insert-fresh):
//!   A  graveyard: tombstone deletes, rebuild every n/(4x) ops planting tombs at 2ix (BKK §8)
//!   B  tombstone deletes, same rebuild cadence, no planting
//!   C  Robin Hood backward-shift deletes, no tombstones (history-independent layout)
//!
//! Costs (slots touched):
//!   ins      BKK insertion time: from home slot q to the slot finally used (RSQF model:
//!            run located through occupieds/runends/offsets, so the scan from q is the cost)
//!   qry      BKK query time: q .. end of run q (random uniform q)
//!   classic  classic 3-bit QF without offsets: walk back from q to the nearest slot that is
//!            empty or holds an unshifted item (element or tomb), then walk forward to the run
//!            of q. Graveyard tombs do not help this walk (the Quaye–Taylor design).
//!   anchD(b) anchored tombstones: each tomb stores its displacement d = pos - q in b bits of
//!            its remainder field (the other remainder bit is the run-start flag), valid when
//!            d <= 2^b - 2. Proven algorithm (doc §5): scan *forward* from q to the first
//!            accepted anchor a, i.e. an empty slot, an unshifted item, or a tomb with stored
//!            d and quotient a - d >= q; then navigate back to run q:
//!            cost = (a - q) + (q_a - q) + (a - target) + 1.
//!   sync8    Bender et al. VLDB'12 synchronizers, one 8-bit offset per l = x buckets:
//!            start at bucket b = floor(q/l)*l (stepping back while the offset overflows),
//!            cost = (q - b) + |target(q) - target(b)| + steps*l + 1.
//!   dfree2   (forward distance from q to the next empty slot)^2 / x^4, mean: checks the
//!            second-moment bound E[D^2] = O(x^4) used by the overflow fallback.
//!
//! Run: `cargo run --release --example hashing_sim`

const E: u32 = u32::MAX;
const TB: u32 = 1 << 31;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, m: usize) -> usize {
        ((self.next() >> 32) * m as u64 >> 32) as usize
    }
}

#[inline]
fn quot(v: u32) -> usize {
    (v & !TB) as usize
}
#[inline]
fn is_tomb(v: u32) -> bool {
    v != E && v & TB != 0
}

#[derive(Clone, Copy, PartialEq)]
enum Policy {
    Graveyard,
    TombNoPlant,
    BackShift,
}

struct Table {
    s: Vec<u32>,
    n: usize,
}

impl Table {
    /// Lay out sorted element quotients plus planted tombs (tomb first on ties).
    fn layout(&mut self, elems: &[u32], plant_gap: Option<usize>) {
        self.s.fill(E);
        let mut prev: isize = -1;
        let mut t = plant_gap.map(|g| (g, 0usize));
        for &q in elems.iter().chain(std::iter::once(&u32::MAX)) {
            while let Some((g, tq)) = t {
                if tq >= self.n || tq as u64 > q as u64 {
                    break;
                }
                let p = (tq as isize).max(prev + 1) as usize;
                self.s[p] = tq as u32 | TB;
                prev = p as isize;
                t = Some((g, tq + g));
            }
            if q == u32::MAX {
                break;
            }
            let p = (q as isize).max(prev + 1) as usize;
            self.s[p] = q;
            prev = p as isize;
        }
    }

    fn rebuild(&mut self, plant_gap: Option<usize>) {
        let elems: Vec<u32> = self.s.iter().copied().filter(|&v| v != E && !is_tomb(v)).collect();
        self.layout(&elems, plant_gap);
    }

    fn insert(&mut self, q: usize) -> usize {
        let s = &mut self.s;
        let mut p = q;
        loop {
            let v = s[p];
            if v == E {
                break;
            }
            let qv = quot(v);
            if if is_tomb(v) { qv >= q } else { qv > q } {
                break;
            }
            p += 1;
        }
        if s[p] == E || is_tomb(s[p]) {
            s[p] = q as u32;
            return p - q + 1;
        }
        let mut k = p + 1;
        while s[k] != E && !is_tomb(s[k]) {
            k += 1;
        }
        s.copy_within(p..k, p + 1);
        s[p] = q as u32;
        k - q + 1
    }

    fn delete(&mut self, q: usize, backshift: bool) {
        let s = &mut self.s;
        let mut p = q;
        while s[p] != q as u32 {
            p += 1;
        }
        if !backshift {
            s[p] = q as u32 | TB;
            return;
        }
        s[p] = E;
        let mut j = p + 1;
        while s[j] != E && quot(s[j]) < j {
            s[j - 1] = s[j];
            s[j] = E;
            j += 1;
        }
    }

    /// First slot >= q that is empty or holds an item with quotient >= q.
    fn target(&self, q: usize) -> usize {
        let mut p = q;
        while self.s[p] != E && quot(self.s[p]) < q {
            p += 1;
        }
        p
    }

    fn qry(&self, q: usize, t: usize) -> usize {
        let mut e = t;
        while self.s[e] != E && quot(self.s[e]) == q {
            e += 1;
        }
        e - q + 1
    }

    fn unshifted(&self, a: usize) -> bool {
        let v = self.s[a];
        v == E || quot(v) == a
    }

    fn classic(&self, q: usize, t: usize) -> usize {
        let mut b = q;
        while !self.unshifted(b) {
            b -= 1;
        }
        (q - b) + (t - b) + 1
    }

    fn anchored(&self, q: usize, t: usize, cap: usize) -> usize {
        let mut a = q;
        loop {
            let v = self.s[a];
            let qa = if v == E || quot(v) == a {
                Some(a)
            } else if is_tomb(v) && a - quot(v) <= cap && quot(v) >= q {
                Some(quot(v))
            } else {
                None
            };
            if let Some(qa) = qa {
                return (a - q) + (qa - q) + (a - t) + 1;
            }
            a += 1;
        }
    }

    fn sync(&self, q: usize, t: usize, ell: usize, cap: usize) -> usize {
        let mut b = q / ell * ell;
        let mut steps = 0;
        loop {
            let tb = self.target(b);
            if tb - b <= cap || b == 0 {
                return (q - b) + t.abs_diff(tb) + steps * ell + 1;
            }
            b -= ell;
            steps += 1;
        }
    }

    fn dfree(&self, q: usize) -> usize {
        let mut a = q;
        while self.s[a] != E {
            a += 1;
        }
        a - q
    }
}

const COLS: [&str; 8] = [
    "ins", "qry", "classic", "anchD8", "anchD12", "anchInf", "sync8", "dfree2",
];
const CAPS: [usize; 3] = [(1 << 8) - 2, (1 << 12) - 2, usize::MAX];

#[derive(Default)]
struct Acc {
    sum: [f64; 8],
    ni: f64,
    nq: f64,
    true_load: f64,
    nl: f64,
    /// tomb displacements (pos - quotient), sampled at the end of each measured window
    tdisp: Vec<u32>,
}

fn run(n: usize, x: usize, pol: Policy, seed: u64) -> Acc {
    let mut rng = Rng(seed);
    let m = n - n / x;
    let mut live: Vec<u32> = (0..m).map(|_| rng.below(n) as u32).collect();
    let mut sorted = live.clone();
    sorted.sort_unstable();
    let mut t = Table { s: vec![E; n + n / 4 + 64 * x * x], n };
    let gap = (pol == Policy::Graveyard).then_some(2 * x);
    t.layout(&sorted, gap);
    drop(sorted);
    let window = n / (4 * x);
    let windows = 4;
    let mut acc = Acc::default();
    for w in 0..windows {
        let measure = w > 0;
        let mut ops = 0;
        while ops < window {
            let i = rng.below(live.len());
            let q = live.swap_remove(i) as usize;
            t.delete(q, pol == Policy::BackShift);
            let q = rng.below(n);
            let c = t.insert(q);
            live.push(q as u32);
            ops += 2;
            if measure {
                acc.sum[0] += c as f64;
                acc.ni += 1.0;
                let q = rng.below(n);
                let tg = t.target(q);
                acc.sum[1] += t.qry(q, tg) as f64;
                acc.sum[2] += t.classic(q, tg) as f64;
                for (k, &cap) in CAPS.iter().enumerate() {
                    acc.sum[3 + k] += t.anchored(q, tg, cap) as f64;
                }
                acc.sum[6] += t.sync(q, tg, x, 254) as f64;
                let d = t.dfree(q) as f64 / (x * x) as f64;
                acc.sum[7] += d * d;
                acc.nq += 1.0;
            }
        }
        if measure {
            let used = t.s.iter().filter(|&&v| v != E).count();
            acc.true_load += used as f64 / n as f64;
            acc.nl += 1.0;
            for (p, &v) in t.s.iter().enumerate() {
                if is_tomb(v) {
                    acc.tdisp.push((p - quot(v)) as u32);
                }
            }
        }
        if pol != Policy::BackShift {
            t.rebuild(gap);
        }
    }
    acc
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1 << 23);
    let xs = [4usize, 8, 16, 32, 64, 128];
    let pols = [
        (Policy::Graveyard, "A graveyard"),
        (Policy::TombNoPlant, "B tomb, no plant"),
        (Policy::BackShift, "C backshift"),
    ];
    println!("n = {n}, hovering at load 1-1/x, 3 measured windows of n/(4x) ops");
    println!("anchDb = anchored tombs, b displacement bits (cap 2^b-2); sync8 = l=x, c=8");
    println!("tdisp = tomb displacement (pos - quotient) / x: mean, p99, frac > 254");
    for (pol, name) in pols {
        println!("\n{name}");
        print!("{:>4}", "x");
        for c in COLS {
            print!(" {c:>9}");
        }
        println!(" {:>9} {:>17}", "trueload", "tdisp/x mean p99 >254");
        let mut rows = Vec::new();
        for &x in &xs {
            let mut a = run(n, x, pol, 0x5EED ^ (x as u64 * 7919));
            let r: Vec<f64> = (0..COLS.len())
                .map(|k| a.sum[k] / if k == 0 { a.ni } else { a.nq })
                .collect();
            print!("{x:>4}");
            for v in &r {
                print!(" {v:>9.2}");
            }
            print!(" {:>9.4}", a.true_load / a.nl);
            if a.tdisp.is_empty() {
                println!();
            } else {
                a.tdisp.sort_unstable();
                let len = a.tdisp.len();
                let mean = a.tdisp.iter().map(|&d| d as f64).sum::<f64>() / len as f64;
                let p99 = a.tdisp[len * 99 / 100] as f64;
                let over = a.tdisp.iter().filter(|&&d| d > 254).count() as f64 / len as f64;
                println!(
                    " {:>6.2} {:>5.1} {:>6.3}",
                    mean / x as f64,
                    p99 / x as f64,
                    over
                );
            }
            rows.push((x, r));
        }
        print!("slope log(cost)/log(x), x=16..128:");
        let (x0, r0) = &rows[2];
        let (x1, r1) = &rows[rows.len() - 1];
        let lx = (*x1 as f64 / *x0 as f64).ln();
        for (k, lbl) in COLS.iter().enumerate() {
            print!(" {lbl}={:.2}", (r1[k] / r0[k]).ln() / lx);
        }
        println!();
    }
}
