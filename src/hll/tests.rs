use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;

/// Hash that lands in register `j` with rank `r` (`1..=65 - p`).
fn hash_of(j: usize, r: u8, p: u8, noise: u64) -> u64 {
    let q = 64 - p as u32;
    let rest = if r as u32 > q {
        0
    } else {
        let bit = 1u64 << (q - r as u32);
        bit | (noise & (bit - 1))
    };
    (j as u64) << q | rest
}

/// Asserts `s` holds exactly the reference registers and estimates.
fn same<S: Sketch>(s: &S, r: &RefHll) {
    assert_eq!(s.registers(), r.registers(), "registers");
    assert_eq!(s.histogram(), r.histogram(), "histogram");
    assert_eq!(s.estimate().to_bits(), r.estimate().to_bits(), "estimate");
    assert_eq!(s.estimate_classic().to_bits(), r.estimate_classic().to_bits(), "classic");
}

/// Runs a hash stream through `S` (alternating single and batch inserts)
/// and the reference, comparing at every chunk boundary.
fn stream<S: Sketch>(p: u8, hs: &[u64], chunk: usize, check: impl Fn(&S)) -> (S, RefHll) {
    let mut s = S::new(p);
    let mut r = RefHll::new(p);
    for (i, c) in hs.chunks(chunk).enumerate() {
        if i % 2 == 0 {
            c.iter().for_each(|&h| s.insert_hash(h));
        } else {
            s.insert_hashes(c);
        }
        r.insert_hashes(c);
        same(&s, &r);
        check(&s);
    }
    (s, r)
}

/// Random hash streams of several kinds.
fn workloads(rng: &mut StdRng, p: u8) -> Vec<Vec<u64>> {
    let m = 1usize << p;
    let q = 64 - p as u32;
    let mut w = Vec::new();
    // Uniform hashes.
    w.push((0..rng.random_range(1..40 * m)).map(|_| rng.random()).collect());
    // Hashed counter (the benchmark stream).
    w.push((0..20 * m as u64).map(mix64).collect());
    // Skewed ranks: extra leading zeros.
    w.push(
        (0..8 * m)
            .map(|_| {
                let j = rng.random_range(0..m);
                let s = rng.random_range(0..=q + 2);
                let low: u64 = rng.random::<u64>() >> (p as u32 + s.min(63 - p as u32));
                (j as u64) << q | if s > q { 0 } else { low }
            })
            .collect(),
    );
    // Rising ranks with a few laggard registers (exceptions below the base).
    let mut v = Vec::new();
    for r in 1..=(65 - p).min(40) {
        for j in 0..m {
            if j % 31 != 7 || r < 3 {
                v.push(hash_of(j, r, p, rng.random()));
            }
        }
    }
    let n = v.len();
    for i in 0..n {
        // Local shuffle keeps the rising trend.
        let k = rng.random_range(i..(i + m / 2).min(n));
        v.swap(i, k);
    }
    w.push(v);
    // Near the maximum rank.
    w.push((0..4 * m).map(|_| hash_of(rng.random_range(0..m), rng.random_range(55 - p..=65 - p), p, rng.random())).collect());
    // All the same item.
    w.push(vec![mix64(42); 1000]);
    w
}

fn all_streams<S: Sketch>(check: impl Fn(&S) + Copy) {
    let mut rng = StdRng::seed_from_u64(7);
    for p in [4, 5, 6, 8, 10, 12, 14] {
        for hs in workloads(&mut rng, p) {
            let chunk = rng.random_range(1..=hs.len().max(1)).max(hs.len() / 16).max(1);
            stream::<S>(p, &hs, chunk, check);
        }
    }
}

#[test]
fn rank_and_index() {
    for p in MIN_P..=MAX_P {
        assert_eq!(rank(0, p), 65 - p);
        assert_eq!(rank(u64::MAX, p), 1);
        for r in 1..=65 - p {
            let h = hash_of(5, r, p, u64::MAX);
            assert_eq!((index(h, p), rank(h, p)), (5, r));
        }
    }
}

#[test]
fn estimates_sane() {
    let mut r = RefHll::new(14);
    assert_eq!(r.estimate(), 0.0);
    assert_eq!(r.estimate_classic(), 0.0);
    let mut d = Dense6::new(14);
    for x in 0..1_000_000u64 {
        r.insert(x);
        d.insert(x);
    }
    for e in [r.estimate(), r.estimate_classic()] {
        assert!((e / 1e6 - 1.0).abs() < 0.03, "{e}");
    }
}

#[test]
fn dense6_streams() {
    all_streams::<Dense6>(|_| {});
}

#[test]
fn hlll3_streams() {
    all_streams::<Hlll3>(|s| s.check_invariants());
}

#[test]
fn hlll4_streams() {
    all_streams::<Hlll4>(|s| s.check_invariants());
}

#[test]
fn hlll_saturation() {
    for p in [4, 9, 12, 18] {
        let m = 1usize << p;
        let hs: Vec<u64> = (0..m).map(|j| hash_of(j, 65 - p, p, 0)).collect();
        let (s, r) = stream::<Hlll3>(p, &hs, m / 4, |s| s.check_invariants());
        assert!(r.registers().iter().all(|&v| v == 65 - p));
        assert_eq!(s.exceptions(), 0);
        assert_eq!(s.min(), 65 - p);
        stream::<Hlll4>(p, &hs, m / 4, |s| s.check_invariants());
        stream::<Dense6>(p, &hs, m / 4, |_| {});
    }
}

/// Most registers at 20, some far below and above: exceptions on both sides
/// of the window, then updates and merges across them.
#[test]
fn hlll_two_sided_exceptions() {
    let mut rng = StdRng::seed_from_u64(3);
    let p = 10;
    let m = 1usize << p;
    let mut hs = Vec::new();
    for j in 0..m {
        let r = match j % 16 {
            0 => 2,
            1 => 45,
            _ => 20,
        };
        hs.push(hash_of(j, r, p, rng.random()));
    }
    let (mut s, mut r) = stream::<Hlll3>(p, &hs, 97, |s| s.check_invariants());
    assert!(s.base() > 2 && s.base() <= 20, "base {}", s.base());
    assert_eq!(s.exceptions(), 2 * m / 16);
    let (o, ro) = stream::<Hlll3>(p, &hs.iter().map(|&h| h ^ 1 << 40).collect::<Vec<_>>(), 300, |_| {});
    s.merge(&o);
    r.merge(&ro);
    same(&s, &r);
    s.check_invariants();
    let more: Vec<u64> = (0..m).map(|j| hash_of(j, rng.random_range(1..30), p, 0)).collect();
    for c in more.chunks(50) {
        s.insert_hashes(c);
        r.insert_hashes(c);
        same(&s, &r);
        s.check_invariants();
    }
}

/// Merges sketches of all kinds of fill levels (equal and differing bases),
/// including empty ones and self-merge.
fn merges<S: Sketch>(check: impl Fn(&S)) {
    let mut rng = StdRng::seed_from_u64(11);
    for p in [4, 7, 10, 12] {
        let m = 1usize << p;
        let sizes = [0, 1, m / 8, m, 4 * m, 16 * m, 64 * m, 300 * m];
        let build = |n: usize, rng: &mut StdRng| {
            let hs: Vec<u64> = (0..n).map(|_| rng.random()).collect();
            let mut s = S::new(p);
            let mut r = RefHll::new(p);
            s.insert_hashes(&hs);
            r.insert_hashes(&hs);
            (s, r)
        };
        for &na in &sizes {
            for &nb in &sizes {
                let (mut a, mut ra) = build(na, &mut rng);
                let (b, rb) = build(nb, &mut rng);
                a.merge(&b);
                ra.merge(&rb);
                same(&a, &ra);
                check(&a);
                a.merge(&a.clone());
                same(&a, &ra);
                // Keep inserting after the merge.
                let more: Vec<u64> = (0..m).map(|_| rng.random()).collect();
                a.insert_hashes(&more);
                ra.insert_hashes(&more);
                same(&a, &ra);
                check(&a);
            }
        }
        // Skewed: exceptions on both sides, below and above the window.
        let mut a = S::new(p);
        let mut b = S::new(p);
        let mut ra = RefHll::new(p);
        let mut rb = RefHll::new(p);
        for j in 0..m {
            let (x, y) = (rng.random_range(1..=65 - p), rng.random_range(1..=65 - p));
            let (hx, hy) = (hash_of(j, x, p, 0), hash_of(j, y.min(x + 9), p, 0));
            a.insert_hash(hx);
            ra.insert_hash(hx);
            b.insert_hash(hy);
            rb.insert_hash(hy);
        }
        a.merge(&b);
        ra.merge(&rb);
        same(&a, &ra);
        check(&a);
    }
}

#[test]
fn dense6_merge() {
    merges::<Dense6>(|_| {});
}

#[test]
fn hlll3_merge() {
    merges::<Hlll3>(|s| s.check_invariants());
}

#[test]
fn hlll4_merge() {
    merges::<Hlll4>(|s| s.check_invariants());
}

#[test]
fn hlll_memory_below_dense6() {
    for p in [12, 14, 16] {
        let mut h = Hlll3::new(p);
        let d = Dense6::new(p);
        for x in 0..(100u64 << p) {
            h.insert(x);
        }
        assert!(h.bytes() * 4 < d.bytes() * 3, "p={p}: {} vs {}", h.bytes(), d.bytes());
    }
}

/// Every base move (up and down by 1..2^K and beyond) from sketches with
/// exceptions on both sides keeps the registers; inserts and merges after an
/// unoptimal base still match the reference.
fn forced_rebases<const K: u32>() {
    let mut rng = StdRng::seed_from_u64(5);
    for p in [4, 7, 11] {
        let m = 1usize << p;
        for n in [m / 2, 3 * m, 50 * m, 2000 * m] {
            let hs: Vec<u64> = (0..n).map(|_| rng.random()).collect();
            let (s, r) = stream::<Hlll<K>>(p, &hs, n, |s| s.check_invariants());
            for nb in 0..=(64 - (1u8 << K)) {
                let mut t = s.clone();
                t.force_rebase(nb);
                t.check_structure();
                same(&t, &r);
                let more: Vec<u64> = (0..m).map(|_| rng.random()).collect();
                let mut r2 = r.clone();
                let mut t2 = t.clone();
                t2.insert_hashes(&more);
                r2.insert_hashes(&more);
                same(&t2, &r2);
                t2.check_structure();
                t.merge(&s);
                same(&t, &r);
                t.check_invariants();
            }
        }
    }
}

#[test]
fn hlll3_forced_rebases() {
    forced_rebases::<3>();
}

#[test]
fn hlll4_forced_rebases() {
    forced_rebases::<4>();
}
