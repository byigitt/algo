use std::collections::HashMap;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::reference::{RefS3Fifo, RefSieve};
use super::{S3Fifo, Sieve, fingerprint};

/// Operation mix: mostly `access`, some `get` and `insert` (updates).
#[derive(Clone, Copy, Debug)]
enum Op {
    Access(u64),
    Get(u64),
    Insert(u64, u64),
}

/// Skewed random trace over `universe` keys drawn from `keys`.
fn trace(rng: &mut StdRng, keys: &[u64], len: usize) -> Vec<Op> {
    (0..len)
        .map(|_| {
            // Square a uniform to skew towards the front of `keys`.
            let u: f64 = rng.random();
            let skew = rng.random_range(1..4);
            let k = keys[((u.powi(skew)) * keys.len() as f64) as usize % keys.len()];
            match rng.random_range(0..10) {
                0 => Op::Get(k),
                1 => Op::Insert(k, rng.random()),
                _ => Op::Access(k),
            }
        })
        .collect()
}

fn key_set(rng: &mut StdRng, universe: usize) -> Vec<u64> {
    (0..universe).map(|_| rng.random()).collect()
}

/// Pairs of distinct keys sharing a 32-bit fingerprint (birthday search).
fn colliding_keys(rng: &mut StdRng, n_pairs: usize) -> Vec<u64> {
    let mut seen = HashMap::new();
    let mut out = Vec::new();
    while out.len() < 2 * n_pairs {
        let k: u64 = rng.random();
        match seen.insert(fingerprint(k), k) {
            Some(o) if o != k => {
                out.push(o);
                out.push(k);
            }
            _ => {}
        }
    }
    out
}

fn run_sieve(cap: usize, ops: &[Op], force_m: Option<u64>) {
    let mut a = Sieve::new(cap);
    if let Some(m) = force_m {
        a.force_buckets(m);
    }
    let mut b = RefSieve::new(cap);
    for (i, &op) in ops.iter().enumerate() {
        match op {
            Op::Access(k) => assert_eq!(a.access(k, !k), b.access(k, !k), "op {i} {op:?} cap {cap}"),
            Op::Get(k) => assert_eq!(a.get(k), b.get(k), "op {i} {op:?} cap {cap}"),
            Op::Insert(k, v) => {
                a.insert(k, v);
                b.insert(k, v);
            }
        }
        assert_eq!(a.len(), b.len());
        if i % 997 == 0 {
            assert_eq!(a.order(), b.order(), "op {i} cap {cap}");
        }
    }
    assert_eq!(a.order(), b.order(), "final cap {cap}");
}

fn run_s3(cap: usize, ops: &[Op], force_m: Option<u64>) {
    let mut a = S3Fifo::new(cap);
    if let Some(m) = force_m {
        a.force_buckets(m);
    }
    let mut b = RefS3Fifo::new(cap);
    let check = |a: &S3Fifo, b: &RefS3Fifo, i: usize| {
        let (s, m, g) = a.state();
        let (rs, rm, rg) = b.state();
        assert_eq!(s, rs, "S at op {i} cap {cap}");
        assert_eq!(m, rm, "M at op {i} cap {cap}");
        assert_eq!(g.iter().map(|&x| x as u64).collect::<Vec<_>>(), rg, "ghost at op {i} cap {cap}");
    };
    for (i, &op) in ops.iter().enumerate() {
        match op {
            Op::Access(k) => assert_eq!(a.access(k, !k), b.access(k, !k), "op {i} {op:?} cap {cap}"),
            Op::Get(k) => assert_eq!(a.get(k), b.get(k), "op {i} {op:?} cap {cap}"),
            Op::Insert(k, v) => {
                a.insert(k, v);
                b.insert(k, v);
            }
        }
        assert_eq!(a.len(), b.len());
        if i % 997 == 0 {
            check(&a, &b, i);
        }
    }
    check(&a, &b, ops.len());
}

const CAPS: [usize; 8] = [2, 3, 7, 10, 64, 100, 1000, 4096];

#[test]
fn sieve_matches_reference() {
    let mut rng = StdRng::seed_from_u64(1);
    run_sieve(1, &trace(&mut rng, &[1, 2, 3], 2000), None);
    for cap in CAPS {
        for mult in [0.5, 1.1, 2.0, 8.0] {
            let keys = key_set(&mut rng, ((cap as f64 * mult) as usize).max(2));
            run_sieve(cap, &trace(&mut rng, &keys, 30_000), None);
        }
    }
}

#[test]
fn s3fifo_matches_reference() {
    let mut rng = StdRng::seed_from_u64(2);
    for cap in CAPS {
        for mult in [0.5, 1.1, 2.0, 8.0] {
            let keys = key_set(&mut rng, ((cap as f64 * mult) as usize).max(2));
            run_s3(cap, &trace(&mut rng, &keys, 30_000), None);
        }
    }
}

#[test]
fn matches_reference_with_fingerprint_collisions() {
    let mut rng = StdRng::seed_from_u64(3);
    let mut keys = colliding_keys(&mut rng, 16);
    keys.extend(key_set(&mut rng, 32));
    for cap in [2, 5, 10, 20, 40] {
        let ops = trace(&mut rng, &keys, 50_000);
        run_sieve(cap, &ops, None);
        run_s3(cap, &ops, None);
    }
}

#[test]
fn matches_reference_through_index_overflow() {
    // A 1-bucket index forces displacement overflow and repeated rebuilds.
    let mut rng = StdRng::seed_from_u64(4);
    for cap in [100, 1000] {
        let keys = key_set(&mut rng, cap * 3);
        let ops = trace(&mut rng, &keys, 20_000);
        run_sieve(cap, &ops, Some(1));
        run_s3(cap, &ops, Some(1));
    }
}

#[test]
fn scan_loop_behaviour() {
    // Loop over 1.5x capacity. With no hit ever setting a visited bit SIEVE
    // is plain FIFO (like LRU: zero hits); S3-FIFO's ghost routes the second
    // lap into M, which then keeps part of the loop.
    let cap = 1000;
    let keys: Vec<u64> = (0..1500).cycle().take(60_000).collect();
    let mut a = Sieve::new(cap);
    let mut b = RefSieve::new(cap);
    let mut c = S3Fifo::new(cap);
    let mut d = RefS3Fifo::new(cap);
    let (mut h1, mut h2) = (0, 0);
    for &k in &keys {
        let x = a.access(k, k);
        assert_eq!(x, b.access(k, k));
        h1 += x as usize;
        let y = c.access(k, k);
        assert_eq!(y, d.access(k, k));
        h2 += y as usize;
    }
    assert_eq!(h1, 0);
    assert!(h2 > keys.len() / 4, "{h2}");
}

#[test]
fn memory_footprint() {
    let cap = 100_000;
    let mut s = Sieve::new(cap);
    let mut f = S3Fifo::new(cap);
    for k in 0..3 * cap as u64 {
        s.access(k, k);
        f.access(k, k);
    }
    let bs = s.heap_bytes() as f64 / cap as f64;
    let bf = f.heap_bytes() as f64 / cap as f64;
    assert!(bs < 24.0, "sieve {bs} B/entry");
    assert!(bf < 32.0, "s3fifo {bf} B/entry");
}
