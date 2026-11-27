use std::collections::HashMap;

use super::elastic::{Elastic, phi};
use super::funnel::Funnel;
use super::hash::{SplitMix, mix64, sort_by_home};
use super::lp::{Deletion, LinearProbing};
use super::olp::{OrderedLinearProbing, Policy};
use super::uniform::UniformProbing;

trait Dyn {
    fn ins(&mut self, k: u64, v: u64) -> Option<u64>;
    fn del(&mut self, k: u64) -> Option<u64>;
    fn get(&mut self, k: u64) -> Option<u64>;
    fn len(&self) -> usize;
    fn check(&self);
}

impl Dyn for LinearProbing {
    fn ins(&mut self, k: u64, v: u64) -> Option<u64> {
        self.insert(k, v)
    }
    fn del(&mut self, k: u64) -> Option<u64> {
        self.remove(k)
    }
    fn get(&mut self, k: u64) -> Option<u64> {
        LinearProbing::get(self, k)
    }
    fn len(&self) -> usize {
        LinearProbing::len(self)
    }
    fn check(&self) {
        LinearProbing::check(self)
    }
}

impl Dyn for OrderedLinearProbing {
    fn ins(&mut self, k: u64, v: u64) -> Option<u64> {
        self.insert(k, v)
    }
    fn del(&mut self, k: u64) -> Option<u64> {
        self.remove(k)
    }
    fn get(&mut self, k: u64) -> Option<u64> {
        OrderedLinearProbing::get(self, k)
    }
    fn len(&self) -> usize {
        OrderedLinearProbing::len(self)
    }
    fn check(&self) {
        OrderedLinearProbing::check(self)
    }
}

/// Random insert/update/delete/query mix over a small universe (so keys
/// repeat), with the load capped at `max_load` of `n`, against `HashMap`.
fn churn(t: &mut dyn Dyn, n: usize, max_load: usize, universe: u64, ops: usize, seed: u64) {
    let mut r: HashMap<u64, u64> = HashMap::new();
    let mut rng = SplitMix(seed);
    let special = [0, 1, u64::MAX, u64::MAX - 1];
    for i in 0..ops {
        let x = rng.next_u64();
        let k = if x.is_multiple_of(97) { special[(x >> 8) as usize % 4] } else { mix64(x % universe) };
        match (x >> 32) % 10 {
            0..=4 => {
                if r.len() < max_load || r.contains_key(&k) {
                    assert_eq!(t.ins(k, i as u64), r.insert(k, i as u64), "insert {k}");
                }
            }
            5..=7 => assert_eq!(t.del(k), r.remove(&k), "remove {k}"),
            _ => assert_eq!(t.get(k), r.get(&k).copied(), "get {k}"),
        }
        assert_eq!(t.len(), r.len());
        if i % 4096 == 0 {
            t.check();
        }
    }
    t.check();
    for (&k, &v) in &r {
        assert_eq!(t.get(k), Some(v));
    }
    assert!(n > 0);
}

#[test]
fn linear_probing_matches_hashmap() {
    for mode in [Deletion::Tombstone, Deletion::BackwardShift] {
        for (n, load) in [(64, 63), (1024, 1000), (1024, 512), (4096, 4000)] {
            let mut t = LinearProbing::new(n, mode, n as u64);
            churn(&mut t, n, load, 2 * n as u64, 60_000, 7 + n as u64);
        }
    }
}

#[test]
fn ordered_and_graveyard_match_hashmap() {
    for policy in [Policy::Tombstone, Policy::Graveyard] {
        for (n, load) in [(64, 63), (1024, 1000), (1024, 512), (4096, 4000)] {
            let mut t = OrderedLinearProbing::new(n, policy, n as u64);
            churn(&mut t, n, load, 2 * n as u64, 60_000, 11 + n as u64);
        }
    }
}

#[test]
fn graveyard_places_primitive_tombstones() {
    let n = 1 << 12;
    let mut t = OrderedLinearProbing::new(n, Policy::Graveyard, 3);
    // Empty table: x = 1, so n/2 tombstones with hashes 0, 2, 4, ...
    assert_eq!(t.tombstones(), n / 2);
    for i in 0..(n - n / 8) as u64 {
        t.insert(mix64(i), i);
    }
    t.rebuild();
    // Load 7/8: x = 8, n/16 tombstones.
    assert_eq!(t.tombstones(), n / 16);
    t.check();
}

#[test]
fn hovering_at_high_load() {
    // Fill to 1 - 1/16 by bulk load, then insert/delete pairs.
    let n = 1 << 12;
    let m = n - n / 16;
    let keys: Vec<u64> = (0..m as u64).map(mix64).collect();
    let sorted = sort_by_home(&keys, n, 5);
    let items = || sorted.iter().map(|&k| (k, !k));
    for ti in 0..4 {
        let mut t: Box<dyn Dyn> = if ti < 2 {
            let mut l = LinearProbing::new(n, [Deletion::Tombstone, Deletion::BackwardShift][ti], 5);
            l.bulk_load(items());
            Box::new(l)
        } else {
            let mut o = OrderedLinearProbing::new(n, [Policy::Tombstone, Policy::Graveyard][ti - 2], 5);
            o.bulk_load(items());
            Box::new(o)
        };
        t.check();
        let mut live = sorted.clone();
        let mut rng = SplitMix(ti as u64);
        for (step, next) in (0..50_000).zip(m as u64..) {
            let k = mix64(next);
            assert_eq!(t.ins(k, !k), None);
            live.push(k);
            let i = (rng.next_u64() % live.len() as u64) as usize;
            let d = live.swap_remove(i);
            assert_eq!(t.del(d), Some(!d));
            assert_eq!(t.get(d), None);
            if step % 5000 == 0 {
                t.check();
                for &k in live.iter().step_by(37) {
                    assert_eq!(t.get(k), Some(!k));
                }
            }
        }
        t.check();
        for &k in &live {
            assert_eq!(t.get(k), Some(!k));
        }
    }
}

#[test]
fn phi_is_an_injection_with_the_lemma_bound() {
    let mut seen = std::collections::HashSet::new();
    for i in 1..=64u64 {
        for j in 1..=300u64 {
            let p = phi(i, j);
            assert!(p < 16 * i as u128 * (j as u128).pow(2));
            assert!(seen.insert(p));
        }
    }
}

/// Fills to capacity with fresh keys interleaved with updates, positive and
/// negative lookups, against `HashMap`.
fn fill_check(ins: &mut dyn FnMut(u64, u64) -> Option<u64>, get: &mut dyn FnMut(u64) -> Option<u64>, cap: usize, seed: u64) {
    let mut r: HashMap<u64, u64> = HashMap::new();
    let mut rng = SplitMix(seed);
    let mut next = 0u64;
    let mut keys = Vec::new();
    for &k in &[0u64, u64::MAX] {
        assert_eq!(ins(k, 5), None);
        r.insert(k, 5);
    }
    while r.len() < cap {
        let x = rng.next_u64();
        match x % 8 {
            0 if !keys.is_empty() => {
                let k = keys[(x >> 8) as usize % keys.len()];
                assert_eq!(ins(k, x), r.insert(k, x));
            }
            1 => {
                let k = mix64(x | 1 << 63);
                assert_eq!(get(k), r.get(&k).copied());
            }
            2 if !keys.is_empty() => {
                let k = keys[(x >> 8) as usize % keys.len()];
                assert_eq!(get(k), r.get(&k).copied());
            }
            _ => {
                let k = mix64(next);
                next += 1;
                if k == 0 || k == u64::MAX {
                    continue;
                }
                assert_eq!(ins(k, x), None);
                r.insert(k, x);
                keys.push(k);
            }
        }
    }
    for (&k, &v) in &r {
        assert_eq!(get(k), Some(v));
    }
    for i in 0..2000u64 {
        assert_eq!(get(mix64(i | 1 << 62)), None);
    }
}

#[test]
fn uniform_matches_hashmap() {
    for (n, d) in [(256usize, 3u32), (4096, 6), (1 << 14, 10)] {
        let t = std::cell::RefCell::new(UniformProbing::new(n, d as u64));
        // `n - ⌊δn⌋` plus the out-of-band key.
        fill_check(&mut |k, v| t.borrow_mut().insert(k, v), &mut |k| t.borrow_mut().get(k), n - (n >> d) + 1, 1);
    }
}

#[test]
fn elastic_matches_hashmap() {
    for (n, d, c) in [(256usize, 2u32, 1.0), (4096, 5, 1.0), (1 << 14, 8, 2.0), (1 << 15, 12, 1.0), (1000, 4, 4.0)] {
        let t = std::cell::RefCell::new(Elastic::new(n, d, c, n as u64));
        let cap = t.borrow().capacity();
        fill_check(&mut |k, v| t.borrow_mut().insert(k, v), &mut |k| t.borrow_mut().get(k), cap + 1, 2);
        assert_eq!(t.borrow().len(), cap + 1);
    }
}

#[test]
fn elastic_insert_new_reaches_capacity() {
    let (n, d) = (1 << 16, 10);
    let mut t = Elastic::new(n, d, 1.0, 9);
    let cap = t.capacity();
    for i in 0..cap as u64 {
        t.insert_new(mix64(i), i);
    }
    for i in 0..cap as u64 {
        assert_eq!(t.get(mix64(i)), Some(i));
    }
    let c = t.cases;
    assert_eq!(c.batch0 + c.case1_first + c.case1_next + c.case2 + c.case3, cap as u64);
    // A φ-order query never probes more than the key's index φ(i, j).
    for i in (0..cap as u64).step_by(97) {
        let p0 = t.stats.probes;
        assert!(t.get(mix64(i)).is_some());
        let q = (t.stats.probes - p0) as u128;
        assert!(q <= t.probe_complexity(mix64(i)).unwrap());
    }
}

#[test]
fn funnel_matches_hashmap() {
    let mut special = 0;
    for (n, d) in [(256usize, 2u32), (4096, 5), (1 << 14, 8), (1 << 15, 12), (1000, 4), (1 << 12, 9), (256, 6)] {
        let t = std::cell::RefCell::new(Funnel::new(n, d, n as u64));
        let cap = t.borrow().capacity();
        fill_check(&mut |k, v| t.borrow_mut().insert(k, v), &mut |k| t.borrow_mut().get(k), cap + 1, 3);
        assert_eq!(t.borrow().len(), cap + 1);
        special += t.borrow().special;
    }
    // The special array (B, C) must be exercised by some configuration.
    assert!(special > 0);
}

#[test]
fn funnel_special_array_and_stash() {
    let mut t = Funnel::new(1024, 3, 1);
    t.disable_levels();
    let mut r = HashMap::new();
    for i in 0..300u64 {
        let k = mix64(i);
        assert_eq!(t.insert(k, i), r.insert(k, i));
        assert_eq!(t.insert(k, i + 1), r.insert(k, i + 1));
    }
    assert!(t.stash_len() > 0 && t.special == 300);
    for i in 0..600u64 {
        assert_eq!(t.get(mix64(i)), r.get(&mix64(i)).copied());
    }
}
