use super::dist::{Dist, Sampler, sorted_keys};
use super::*;
use crate::graph::generate::Rng;

fn reference<K: Key>(keys: &[K], q: K) -> usize {
    keys.partition_point(|&x| x < q)
}

/// Every searcher (several block widths / guards / radix sizes) vs std.
fn check_all<K: Key>(keys: &[K], qs: &[K]) {
    let searchers: Vec<(&str, Box<dyn LowerBound<K> + '_>)> = vec![
        ("sip", Box::new(Sip::<K>::new(keys))),
        ("sip-w4-g1", Box::new(Sip::<K, 4, 1>::new(keys))),
        ("tip", Box::new(Tip::<K>::new(keys))),
        ("tip-w2-g0", Box::new(Tip::<K, 2, 0>::new(keys))),
        ("gsip", Box::new(GuardedSip::<K>::new(keys))),
        ("gsip-w2", Box::new(GuardedSip::<K, 2>::new(keys))),
        ("gsip-w16", Box::new(GuardedSip::<K, 16>::new(keys))),
        ("gtip", Box::new(GuardedTip::<K>::new(keys))),
        ("gtip-w4", Box::new(GuardedTip::<K, 4>::new(keys))),
        ("radix1", Box::new(RadixSip::<K>::new(keys, 1))),
        ("radix6-w4", Box::new(RadixSip::<K, 4>::new(keys, 6))),
        ("radix12-w16", Box::new(RadixSip::<K, 16>::new(keys, 12))),
        ("radix12", Box::new(RadixSip::<K>::new(keys, 12))),
        ("logradix0", Box::new(LogRadixSip::<K>::new(keys, 0))),
        ("logradix3-w4", Box::new(LogRadixSip::<K, 4>::new(keys, 3))),
        ("logradix8-w16", Box::new(LogRadixSip::<K, 16>::new(keys, 8))),
        ("radix-max64", Box::new(RadixSip::<K>::with_max_entries(keys, 64))),
        ("logradix-max300", Box::new(LogRadixSip::<K>::with_max_entries(keys, 300))),
    ];
    for &q in qs {
        let want = reference(keys, q);
        for (name, s) in &searchers {
            assert_eq!(s.lower_bound(q), want, "{name} n={} q={q:?} keys={:?}", keys.len(), &keys[..keys.len().min(40)]);
        }
    }
}

/// Queries: every key and its neighbours, extremes, plus random ones.
fn queries<K: Key>(keys: &[K], extra: &[K]) -> Vec<K> {
    let mut qs = vec![K::from_u64(0), K::from_u64(1), K::from_u64(u64::MAX), K::from_u64(u64::MAX - 1)];
    for &k in keys {
        let k = k.to_u64();
        qs.extend([k.wrapping_sub(1), k, k.wrapping_add(1)].map(K::from_u64));
    }
    qs.extend_from_slice(extra);
    qs
}

fn edge_cases<K: Key>() {
    let max = u64::MAX >> (64 - K::BITS);
    let mut cases: Vec<Vec<u64>> = vec![
        vec![],
        vec![0],
        vec![5],
        vec![max],
        vec![3, 3],
        vec![0, max],
        vec![7; 100],
        vec![0; 1000],
        vec![max; 1000],
        (0..1000).collect(),
        (0..1000).map(|i| i / 7).collect(),
        (0..1000).map(|i| if i < 500 { 1 } else { 2 }).collect(),
        (0..1000).map(|i| if i < 999 { 1 } else { max }).collect(),
        (0..1000).map(|i| if i == 0 { 0 } else { max }).collect(),
        (0..300).map(|i| max - 300 + i).collect(),
    ];
    // Every length around the block / guard thresholds.
    for n in 0..80u64 {
        cases.push((0..n).map(|i| i * 3).collect());
        cases.push((0..n).map(|i| i / 3).collect());
    }
    for c in cases {
        let keys: Vec<K> = c.into_iter().map(K::from_u64).collect();
        let qs = queries(&keys, &[]);
        check_all(&keys, &qs);
    }
}

#[test]
fn edge_cases_u32() {
    edge_cases::<u32>();
}

#[test]
fn edge_cases_u64() {
    edge_cases::<u64>();
}

fn distributions<K: Key>() {
    let mut rng = Rng::new(7);
    for dist in Dist::ALL {
        for n in [17, 100, 1000, 5000, 1 << 16] {
            let keys: Vec<K> = sorted_keys(dist, n, rng.next_u64());
            let extra: Vec<K> = Sampler::new(dist, K::BITS, rng.next_u64()).take(2000);
            let qs = if n <= 5000 { queries(&keys, &extra) } else { extra };
            check_all(&keys, &qs);
        }
    }
}

#[test]
fn distributions_u32() {
    distributions::<u32>();
}

#[test]
fn distributions_u64() {
    distributions::<u64>();
}

/// Random small arrays over a tiny alphabet (heavy duplicates).
#[test]
fn random_duplicates() {
    let mut rng = Rng::new(11);
    for _ in 0..300 {
        let n = rng.below(300) as usize;
        let alpha = 1 + rng.below(20);
        let base = rng.next_u64() >> rng.below(64);
        let mut keys: Vec<u64> = (0..n).map(|_| base.saturating_add(rng.below(alpha) * (1 + rng.below(5)))).collect();
        keys.sort_unstable();
        let qs = queries(&keys, &[]);
        check_all(&keys, &qs);
        let mut k32: Vec<u32> = keys.iter().map(|&x| x as u32).collect();
        k32.sort_unstable();
        let qs = queries(&k32, &[]);
        check_all(&k32, &qs);
    }
}

fn probes_of<K: Key>(s: &dyn LowerBound<K>, q: K) -> [usize; 2] {
    guard::stats::reset();
    s.lower_bound(q);
    guard::stats::get()
}

/// The progress guard bounds block probes by `2 log2(n) + 2` (then at most
/// one binary search) even on the adversarial exponential input.
#[test]
fn guard_bounds_probes() {
    let n = 1 << 16;
    let keys: Vec<u64> = sorted_keys(Dist::Exp, n, 3);
    let searchers: [Box<dyn LowerBound<u64>>; 4] = [
        Box::new(GuardedSip::<u64, 16>::new(&keys)),
        Box::new(GuardedTip::<u64, 16>::new(&keys)),
        Box::new(RadixSip::<u64, 16>::new(&keys, 4)),
        Box::new(LogRadixSip::<u64, 16>::new(&keys, 2)),
    ];
    let mut rng = Rng::new(5);
    for s in &searchers {
        for _ in 0..2000 {
            let q = keys[rng.below(n as u64) as usize] + rng.below(3);
            let [probes, fallback] = probes_of(s.as_ref(), q);
            assert!(probes <= 2 * 16 + 2 && fallback <= 1, "{probes} probes, {fallback} fallbacks");
        }
    }
}

/// Mean block probes per query and fraction of queries that fell back to
/// binary search, for the doc:
/// `cargo test --release --lib -- interp::tests::probe_stats --ignored --nocapture`.
#[test]
#[ignore]
fn probe_stats() {
    for dist in Dist::ALL {
        for log in [16, 20, 24] {
            let keys: Vec<u32> = sorted_keys(dist, 1 << log, 42);
            let qs: Vec<u32> = Sampler::new(dist, 32, 4242).take(20000);
            let entries = (1 << (log - 4)) + 2;
            let searchers: [(&str, Box<dyn LowerBound<u32>>); 4] = [
                ("gsip", Box::new(GuardedSip::<u32>::new(&keys))),
                ("gtip", Box::new(GuardedTip::<u32>::new(&keys))),
                ("radix", Box::new(RadixSip::<u32>::with_max_entries(&keys, entries))),
                ("logradix", Box::new(LogRadixSip::<u32>::with_max_entries(&keys, entries))),
            ];
            for (name, s) in &searchers {
                let mut t = [0usize; 2];
                for &q in &qs {
                    let [p, f] = probes_of(s.as_ref(), q);
                    t[0] += p;
                    t[1] += f;
                }
                let m = qs.len() as f64;
                let [p, f] = t.map(|x| x as f64 / m);
                println!("{:10} 2^{log} {name:9} probes {p:5.2} fallback {f:4.2}", dist.name());
            }
        }
    }
}
