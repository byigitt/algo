use super::sa::{Rmq, lcp_array, suffix_array};
use super::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn dp(a: &[u8], b: &[u8]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, &x) in a.iter().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, &y) in b.iter().enumerate() {
            let sub = diag + (x != y) as usize;
            diag = row[j + 1];
            row[j + 1] = sub.min(row[j] + 1).min(diag + 1);
        }
    }
    row[b.len()]
}

fn rand_str(rng: &mut StdRng, len: std::ops::Range<usize>, sigma: u8) -> Vec<u8> {
    let n = rng.random_range(len);
    (0..n).map(|_| rng.random_range(0..sigma)).collect()
}

fn mutate(rng: &mut StdRng, a: &[u8], k: usize, sigma: u8) -> Vec<u8> {
    let mut b = a.to_vec();
    for _ in 0..k {
        let p = rng.random_range(0..=b.len());
        match rng.random_range(0..3) {
            0 if p < b.len() => b[p] = rng.random_range(0..sigma),
            1 if p < b.len() => {
                b.remove(p);
            }
            _ => b.insert(p, rng.random_range(0..sigma)),
        }
    }
    b
}

fn all_algos(a: &[u8], b: &[u8]) -> [usize; 9] {
    let mut st = LvStats::default();
    let mut c = 0;
    let tiny = landau_vishkin(a.len(), b.len(), &mut HybridLce::new(a, b, 3), None, &mut st).unwrap();
    [
        lv_direct(a, b, &mut st),
        lv_word(a, b, &mut st),
        lv_karp_rabin(a, b, 0x1234_5678, &mut st),
        lv_suffix_array(a, b, &mut st),
        lv_hybrid(a, b, &mut st),
        tiny,
        band_dp_doubling(a, b, &mut c),
        myers_full(a, b, &mut c),
        crate::edit::levenshtein(a, b),
    ]
}

fn check(a: &[u8], b: &[u8]) {
    let want = dp(a, b);
    assert_eq!(all_algos(a, b), [want; 9], "a={a:?} b={b:?}");
}

#[test]
fn edge_cases() {
    check(b"", b"");
    check(b"", b"abc");
    check(b"abcd", b"");
    check(b"same", b"same");
    check(b"aaaa", b"bbbbbbb");
    check(b"kitten", b"sitting");
    check(b"a", b"b");
    check(&[0, 255, 0], &[255, 0, 255]);
    let a: Vec<u8> = (0..300).map(|i| (i % 7) as u8).collect();
    let b: Vec<u8> = (0..300).map(|i| (i % 5) as u8 + 100).collect();
    check(&a, &b); // distance = max(n, m)
    check(&a, &a[..0]);
    check(&a[..130], &b[..64]);
}

#[test]
fn random_small() {
    let mut rng = StdRng::seed_from_u64(1);
    for _ in 0..3000 {
        let sigma = [2u8, 4, 26, 255][rng.random_range(0..4)];
        let a = rand_str(&mut rng, 0..40, sigma);
        let b = if rng.random_bool(0.5) {
            rand_str(&mut rng, 0..40, sigma)
        } else {
            let k = rng.random_range(0..6);
            mutate(&mut rng, &a, k, sigma)
        };
        check(&a, &b);
    }
}

#[test]
fn random_medium() {
    let mut rng = StdRng::seed_from_u64(2);
    for _ in 0..60 {
        let sigma = [2u8, 4, 255][rng.random_range(0..3)];
        let a = rand_str(&mut rng, 100..1500, sigma);
        let k = rng.random_range(0..80);
        let b = mutate(&mut rng, &a, k, sigma);
        check(&a, &b);
    }
    // Periodic strings: long LCEs on every diagonal.
    for p in 1..5 {
        let a: Vec<u8> = (0..1000).map(|i| (i % p) as u8).collect();
        let b = mutate(&mut rng, &a, 25, 4);
        check(&a, &b);
    }
}

#[test]
fn bounded() {
    let mut rng = StdRng::seed_from_u64(3);
    for _ in 0..500 {
        let a = rand_str(&mut rng, 0..60, 4);
        let k = rng.random_range(0..10);
        let b = mutate(&mut rng, &a, k, 4);
        let d = dp(&a, &b);
        for k in 0..12 {
            let want = (d <= k).then_some(d);
            let mut st = LvStats::default();
            let got = landau_vishkin(a.len(), b.len(), &mut WordLce::new(&a, &b), Some(k), &mut st);
            assert_eq!(got, want);
            assert_eq!(band_dp(&a, &b, k, &mut 0), want);
        }
    }
}

#[test]
fn lce_oracles_agree() {
    let mut rng = StdRng::seed_from_u64(4);
    for round in 0..40 {
        let sigma = if round % 4 == 0 { 1 } else { [2u8, 4, 255][round % 3] };
        let a = rand_str(&mut rng, 0..300, sigma);
        let b = if round % 2 == 0 { mutate(&mut rng, &a, 5, sigma.max(2)) } else { rand_str(&mut rng, 200..201, sigma) };
        let mut d = DirectLce::new(&a, &b);
        let mut w = WordLce::new(&a, &b);
        let mut h = KarpRabinLce::new(&a, &b, round as u64);
        let mut s = SaLce::new(&a, &b);
        for i in 0..=a.len() {
            for j in (0..=b.len()).step_by(7) {
                let want = d.lce(i, j);
                assert_eq!(w.lce(i, j), want);
                assert_eq!(h.lce(i, j), want);
                assert_eq!(s.lce(i, j), want);
            }
        }
    }
}

#[test]
fn suffix_array_and_lcp() {
    let mut rng = StdRng::seed_from_u64(5);
    for _ in 0..300 {
        let n = rng.random_range(0..200);
        let up = [1u32, 2, 3, 256][rng.random_range(0..4)];
        let s: Vec<u32> = (0..n).map(|_| rng.random_range(0..=up)).collect();
        let mut naive: Vec<u32> = (0..n as u32).collect();
        naive.sort_by(|&x, &y| s[x as usize..].cmp(&s[y as usize..]));
        let sa = suffix_array(&s, up);
        assert_eq!(sa, naive);
        let (lcp, _) = lcp_array(&s, &sa);
        for r in 1..n {
            let (x, y) = (&s[sa[r - 1] as usize..], &s[sa[r] as usize..]);
            assert_eq!(lcp[r] as usize, x.iter().zip(y).take_while(|(p, q)| p == q).count());
        }
    }
}

#[test]
fn rmq_matches_scan() {
    let mut rng = StdRng::seed_from_u64(6);
    for n in [1usize, 31, 32, 33, 64, 65, 200, 1000] {
        let v: Vec<u32> = (0..n).map(|_| rng.random_range(0..20)).collect();
        let r = Rmq::new(v.clone());
        for _ in 0..2000 {
            let l = rng.random_range(0..n);
            let h = rng.random_range(l..n);
            assert_eq!(r.min(l, h), *v[l..=h].iter().min().unwrap());
        }
    }
}

#[test]
fn lv_calls_quadratic_in_d() {
    // O(d²) oracle calls: at most (d + 1)² regardless of n.
    let mut rng = StdRng::seed_from_u64(7);
    let a = rand_str(&mut rng, 20000..20001, 4);
    for k in [0, 5, 40] {
        let b = mutate(&mut rng, &a, k, 4);
        let mut st = LvStats::default();
        let d = lv_word(&a, &b, &mut st);
        assert!(st.lce_calls as usize <= (d + 1) * (d + 1), "{} {}", st.lce_calls, d);
    }
}
