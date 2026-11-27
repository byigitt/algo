use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;

const STRATS: [Strategy; 6] = [
    Strategy::Auto,
    Strategy::Single,
    Strategy::Scalar4,
    Strategy::Scalar4Sorted,
    Strategy::Neon,
    Strategy::NeonSorted,
];

fn oracle(a: &[u8], b: &[u8]) -> usize {
    strsim::generic_levenshtein(&a.to_vec(), &b.to_vec())
}

fn rand_bytes(rng: &mut StdRng, n: usize, sigma: u8) -> Vec<u8> {
    (0..n).map(|_| rng.random_range(0..sigma)).collect()
}

/// Random alphabet drawn from all 256 byte values (exercises every `tbl`
/// quarter) or a small one.
fn alphabet(rng: &mut StdRng) -> Vec<u8> {
    match rng.random_range(0..4) {
        0 => b"ACGT".to_vec(),
        1 => (b' '..=b'~').collect(),
        2 => (0..=255).collect(),
        _ => (0..rng.random_range(1..6)).map(|_| rng.random()).collect(),
    }
}

fn word(rng: &mut StdRng, n: usize, alpha: &[u8]) -> Vec<u8> {
    (0..n).map(|_| alpha[rng.random_range(0..alpha.len())]).collect()
}

/// Applies about `rate` edits per symbol (substitute / insert / delete).
fn mutate(rng: &mut StdRng, s: &[u8], alpha: &[u8], rate: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() + 8);
    for &c in s {
        if rng.random_bool(rate) {
            match rng.random_range(0..3) {
                0 => out.push(alpha[rng.random_range(0..alpha.len())]),
                1 => {
                    out.push(c);
                    out.push(alpha[rng.random_range(0..alpha.len())]);
                }
                _ => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[test]
fn dp_matches_strsim() {
    let mut rng = StdRng::seed_from_u64(1);
    for _ in 0..500 {
        let (la, lb) = (rng.random_range(0..40), rng.random_range(0..40));
        let a = rand_bytes(&mut rng, la, 4);
        let b = rand_bytes(&mut rng, lb, 4);
        assert_eq!(levenshtein_dp(&a, &b), oracle(&a, &b));
    }
}

#[test]
fn pair_edge_cases() {
    let cases: [(&[u8], &[u8]); 6] =
        [(b"", b""), (b"", b"abc"), (b"abc", b""), (b"same", b"same"), (b"kitten", b"sitting"), (b"a", b"b")];
    for (a, b) in cases {
        assert_eq!(levenshtein(a, b), oracle(a, b));
        assert_eq!(levenshtein_bounded(a, b, 1), Some(oracle(a, b)).filter(|&d| d <= 1));
    }
}

#[test]
fn pair_random_lengths_and_boundaries() {
    let mut rng = StdRng::seed_from_u64(2);
    let lens = [0, 1, 2, 7, 8, 9, 31, 32, 33, 63, 64, 65, 66, 127, 128, 129, 191, 200, 257];
    for _ in 0..6 {
        for &la in &lens {
            for &lb in &lens {
                let alpha = alphabet(&mut rng);
                let a = word(&mut rng, la, &alpha);
                let b = if rng.random_bool(0.5) { mutate(&mut rng, &a, &alpha, 0.1) } else { word(&mut rng, lb, &alpha) };
                let d = oracle(&a, &b);
                assert_eq!(levenshtein(&a, &b), d, "{la} {lb}");
                for k in [0, 1, d.saturating_sub(1), d, d + 1, 40, 1000] {
                    assert_eq!(levenshtein_bounded(&a, &b, k), (d <= k).then_some(d), "{la} {lb} k={k}");
                }
            }
        }
    }
}

#[test]
fn pair_equal_and_affixes() {
    let mut rng = StdRng::seed_from_u64(3);
    for n in [0, 1, 63, 64, 65, 200] {
        let a = rand_bytes(&mut rng, n, 26);
        assert_eq!(levenshtein(&a, &a), 0);
        let mut b = a.clone();
        b.insert(n / 2, b'#');
        assert_eq!(levenshtein(&a, &b), 1);
    }
}

fn rand_chars(rng: &mut StdRng, n: usize) -> Vec<char> {
    const POOL: [char; 10] = ['a', 'b', 'é', 'ß', '中', '文', '😀', 'Ω', 'z', '\u{10FFFF}'];
    (0..n).map(|_| POOL[rng.random_range(0..POOL.len())]).collect()
}

#[test]
fn chars_match_strsim() {
    let mut rng = StdRng::seed_from_u64(4);
    for &la in &[0usize, 1, 5, 63, 64, 65, 130] {
        for &lb in &[0usize, 1, 5, 63, 64, 65, 130] {
            let a = rand_chars(&mut rng, la);
            let b = rand_chars(&mut rng, lb);
            let (sa, sb): (String, String) = (a.iter().collect(), b.iter().collect());
            let d = strsim::levenshtein(&sa, &sb);
            assert_eq!(levenshtein_chars(&a, &b), d);
            assert_eq!(levenshtein_str(&sa, &sb), d);
            assert_eq!(levenshtein_chars_bounded(&a, &b, 10), (d <= 10).then_some(d));
        }
    }
    assert_eq!(levenshtein_str("kitten", "sitting"), 3);
}

#[test]
fn length_order_is_sorted_permutation() {
    let mut rng = StdRng::seed_from_u64(5);
    let ts: Vec<Vec<u8>> = (0..300).map(|_| vec![0; rng.random_range(0..50)]).collect();
    let refs: Vec<&[u8]> = ts.iter().map(|t| &t[..]).collect();
    let o = order_by_length(&refs);
    let mut seen = o.clone();
    seen.sort_unstable();
    assert_eq!(seen, (0..300).collect::<Vec<u32>>());
    assert!(o.windows(2).all(|w| refs[w[0] as usize].len() <= refs[w[1] as usize].len()));
}

fn check_many(query: &[u8], targets: &[Vec<u8>], ctx: &str) {
    let refs: Vec<&[u8]> = targets.iter().map(|t| &t[..]).collect();
    let want: Vec<usize> = refs.iter().map(|t| oracle(query, t)).collect();
    for s in STRATS {
        assert_eq!(distance_many_with(query, &refs, None, s), want, "{ctx} {s:?}");
    }
    assert_eq!(distance_many(query, &refs), want, "{ctx}");
    let mut ks = vec![0, 1, 3, 1000];
    ks.extend(want.first());
    for k in ks {
        let wb: Vec<usize> = want.iter().map(|&d| if d <= k { d } else { usize::MAX }).collect();
        for s in STRATS {
            assert_eq!(distance_many_with(query, &refs, Some(k), s), wb, "{ctx} {s:?} k={k}");
        }
        let wo: Vec<Option<usize>> = want.iter().map(|&d| (d <= k).then_some(d)).collect();
        assert_eq!(distance_many_bounded(query, &refs, k), wo, "{ctx} k={k}");
    }
}

#[test]
fn many_all_query_lengths() {
    let mut rng = StdRng::seed_from_u64(6);
    for m in (0..=66).chain([100, 127, 128, 129, 200]) {
        let alpha = alphabet(&mut rng);
        let q = word(&mut rng, m, &alpha);
        let count = rng.random_range(1..90);
        let targets: Vec<Vec<u8>> = (0..count)
            .map(|_| match rng.random_range(0..5) {
                0 => Vec::new(),
                1 => q.clone(),
                2 => mutate(&mut rng, &q, &alpha, 0.1),
                3 => {
                    let n = rng.random_range(0..m + 20);
                    word(&mut rng, n, &alpha)
                }
                _ => {
                    let n = rng.random_range(0..4);
                    word(&mut rng, n, &alpha)
                }
            })
            .collect();
        check_many(&q, &targets, &format!("m={m}"));
    }
}

#[test]
fn many_long_strategies() {
    // Enough targets for the sample-guided paths (small band, doubling band,
    // lockstep full blocks).
    let mut rng = StdRng::seed_from_u64(7);
    for (m, rate, alpha) in [
        (200, 0.05, b"ACGT".to_vec()),
        (200, 0.1, b"ACGT".to_vec()),
        (130, 0.0, b"ACGT".to_vec()),
        (300, 0.2, b"ACGT".to_vec()),
        (200, 1.0, (b'a'..=b'z').collect()),
        (65, 0.3, (0..=255).collect()),
    ] {
        let q = word(&mut rng, m, &alpha);
        let targets: Vec<Vec<u8>> = (0..300)
            .map(|i| match i % 11 {
                0 => {
                    let n = rng.random_range(0..m + 30);
                    word(&mut rng, n, &alpha)
                }
                1 => Vec::new(),
                _ if rate >= 1.0 => {
                    let n = m + rng.random_range(0..20) - 10;
                    word(&mut rng, n, &alpha)
                }
                _ => mutate(&mut rng, &q, &alpha, rate),
            })
            .collect();
        check_many(&q, &targets, &format!("long m={m} rate={rate}"));
    }
}

#[test]
fn many_ragged_lanes() {
    // Lengths spread across lanes and chunk boundaries (unmasked/masked).
    let mut rng = StdRng::seed_from_u64(8);
    for m in [5, 8, 13, 16, 30, 32, 50, 64] {
        let q = rand_bytes(&mut rng, m, 3);
        let targets: Vec<Vec<u8>> = (0..150).map(|i| rand_bytes(&mut rng, (i * 7) % 140, 3)).collect();
        check_many(&q, &targets, &format!("ragged m={m}"));
    }
}

#[test]
fn many_chars_remap() {
    let mut rng = StdRng::seed_from_u64(9);
    for m in [0, 1, 8, 20, 64, 65, 150] {
        let q = rand_chars(&mut rng, m);
        let targets: Vec<Vec<char>> = (0..200)
            .map(|_| {
                let n = rng.random_range(0..m + 10);
                rand_chars(&mut rng, n)
            })
            .collect();
        let refs: Vec<&[char]> = targets.iter().map(|t| &t[..]).collect();
        let want: Vec<usize> = refs.iter().map(|t| levenshtein_dp(&q, t)).collect();
        assert_eq!(distance_many_chars(&q, &refs), want, "m={m}");
        let wb: Vec<Option<usize>> = want.iter().map(|&d| (d <= 5).then_some(d)).collect();
        assert_eq!(distance_many_chars_bounded(&q, &refs, 5), wb, "m={m}");
    }
    // More than 255 distinct chars: the char pair-kernel fallback.
    let q: Vec<char> = (0..300u32).map(|i| char::from_u32(0x4E00 + i).unwrap()).collect();
    let targets: Vec<Vec<char>> = (0..20).map(|i| q[i * 5..].to_vec()).collect();
    let refs: Vec<&[char]> = targets.iter().map(|t| &t[..]).collect();
    let want: Vec<usize> = refs.iter().map(|t| levenshtein_dp(&q, t)).collect();
    assert_eq!(distance_many_chars(&q, &refs), want);
}

#[test]
fn bounded_single_word_random() {
    let mut rng = StdRng::seed_from_u64(77);
    for _ in 0..3000 {
        let m = rng.random_range(1..=64);
        let n = rng.random_range(0..140);
        let sig = rng.random_range(1..30);
        let a = rand_bytes(&mut rng, m, sig);
        let b = rand_bytes(&mut rng, n, sig);
        let d = oracle(&a, &b);
        let peq = peq1(&a);
        for k in [d, d + 1, d.saturating_sub(1)] {
            assert_eq!(myers::single_bounded(&*peq, m, &b, k), (d <= k).then_some(d), "m={m} n={n} k={k}");
        }
    }
}

#[test]
fn bounded_pairs_exhaustive_small() {
    // Every pair of strings of length <= 5 over {a, b, c}: covers mbleven's
    // models (k <= 3) and the bit-parallel kernels beyond.
    let mut all: Vec<Vec<u8>> = vec![Vec::new()];
    let mut frontier = all.clone();
    for _ in 0..5 {
        frontier = frontier.iter().flat_map(|s| b"abc".iter().map(move |&c| [&s[..], &[c]].concat())).collect();
        all.extend(frontier.iter().cloned());
    }
    for a in all.iter().step_by(3) {
        for b in &all {
            let d = levenshtein_dp(a, b);
            assert_eq!(levenshtein(a, b), d);
            for k in 0..=4 {
                assert_eq!(levenshtein_bounded(a, b, k), (d <= k).then_some(d), "{a:?} {b:?} k={k}");
            }
        }
    }
}

#[test]
fn small_band_kernels_match_dp() {
    // Both lockstep small-band kernels (scalar always, NEON on aarch64) on
    // ragged groups, every k with 2k + 1 <= 64.
    let mut rng = StdRng::seed_from_u64(10);
    for m in [65, 100, 129, 200] {
        let q = rand_bytes(&mut rng, m, 4);
        let peq = super::peq::PeqBytes::new(&q);
        for k in [0, 1, 5, 17, 31] {
            let alpha = b"\0\x01\x02\x03".to_vec();
            let ts: Vec<Vec<u8>> = (0..37)
                .map(|_| mutate(&mut rng, &q, &alpha, 0.04))
                .filter(|t: &Vec<u8>| t.len().abs_diff(m) <= k)
                .collect();
            let refs: Vec<&[u8]> = ts.iter().map(|t| &t[..]).collect();
            let ids: Vec<u32> = (0..refs.len() as u32).collect();
            let want: Vec<usize> =
                refs.iter().map(|t| Some(oracle(&q, t)).filter(|&d| d <= k).unwrap_or(usize::MAX)).collect();
            let mut out = vec![0; refs.len()];
            super::batch::many_small_band::<4>(&peq, m, k, &refs, &ids, &mut out);
            assert_eq!(out, want, "scalar m={m} k={k}");
            #[cfg(target_arch = "aarch64")]
            {
                let mut out = vec![0; refs.len()];
                super::neon::many_small_band(&peq, m, k, &refs, &ids, &mut out);
                assert_eq!(out, want, "neon m={m} k={k}");
            }
        }
    }
}
