use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;

/// Random u32 with log-uniform magnitude (uniform bit length 0..=32).
fn log_uniform(rng: &mut StdRng, n: usize) -> Vec<u32> {
    (0..n)
        .map(|_| {
            let bits = rng.random_range(0..=32u32);
            if bits == 0 { 0 } else { rng.random::<u32>() >> (32 - bits) }
        })
        .collect()
}

/// Strictly increasing list with gaps uniform in `1..2 * gap`.
fn sorted_list(rng: &mut StdRng, n: usize, gap: u32) -> Vec<u32> {
    let mut x = 0u32;
    (0..n)
        .map(|_| {
            x = x.wrapping_add(rng.random_range(1..2 * gap));
            x
        })
        .collect()
}

/// Every value class that hits the byte-length boundaries.
fn boundary_values() -> Vec<u32> {
    let mut v = vec![0, 1, u32::MAX, u32::MAX - 1];
    for b in [8, 16, 24] {
        let p = 1u32 << b;
        v.extend_from_slice(&[p - 1, p, p + 1]);
    }
    v
}

fn inputs() -> Vec<Vec<u32>> {
    let mut rng = StdRng::seed_from_u64(7);
    let mut out = Vec::new();
    for n in 0..=17 {
        out.push(log_uniform(&mut rng, n));
        out.push(vec![0; n]);
        out.push(vec![u32::MAX; n]);
        out.push(sorted_list(&mut rng, n, 300));
    }
    let bv = boundary_values();
    for n in [1, 5, 63, 64, 255, 256, 257, 511, 512, 513, 1000, 4099] {
        out.push((0..n).map(|i| bv[(i * 7 + i / 3) % bv.len()]).collect());
        // Gaps exactly at byte-length boundaries (delta codes all four sizes).
        let mut x = 0u32;
        out.push(
            (0..n)
                .map(|i| {
                    x = x.wrapping_add([255, 256, 65535, 65536, 1 << 24, (1 << 24) - 1, 1][i % 7]);
                    x
                })
                .collect(),
        );
        out.push(log_uniform(&mut rng, n));
        for gap in [4, 64, 4096] {
            out.push(sorted_list(&mut rng, n, gap));
        }
    }
    for seed in 0..20 {
        let mut rng = StdRng::seed_from_u64(seed);
        let n = rng.random_range(0..3000);
        out.push(log_uniform(&mut rng, n));
        let gap = 1 << rng.random_range(0..14);
        out.push(sorted_list(&mut rng, n, gap));
    }
    out
}

fn delta_ref(v: &[u32], prev: u32) -> Vec<u32> {
    let mut p = prev;
    v.iter()
        .map(|&x| {
            let d = x.wrapping_sub(p);
            p = x;
            d
        })
        .collect()
}

#[test]
fn tables() {
    for c in 0..=255u8 {
        let lens: Vec<u8> = (0..4).map(|i| ((c >> (2 * i)) & 3) + 1).collect();
        assert_eq!(LENGTHS[usize::from(c)], lens.iter().sum::<u8>());
    }
    assert_eq!(code(0), 0);
    assert_eq!(code(255), 0);
    assert_eq!(code(256), 1);
    assert_eq!(code(65535), 1);
    assert_eq!(code(65536), 2);
    assert_eq!(code((1 << 24) - 1), 2);
    assert_eq!(code(1 << 24), 3);
    assert_eq!(code(u32::MAX), 3);
}

#[test]
fn roundtrip_plain() {
    for v in inputs() {
        let s = encode_scalar(&v);
        assert_eq!(s.len(), encoded_len(&v));
        assert!(s.len() <= max_encoded_len(v.len()));
        assert_eq!(encode(&v), s, "n={}", v.len());
        let mut out = vec![0xDEAD_BEEF; v.len()];
        assert_eq!(decode_scalar(&s, &mut out), s.len());
        assert_eq!(out, v);
        out.fill(0xDEAD_BEEF);
        assert_eq!(decode(&s, &mut out), s.len());
        assert_eq!(out, v, "n={}", v.len());
        #[cfg(target_arch = "aarch64")]
        {
            out.fill(0xDEAD_BEEF);
            assert_eq!(neon::decode_table(&s, &mut out), s.len());
            assert_eq!(out, v);
        }
    }
}

#[test]
fn roundtrip_delta() {
    for v in inputs() {
        for prev in [0, 12345, u32::MAX] {
            let s = encode_delta_scalar(&v, prev);
            assert_eq!(s, encode_scalar(&delta_ref(&v, prev)));
            assert_eq!(encode_delta(&v, prev), s, "n={}", v.len());
            let mut out = vec![0xDEAD_BEEF; v.len()];
            assert_eq!(decode_delta_scalar(&s, &mut out, prev), s.len());
            assert_eq!(out, v);
            out.fill(0xDEAD_BEEF);
            assert_eq!(decode_delta(&s, &mut out, prev), s.len());
            assert_eq!(out, v, "n={} prev={prev}", v.len());
        }
    }
}

#[test]
fn matches_svb_crate() {
    for v in inputs() {
        let s = encode(&v);
        assert_eq!(svb::u32::U32Classic.encode(&v), s, "n={}", v.len());
        assert_eq!(svb::u32::U32Classic.decode(&s, v.len()).unwrap(), v);
    }
}

#[test]
#[should_panic]
fn truncated_stream_panics() {
    let v: Vec<u32> = (0..100).map(|i| i * 1000).collect();
    let s = encode(&v);
    let mut out = vec![0; v.len()];
    decode(&s[..s.len() - 1], &mut out);
}

#[test]
fn list_blocks_and_sum() {
    for v in inputs() {
        let want: u64 = v.iter().map(|&x| u64::from(x)).sum();
        for l in [SvbList::new(&v), SvbList::new_delta(&v)] {
            assert_eq!(l.len(), v.len());
            assert_eq!(l.to_vec(), v);
            let plain = if l.is_delta() { encode_delta(&v, 0) } else { encode(&v) };
            assert_eq!(l.stream(), &plain[..]);
            for x2 in [false, true] {
                let mut got = Vec::new();
                let mut sizes = Vec::new();
                let f = |b: &[u32]| {
                    sizes.push(b.len());
                    got.extend_from_slice(b);
                };
                if x2 { l.for_each_block_x2(f) } else { l.for_each_block(f) }
                assert_eq!(got, v, "x2={x2} delta={}", l.is_delta());
                assert!(sizes.iter().all(|&s| s == BLOCK) || sizes[..sizes.len() - 1].iter().all(|&s| s == BLOCK));
            }
            assert_eq!(l.sum(), want, "n={} delta={}", v.len(), l.is_delta());
        }
    }
}

#[test]
fn list_successor() {
    let mut rng = StdRng::seed_from_u64(3);
    for v in inputs() {
        if !v.is_sorted() {
            continue;
        }
        for l in [SvbList::new(&v), SvbList::new_delta(&v)] {
            assert!(l.is_sorted());
            let mut probes: Vec<u32> = vec![0, 1, u32::MAX];
            probes.extend(v.iter().flat_map(|&x| [x, x.wrapping_add(1), x.wrapping_sub(1)]).take(3000));
            probes.extend((0..200).map(|_| rng.random::<u32>()));
            for x in probes {
                let i = v.partition_point(|&y| y < x);
                assert_eq!(l.successor(x), v.get(i).copied(), "x={x} n={}", v.len());
                assert_eq!(l.contains(x), v.binary_search(&x).is_ok());
            }
        }
    }
}

#[test]
fn list_intersect() {
    let mut rng = StdRng::seed_from_u64(11);
    for v in inputs() {
        if !v.is_sorted() || v.windows(2).any(|w| w[0] == w[1]) {
            continue;
        }
        let l = SvbList::new_delta(&v);
        let lp = SvbList::new(&v);
        for density in [0.0001, 0.01, 0.3, 1.0] {
            // `other`: some of v plus random values, strictly increasing.
            let mut o: Vec<u32> = v.iter().copied().filter(|_| rng.random_bool(density)).collect();
            o.extend((0..(v.len() as f64 * density) as usize + 2).map(|_| rng.random::<u32>()));
            if rng.random_bool(0.3) {
                o.push(u32::MAX);
            }
            o.sort_unstable();
            o.dedup();
            let mut want = vec![0; o.len().min(v.len())];
            let k = crate::sets::intersect_branchy(&v, &o, &mut want);
            want.truncate(k);
            for l in [&l, &lp] {
                assert_eq!(l.intersect_count(&o), k);
                let mut out = vec![0; o.len().min(v.len())];
                let w = l.intersect(&o, &mut out);
                assert_eq!(&out[..w], &want[..], "n={} density={density}", v.len());
            }
        }
    }
}

#[test]
fn list_index_size() {
    let v: Vec<u32> = (0..100_000).collect();
    let l = SvbList::new_delta(&v);
    assert_eq!(l.blocks(), 100_000usize.div_ceil(BLOCK));
    // 1-byte gaps: 1.25 B/int + index + padding.
    let per = l.heap_bytes() as f64 / v.len() as f64;
    assert!(per < 1.30, "{per}");
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_decode_all_controls_and_tails_match_scalar() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    fn compare<const DELTA: bool>(ctrl: &[u8], body: &[u8], n: usize) {
        let (mut got, mut want) = ([0; 72], [0; 72]);
        let base = u32::MAX - 7;
        let expected = decode_groups_scalar::<DELTA>(ctrl, body, 0, &mut want[..n], base);
        // SAFETY: the enclosing test only calls this on an AVX2 CPU.
        let actual = unsafe { avx2::decode_groups::<DELTA>(ctrl, body, 0, &mut got[..n], base) };
        assert_eq!(actual, expected);
        assert_eq!(got, want);
    }
    // For each shuffle row, run the four-group loop, then end at every
    // possible lane of the final group without padding after the stream.
    for code in 0..=255u32 {
        let gaps: Vec<u32> = (0..72)
            .map(|i| (1u32 << (8 * ((code >> (2 * (i % 4))) & 3))) + i)
            .collect();
        for n in 65..=72 {
            let input = &gaps[..n];
            let s = encode_scalar(input);
            let (ctrl, body) = s.split_at(n.div_ceil(4));
            compare::<false>(ctrl, body, n);
            compare::<true>(ctrl, body, n);
        }
    }
}
