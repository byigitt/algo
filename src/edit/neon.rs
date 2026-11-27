//! NEON batch kernels (aarch64): one query against many targets.
//!
//! [`many_word`] (query of at most 64 bytes): `128 / W` targets per vector
//! in `W`-bit lanes (`W = 8, 16, 32, 64` for `m <= 8, 16, 32, 64`). Per
//! chunk of 8 columns and per group of 16 targets:
//! 1. ingest: 8 bytes of each target, a 16x8 byte transpose (`trn`), so
//!    vector `c` holds column `c` of all 16 targets;
//! 2. lookup: the match mask of each byte via `tbl`/`tbx` over a 256-byte
//!    table per byte plane of the mask (`ceil(m / 8)` planes; only the
//!    64-byte quarters holding query bytes are probed, chosen at compile
//!    time), then `zip` the planes into `W`-bit lanes;
//! 3. Myers' column step on 4 independent vectors at a time (latency hiding
//!    across chains), plus `S` scalar targets stepped in the same column
//!    loop on the otherwise idle integer ALUs. No score is tracked:
//!    `D[m][n] = n + popcount(vp) - popcount(vn)` on the last column.
//!
//! Ragged lengths: columns before the shortest target of the super-group
//! run unmasked; later ones select (`bsl`) the new `vp`/`vn` only in lanes
//! whose target is still running, so each lane freezes at its own length.
//!
//! [`many_blocks`] (longer queries): Hyyrö blocks in `u64x2` lanes with
//! per-lane carries, match masks gathered from the per-word tables.

use core::arch::aarch64::*;

use super::batch::cut;
use super::myers::{self, CHECK, cell, diag_bound, low};
use super::peq::{Peq1, PeqBytes, peq1};

type V = uint8x16_t;

/// Byte planes of the query's match masks as `tbl` tables, plus the plain
/// table for the scalar streams.
pub(crate) struct Planes {
    m: usize,
    tables: Vec<[uint8x16x4_t; 4]>,
    peq: Box<Peq1>,
    /// Bit `q` set iff some query byte lies in `64q .. 64q + 64`.
    quarters: u8,
}

impl Planes {
    pub(crate) fn new(query: &[u8]) -> Self {
        let m = query.len();
        assert!((1..=64).contains(&m));
        let peq = peq1(query);
        let tables = (0..m.div_ceil(8))
            .map(|p| {
                let bytes: [u8; 256] = core::array::from_fn(|c| (peq[c] >> (8 * p)) as u8);
                // SAFETY: `bytes` holds 256 readable bytes.
                core::array::from_fn(|q| unsafe { vld1q_u8_x4(bytes.as_ptr().add(64 * q)) })
            })
            .collect();
        let quarters = query.iter().fold(0u8, |q, &c| q | (1 << (c >> 6)));
        Self { m, tables, peq, quarters }
    }
}

macro_rules! lanewise {
    ($name:ident, $f8:ident, $f16:ident, $f32:ident, $f64:ident) => {
        #[inline]
        #[target_feature(enable = "neon")]
        fn $name<const W: u32>(a: V, b: V) -> V {
            match W {
                8 => $f8(a, b),
                16 => vreinterpretq_u8_u16($f16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b))),
                32 => vreinterpretq_u8_u32($f32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b))),
                _ => vreinterpretq_u8_u64($f64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b))),
            }
        }
    };
}
lanewise!(add, vaddq_u8, vaddq_u16, vaddq_u32, vaddq_u64);
lanewise!(sub, vsubq_u8, vsubq_u16, vsubq_u32, vsubq_u64);
lanewise!(cgt, vcgtq_u8, vcgtq_u16, vcgtq_u32, vcgtq_u64);

/// `a << 1` per lane.
#[inline]
#[target_feature(enable = "neon")]
fn shl1<const W: u32>(a: V) -> V {
    match W {
        8 => vshlq_n_u8::<1>(a),
        16 => vreinterpretq_u8_u16(vshlq_n_u16::<1>(vreinterpretq_u16_u8(a))),
        32 => vreinterpretq_u8_u32(vshlq_n_u32::<1>(vreinterpretq_u32_u8(a))),
        _ => vreinterpretq_u8_u64(vshlq_n_u64::<1>(vreinterpretq_u64_u8(a))),
    }
}

/// Broadcast `x` (truncated to `W` bits).
#[inline]
#[target_feature(enable = "neon")]
fn splat<const W: u32>(x: u64) -> V {
    match W {
        8 => vdupq_n_u8(x as u8),
        16 => vreinterpretq_u8_u16(vdupq_n_u16(x as u16)),
        32 => vreinterpretq_u8_u32(vdupq_n_u32(x as u32)),
        _ => vreinterpretq_u8_u64(vdupq_n_u64(x)),
    }
}

/// Per-lane popcount.
#[inline]
#[target_feature(enable = "neon")]
fn popcnt<const W: u32>(a: V) -> V {
    let c = vcntq_u8(a);
    match W {
        8 => c,
        16 => vreinterpretq_u8_u16(vpaddlq_u8(c)),
        32 => vreinterpretq_u8_u32(vpaddlq_u16(vpaddlq_u8(c))),
        _ => vreinterpretq_u8_u64(vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(c)))),
    }
}

/// Lane `l` of the stored vector `bytes`, zero-extended.
#[inline(always)]
fn lane<const W: u32>(bytes: &[u8; 16], l: usize) -> u64 {
    let b = (W / 8) as usize;
    let mut x = [0u8; 8];
    x[..b].copy_from_slice(&bytes[l * b..l * b + b]);
    u64::from_le_bytes(x)
}

/// Lane `l` of the stored vector `bytes`, sign-extended.
#[inline(always)]
fn lane_signed<const W: u32>(bytes: &[u8; 16], l: usize) -> i64 {
    let s = 64 - W;
    ((lane::<W>(bytes, l) << s) as i64) >> s
}

#[inline]
#[target_feature(enable = "neon")]
fn store(v: V) -> [u8; 16] {
    let mut b = [0u8; 16];
    // SAFETY: `b` has 16 writable bytes.
    unsafe { vst1q_u8(b.as_mut_ptr(), v) };
    b
}

/// Myers column step (see `myers::step`) on every lane, in complemented
/// form: with `s = ~ph << 1`, the shifted `ph` with its carry-in 1 is `~s`,
/// so `vp' = (mh << 1) | (s & ~xv)` and `vn' = xv & ~s` (13 ops, no move
/// for a destructive `sli`).
#[inline]
#[target_feature(enable = "neon")]
fn step<const W: u32>(vp: &mut V, vn: &mut V, eq: V) {
    let xv = vorrq_u8(eq, *vn);
    let xh = vorrq_u8(veorq_u8(add::<W>(vandq_u8(eq, *vp), *vp), *vp), eq);
    let nph = vbicq_u8(vorrq_u8(xh, *vp), *vn);
    let mh = vandq_u8(*vp, xh);
    let s = shl1::<W>(nph);
    *vp = vorrq_u8(shl1::<W>(mh), vbicq_u8(s, xv));
    *vn = vbicq_u8(xv, s);
}

/// Match-mask byte of every lane of `idx` for one plane; probes only the
/// table quarters in `QM`.
#[inline]
#[target_feature(enable = "neon")]
fn lut<const QM: u8>(t: &[uint8x16x4_t; 4], idx: V) -> V {
    let mut r = vdupq_n_u8(0);
    for (q, tq) in t.iter().enumerate() {
        if QM & (1 << q) != 0 {
            r = vqtbx4q_u8(r, *tq, veorq_u8(idx, vdupq_n_u8((q as u8) << 6)));
        }
    }
    r
}

/// In-register 8x8 byte transpose of both 64-bit halves: `a[i]` holds row
/// `i` (low half) and row `i + 8` (high half); result `c` holds column `c`.
#[inline]
#[target_feature(enable = "neon")]
fn transpose(a: [V; 8]) -> [V; 8] {
    let t = [
        vtrn1q_u8(a[0], a[1]),
        vtrn2q_u8(a[0], a[1]),
        vtrn1q_u8(a[2], a[3]),
        vtrn2q_u8(a[2], a[3]),
        vtrn1q_u8(a[4], a[5]),
        vtrn2q_u8(a[4], a[5]),
        vtrn1q_u8(a[6], a[7]),
        vtrn2q_u8(a[6], a[7]),
    ];
    let h = |x: V| vreinterpretq_u16_u8(x);
    let u = [
        vtrn1q_u16(h(t[0]), h(t[2])),
        vtrn1q_u16(h(t[1]), h(t[3])),
        vtrn2q_u16(h(t[0]), h(t[2])),
        vtrn2q_u16(h(t[1]), h(t[3])),
        vtrn1q_u16(h(t[4]), h(t[6])),
        vtrn1q_u16(h(t[5]), h(t[7])),
        vtrn2q_u16(h(t[4]), h(t[6])),
        vtrn2q_u16(h(t[5]), h(t[7])),
    ];
    let w = |x: uint16x8_t| vreinterpretq_u32_u16(x);
    let b = |x: uint32x4_t| vreinterpretq_u8_u32(x);
    [
        b(vtrn1q_u32(w(u[0]), w(u[4]))),
        b(vtrn1q_u32(w(u[1]), w(u[5]))),
        b(vtrn1q_u32(w(u[2]), w(u[6]))),
        b(vtrn1q_u32(w(u[3]), w(u[7]))),
        b(vtrn2q_u32(w(u[0]), w(u[4]))),
        b(vtrn2q_u32(w(u[1]), w(u[5]))),
        b(vtrn2q_u32(w(u[2]), w(u[6]))),
        b(vtrn2q_u32(w(u[3]), w(u[7]))),
    ]
}

/// Interleaves byte planes into `W`-bit lanes: output `q` (of `W / 8`)
/// holds targets `q * 128 / W ..` of the 16.
#[inline]
#[target_feature(enable = "neon")]
fn widen<const W: u32>(p: [V; 8]) -> [V; 8] {
    let z = vdupq_n_u8(0);
    match W {
        8 => [p[0], z, z, z, z, z, z, z],
        16 => [vzip1q_u8(p[0], p[1]), vzip2q_u8(p[0], p[1]), z, z, z, z, z, z],
        _ => {
            let l: [V; 4] = core::array::from_fn(|i| vzip1q_u8(p[2 * i], p[2 * i + 1]));
            let h: [V; 4] = core::array::from_fn(|i| vzip2q_u8(p[2 * i], p[2 * i + 1]));
            let z1 = |a: V, b: V| vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
            let z2 = |a: V, b: V| vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
            // u32 lanes of planes 0-3: targets 0-3, 4-7, 8-11, 12-15.
            let a = [z1(l[0], l[1]), z2(l[0], l[1]), z1(h[0], h[1]), z2(h[0], h[1])];
            if W == 32 {
                return [a[0], a[1], a[2], a[3], z, z, z, z];
            }
            // Planes 4-7, then u64 lanes: targets (0, 1), (2, 3), ...
            let b = [z1(l[2], l[3]), z2(l[2], l[3]), z1(h[2], h[3]), z2(h[2], h[3])];
            let y1 = |a: V, b: V| vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
            let y2 = |a: V, b: V| vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
            [
                y1(a[0], b[0]),
                y2(a[0], b[0]),
                y1(a[1], b[1]),
                y2(a[1], b[1]),
                y1(a[2], b[2]),
                y2(a[2], b[2]),
                y1(a[3], b[3]),
                y2(a[3], b[3]),
            ]
        }
    }
}

/// `min(len - j0, 8)` (saturating at 0) of a chain's `128 / W` lanes, in
/// `W`-bit lanes.
#[inline]
#[target_feature(enable = "neon")]
fn remaining<const W: u32>(lens: &[u32], j0: u32) -> V {
    let j = vdupq_n_u32(j0);
    let eight = vdupq_n_u32(8);
    let clamp = |v: uint32x4_t| vminq_u32(vqsubq_u32(v, j), eight);
    // SAFETY: each load reads 4 lanes inside `lens` (bounds-checked slice).
    let r = |i: usize| clamp(unsafe { vld1q_u32(lens[i..i + 4].as_ptr()) });
    match W {
        8 => {
            let a = vcombine_u16(vmovn_u32(r(0)), vmovn_u32(r(4)));
            let b = vcombine_u16(vmovn_u32(r(8)), vmovn_u32(r(12)));
            vcombine_u8(vmovn_u16(a), vmovn_u16(b))
        }
        16 => vreinterpretq_u8_u16(vcombine_u16(vmovn_u32(r(0)), vmovn_u32(r(4)))),
        32 => vreinterpretq_u8_u32(r(0)),
        _ => {
            let x = [lens[0], lens[1], 0, 0];
            // SAFETY: `x` has 4 readable lanes.
            let v = clamp(unsafe { vld1q_u32(x.as_ptr()) });
            vreinterpretq_u8_u64(vmovl_u32(vget_low_u32(v)))
        }
    }
}

/// Bytes `j0 .. j0 + 8` of the `n` bytes at `p` as a little-endian word.
/// Bytes at or past `n` are unspecified (those columns are masked).
///
/// # Safety
/// `p` must be valid for reads of `n` bytes.
#[inline(always)]
unsafe fn load8_raw(p: *const u8, n: usize, j0: usize) -> u64 {
    // SAFETY (all reads): every offset read lies in `0 .. n`.
    unsafe {
        if n >= 8 {
            let b = j0.min(n - 8);
            return p.add(b).cast::<u64>().read_unaligned().to_le() >> (8 * (j0 - b).min(7));
        }
        // n < 8: only the chunk at j0 = 0 has live bytes.
        if j0 != 0 || n == 0 {
            return 0;
        }
        if n >= 4 {
            let lo = p.cast::<u32>().read_unaligned().to_le() as u64;
            let hi = p.add(n - 4).cast::<u32>().read_unaligned().to_le() as u64;
            lo | (hi << (8 * (n - 4)))
        } else {
            *p as u64 | ((*p.add(n / 2) as u64) << (8 * (n / 2))) | ((*p.add(n - 1) as u64) << (8 * (n - 1)))
        }
    }
}

/// Chunks between cutoff checks.
const BOUND_EVERY: usize = 4;

/// One super-group: `T` NEON lanes (`T / 16` groups, `Q = T * W / 128`
/// chains, `Q % 4 == 0`) plus `S` scalar streams stepped in the same column
/// loop (integer ALUs are idle while NEON works). `ids` holds at most
/// `T + S` targets, NEON lanes first; missing lanes are empty. Writes `out`.
#[inline]
#[target_feature(enable = "neon")]
fn super_group<const P: usize, const W: u32, const T: usize, const Q: usize, const QM: u8, const S: usize>(
    pl: &Planes,
    targets: &[&[u8]],
    ids: &[u32],
    max: Option<usize>,
    out: &mut [usize],
) {
    debug_assert!(T.is_multiple_of(16) && Q * 128 == T * W as usize && Q.is_multiple_of(4) && ids.len() <= T + S);
    let m = pl.m;
    let lanes = 128 / W as usize;
    let cpg = W as usize / 8; // chains per group
    let (vids, sids) = ids.split_at(ids.len().min(T));
    let dangling = core::ptr::NonNull::<u8>::dangling().as_ptr() as *const u8;
    let mut ptrs = [dangling; T];
    let mut lens = [0u32; T];
    let mut sptr = [dangling; S];
    let mut slen = [0usize; S];
    let (mut lo, mut hi) = (if ids.len() < T + S { 0 } else { usize::MAX }, 0usize);
    for (i, &id) in vids.iter().enumerate() {
        let t = targets[id as usize];
        assert!(t.len() < 1 << 31, "target longer than 2^31 bytes");
        ptrs[i] = t.as_ptr();
        lens[i] = t.len() as u32;
        lo = lo.min(t.len());
        hi = hi.max(t.len());
    }
    for (s, &id) in sids.iter().enumerate() {
        let t = targets[id as usize];
        sptr[s] = t.as_ptr();
        slen[s] = t.len();
        lo = lo.min(t.len());
        hi = hi.max(t.len());
    }
    let mut vp = [splat::<W>(!0); Q];
    let mut vn = [vdupq_n_u8(0); Q];
    let mut svp = [!0u64; S];
    let mut svn = [0u64; S];
    let mut eq = [[vdupq_n_u8(0); Q]; 8];
    let mut live = [[vdupq_n_u8(0); Q]; 8];
    let speq = &*pl.peq;
    let nb = Q / 4;

    let mut j0 = 0;
    let mut chunk = 0;
    while j0 < hi {
        let full = j0 + 8 <= lo;
        // Phase A: match masks of 8 columns for every chain.
        for g in 0..T / 16 {
            let (p, n) = (&ptrs[16 * g..16 * g + 16], &lens[16 * g..16 * g + 16]);
            let rows: [V; 8] = core::array::from_fn(|i| {
                // SAFETY: `p[i]` is valid for `n[i]` bytes; the full path
                // reads `j0 .. j0 + 8` with `j0 + 8 <= lo <= n[i]`.
                unsafe {
                    if full {
                        vcombine_u8(vld1_u8(p[i].add(j0)), vld1_u8(p[i + 8].add(j0)))
                    } else {
                        vcombine_u8(
                            vcreate_u8(load8_raw(p[i], n[i] as usize, j0)),
                            vcreate_u8(load8_raw(p[i + 8], n[i + 8] as usize, j0)),
                        )
                    }
                }
            });
            let cols = transpose(rows);
            for (c, &col) in cols.iter().enumerate() {
                let mut pb = [vdupq_n_u8(0); 8];
                for pi in 0..P {
                    pb[pi] = lut::<QM>(&pl.tables[pi], col);
                }
                let w = widen::<W>(pb);
                for u in 0..cpg {
                    eq[c][g * cpg + u] = w[u];
                }
            }
        }
        // Phase B: 8 column steps, 4 chains at a time, plus this batch's
        // share of the scalar streams.
        if full {
            for b in 0..nb {
                let qb = 4 * b;
                let mut p: [V; 4] = core::array::from_fn(|u| vp[qb + u]);
                let mut n: [V; 4] = core::array::from_fn(|u| vn[qb + u]);
                for (c, e) in eq.iter().enumerate() {
                    for u in 0..4 {
                        step::<W>(&mut p[u], &mut n[u], e[qb + u]);
                    }
                    for s in b * S / nb..(b + 1) * S / nb {
                        // SAFETY: j0 + c < j0 + 8 <= lo <= slen[s].
                        let ch = unsafe { *sptr[s].add(j0 + c) };
                        (svp[s], svn[s]) = myers::step(svp[s], svn[s], speq[ch as usize]);
                    }
                }
                vp[qb..qb + 4].copy_from_slice(&p);
                vn[qb..qb + 4].copy_from_slice(&n);
            }
        } else {
            for q in 0..Q {
                let rem = remaining::<W>(&lens[q * lanes..q * lanes + lanes], j0 as u32);
                for (c, l) in live.iter_mut().enumerate() {
                    l[q] = cgt::<W>(rem, splat::<W>(c as u64));
                }
            }
            for b in 0..nb {
                let qb = 4 * b;
                let mut p: [V; 4] = core::array::from_fn(|u| vp[qb + u]);
                let mut n: [V; 4] = core::array::from_fn(|u| vn[qb + u]);
                for (c, (e, l)) in eq.iter().zip(&live).enumerate() {
                    for u in 0..4 {
                        let (mut a, mut b) = (p[u], n[u]);
                        step::<W>(&mut a, &mut b, e[qb + u]);
                        p[u] = vbslq_u8(l[qb + u], a, p[u]);
                        n[u] = vbslq_u8(l[qb + u], b, n[u]);
                    }
                    for s in b * S / nb..(b + 1) * S / nb {
                        if j0 + c < slen[s] {
                            // SAFETY: j0 + c < slen[s].
                            let ch = unsafe { *sptr[s].add(j0 + c) };
                            (svp[s], svn[s]) = myers::step(svp[s], svn[s], speq[ch as usize]);
                        }
                    }
                }
                vp[qb..qb + 4].copy_from_slice(&p);
                vn[qb..qb + 4].copy_from_slice(&n);
            }
        }
        j0 += 8;
        chunk += 1;
        if let Some(k) = max
            && chunk % BOUND_EVERY == 0
            && j0 < hi
        {
            let bound = |p: u64, v: u64, n: usize| {
                if j0 >= n { cell(p, v, m, n) } else { diag_bound(p, v, m, n, j0) }
            };
            let alive = (0..vids.len()).any(|i| {
                let (q, l) = (i / lanes, i % lanes);
                let (bp, bn) = (store(vp[q]), store(vn[q]));
                bound(lane::<W>(&bp, l), lane::<W>(&bn, l), lens[i] as usize) <= k
            }) || (0..sids.len()).any(|s| bound(svp[s], svn[s], slen[s]) <= k);
            if !alive {
                for &id in ids {
                    out[id as usize] = usize::MAX;
                }
                return;
            }
        }
    }
    // D[m][n] = n + popcount(vp) - popcount(vn) over the pattern rows.
    let rows = splat::<W>(low(m));
    for (q, ch) in vids.chunks(lanes).enumerate() {
        let d = store(sub::<W>(popcnt::<W>(vandq_u8(vp[q], rows)), popcnt::<W>(vandq_u8(vn[q], rows))));
        for (l, &id) in ch.iter().enumerate() {
            let n = lens[q * lanes + l] as i64;
            out[id as usize] = cut((n + lane_signed::<W>(&d, l)) as usize, max);
        }
    }
    for (s, &id) in sids.iter().enumerate() {
        out[id as usize] = cut(cell(svp[s], svn[s], m, slen[s]), max);
    }
}

/// Visits `ids` in super-groups of `T`.
#[target_feature(enable = "neon")]
fn drive<const P: usize, const W: u32, const T: usize, const Q: usize, const QM: u8, const S: usize>(
    pl: &Planes,
    targets: &[&[u8]],
    ids: &[u32],
    max: Option<usize>,
    out: &mut [usize],
) {
    assert_eq!(pl.tables.len(), P);
    for g in ids.chunks(T + S) {
        super_group::<P, W, T, Q, QM, S>(pl, targets, g, max, out);
    }
}

/// Picks the plane count (`ceil(m / 8)`), lane width and number of scalar
/// streams for `m`. Scalar streams measured on M4 (`docs/results/edit.md`):
/// none help next to 16-lane bytes, 4 help 32-bit lanes, 8 help 64-bit
/// lanes (where NEON alone only matches scalar).
#[target_feature(enable = "neon")]
fn by_width<const QM: u8>(pl: &Planes, targets: &[&[u8]], ids: &[u32], max: Option<usize>, out: &mut [usize]) {
    match pl.tables.len() {
        1 => drive::<1, 8, 64, 4, QM, 0>(pl, targets, ids, max, out),
        2 => drive::<2, 16, 32, 4, QM, 4>(pl, targets, ids, max, out),
        3 => drive::<3, 32, 16, 4, QM, 4>(pl, targets, ids, max, out),
        4 => drive::<4, 32, 16, 4, QM, 4>(pl, targets, ids, max, out),
        5 => drive::<5, 64, 16, 8, QM, 8>(pl, targets, ids, max, out),
        6 => drive::<6, 64, 16, 8, QM, 8>(pl, targets, ids, max, out),
        7 => drive::<7, 64, 16, 8, QM, 8>(pl, targets, ids, max, out),
        _ => drive::<8, 64, 16, 8, QM, 8>(pl, targets, ids, max, out),
    }
}

/// Single-word NEON batch (`1 <= m <= 64`) over targets `ids`.
pub(crate) fn many_word(pl: &Planes, targets: &[&[u8]], ids: &[u32], max: Option<usize>, out: &mut [usize]) {
    // Table quarters present in the query. A probed quarter with no query
    // byte would only return zeros, so any superset is correct.
    // SAFETY: NEON is mandatory on aarch64.
    unsafe {
        match pl.quarters {
            0b0001 => by_width::<0b0001>(pl, targets, ids, max, out),
            0b0010 => by_width::<0b0010>(pl, targets, ids, max, out),
            0b0011 => by_width::<0b0011>(pl, targets, ids, max, out),
            _ => by_width::<0b1111>(pl, targets, ids, max, out),
        }
    }
}

/// Chains of two `u64` lanes per group in [`many_blocks`] (measured: 2 and
/// 4 tie; scalar streams next to the gathers only slowed it down).
const BLOCK_CHAINS: usize = 4;

/// Lockstep Hyyrö blocks for queries longer than 64 bytes: groups of
/// `2 * BLOCK_CHAINS` targets in `u64x2` lanes over the full pattern (no
/// band). Match masks are gathered per lane from the word tables; scores
/// are read off the last column by popcount.
pub(crate) fn many_blocks(peq: &PeqBytes, m: usize, targets: &[&[u8]], ids: &[u32], out: &mut [usize]) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { blocks::<BLOCK_CHAINS>(peq, m, targets, ids, out) }
}

#[target_feature(enable = "neon")]
fn blocks<const C: usize>(peq: &PeqBytes, m: usize, targets: &[&[u8]], ids: &[u32], out: &mut [usize]) {
    let words = m.div_ceil(64);
    let last = words - 1;
    let lane_bits = |w: usize| if w == last { low(m - 64 * last) } else { !0 };
    let one = vdupq_n_u64(1);
    let shr63 = vdupq_n_s64(-63);
    let shr_last = vdupq_n_s64(-(((m - 1) % 64) as i64));
    let mut vp = vec![vdupq_n_u64(!0); words * C];
    let mut vn = vec![vdupq_n_u64(0); words * C];
    let dangling = core::ptr::NonNull::<u8>::dangling().as_ptr() as *const u8;
    for grp in ids.chunks(2 * C) {
        let mut ptr = [[dangling; 2]; C];
        let mut len = [[0usize; 2]; C];
        let (mut lo, mut hi) = (if grp.len() < 2 * C { 0 } else { usize::MAX }, 0);
        for (i, &id) in grp.iter().enumerate() {
            let t = targets[id as usize];
            (ptr[i / 2][i % 2], len[i / 2][i % 2]) = (t.as_ptr(), t.len());
            (lo, hi) = (lo.min(t.len()), hi.max(t.len()));
        }
        vp.fill(vdupq_n_u64(!0));
        vn.fill(vdupq_n_u64(0));
        for j in 0..hi {
            let full = j < lo;
            // Symbols of column j (0 for finished lanes; they are frozen).
            let at = |c: usize, l: usize| -> usize {
                // SAFETY: read only when j < len.
                if full || j < len[c][l] { unsafe { *ptr[c][l].add(j) as usize } } else { 0 }
            };
            let sym: [[usize; 2]; C] = core::array::from_fn(|c| [at(c, 0), at(c, 1)]);
            let live: [uint64x2_t; C] = core::array::from_fn(|c| {
                let l = |i: usize| if j < len[c][i] { !0u64 } else { 0 };
                vcombine_u64(vcreate_u64(l(0)), vcreate_u64(l(1)))
            });
            let mut hpc = [one; C];
            let mut hnc = [vdupq_n_u64(0); C];
            for w in 0..words {
                let row = peq.row(w);
                let sh = if w == last { shr_last } else { shr63 };
                for c in 0..C {
                    // SAFETY: symbols index the 256-entry row.
                    let eq = unsafe {
                        let lo = vld1_u64(row.as_ptr().add(sym[c][0]));
                        vld1q_lane_u64::<1>(row.as_ptr().add(sym[c][1]), vcombine_u64(lo, vdup_n_u64(0)))
                    };
                    // Hyyrö 2003 block (see `batch::block_step`), lane-wise.
                    let (op, on) = (vp[w * C + c], vn[w * C + c]);
                    let x = vorrq_u64(eq, hnc[c]);
                    let d0 = vorrq_u64(vorrq_u64(veorq_u64(vaddq_u64(vandq_u64(x, op), op), op), x), on);
                    let hp = vornq_u64(on, vorrq_u64(d0, op));
                    let hn = vandq_u64(d0, op);
                    let (hp_in, hn_in) = (hpc[c], hnc[c]);
                    hpc[c] = vandq_u64(vshlq_u64(hp, sh), one);
                    hnc[c] = vandq_u64(vshlq_u64(hn, sh), one);
                    let hp = vsliq_n_u64::<1>(hp_in, hp);
                    let hn = vsliq_n_u64::<1>(hn_in, hn);
                    let (np, nn) = (vornq_u64(hn, vorrq_u64(d0, hp)), vandq_u64(hp, d0));
                    if full {
                        (vp[w * C + c], vn[w * C + c]) = (np, nn);
                    } else {
                        vp[w * C + c] = vbslq_u64(live[c], np, op);
                        vn[w * C + c] = vbslq_u64(live[c], nn, on);
                    }
                }
            }
        }
        // D[m][n] = n + popcount(vp) - popcount(vn) over the pattern rows.
        for (i, &id) in grp.iter().enumerate() {
            let (c, l) = (i / 2, i % 2);
            let mut d = len[c][l] as isize;
            for w in 0..words {
                let mask = lane_bits(w);
                let (p, n) = (store(vreinterpretq_u8_u64(vp[w * C + c])), store(vreinterpretq_u8_u64(vn[w * C + c])));
                d += (lane::<64>(&p, l) & mask).count_ones() as isize - (lane::<64>(&n, l) & mask).count_ones() as isize;
            }
            out[id as usize] = d as usize;
        }
    }
}

/// Lockstep small Ukkonen band (`2k + 1 <= 64`, `m > 64`; see
/// `batch::many_small_band`) in `u64x2` lanes, `BAND_CHAINS` chains per
/// group. All lanes share the band offset of a column, so the window shift
/// is one broadcast; only the gathered match words differ. Every target
/// must satisfy `|m - n| <= k`; lanes above `k` get `usize::MAX`.
pub(crate) fn many_small_band(peq: &PeqBytes, m: usize, k: usize, targets: &[&[u8]], ids: &[u32], out: &mut [usize]) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { small_band::<BAND_CHAINS>(peq, m, k, targets, ids, out) }
}

/// Chains of two `u64` lanes per group in [`many_small_band`].
const BAND_CHAINS: usize = 4;

#[target_feature(enable = "neon")]
fn small_band<const C: usize>(peq: &PeqBytes, m: usize, k: usize, targets: &[&[u8]], ids: &[u32], out: &mut [usize]) {
    debug_assert!(2 * k < 64 && m > 64);
    let words = m.div_ceil(64);
    let diag = m - k;
    let dangling = core::ptr::NonNull::<u8>::dangling().as_ptr() as *const u8;
    for grp in ids.chunks(2 * C) {
        let mut ptr = [[dangling; 2]; C];
        let mut len = [[diag; 2]; C];
        let (mut lo, mut hi) = (usize::MAX, 0);
        for (i, &id) in grp.iter().enumerate() {
            let t = targets[id as usize];
            debug_assert!(t.len().abs_diff(m) <= k);
            (ptr[i / 2][i % 2], len[i / 2][i % 2]) = (t.as_ptr(), t.len());
            (lo, hi) = (lo.min(t.len()), hi.max(t.len()));
        }
        if grp.len() < 2 * C {
            // Padding lanes read a real target's symbols but stay frozen.
            for i in grp.len()..2 * C {
                (ptr[i / 2][i % 2], len[i / 2][i % 2]) = (ptr[0][0], 0);
            }
            lo = 0;
        }
        // brk = 2k + n - m per lane (>= k as n >= m - k); exceeding it
        // proves d > k.
        let brk = |c: usize, l: usize| 2 * k + len[c][l] - m;
        let mut vp = [vdupq_n_u64(!0u64 << (63 - k)); C];
        let mut vn = [vdupq_n_u64(0); C];
        // dist = k + min(j, diag) - acc.
        let mut acc = [vdupq_n_u64(0); C];
        let mut hmask = vdupq_n_u64(1 << 62);
        let mut alive = true;
        for j in 0..hi {
            let start = k as isize + 1 - 64 + j as isize;
            let (w, b) = if start < 0 { (0, 0) } else { (start as usize / 64, start as usize % 64) };
            let with_hi = start >= 0 && b != 0 && w + 1 < words;
            let (shr, shl) = if start < 0 {
                (vdupq_n_s64(-start as i64), vdupq_n_s64(0))
            } else {
                (vdupq_n_s64(-(b as i64)), vdupq_n_s64(64 - b as i64))
            };
            let (row, row1) = (peq.row(w), peq.row((w + 1).min(words - 1)));
            let masked = j >= lo;
            for c in 0..C {
                // SAFETY: j < len for live lanes; finished and padding lanes
                // re-read symbol 0 of a target with at least `diag` symbols
                // (or `ptr[0][0]`, always readable when `lo > 0`).
                let sym = |l: usize| unsafe {
                    if j < len[c][l] { *ptr[c][l].add(j) as usize } else { *ptr[c][l] as usize }
                };
                let (s0, s1) = (sym(0), sym(1));
                // SAFETY: symbols index 256-entry rows.
                let gather = |r: &Peq1| unsafe {
                    vld1q_lane_u64::<1>(r.as_ptr().add(s1), vcombine_u64(vld1_u64(r.as_ptr().add(s0)), vdup_n_u64(0)))
                };
                let mut x = vshlq_u64(gather(row), shr);
                if with_hi {
                    x = vorrq_u64(x, vshlq_u64(gather(row1), shl));
                }
                let (op, on) = (vp[c], vn[c]);
                let d0 = vorrq_u64(vorrq_u64(veorq_u64(vaddq_u64(vandq_u64(x, op), op), op), x), on);
                let hp = vornq_u64(on, vorrq_u64(d0, op));
                let hn = vandq_u64(d0, op);
                let a = if j < diag {
                    vaddq_u64(acc[c], vshrq_n_u64::<63>(d0))
                } else {
                    let p = vreinterpretq_u64_s64(vreinterpretq_s64_u64(vtstq_u64(hp, hmask)));
                    vsubq_u64(vaddq_u64(acc[c], p), vtstq_u64(hn, hmask))
                };
                let d1 = vshrq_n_u64::<1>(d0);
                let (np, nn) = (vornq_u64(hn, vorrq_u64(d1, hp)), vandq_u64(d1, hp));
                if masked {
                    let live = vcombine_u64(
                        vcreate_u64(if j < len[c][0] { !0 } else { 0 }),
                        vcreate_u64(if j < len[c][1] { !0 } else { 0 }),
                    );
                    vp[c] = vbslq_u64(live, np, op);
                    vn[c] = vbslq_u64(live, nn, on);
                    acc[c] = vbslq_u64(live, a, acc[c]);
                } else {
                    (vp[c], vn[c], acc[c]) = (np, nn, a);
                }
            }
            if j >= diag {
                hmask = vshrq_n_u64::<1>(hmask);
            }
            if (j + 1) % CHECK == 0 {
                let over = (0..grp.len()).all(|i| {
                    let (c, l) = (i / 2, i % 2);
                    let a = lane::<64>(&store(vreinterpretq_u8_u64(acc[c])), l) as i64;
                    // Frozen lanes hold their final distance.
                    let jj = (j + 1).min(len[c][l]).min(diag);
                    (k + jj) as i64 - a > brk(c, l) as i64
                });
                if over {
                    alive = false;
                    break;
                }
            }
        }
        for (i, &id) in grp.iter().enumerate() {
            let (c, l) = (i / 2, i % 2);
            let a = lane::<64>(&store(vreinterpretq_u8_u64(acc[c])), l) as usize;
            let d = (k + diag).wrapping_sub(a);
            out[id as usize] = if alive && d <= k { d } else { usize::MAX };
        }
    }
}
