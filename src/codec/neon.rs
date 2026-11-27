//! NEON StreamVByte kernels (aarch64). Decoding a group: one `tbl` with the
//! control byte's 16-byte mask expands the packed bytes to four `u32` lanes.
//! Eight groups are handled per step: one `u64` control load, and the eight
//! data offsets come from SWAR arithmetic on the integer pipes (no length
//! table loads), so the only loop-carried scalar dependency is one add per 32
//! values. The delta variant adds a 4-lane in-register scan (two `ext` +
//! `add`) and a carry that only the 16-value total touches.

use core::arch::aarch64::*;

use super::{BLOCK, DECODE_SHUFFLE, ENCODE_SHUFFLE, LENGTHS, decode_groups_scalar, encode_scalar_into};

/// Four values of control byte `c` from packed bytes at `data`.
///
/// # Safety
/// `data..data + 16` must be readable.
#[inline(always)]
unsafe fn group(c: u8, data: *const u8) -> uint32x4_t {
    // SAFETY: the mask row is 16 bytes; the caller guarantees 16 data bytes.
    unsafe {
        let m = vld1q_u8(DECODE_SHUFFLE.get_unchecked(usize::from(c)).as_ptr());
        vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(data), m))
    }
}

/// In-register inclusive scan of 4 lanes.
#[inline(always)]
fn scan4(v: uint32x4_t) -> uint32x4_t {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe {
        let z = vdupq_n_u32(0);
        let v = vaddq_u32(v, vextq_u32::<3>(z, v));
        vaddq_u32(v, vextq_u32::<2>(z, v))
    }
}

#[inline(always)]
fn len(c: u8) -> usize {
    // SAFETY: `c < 256`.
    usize::from(unsafe { *LENGTHS.get_unchecked(usize::from(c)) })
}

/// Exclusive byte offsets of the 8 groups described by the control bytes in
/// `c` (little-endian), and their total length. SWAR on the integer pipes:
/// lengths from two masked adds, prefix sum by one multiply (byte sums stay
/// below 256: 8 groups × 16 bytes = 128). Replaces 8 `LENGTHS` loads.
#[inline(always)]
fn offsets8(c: u64) -> (u64, usize) {
    const M2: u64 = 0x3333_3333_3333_3333;
    const M4: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    const ONES: u64 = 0x0101_0101_0101_0101;
    let t = (c & M2) + ((c >> 2) & M2);
    let l = (t & M4) + ((t >> 4) & M4) + 4 * ONES;
    let incl = l.wrapping_mul(ONES);
    (incl << 8, (incl >> 56) as usize)
}

/// Prefix sum of 4 consecutive groups against `carry`; returns the values
/// and the new carry. Only one `add` per 16 values sits on the carry chain.
#[inline(always)]
fn scan16(v: [uint32x4_t; 4], carry: uint32x4_t) -> ([uint32x4_t; 4], uint32x4_t) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe {
        let a0 = scan4(v[0]);
        let a1 = vaddq_u32(scan4(v[1]), vdupq_laneq_u32::<3>(a0));
        let a2 = vaddq_u32(scan4(v[2]), vdupq_laneq_u32::<3>(a1));
        let a3 = vaddq_u32(scan4(v[3]), vdupq_laneq_u32::<3>(a2));
        let next = vaddq_u32(carry, vdupq_laneq_u32::<3>(a3));
        ([vaddq_u32(a0, carry), vaddq_u32(a1, carry), vaddq_u32(a2, carry), vaddq_u32(a3, carry)], next)
    }
}

/// Consumer of decoded groups inside the kernels.
trait Sink {
    /// Group `g` of the stream (4 final values); `k = g % 8` is a
    /// compile-time constant after unrolling.
    ///
    /// # Safety
    /// Implementation-specific (see each sink).
    unsafe fn put(&mut self, g: usize, k: usize, v: uint32x4_t);
}

/// Stores group `g` at `ptr + 4g` (the caller guarantees room).
struct Store(*mut u32);

impl Sink for Store {
    #[inline(always)]
    unsafe fn put(&mut self, g: usize, _k: usize, v: uint32x4_t) {
        // SAFETY: the kernel's caller guarantees `4 * groups` writable values.
        unsafe { vst1q_u32(self.0.add(4 * g), v) }
    }
}

/// Widening sum into two accumulators (alternating, to halve the chain).
struct Acc([uint64x2_t; 2]);

impl Acc {
    fn new() -> Self {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { Self([vdupq_n_u64(0); 2]) }
    }

    fn total(&self) -> u64 {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { vaddvq_u64(vaddq_u64(self.0[0], self.0[1])) }
    }
}

impl Sink for Acc {
    #[inline(always)]
    unsafe fn put(&mut self, _g: usize, k: usize, v: uint32x4_t) {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { self.0[k & 1] = vpadalq_u32(self.0[k & 1], v) }
    }
}

/// One step of 8 groups: loads, optional scan, hands the vectors to `s`.
///
/// # Safety
/// `ctrl..+8` readable; 16 readable bytes after each group start.
#[inline(always)]
unsafe fn step8<const DELTA: bool, S: Sink>(
    ctrl: *const u8,
    g: usize,
    d: *const u8,
    carry: uint32x4_t,
    s: &mut S,
) -> (*const u8, uint32x4_t) {
    // SAFETY: forwarded from the caller.
    unsafe {
        let c = (ctrl.add(g) as *const u64).read_unaligned().to_le();
        let (ex, total) = offsets8(c);
        let v: [uint32x4_t; 8] =
            core::array::from_fn(|k| group((c >> (8 * k)) as u8, d.add(((ex >> (8 * k)) & 0xFF) as usize)));
        let (v, carry) = if DELTA {
            let (a, c1) = scan16([v[0], v[1], v[2], v[3]], carry);
            let (b, c2) = scan16([v[4], v[5], v[6], v[7]], c1);
            ([a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]], c2)
        } else {
            (v, carry)
        };
        for (k, x) in v.into_iter().enumerate() {
            s.put(g + k, k, x);
        }
        (d.add(total), carry)
    }
}

/// One group (tail of [`run`]).
///
/// # Safety
/// `ctrl + g` readable; 16 readable bytes at `d`.
#[inline(always)]
unsafe fn step1<const DELTA: bool, S: Sink>(
    ctrl: *const u8,
    g: usize,
    d: *const u8,
    carry: uint32x4_t,
    s: &mut S,
) -> (*const u8, uint32x4_t) {
    // SAFETY: forwarded from the caller.
    unsafe {
        let c = *ctrl.add(g);
        let mut v = group(c, d);
        let mut carry = carry;
        if DELTA {
            v = vaddq_u32(scan4(v), carry);
            carry = vdupq_laneq_u32::<3>(v);
        }
        s.put(g, 0, v);
        (d.add(len(c)), carry)
    }
}

/// Decodes groups `0..groups` (control bytes at `ctrl`, data at `d`) into
/// `s`. Returns the data pointer after them and the carry (broadcast last
/// lane).
///
/// Every group load reads 16 bytes from that group's own start, which is at
/// most the end of the data, so 16 readable bytes past the data end cover all
/// loads, including a final partial group's phantom lanes.
///
/// # Safety
/// `ctrl..+groups` readable (`+8` rounded up is not needed: 8-group steps
/// run only while 8 groups remain); 16 readable bytes after each group start;
/// the sink's own requirements for groups `0..groups`.
#[inline(always)]
unsafe fn run<const DELTA: bool, S: Sink>(
    ctrl: *const u8,
    mut d: *const u8,
    groups: usize,
    mut carry: uint32x4_t,
    s: &mut S,
) -> (*const u8, uint32x4_t) {
    // SAFETY: forwarded from the caller.
    unsafe {
        let mut g = 0;
        while g + 8 <= groups {
            (d, carry) = step8::<DELTA, S>(ctrl, g, d, carry, s);
            g += 8;
        }
        while g < groups {
            (d, carry) = step1::<DELTA, S>(ctrl, g, d, carry, s);
            g += 1;
        }
        (d, carry)
    }
}

/// Two independent streams of `BLOCK / 4` groups in one loop: the two
/// pointer chains and load latencies overlap.
///
/// # Safety
/// As [`run`] for each stream with `groups = BLOCK / 4`.
#[inline(always)]
unsafe fn run2<const DELTA: bool, S: Sink>(
    (ca, mut da, mut ka, sa): (*const u8, *const u8, uint32x4_t, &mut S),
    (cb, mut db, mut kb, sb): (*const u8, *const u8, uint32x4_t, &mut S),
) {
    // SAFETY: forwarded from the caller.
    unsafe {
        let mut g = 0;
        while g < BLOCK / 4 {
            (da, ka) = step8::<DELTA, S>(ca, g, da, ka, sa);
            (db, kb) = step8::<DELTA, S>(cb, g, db, kb, sb);
            g += 8;
        }
    }
}

/// A/B baseline for [`decode_from`]: the reference loop (one group per
/// iteration, data pointer advanced by a `LENGTHS` table load), as in
/// Lemire's C library and the `svb` crate. Returns the bytes consumed.
pub fn decode_table(data: &[u8], out: &mut [u32]) -> usize {
    let n = out.len();
    let ctrl_len = n.div_ceil(4);
    let (ctrl, body) = data.split_at(ctrl_len);
    let full = n / 4;
    let (mut g, mut dp) = (0, 0);
    while g < full && dp + 16 <= body.len() {
        let c = ctrl[g];
        // SAFETY: `dp + 16 <= body.len()` and group `g < n / 4` fits `out`.
        unsafe { vst1q_u32(out.as_mut_ptr().add(4 * g), group(c, body.as_ptr().add(dp))) };
        dp += len(c);
        g += 1;
    }
    let prev = if g > 0 { out[4 * g - 1] } else { 0 };
    ctrl_len + decode_groups_scalar::<false>(&ctrl[g..], body, dp, &mut out[4 * g..], prev).0
}

/// Whole-stream decoder: runs the unchecked kernel on chunks of `cg` groups
/// where `dp + 16 * cg <= body.len()` (each group takes at most 16 bytes, so
/// every group start has 16 readable bytes), then a scalar tail of at most
/// three groups. Returns `(bytes consumed, last value)`.
pub(crate) fn decode_from<const DELTA: bool>(data: &[u8], out: &mut [u32], prev: u32) -> (usize, u32) {
    let n = out.len();
    let ctrl_len = n.div_ceil(4);
    let (ctrl, body) = data.split_at(ctrl_len);
    let full = n / 4;
    let base = body.as_ptr();
    let mut g = 0;
    let mut dp = 0usize;
    // SAFETY: NEON is mandatory on aarch64.
    let mut carry = unsafe { vdupq_n_u32(prev) };
    loop {
        let cg = (full - g).min((body.len() - dp) / 16);
        if cg == 0 {
            break;
        }
        // SAFETY: groups `g..g+cg` exist (`g + cg <= full <= ctrl.len()`),
        // their outputs are inside `out`, and their loads end before
        // `dp + 16 * cg <= body.len()`.
        unsafe {
            let mut s = Store(out.as_mut_ptr().add(4 * g));
            let (d, c) = run::<DELTA, _>(ctrl.as_ptr().add(g), base.add(dp), cg, carry, &mut s);
            dp = d.offset_from(base) as usize;
            carry = c;
        }
        g += cg;
    }
    let prev = if DELTA {
        // SAFETY: NEON is mandatory on aarch64; lane 3 is the last value (or `prev`).
        unsafe { vgetq_lane_u32::<3>(carry) }
    } else if g > 0 {
        out[4 * g - 1]
    } else {
        prev
    };
    let (dp, last) = decode_groups_scalar::<DELTA>(&ctrl[g..], body, dp, &mut out[4 * g..], prev);
    (ctrl_len + dp, last)
}

/// Decodes `groups` groups of one block into `out` (whole groups: the last
/// group may decode garbage lanes past the list end).
///
/// # Safety
/// As [`run`]; `groups <= BLOCK / 4`.
#[inline(always)]
pub(crate) unsafe fn decode_block<const DELTA: bool>(
    ctrl: *const u8,
    data: *const u8,
    groups: usize,
    prev: u32,
    out: &mut [u32; BLOCK],
) {
    // SAFETY: forwarded; `out` holds `BLOCK >= 4 * groups` values.
    unsafe {
        run::<DELTA, _>(ctrl, data, groups, vdupq_n_u32(prev), &mut Store(out.as_mut_ptr()));
    }
}

/// Two full blocks `(ctrl, data, prev, out)` in one interleaved loop.
///
/// # Safety
/// As [`run`] for each block, with `groups = BLOCK / 4`.
#[inline(always)]
pub(crate) unsafe fn decode_block2<const DELTA: bool>(
    (ca, da, pa, oa): (*const u8, *const u8, u32, &mut [u32; BLOCK]),
    (cb, db, pb, ob): (*const u8, *const u8, u32, &mut [u32; BLOCK]),
) {
    // SAFETY: forwarded; each buffer holds a whole block.
    unsafe {
        run2::<DELTA, _>(
            (ca, da, vdupq_n_u32(pa), &mut Store(oa.as_mut_ptr())),
            (cb, db, vdupq_n_u32(pb), &mut Store(ob.as_mut_ptr())),
        );
    }
}

/// Sum of the first `count` values of one block, decoded in registers and
/// never stored.
///
/// # Safety
/// As [`run`] with `groups = count.div_ceil(4)`.
#[inline(always)]
pub(crate) unsafe fn sum_block<const DELTA: bool>(ctrl: *const u8, data: *const u8, count: usize, prev: u32) -> u64 {
    // SAFETY: forwarded from the caller.
    unsafe {
        let mut acc = Acc::new();
        let full = count / 4;
        let (d, carry) = run::<DELTA, _>(ctrl, data, full, vdupq_n_u32(prev), &mut acc);
        let rem = count % 4;
        if rem != 0 {
            let mut v = group(*ctrl.add(full), d);
            if DELTA {
                v = vaddq_u32(scan4(v), carry);
            }
            let keep = vcltq_u32(vld1q_u32([0u32, 1, 2, 3].as_ptr()), vdupq_n_u32(rem as u32));
            acc.put(0, 0, vandq_u32(v, keep));
        }
        acc.total()
    }
}

/// Sum of two full blocks `(ctrl, data, prev)`, interleaved.
///
/// # Safety
/// As [`run`] for each block, with `groups = BLOCK / 4`.
#[inline(always)]
pub(crate) unsafe fn sum_block2<const DELTA: bool>(
    (ca, da, pa): (*const u8, *const u8, u32),
    (cb, db, pb): (*const u8, *const u8, u32),
) -> u64 {
    // SAFETY: forwarded from the caller.
    unsafe {
        let (mut x, mut y) = (Acc::new(), Acc::new());
        run2::<DELTA, _>((ca, da, vdupq_n_u32(pa), &mut x), (cb, db, vdupq_n_u32(pb), &mut y));
        x.total() + y.total()
    }
}

/// First value `>= x` in a sorted block, decoding group by group and
/// stopping at the first group holding one.
///
/// # Safety
/// As [`decode_block`]; the block's real values must include one `>= x`
/// (phantom lanes of a final partial group come after it).
#[inline(always)]
pub(crate) unsafe fn successor_block<const DELTA: bool>(
    ctrl: *const u8,
    data: *const u8,
    count: usize,
    prev: u32,
    x: u32,
) -> u32 {
    // SAFETY: forwarded from the caller. The 8-group phase covers only whole
    // groups of real values (`g + 8 <= count / 4`); the per-group phase stops
    // at or before the block's last real group.
    unsafe {
        let mut d = data;
        let mut carry = vdupq_n_u32(prev);
        let mut g = 0;
        let mut buf = [0u32; 32];
        // 8 groups per step with the cheap carry chain; stop at the first
        // step whose last value reaches `x`, then rank inside its 32 values.
        while g + 8 <= count / 4 {
            (d, carry) = step8::<DELTA, _>(ctrl.add(g), 0, d, carry, &mut Store(buf.as_mut_ptr()));
            if buf[31] >= x {
                let r = buf.iter().map(|&y| usize::from(y < x)).sum::<usize>();
                return buf[r];
            }
            g += 8;
        }
        let xv = vdupq_n_u32(x);
        loop {
            debug_assert!(g < BLOCK / 4);
            let c = *ctrl.add(g);
            let mut v = group(c, d);
            if DELTA {
                v = vaddq_u32(scan4(v), carry);
                carry = vdupq_laneq_u32::<3>(v);
            }
            // Phantom lanes of a final partial group follow the answer, so
            // the first lane `>= x` is a real value.
            let ge = vcgeq_u32(v, xv);
            if vmaxvq_u32(ge) != 0 {
                let m = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(ge)));
                let mut lanes = [0u32; 4];
                vst1q_u32(lanes.as_mut_ptr(), v);
                return lanes[(m.trailing_zeros() / 16) as usize];
            }
            d = d.add(len(c));
            g += 1;
        }
    }
}

/// Lane-wise 2-bit codes packed into a control byte, plus the 16-byte packed
/// vector.
#[inline(always)]
fn encode_group(x: uint32x4_t) -> (u8, uint8x16_t) {
    // SAFETY: NEON is mandatory on aarch64; the table row is 16 bytes.
    unsafe {
        // code = (31 - clz(x | 1)) / 8.
        let lz = vclzq_u32(vorrq_u32(x, vdupq_n_u32(1)));
        let k = vshrq_n_u32::<3>(vsubq_u32(vdupq_n_u32(31), lz));
        let sh = vld1q_s32([0, 2, 4, 6].as_ptr());
        let c = vaddvq_u32(vshlq_u32(k, sh)) as u8;
        let m = vld1q_u8(ENCODE_SHUFFLE.get_unchecked(usize::from(c)).as_ptr());
        (c, vqtbl1q_u8(vreinterpretq_u8_u32(x), m))
    }
}

/// NEON encoder; appends to `out` and returns the last value.
pub(crate) fn encode_into<const DELTA: bool>(values: &[u32], prev: u32, out: &mut Vec<u8>) -> u32 {
    let n = values.len();
    let full = n / 4;
    let ctrl_start = out.len();
    let ctrl_len = n.div_ceil(4);
    out.reserve(ctrl_len + 4 * n + 16);
    out.resize(ctrl_start + ctrl_len, 0);
    let mut p = prev;
    // SAFETY: `reserve` made capacity >= ctrl_start + ctrl_len + 4n + 16. Group
    // `g` writes 16 bytes at `dp <= 16g`, ending at most at `4n` data bytes;
    // `set_len` covers only bytes that were written.
    unsafe {
        let base = out.as_mut_ptr();
        let data = base.add(ctrl_start + ctrl_len);
        let mut dp = 0usize;
        let mut pv = vdupq_n_u32(prev);
        for g in 0..full {
            let v = vld1q_u32(values.as_ptr().add(4 * g));
            let x = if DELTA { vsubq_u32(v, vextq_u32::<3>(pv, v)) } else { v };
            pv = v;
            let (c, packed) = encode_group(x);
            *base.add(ctrl_start + g) = c;
            vst1q_u8(data.add(dp), packed);
            dp += len(c);
        }
        out.set_len(ctrl_start + ctrl_len + dp);
        if full > 0 {
            p = values[4 * full - 1];
        }
    }
    // Tail (< 4 values): append its control bits and bytes.
    let tail = &values[4 * full..];
    if !tail.is_empty() {
        let mut tmp = Vec::with_capacity(17);
        p = encode_scalar_into::<DELTA>(tail, p, &mut tmp);
        out[ctrl_start + full] = tmp[0];
        out.extend_from_slice(&tmp[1..]);
    }
    p
}
