//! StreamVByte compression of `u32` sequences (Lemire, Kurz, Rupp 2017,
//! arXiv:1709.08990), plain and differential (delta), plus a blocked list
//! with a skip index whose decoders feed a consumer block by block so the
//! decompressed array never exists.
//!
//! Byte format (identical to the reference C library and the `svb` crate's
//! `U32Classic`): `n.div_ceil(4)` control bytes, then the data bytes. Control
//! byte `g` describes values `4g..4g+4`, two bits each starting from the low
//! bits; a 2-bit code `k` means the value is stored in `k + 1` little-endian
//! bytes. The delta variant stores `v[i] - v[i-1]` (wrapping, `v[-1] = prev`),
//! so it round-trips any sequence; on sorted posting lists the gaps are small.
//!
//! Layers:
//! - [`encode`] / [`decode`] / [`encode_delta`] / [`decode_delta`]: whole
//!   streams; NEON on aarch64 (`tbl` with a 256-entry shuffle table, 4 values
//!   per control byte, prefix sum fused in registers for delta). AVX2 CPUs
//!   decode with `pshufb` and a fused scan. Both have scalar tails.
//! - [`SvbList`]: the same stream plus one skip entry per [`BLOCK`] values
//!   (last value of the block, byte offset of its data), giving
//!   [`SvbList::for_each_block`], [`SvbList::sum`], successor queries and
//!   intersection with a plain sorted slice without materializing the list.
//!
//! See `docs/results/codec.md` for measurements.

#[cfg(target_arch = "x86_64")]
mod avx2;
mod list;
#[cfg(target_arch = "aarch64")]
pub mod neon;

#[cfg(test)]
mod tests;

pub use list::SvbList;

/// Values per skip-index entry and per consumer callback.
pub const BLOCK: usize = 256;

/// Data bytes of the 4 values described by control byte `c`.
const fn group_len(c: u8) -> u8 {
    (c & 3) + ((c >> 2) & 3) + ((c >> 4) & 3) + (c >> 6) + 4
}

const fn make_lengths() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut c = 0;
    while c < 256 {
        t[c] = group_len(c as u8);
        c += 1;
    }
    t
}

/// Decode shuffle: output byte `4i + j` takes input byte `off_i + j` for
/// `j < len_i`, else index 0xFF (which `tbl` turns into 0).
const fn make_decode_shuffle() -> [[u8; 16]; 256] {
    let mut t = [[0xFFu8; 16]; 256];
    let mut c = 0;
    while c < 256 {
        let mut off = 0u8;
        let mut i = 0;
        while i < 4 {
            let len = ((c >> (2 * i)) & 3) as u8 + 1;
            let mut j = 0;
            while j < len {
                t[c][4 * i + j as usize] = off + j;
                j += 1;
            }
            off += len;
            i += 1;
        }
        c += 1;
    }
    t
}

/// Encode shuffle: packs the low `len_i` bytes of each lane consecutively.
const fn make_encode_shuffle() -> [[u8; 16]; 256] {
    let mut t = [[0xFFu8; 16]; 256];
    let mut c = 0;
    while c < 256 {
        let mut off = 0usize;
        let mut i = 0;
        while i < 4 {
            let len = ((c >> (2 * i)) & 3) + 1;
            let mut j = 0;
            while j < len {
                t[c][off + j] = (4 * i + j) as u8;
                j += 1;
            }
            off += len;
            i += 1;
        }
        c += 1;
    }
    t
}

/// Data bytes per control byte.
pub static LENGTHS: [u8; 256] = make_lengths();
/// `tbl` masks expanding a group's packed bytes to four `u32` lanes.
pub static DECODE_SHUFFLE: [[u8; 16]; 256] = make_decode_shuffle();
/// `tbl` masks packing four `u32` lanes into their significant bytes.
pub static ENCODE_SHUFFLE: [[u8; 16]; 256] = make_encode_shuffle();

/// 2-bit code of `v`: byte length minus one.
#[inline]
fn code(v: u32) -> u8 {
    // 0 for v < 2^8, 1 for < 2^16, 2 for < 2^24, 3 otherwise.
    (u8::from(v > 0xFF) + u8::from(v > 0xFFFF)) + u8::from(v > 0xFF_FFFF)
}

/// Upper bound of the encoded size of `n` values.
pub fn max_encoded_len(n: usize) -> usize {
    n.div_ceil(4) + 4 * n
}

/// Exact encoded size of `values` in the plain variant.
pub fn encoded_len(values: &[u32]) -> usize {
    values.len().div_ceil(4) + values.iter().map(|&v| usize::from(code(v)) + 1).sum::<usize>()
}

/// Scalar encoder: appends `values` (deltas against the running previous
/// value when `DELTA`, starting from `prev`) to `out`. Returns the last value.
pub(crate) fn encode_scalar_into<const DELTA: bool>(values: &[u32], mut prev: u32, out: &mut Vec<u8>) -> u32 {
    let ctrl_start = out.len();
    let ctrl_len = values.len().div_ceil(4);
    out.resize(ctrl_start + ctrl_len, 0);
    for (i, &v) in values.iter().enumerate() {
        let x = if DELTA { v.wrapping_sub(prev) } else { v };
        prev = v;
        let k = code(x);
        out[ctrl_start + i / 4] |= k << (2 * (i % 4));
        out.extend_from_slice(&x.to_le_bytes()[..usize::from(k) + 1]);
    }
    prev
}

/// Scalar decoder of `out.len()` values from the stream starting at `data`
/// (control bytes first). Returns `(bytes consumed, last value)`. Panics if
/// `data` is too short.
pub(crate) fn decode_scalar_from<const DELTA: bool>(data: &[u8], out: &mut [u32], prev: u32) -> (usize, u32) {
    let ctrl_len = out.len().div_ceil(4);
    let (ctrl, body) = data.split_at(ctrl_len);
    let (dp, last) = decode_groups_scalar::<DELTA>(ctrl, body, 0, out, prev);
    (ctrl_len + dp, last)
}

/// Decodes `out.len()` values whose control bytes are `ctrl` (from group 0)
/// and data starts at `body[dp..]`. Returns `(data end, last value)`.
pub(crate) fn decode_groups_scalar<const DELTA: bool>(
    ctrl: &[u8],
    body: &[u8],
    mut dp: usize,
    out: &mut [u32],
    mut prev: u32,
) -> (usize, u32) {
    for (i, o) in out.iter_mut().enumerate() {
        let len = usize::from((ctrl[i / 4] >> (2 * (i % 4))) & 3) + 1;
        let x = if let Some(w) = body.get(dp..dp + 4) {
            // Whole-word load, masked to the value's bytes.
            u32::from_le_bytes(w.try_into().unwrap()) & (u32::MAX >> (32 - 8 * len))
        } else {
            let mut b = [0u8; 4];
            b[..len].copy_from_slice(&body[dp..dp + len]);
            u32::from_le_bytes(b)
        };
        dp += len;
        prev = if DELTA { prev.wrapping_add(x) } else { x };
        *o = prev;
    }
    (dp, prev)
}

/// Baseline scalar encoder.
pub fn encode_scalar(values: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(max_encoded_len(values.len()));
    encode_scalar_into::<false>(values, 0, &mut out);
    out
}

/// Baseline scalar decoder; returns the bytes consumed.
pub fn decode_scalar(data: &[u8], out: &mut [u32]) -> usize {
    decode_scalar_from::<false>(data, out, 0).0
}

/// Baseline scalar delta encoder (`v[-1] = prev`).
pub fn encode_delta_scalar(values: &[u32], prev: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(max_encoded_len(values.len()));
    encode_scalar_into::<true>(values, prev, &mut out);
    out
}

/// Baseline scalar delta decoder; returns the bytes consumed.
pub fn decode_delta_scalar(data: &[u8], out: &mut [u32], prev: u32) -> usize {
    decode_scalar_from::<true>(data, out, prev).0
}

/// Appends the encoding of `values` to `out`; returns the last value.
pub(crate) fn encode_into<const DELTA: bool>(values: &[u32], prev: u32, out: &mut Vec<u8>) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        neon::encode_into::<DELTA>(values, prev, out)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        encode_scalar_into::<DELTA>(values, prev, out)
    }
}

/// Decodes `out.len()` values from `data`; returns `(consumed, last)`.
pub(crate) fn decode_from<const DELTA: bool>(data: &[u8], out: &mut [u32], prev: u32) -> (usize, u32) {
    #[cfg(target_arch = "aarch64")]
    {
        neon::decode_from::<DELTA>(data, out, prev)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let ctrl_len = out.len().div_ceil(4);
        let (ctrl, body) = data.split_at(ctrl_len);
        let (dp, last) = decode_groups::<DELTA>(ctrl, body, 0, out, prev);
        (ctrl_len + dp, last)
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn decode_groups<const DELTA: bool>(
    ctrl: &[u8], body: &[u8], dp: usize, out: &mut [u32], prev: u32,
) -> (usize, u32) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected and the decoder checks every load.
        return unsafe { avx2::decode_groups::<DELTA>(ctrl, body, dp, out, prev) };
    }
    decode_groups_scalar::<DELTA>(ctrl, body, dp, out, prev)
}

/// Encodes `values` (fastest variant for the target).
pub fn encode(values: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(max_encoded_len(values.len()));
    encode_into::<false>(values, 0, &mut out);
    out
}

/// Decodes `out.len()` values from `data`; returns the bytes consumed.
/// Panics if `data` is shorter than the encoding.
pub fn decode(data: &[u8], out: &mut [u32]) -> usize {
    decode_from::<false>(data, out, 0).0
}

/// Delta-encodes `values` against `prev` (wrapping), fastest variant.
pub fn encode_delta(values: &[u32], prev: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(max_encoded_len(values.len()));
    encode_into::<true>(values, prev, &mut out);
    out
}

/// Decodes a delta stream (prefix sum fused into the decode); returns the
/// bytes consumed.
pub fn decode_delta(data: &[u8], out: &mut [u32], prev: u32) -> usize {
    decode_from::<true>(data, out, prev).0
}
