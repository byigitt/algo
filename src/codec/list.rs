//! Blocked StreamVByte list with a skip index, decoded block by block into a
//! stack buffer and handed to a consumer.

use super::{BLOCK, LENGTHS, encode_into};

/// Control bytes per full block.
const CTRL_PER_BLOCK: usize = BLOCK / 4;
/// Zero bytes after the data so whole-group loads never leave the buffer.
const PAD: usize = 16;

/// A StreamVByte-compressed `u32` sequence (plain or delta) with one skip
/// entry per [`BLOCK`] values: the block's last value (the delta base of the
/// next block and the key for successor search) and the byte offset of its
/// data. [`SvbList::stream`] is the plain Lemire-format stream; the index
/// adds 8 bytes per 256 values (0.03 B/int).
#[derive(Clone, Debug)]
pub struct SvbList {
    n: usize,
    delta: bool,
    sorted: bool,
    ctrl_len: usize,
    /// Control bytes, data bytes, `PAD` zero bytes.
    buf: Vec<u8>,
    last: Vec<u32>,
    off: Vec<u32>,
}

impl SvbList {
    /// Plain encoding of `values`.
    pub fn new(values: &[u32]) -> Self {
        Self::build::<false>(values)
    }

    /// Delta encoding of `values` (wrapping differences, base 0): small on
    /// sorted posting lists, exact for any sequence.
    pub fn new_delta(values: &[u32]) -> Self {
        Self::build::<true>(values)
    }

    fn build<const DELTA: bool>(values: &[u32]) -> Self {
        let n = values.len();
        let ctrl_len = n.div_ceil(4);
        let mut buf = Vec::with_capacity(ctrl_len + 4 * n + PAD);
        encode_into::<DELTA>(values, 0, &mut buf);
        let data_len = buf.len() - ctrl_len;
        assert!(u32::try_from(data_len).is_ok(), "data exceeds 4 GiB");
        buf.resize(buf.len() + PAD, 0);
        buf.shrink_to_fit();
        let blocks = n.div_ceil(BLOCK);
        let mut last = Vec::with_capacity(blocks);
        let mut off = Vec::with_capacity(blocks);
        let mut dp = 0u32;
        for (b, chunk) in buf[..ctrl_len].chunks(CTRL_PER_BLOCK).enumerate() {
            off.push(dp);
            dp += chunk.iter().map(|&c| u32::from(LENGTHS[usize::from(c)])).sum::<u32>();
            last.push(values[((b + 1) * BLOCK).min(n) - 1]);
        }
        // A final partial group counts phantom 1-byte lanes; they are never
        // used as an offset.
        Self { n, delta: DELTA, sorted: values.is_sorted(), ctrl_len, buf, last, off }
    }

    /// Number of values.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether the list is empty.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Whether values are stored as differences.
    pub fn is_delta(&self) -> bool {
        self.delta
    }

    /// Whether the values are non-decreasing (required by [`Self::successor`]
    /// and the intersections).
    pub fn is_sorted(&self) -> bool {
        self.sorted
    }

    /// The Lemire-format stream (control bytes, then data), without padding.
    pub fn stream(&self) -> &[u8] {
        &self.buf[..self.buf.len() - PAD]
    }

    /// Heap bytes held: stream, padding and skip index.
    pub fn heap_bytes(&self) -> usize {
        self.buf.capacity() + 4 * (self.last.capacity() + self.off.capacity())
    }

    /// Number of skip blocks.
    pub fn blocks(&self) -> usize {
        self.last.len()
    }

    /// Last value of each block (the skip keys).
    pub fn block_lasts(&self) -> &[u32] {
        &self.last
    }

    #[inline]
    fn count(&self, b: usize) -> usize {
        (self.n - b * BLOCK).min(BLOCK)
    }

    #[inline]
    fn base(&self, b: usize) -> u32 {
        if b == 0 { 0 } else { self.last[b - 1] }
    }

    /// Control and data pointers of block `b < blocks()`. The control bytes
    /// are `buf[64b..]`; the data starts at `ctrl_len + off[b]` and every
    /// group start inside it is followed by at least 16 bytes of later data
    /// or `PAD`, as the kernels require.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn ptrs(&self, b: usize) -> (*const u8, *const u8) {
        let p = self.buf.as_ptr();
        let off = b * CTRL_PER_BLOCK;
        let data = self.ctrl_len + self.off[b] as usize;
        assert!(off < self.ctrl_len && data < self.buf.len());
        // SAFETY: both offsets were just checked to be inside `buf`.
        unsafe { (p.add(off), p.add(data)) }
    }

    /// Decodes block `b` into `buf`; returns its values.
    #[inline]
    fn block<'a>(&self, b: usize, buf: &'a mut [u32; BLOCK]) -> &'a [u32] {
        let count = self.count(b);
        let base = self.base(b);
        #[cfg(target_arch = "aarch64")]
        {
            let (ctrl, data) = self.ptrs(b);
            // SAFETY: see `ptrs`; `buf` holds a whole block. Full blocks get
            // a constant group count so the kernel loop is fully unrolled.
            unsafe {
                match (self.delta, count == BLOCK) {
                    (true, true) => super::neon::decode_block::<true>(ctrl, data, BLOCK / 4, base, buf),
                    (false, true) => super::neon::decode_block::<false>(ctrl, data, BLOCK / 4, base, buf),
                    (true, false) => super::neon::decode_block::<true>(ctrl, data, count.div_ceil(4), base, buf),
                    (false, false) => super::neon::decode_block::<false>(ctrl, data, count.div_ceil(4), base, buf),
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let ctrl = &self.buf[b * CTRL_PER_BLOCK..self.ctrl_len];
            let body = &self.buf[self.ctrl_len..];
            let (out, dp) = (&mut buf[..count], self.off[b] as usize);
            if self.delta {
                super::decode_groups_scalar::<true>(ctrl, body, dp, out, base);
            } else {
                super::decode_groups_scalar::<false>(ctrl, body, dp, out, base);
            }
        }
        &buf[..count]
    }

    /// Calls `f` with each block of decoded values, in order. Uses a 1 KiB
    /// stack buffer; no full-size array is ever allocated.
    pub fn for_each_block(&self, mut f: impl FnMut(&[u32])) {
        let mut buf = [0u32; BLOCK];
        for b in 0..self.blocks() {
            f(self.block(b, &mut buf));
        }
    }

    /// [`Self::for_each_block`] decoding two consecutive full blocks in one
    /// interleaved loop (independent pointer chains thanks to the skip index).
    pub fn for_each_block_x2(&self, mut f: impl FnMut(&[u32])) {
        let mut b = 0;
        #[cfg(target_arch = "aarch64")]
        {
            let (mut x, mut y) = ([0u32; BLOCK], [0u32; BLOCK]);
            let full = self.n / BLOCK;
            while b + 2 <= full {
                let (ca, da) = self.ptrs(b);
                let (cb, db) = self.ptrs(b + 1);
                let (pa, pb) = (self.base(b), self.base(b + 1));
                // SAFETY: see `ptrs`; blocks `b` and `b + 1` are full.
                unsafe {
                    if self.delta {
                        super::neon::decode_block2::<true>((ca, da, pa, &mut x), (cb, db, pb, &mut y));
                    } else {
                        super::neon::decode_block2::<false>((ca, da, pa, &mut x), (cb, db, pb, &mut y));
                    }
                }
                f(&x);
                f(&y);
                b += 2;
            }
        }
        let mut buf = [0u32; BLOCK];
        while b < self.blocks() {
            f(self.block(b, &mut buf));
            b += 1;
        }
    }

    /// Decodes everything into `out` (`out.len() == self.len()`).
    pub fn decode_into(&self, out: &mut [u32]) {
        assert_eq!(out.len(), self.n, "out length must equal list length");
        if self.delta {
            super::decode_from::<true>(self.stream(), out, 0);
        } else {
            super::decode_from::<false>(self.stream(), out, 0);
        }
    }

    /// Decodes everything into a new `Vec`.
    pub fn to_vec(&self) -> Vec<u32> {
        let mut v = vec![0; self.n];
        self.decode_into(&mut v);
        v
    }

    /// Sum of all values as `u64`, decoded in registers (no buffer at all),
    /// two consecutive full blocks interleaved per loop.
    pub fn sum(&self) -> u64 {
        #[cfg(target_arch = "aarch64")]
        {
            let mut s = 0u64;
            let mut b = 0;
            let full = self.n / BLOCK;
            while b + 2 <= full {
                let (ca, da) = self.ptrs(b);
                let (cb, db) = self.ptrs(b + 1);
                let (pa, pb) = (self.base(b), self.base(b + 1));
                // SAFETY: see `ptrs`; blocks `b` and `b + 1` are full.
                s += unsafe {
                    if self.delta {
                        super::neon::sum_block2::<true>((ca, da, pa), (cb, db, pb))
                    } else {
                        super::neon::sum_block2::<false>((ca, da, pa), (cb, db, pb))
                    }
                };
                b += 2;
            }
            while b < self.blocks() {
                let (ctrl, data) = self.ptrs(b);
                // SAFETY: see `ptrs`.
                s += unsafe {
                    if self.delta {
                        super::neon::sum_block::<true>(ctrl, data, self.count(b), self.base(b))
                    } else {
                        super::neon::sum_block::<false>(ctrl, data, self.count(b), self.base(b))
                    }
                };
                b += 1;
            }
            s
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut s = 0u64;
            self.for_each_block(|v| s += v.iter().map(|&x| u64::from(x)).sum::<u64>());
            s
        }
    }

    /// First value `>= x`, or `None`. Binary search over the skip keys, then
    /// decodes only the groups of one block up to the answer. Panics if the
    /// list is not sorted.
    pub fn successor(&self, x: u32) -> Option<u32> {
        assert!(self.sorted, "successor needs a sorted list");
        let b = self.last.partition_point(|&l| l < x);
        if b == self.blocks() {
            return None;
        }
        Some(self.successor_in(b, x))
    }

    /// Whether `x` is in the (sorted) list.
    pub fn contains(&self, x: u32) -> bool {
        self.successor(x) == Some(x)
    }

    /// First value `>= x` in block `b`, which must contain one.
    #[inline]
    fn successor_in(&self, b: usize, x: u32) -> u32 {
        #[cfg(target_arch = "aarch64")]
        {
            let (ctrl, data) = self.ptrs(b);
            // SAFETY: see `ptrs`; `last[b] >= x` guarantees an answer among
            // the block's real values.
            unsafe {
                if self.delta {
                    super::neon::successor_block::<true>(ctrl, data, self.count(b), self.base(b), x)
                } else {
                    super::neon::successor_block::<false>(ctrl, data, self.count(b), self.base(b), x)
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut buf = [0u32; BLOCK];
            let v = self.block(b, &mut buf);
            v[v.partition_point(|&y| y < x)]
        }
    }

    /// `|self ∩ other|` for a strictly increasing list and slice. Skips whole
    /// blocks through the index and only decodes blocks that can match.
    pub fn intersect_count(&self, other: &[u32]) -> usize {
        let mut k = 0;
        self.intersect_blocks(other, |blk, o| k += crate::sets::intersect_count(blk, o));
        k
    }

    /// `self ∩ other` into `out`; returns the count. Needs
    /// `out.len() >= min(self.len(), other.len())`.
    pub fn intersect(&self, other: &[u32], out: &mut [u32]) -> usize {
        assert!(out.len() >= self.n.min(other.len()), "out shorter than min(a, b)");
        let mut w = 0;
        self.intersect_blocks(other, |blk, o| w += crate::sets::intersect(blk, o, &mut out[w..]));
        w
    }

    /// Drives the intersection: for each run of blocks that can match, calls
    /// `pair(decoded blocks, probes of other inside their value range)`.
    /// Blocks with no probe are skipped by galloping over the skip keys; when
    /// a block holds many probes, up to [`GANG`] consecutive blocks are
    /// decoded into one 8 KiB buffer so `sets::intersect` runs on longer
    /// inputs (fewer calls and setup).
    #[inline]
    fn intersect_blocks(&self, other: &[u32], mut pair: impl FnMut(&[u32], &[u32])) {
        assert!(self.sorted, "intersection needs a sorted list");
        if self.n == 0 {
            return;
        }
        let mut buf = [0u32; GANG * BLOCK];
        let (mut b, mut j) = (0, 0);
        let nb = self.blocks();
        let probes_end = |j: usize, hi: u32| if hi == u32::MAX { other.len() } else { crate::sets::gallop(other, j, hi + 1) };
        while j < other.len() {
            let y = other[j];
            if self.last[b] < y {
                b = crate::sets::gallop(&self.last, b, y);
                if b == nb {
                    break;
                }
            }
            let mut k = probes_end(j, self.last[b]);
            let mut e = b + 1;
            let mut len = self.block(b, (&mut buf[..BLOCK]).try_into().unwrap()).len();
            if k - j >= GANG_MIN_PROBES {
                e = (b + GANG).min(nb);
                for (i, bb) in (b + 1..e).enumerate() {
                    let dst = &mut buf[(i + 1) * BLOCK..(i + 2) * BLOCK];
                    len += self.block(bb, dst.try_into().unwrap()).len();
                }
                k = probes_end(k, self.last[e - 1]);
            }
            pair(&buf[..len], &other[j..k]);
            j = k;
            b = e;
            if b == nb {
                break;
            }
        }
    }
}

/// Blocks decoded together by dense intersections.
const GANG: usize = 8;
/// Probes in one block from which intersection decodes a gang of blocks.
const GANG_MIN_PROBES: usize = BLOCK / 8;
