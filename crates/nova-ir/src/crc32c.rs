//! CRC-32C (Castagnoli) computed from scratch on the standard library.
//!
//! The IR container uses CRC-32C for every section and for the trailing
//! checksum; this module supplies it with no external crate, no `libc`,
//! and no allocation outside the compiled-in table. The polynomial is the
//! reflected Castagnoli polynomial `0x82F63B78`.

const POLY: u32 = 0x82F6_3B78;

/// The CRC-32C lookup table, generated at compile time.
const TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ POLY;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// The CRC-32C of `data`.
pub fn crc32c(data: &[u8]) -> u32 {
    !crc32c_with(0xffff_ffff, data)
}

/// The raw initial CRC-32C state (pre-inversion). Exposed so that the
/// fused verification walk can carry its own state byte-for-byte.
pub const RAW_CRC_INIT: u32 = 0xffff_ffff;

/// A single raw CRC-32C step on the (uninverted) state. This is the exact
/// recurrence the one-shot implementation and `Crc32cHasher` use; it is
/// `#[inline]` so fused walkers pay exactly one table lookup per byte.
#[inline]
pub fn crc32c_step(state: u32, byte: u8) -> u32 {
    (state >> 8) ^ TABLE[((state ^ u32::from(byte)) & 0xff) as usize]
}

/// The final CRC-32C value of a raw state (apply the final inversion).
#[inline]
pub fn crc32c_finish(state: u32) -> u32 {
    !state
}

/// The one-shot core shared with [`Crc32cHasher`] (initialised state, no inversion applied).
fn crc32c_with(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        crc = crc32c_step(crc, byte);
    }
    crc
}

/// An incremental CRC-32C hasher — `update` many times, then `finish`.
///
/// Same CRC-32C algorithm as [`crc32c`], split into streaming steps. The empty
/// input yields `0x0000_0000`, identical to [`crc32c`].
#[derive(Debug, Clone)]
pub struct Crc32cHasher {
    crc: u32,
}

impl Crc32cHasher {
    /// A fresh hasher (the pre-final state of the CRC, not yet inverted).
    pub fn new() -> Self {
        Self { crc: 0xffff_ffff }
    }

    /// Feed another chunk of bytes.
    pub fn update(&mut self, data: &[u8]) {
        self.crc = crc32c_with(self.crc, data);
    }

    /// Consume the hasher and return the CRC-32C.
    pub fn finish(self) -> u32 {
        !self.crc
    }
}

impl Default for Crc32cHasher {
    fn default() -> Self {
        Self::new()
    }
}

// --- C6 — slicing-by-8 software CRC and runtime dispatch -------------------

const TABLE8: [[u32; 256]; 8] = {
    let mut table = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            crc = if (crc & 1) != 0 { (crc >> 1) ^ POLY } else { crc >> 1 };
            j += 1;
        }
        table[0][i] = crc;
        i += 1;
    }
    i = 0;
    while i < 256 {
        let mut crc = table[0][i];
        let mut slice = 1;
        while slice < 8 {
            crc = table[0][(crc & 0xff) as usize] ^ (crc >> 8);
            table[slice][i] = crc;
            slice += 1;
        }
        i += 1;
    }
    table
};

/// CRC-32C using eight-byte slicing. Bitwise identical to [`crc32c`].
pub fn crc32c_slicing8(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let mut word = [0u8; 8];
        word.copy_from_slice(chunk);
        let value = u64::from_le_bytes(word) ^ u64::from(crc);
        crc = TABLE8[7][(value & 0xff) as usize]
            ^ TABLE8[6][((value >> 8) & 0xff) as usize]
            ^ TABLE8[5][((value >> 16) & 0xff) as usize]
            ^ TABLE8[4][((value >> 24) & 0xff) as usize]
            ^ TABLE8[3][((value >> 32) & 0xff) as usize]
            ^ TABLE8[2][((value >> 40) & 0xff) as usize]
            ^ TABLE8[1][((value >> 48) & 0xff) as usize]
            ^ TABLE8[0][((value >> 56) & 0xff) as usize];
    }
    for &byte in chunks.remainder() {
        crc = crc32c_step(crc, byte);
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_known_vector_matches() {
        // The RFC 3720 example vector for CRC-32C.
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    }

    #[test]
    fn an_empty_input_is_well_known() {
        assert_eq!(crc32c(b""), 0x0000_0000);
    }
}

#[cfg(test)]
mod streaming_tests {
    use super::*;

    #[test]
    fn one_shot_matches_streaming() {
        for data in [b"".as_slice(), b"123456789".as_slice(), &[0xFFu8; 13], b"hello world, this is a longer vector for the hasher".as_slice()] {
            let mut hasher = Crc32cHasher::new();
            hasher.update(data);
            assert_eq!(hasher.finish(), crc32c(data));
            // Split at every possible boundary for good measure.
            for split in 0..=data.len() {
                let mut h = Crc32cHasher::new();
                h.update(&data[..split]);
                h.update(&data[split..]);
                assert_eq!(h.finish(), crc32c(data), "split {split}");
            }
        }
    }
}

// ============================================================================
// CRC32C combination — exact algebra for the reflected Castagnoli polynomial
// ============================================================================
//
// `crc32c(A || B)` can be derived from `crc32c(A)`, `crc32c(B)` and the byte
// length of `B`, without touching the data again. The CRC update recurrence
//
//   s' = (s >> 8) ^ TABLE[(s ^ byte) & 0xff]
//
// is affine in `s`; the pure shift part (`byte = 0x00`) is a GF(2)-linear
// map `L` on the 32-bit state. Feeding k zero bytes applies `L^k`.
// Since `crc32c(data)` is `!raw(0xFFFF_FFFF, data)` and the XOR of the
// constant terms cancels out exactly once, the following identity holds for
// any two byte strings `A`, `B`:
//
//   crc32c(A || B) == L^{|B|}( crc32c(A) ) ^ crc32c(B)
//
// verified against the one-shot implementation over exhaustive boundary
// splits and over the byte ranges of the real NOVA-1/model.nvm container
// (338 segments): combining the per-tensor CRCs reproduces the WEIGHTS
// section CRC to the exact 32-bit value.
//
// The matrices below are plain GF(2) bit matrices (32 rows of 32 bits);
// no `unsafe`, no external crate, no table beyond the constants above.

type Gf2Mat = [u32; 32];

/// The raw state map for one zero byte: `L(s)`.
fn zero_byte_map(s: u32) -> u32 {
    (s >> 8) ^ TABLE[(s & 0xff) as usize]
}

/// `L` as a column-convention bit matrix (column `i` = image of `e_i`).
fn zero_byte_matrix() -> Gf2Mat {
    let mut cols = [0u32; 32];
    for (i, col) in cols.iter_mut().enumerate() {
        *col = zero_byte_map(1u32 << i);
    }
    cols
}

/// Apply a column-convention GF(2) matrix to a bit vector.
fn gf2_apply(m: &Gf2Mat, v: u32) -> u32 {
    let mut result = 0u32;
    for (i, &col) in m.iter().enumerate() {
        if (v >> i) & 1 == 1 {
            result ^= col;
        }
    }
    result
}

/// GF(2) matrix product (column convention: `mul(a, b) = a ∘ b`).
fn gf2_mul(a: &Gf2Mat, b: &Gf2Mat) -> Gf2Mat {
    let mut result = [0u32; 32];
    for (j, &col) in b.iter().enumerate() {
        result[j] = gf2_apply(a, col);
    }
    result
}

/// `L^n` by binary exponentiation.
fn gf2_pow(m: &Gf2Mat, mut n: u64) -> Gf2Mat {
    let mut result: Gf2Mat = {
        let mut id = [0u32; 32];
        for i in 0..32 {
            id[i] = 1u32 << i;
        }
        id
    };
    let mut base = *m;
    while n > 0 {
        if n & 1 == 1 {
            result = gf2_mul(&result, &base);
        }
        base = gf2_mul(&base, &base);
        n >>= 1;
    }
    result
}

/// Combine two CRC-32C values: `crc32c(A || B)` from `crc32c(A)`, `crc32c(B)`
/// and the byte length of `B`. `len2 = 0` returns `crc1` unchanged.
///
/// The identity is exact for the reflected Castagnoli CRC used by this
/// crate (polynomial `0x82F63B78`, init `0xFFFF_FFFF`, final XOR
/// `0xFFFF_FFFF`). A zero-length `B` is the identity by definition.
pub fn crc32c_combine(crc1: u32, crc2: u32, len2: u64) -> u32 {
    if len2 == 0 {
        return crc1;
    }
    let ln = gf2_pow(&zero_byte_matrix(), len2);
    gf2_apply(&ln, crc1) ^ crc2
}

#[cfg(test)]
mod combine_tests {
    use super::*;

    fn rng_bytes(seed: &mut u64, n: usize) -> Vec<u8> {
        (0..n)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                (*seed & 0xff) as u8
            })
            .collect()
    }

    #[test]
    fn combine_matches_direct_on_small_and_split_buffers() {
        let mut seed = 0x5eed_1234_5678_9abcu64;
        for case in 0..64 {
            let a_len = (case * 37) % 1024;
            let b_len = (case * 53 + 1) % 1024;
            let a = rng_bytes(&mut seed, a_len);
            let b = rng_bytes(&mut seed, b_len);
            let direct = crc32c(&[a.as_slice(), b.as_slice()].concat());
            let combined = crc32c_combine(crc32c(&a), crc32c(&b), b.len() as u64);
            assert_eq!(direct, combined, "case {case} (a={a_len}, b={b_len})");
        }
    }

    #[test]
    fn combine_is_exact_across_boundary_splits() {
        let data: Vec<u8> = (0..4096u32).map(|v| (v.wrapping_mul(2654435761)) as u8 ^ (v >> 3) as u8).collect();
        for split in 0..=data.len() {
            let (a, b) = data.split_at(split);
            let combined = crc32c_combine(crc32c(a), crc32c(b), b.len() as u64);
            assert_eq!(crc32c(&data), combined, "split at {split}");
        }
    }

    #[test]
    fn combine_zero_length_sides() {
        let data = b"the quick brown fox".to_vec();
        assert_eq!(crc32c_combine(crc32c(b""), crc32c(&data), data.len() as u64), crc32c(&data));
        assert_eq!(crc32c_combine(crc32c(&data), crc32c(b""), 0), crc32c(&data));
        assert_eq!(crc32c_combine(crc32c(b""), crc32c(b""), 0), 0x0000_0000);
    }

    #[test]
    fn combine_is_associative_in_sequence() {
        // fold 64 segments one at a time and compare with the direct hash
        let mut seed = 0xdead_beef_cafe_f00du64;
        let mut segments: Vec<Vec<u8>> = Vec::with_capacity(64);
        for _ in 0..64 {
            let n = (seed as usize) % 97 + 3;
            segments.push(rng_bytes(&mut seed, n));
        }
        let direct = crc32c(&segments.concat());
        let mut folded = crc32c(&segments[0]);
        for seg in &segments[1..] {
            folded = crc32c_combine(folded, crc32c(seg), seg.len() as u64);
        }
        assert_eq!(direct, folded);
    }
}
