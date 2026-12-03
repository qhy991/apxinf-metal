//! Lossless 12-bit packing of dense BF16 matrices (v2 coalesced SoA Block-128).
//!
//! A BF16 value is `sign:1 | exponent:8 | mantissa:7`. Every 128-element
//! horizontal block (`BLOCK_ELEMS = 128`, matching one 32-lane simdgroup
//! reading 4 weights/lane) has its own 8-bit `blk_base = max(max_exp - 15, 0)`.
//! On real Inkling-2-Mini dense weights, >99.3% of 128-element blocks fit
//! within a 16-exponent band:
//! - `sm_plane`: `[rows, cols]` U8 — sign (bit 7) + mantissa (bits 6..0).
//!   Each lane reads 1 aligned `uint32_t` (128 B/simdgroup = 1 exact L2 cache line).
//! - `exp_plane`: `[rows, cols / 2]` U8 — 4-bit exponent offset `e - lo`,
//!   packed two per byte. Each lane reads 1 aligned `uint16_t` (64 B/simdgroup).
//! - `blk_base`: `[rows, n_blocks]` U8 — `lo` (`0..=239`), or `0xFF` for an
//!   escaped block (<0.7% of blocks). Uniform across all 32 lanes in a simdgroup.
//! - `esc_idx`: `[rows, n_blocks]` I32 — index into `esc_blocks` (or -1).
//! - `esc_blocks`: `[max(escape_blocks, 1), 128]` BF16 — verbatim BF16 bits.
//!
//! Decoding reproduces the original BF16 bits exactly.

/// Elements per exponent-base block (matches 32 lanes × 4 weights/lane).
pub const BLOCK_ELEMS: usize = 128;
/// Format tag stored in every header.
pub const DENSE12_VERSION: u32 = 2;

/// Self-describing header of a packed `[rows, cols]` matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dense12Header {
    pub version: u32,
    pub rows: usize,
    pub cols: usize,
    /// Number of `BLOCK_ELEMS`-wide blocks per row (`cols.div_ceil(BLOCK_ELEMS)`).
    pub n_blocks: usize,
    /// Number of 128-element blocks kept as raw BF16.
    pub escape_blocks: usize,
    /// Number of rows containing at least one escaped block (telemetry).
    pub escape_rows: usize,
}

/// Host-side packed matrix (v2 SoA Block-128).
#[derive(Clone, Debug)]
pub struct Dense12Host {
    pub header: Dense12Header,
    /// `[rows, cols]` sign + mantissa bytes; zero for escaped blocks.
    pub sm_plane: Vec<u8>,
    /// `[rows, cols / 2]` packed 4-bit exponent offsets; zero for escaped blocks.
    pub exp_plane: Vec<u8>,
    /// `[rows, n_blocks]` per-block `lo` (`0..=239`) or `0xFF` if escaped.
    pub blk_base: Vec<u8>,
    /// `[rows, n_blocks]` index into `esc_blocks`, or -1 for a coded block.
    pub esc_idx: Vec<i32>,
    /// `[escape_blocks, BLOCK_ELEMS]` raw BF16 bits (zero-padded on partial tail blocks).
    pub esc_blocks: Vec<u16>,
}

fn exponent(bits: u16) -> u32 {
    u32::from((bits >> 7) & 0xFF)
}

/// Packs row-major BF16 bits `[rows, cols]`. Returns `None` when `cols` is not a multiple of 4.
pub fn pack(bits: &[u16], rows: usize, cols: usize) -> Option<Dense12Host> {
    if cols == 0 || cols % 4 != 0 || bits.len() != rows * cols {
        return None;
    }
    let n_blocks = cols.div_ceil(BLOCK_ELEMS);
    let half_cols = cols / 2;
    let mut sm_plane = vec![0u8; rows * cols];
    let mut exp_plane = vec![0u8; rows * half_cols];
    let mut blk_base = vec![0u8; rows * n_blocks];
    let mut esc_idx = vec![-1i32; rows * n_blocks];
    let mut esc_blocks: Vec<u16> = Vec::new();
    let mut escape_rows = 0usize;

    for r in 0..rows {
        let row = &bits[r * cols..(r + 1) * cols];
        let sm_row = &mut sm_plane[r * cols..(r + 1) * cols];
        let exp_row = &mut exp_plane[r * half_cols..(r + 1) * half_cols];
        let mut row_had_escape = false;

        for blk in 0..n_blocks {
            let c0 = blk * BLOCK_ELEMS;
            let c1 = (c0 + BLOCK_ELEMS).min(cols);
            let slice = &row[c0..c1];
            let max_e = slice.iter().map(|&b| exponent(b)).max().unwrap_or(0);
            let lo = max_e.saturating_sub(15);
            let escape = max_e == 0xFF || slice.iter().any(|&b| exponent(b) < lo);
            let bidx = r * n_blocks + blk;
            if escape {
                row_had_escape = true;
                blk_base[bidx] = 0xFF;
                esc_idx[bidx] = (esc_blocks.len() / BLOCK_ELEMS) as i32;
                esc_blocks.extend_from_slice(slice);
                if c1 - c0 < BLOCK_ELEMS {
                    esc_blocks.resize(esc_blocks.len() + (BLOCK_ELEMS - (c1 - c0)), 0);
                }
                continue;
            }
            debug_assert!(lo <= 0xEF);
            blk_base[bidx] = lo as u8;
            let mut c = c0;
            while c < c1 {
                let b0 = row[c];
                let b1 = row[c + 1];
                sm_row[c] = (((b0 >> 8) & 0x80) | (b0 & 0x7F)) as u8;
                sm_row[c + 1] = (((b1 >> 8) & 0x80) | (b1 & 0x7F)) as u8;
                let e0 = (exponent(b0) - lo) as u8;
                let e1 = (exponent(b1) - lo) as u8;
                exp_row[c >> 1] = e0 | (e1 << 4);
                c += 2;
            }
        }
        if row_had_escape {
            escape_rows += 1;
        }
    }

    let escape_blocks = esc_blocks.len() / BLOCK_ELEMS;
    Some(Dense12Host {
        header: Dense12Header {
            version: DENSE12_VERSION,
            rows,
            cols,
            n_blocks,
            escape_blocks,
            escape_rows,
        },
        sm_plane,
        exp_plane,
        blk_base,
        esc_idx,
        esc_blocks,
    })
}

impl Dense12Host {
    /// BF16 bits of element `(r, c)`, using the same decode as the Metal kernel.
    pub fn get(&self, r: usize, c: usize) -> u16 {
        let cols = self.header.cols;
        let nb = self.header.n_blocks;
        let blk = c / BLOCK_ELEMS;
        let bb = self.blk_base[r * nb + blk];
        if bb == 0xFF {
            let ei = self.esc_idx[r * nb + blk] as usize;
            return self.esc_blocks[ei * BLOCK_ELEMS + (c % BLOCK_ELEMS)];
        }
        let m = u32::from(self.sm_plane[r * cols + c]);
        let eb = self.exp_plane[r * (cols / 2) + (c >> 1)];
        let nib = u32::from(if (c & 1) == 0 { eb & 0x0F } else { eb >> 4 });
        (((m & 0x80) << 8) | (m & 0x7F) | ((u32::from(bb) + nib) << 7)) as u16
    }

    /// Decodes the whole matrix to row-major BF16 bits.
    pub fn unpack(&self) -> Vec<u16> {
        let (rows, cols) = (self.header.rows, self.header.cols);
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                out.push(self.get(r, c));
            }
        }
        out
    }
}

#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{Dense12Header, Dense12Host, BLOCK_ELEMS};
    use crate::{Array, MlxDType, Stream};
    use apxinf_core::{Error, Result};

    /// Device copy of a packed matrix, the input of the `*_gemv12` kernels.
    #[derive(Clone)]
    pub struct Dense12Weight {
        pub header: Dense12Header,
        /// U8 `[rows, cols]`.
        pub sm_plane: Array,
        /// U8 `[rows, cols / 2]`.
        pub exp_plane: Array,
        /// U8 `[rows, n_blocks]`.
        pub blk_base: Array,
        /// I32 `[rows, n_blocks]`.
        pub esc_idx: Array,
        /// BF16 `[max(escape_blocks, 1), BLOCK_ELEMS]`.
        pub esc_blocks: Array,
    }

    impl Dense12Weight {
        /// Packs a BF16 `[rows, cols]` matrix. Returns `Ok(None)` for shapes or dtypes the format does not cover.
        pub fn pack(stream: &Stream, w: &Array) -> Result<Option<Self>> {
            if w.dtype() != MlxDType::BF16 || w.shape().len() != 2 {
                return Ok(None);
            }
            let (rows, cols) = (w.shape()[0], w.shape()[1]);
            let bytes = w.contiguous()?.to_bytes()?;
            let bits: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|b| u16::from_ne_bytes([b[0], b[1]]))
                .collect();
            let Some(host) = super::pack(&bits, rows, cols) else {
                return Ok(None);
            };
            if host.unpack() != bits {
                return Err(Error::Other("dense12 pack does not round-trip".into()));
            }
            Self::upload(stream, &host).map(Some)
        }

        pub fn upload(stream: &Stream, host: &Dense12Host) -> Result<Self> {
            let h = host.header;
            let (esc_n, esc_bits) = if h.escape_blocks == 0 {
                (1, vec![0u16; BLOCK_ELEMS])
            } else {
                (h.escape_blocks, host.esc_blocks.clone())
            };
            let esc_bytes: Vec<u8> = esc_bits.iter().flat_map(|b| b.to_ne_bytes()).collect();
            let idx_bytes: Vec<u8> = host.esc_idx.iter().flat_map(|i| i.to_ne_bytes()).collect();
            Ok(Self {
                header: h,
                sm_plane: Array::from_u8(stream, &[h.rows, h.cols], &host.sm_plane)?,
                exp_plane: Array::from_u8(stream, &[h.rows, h.cols / 2], &host.exp_plane)?,
                blk_base: Array::from_u8(stream, &[h.rows, h.n_blocks], &host.blk_base)?,
                esc_idx: Array::from_bytes(
                    stream,
                    &[h.rows, h.n_blocks],
                    MlxDType::I32,
                    &idx_bytes,
                )?,
                esc_blocks: Array::from_bytes(
                    stream,
                    &[esc_n, BLOCK_ELEMS],
                    MlxDType::BF16,
                    &esc_bytes,
                )?,
            })
        }
    }
}

#[cfg(all(feature = "native", target_os = "macos", target_arch = "aarch64"))]
pub use device::Dense12Weight;

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
    }

    fn assert_roundtrip(bits: &[u16], rows: usize, cols: usize) -> Dense12Host {
        let p = pack(bits, rows, cols).expect("packable shape");
        assert_eq!(p.unpack(), bits);
        p
    }

    fn row_in_band(rng: &mut Lcg, cols: usize, lo: u32, span: u32) -> Vec<u16> {
        (0..cols)
            .map(|_| {
                let e = lo + rng.next() % (span + 1);
                let sm = rng.next();
                ((sm & 0x8000) | (e << 7) | (sm & 0x7F)) as u16
            })
            .collect()
    }

    #[test]
    fn every_exponent_band_round_trips_and_stays_coded() {
        let mut rng = Lcg(1);
        let cols = 256;
        for lo in 0..=(0xFE - 15) {
            let row = row_in_band(&mut rng, cols, lo, 15);
            let p = assert_roundtrip(&row, 1, cols);
            assert_eq!(p.header.escape_blocks, 0, "band starting at {lo}");
        }
    }

    #[test]
    fn full_scale_sweep_of_all_finite_bf16_values_round_trips() {
        let finite: Vec<u16> = (0u32..=0xFFFF)
            .map(|b| b as u16)
            .filter(|&b| exponent(b) != 0xFF)
            .collect();
        let cols = 256;
        let rows = finite.len() / cols;
        let p = assert_roundtrip(&finite[..rows * cols], rows, cols);
        assert!(p.header.escape_blocks < rows * p.header.n_blocks);
    }

    #[test]
    fn denormals_and_zeros_round_trip_in_low_rows() {
        let mut rng = Lcg(7);
        let cols = 128;
        let mut row = row_in_band(&mut rng, cols, 0, 15);
        row[0] = 0x0000;
        row[1] = 0x8000;
        row[2] = 0x0001;
        row[3] = 0x807F;
        let p = assert_roundtrip(&row, 1, cols);
        assert_eq!(p.header.escape_blocks, 0);
        assert_eq!(p.blk_base[0], 0);
    }

    #[test]
    fn wide_spread_and_non_finite_blocks_escape_and_round_trip() {
        let mut rng = Lcg(3);
        let cols = 16;
        let normal = row_in_band(&mut rng, cols, 120, 10);
        let mut zero_in_wide = row_in_band(&mut rng, cols, 110, 15);
        zero_in_wide[5] = 0x0000;
        let mut with_inf = normal.clone();
        with_inf[3] = 0x7F80;
        let mut with_nan = normal.clone();
        with_nan[9] = 0xFFC1;
        let mut spread16 = normal.clone();
        spread16[0] = (100 << 7) as u16;
        spread16[1] = (116 << 7) as u16;
        let bits: Vec<u16> = [normal, zero_in_wide, with_inf, with_nan, spread16].concat();
        let p = assert_roundtrip(&bits, 5, cols);
        assert_eq!(p.esc_idx, vec![-1, 0, 1, 2, 3]);
        assert_eq!(p.header.escape_blocks, 4);
    }

    #[test]
    fn single_escaped_block_does_not_escape_neighbor_block() {
        let mut rng = Lcg(9);
        let mut row = row_in_band(&mut rng, 256, 120, 10);
        row[200] = 0x0000;
        let p = assert_roundtrip(&row, 1, 256);
        assert_eq!(p.header.n_blocks, 2);
        assert_eq!(p.header.escape_blocks, 1);
        assert_eq!(p.esc_idx, vec![-1, 0]);
    }

    #[test]
    fn random_matrices_round_trip() {
        let mut rng = Lcg(11);
        for &(rows, cols) in &[(1, 4), (7, 12), (33, 256), (128, 1024)] {
            let bits: Vec<u16> = (0..rows * cols)
                .map(|i| {
                    let x = rng.next();
                    if i % 97 == 0 {
                        x as u16
                    } else {
                        let e = 110 + x % 14;
                        ((x & 0x8000) | (e << 7) | ((x >> 8) & 0x7F)) as u16
                    }
                })
                .collect();
            assert_roundtrip(&bits, rows, cols);
        }
    }

    #[test]
    fn unsupported_shapes_are_rejected() {
        assert!(pack(&[0u16; 6], 1, 6).is_none());
        assert!(pack(&[], 0, 0).is_none());
    }
}
