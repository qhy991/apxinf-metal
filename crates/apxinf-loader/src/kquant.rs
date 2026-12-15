//! CPU dequantization of the GGML K-quant block formats (Q3_K, Q4_K, Q6_K).
//!
//! Each format packs 256 weights (`QK_K`) per block. The arithmetic follows
//! `ggml-quants.c` `dequantize_row_*` exactly: an FP16 super-scale times a
//! per-sub-block integer scale, times the quantized integer, minus an optional
//! FP16 min term. Outputs are FP32, so a caller can round to its own dtype.

use half::f16;

pub const QK_K: usize = 256;

pub const GGML_TYPE_Q3_K: u32 = 11;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q6_K: u32 = 14;

/// Bytes per 256-weight block, or `None` for a type this module does not decode.
pub fn block_bytes(ggml_type: u32) -> Option<usize> {
    match ggml_type {
        GGML_TYPE_Q3_K => Some(110),
        GGML_TYPE_Q4_K => Some(144),
        GGML_TYPE_Q6_K => Some(210),
        _ => None,
    }
}

/// Byte length of `count` weights of `ggml_type`; `count` must be whole blocks.
pub fn row_bytes(ggml_type: u32, count: usize) -> Option<usize> {
    if count % QK_K != 0 {
        return None;
    }
    block_bytes(ggml_type).map(|b| b * (count / QK_K))
}

/// Dequantize `out.len()` weights (a multiple of 256) from `src`.
pub fn dequantize(ggml_type: u32, src: &[u8], out: &mut [f32]) -> Result<(), String> {
    let block = block_bytes(ggml_type).ok_or_else(|| format!("ggml type {ggml_type} is not a K-quant"))?;
    if out.len() % QK_K != 0 || src.len() != block * (out.len() / QK_K) {
        return Err(format!(
            "K-quant type {ggml_type}: {} bytes do not hold {} weights",
            src.len(),
            out.len()
        ));
    }
    let decode = match ggml_type {
        GGML_TYPE_Q3_K => q3_k,
        GGML_TYPE_Q4_K => q4_k,
        _ => q6_k,
    };
    for (b, y) in src.chunks_exact(block).zip(out.chunks_exact_mut(QK_K)) {
        decode(b, y.try_into().expect("chunk is QK_K long"));
    }
    Ok(())
}

fn half(bytes: &[u8]) -> f32 {
    f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32()
}

/// `block_q3_K`: hmask[32], qs[64], scales[12], d (f16).
fn q3_k(b: &[u8], y: &mut [f32; QK_K]) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let hm = &b[0..32];
    let qs = &b[32..96];
    let d_all = half(&b[108..110]);

    let mut aux = [0u32; 4];
    for (i, word) in aux.iter_mut().take(3).enumerate() {
        *word = u32::from_le_bytes(b[96 + 4 * i..100 + 4 * i].try_into().unwrap());
    }
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let mut scales = [0i8; 16];
    for (i, s) in scales.iter_mut().enumerate() {
        *s = (aux[i / 4] >> (8 * (i % 4))) as u8 as i8;
    }

    let mut is = 0;
    let mut m: u8 = 1;
    let mut out = 0;
    for half_block in 0..2 {
        let q = &qs[32 * half_block..32 * half_block + 32];
        let mut shift = 0;
        for _ in 0..4 {
            for part in 0..2 {
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 16 * part..16 * part + 16 {
                    let low = ((q[l] >> shift) & 3) as i32;
                    let high = if hm[l] & m != 0 { 0 } else { 4 };
                    y[out] = dl * (low - high) as f32;
                    out += 1;
                }
            }
            shift += 2;
            m <<= 1;
        }
    }
}

/// The 6-bit scale and min of sub-block `j` from Q4_K/Q5_K's packed `scales[12]`.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// `block_q4_K`: d (f16), dmin (f16), scales[12], qs[128].
fn q4_k(b: &[u8], y: &mut [f32; QK_K]) {
    let d = half(&b[0..2]);
    let min = half(&b[2..4]);
    let scales = &b[4..16];
    let qs = &b[16..144];
    let mut is = 0;
    let mut out = 0;
    for chunk in 0..4 {
        let q = &qs[32 * chunk..32 * chunk + 32];
        let (sc, m) = scale_min_k4(is, scales);
        let (d1, m1) = (d * sc as f32, min * m as f32);
        let (sc, m) = scale_min_k4(is + 1, scales);
        let (d2, m2) = (d * sc as f32, min * m as f32);
        for &v in q {
            y[out] = d1 * (v & 0xF) as f32 - m1;
            out += 1;
        }
        for &v in q {
            y[out] = d2 * (v >> 4) as f32 - m2;
            out += 1;
        }
        is += 2;
    }
}

/// `block_q6_K`: ql[128], qh[64], scales[16] (i8), d (f16).
fn q6_k(b: &[u8], y: &mut [f32; QK_K]) {
    let ql_all = &b[0..128];
    let qh_all = &b[128..192];
    let sc_all = &b[192..208];
    let d = half(&b[208..210]);
    for n in 0..2 {
        let ql = &ql_all[64 * n..];
        let qh = &qh_all[32 * n..];
        let sc = &sc_all[8 * n..];
        let base = 128 * n;
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            y[base + l] = d * (sc[is] as i8) as f32 * q1 as f32;
            y[base + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            y[base + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            y[base + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_match_ggml_block_structs() {
        assert_eq!(row_bytes(GGML_TYPE_Q3_K, 2048), Some(8 * 110));
        assert_eq!(row_bytes(GGML_TYPE_Q4_K, 512), Some(2 * 144));
        assert_eq!(row_bytes(GGML_TYPE_Q6_K, 256), Some(210));
        assert_eq!(row_bytes(GGML_TYPE_Q6_K, 100), None);
    }

    #[test]
    fn q4_k_zero_mins_scale_one() {
        // d = 1.0, dmin = 0, every sub-block scale 1, every nibble 0x5 / 0xA.
        let mut b = vec![0u8; 144];
        b[0..2].copy_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
        for j in 0..4 {
            b[4 + j] = 1;
        }
        for j in 8..12 {
            b[4 + j] = 1;
        }
        for v in &mut b[16..144] {
            *v = 0xA5;
        }
        let mut y = vec![0f32; 256];
        dequantize(GGML_TYPE_Q4_K, &b, &mut y).unwrap();
        assert_eq!(&y[0..2], &[5.0, 5.0]);
        assert_eq!(&y[32..34], &[10.0, 10.0]);
    }
}
