//! Reference-parity helpers for the Whisper encoder.
//!
//! These read the same inputs and hash the same values as the reference
//! implementation's own run, so the encoder's parity test compares like for
//! like: the reference's 16 kHz mono WAV through the same `sample / 32768.0`
//! scale its `load_audio` uses, its dumped filterbank and log-mel as text, and
//! its log-mel as the exact `F16` bytes its encoder read, which a `%.6f` text
//! dump cannot carry. Nothing here reads a hash from a file; the tests hold the
//! hashes as literals.
#![allow(dead_code)]
use apxinf_core::{Error, Result};
use apxinf_mlx::Array;
use half::f16;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;

/// A mono 16 kHz WAV's samples as `[-1, 1]` floats. The reference's own
/// `load_audio` reads the integer form through `soundfile`, which scales PCM by
/// `sample / 32768.0`; a 16-bit file truncates the reference's float samples, so
/// the lossless IEEE-float form the reference's samples round-trip as is read
/// directly.
pub(crate) fn read_wav(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path).map_err(|e| Error::Other(format!("read {path:?}: {e}")))?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Error::Other(format!("{path:?} is not a RIFF/WAVE file")));
    }
    let mut format = None;
    let mut data = None;
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let size = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = bytes
            .get(at + 8..at + 8 + size)
            .ok_or_else(|| Error::Other(format!("{path:?} has a truncated chunk")))?;
        match id {
            b"fmt " => format = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        // RIFF chunks are word-aligned.
        at += 8 + size + (size & 1);
    }
    let format = format.ok_or_else(|| Error::Other(format!("{path:?} has no fmt chunk")))?;
    let encoding = u16::from_le_bytes(format[0..2].try_into().unwrap());
    let channels = u16::from_le_bytes(format[2..4].try_into().unwrap());
    let sample_rate = u32::from_le_bytes(format[4..8].try_into().unwrap());
    let bits = u16::from_le_bytes(format[14..16].try_into().unwrap());
    if channels != 1 || sample_rate != 16_000 {
        return Err(Error::Other(format!(
            "{path:?} is not mono 16 kHz (encoding {encoding}, channels {channels}, \
             rate {sample_rate}, bits {bits})"
        )));
    }
    let data = data.ok_or_else(|| Error::Other(format!("{path:?} has no data chunk")))?;
    match (encoding, bits) {
        (1, 16) => Ok(data
            .chunks_exact(2)
            .map(|sample| i16::from_le_bytes([sample[0], sample[1]]) as f32 / 32768.0)
            .collect()),
        (3, 32) => Ok(data
            .chunks_exact(4)
            .map(|sample| f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]))
            .collect()),
        _ => Err(Error::Other(format!(
            "{path:?} is neither 16-bit PCM nor 32-bit IEEE float (encoding {encoding}, bits {bits})"
        ))),
    }
}

/// The reference's `-filters.txt` or `-mel-f32.txt` dump as row-major `f32` of
/// the known shape: each line is a `row N` or `frame N` label, then the columns.
pub(crate) fn read_dump(path: &Path, rows: usize, columns: usize) -> Result<Vec<f32>> {
    let text =
        fs::read_to_string(path).map_err(|e| Error::Other(format!("read {path:?}: {e}")))?;
    let mut values = Vec::with_capacity(rows * columns);
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        // Split the `row N` / `frame N` label off; the rest are the columns.
        let mut fields = line.split_whitespace();
        fields.next();
        fields.next();
        let parsed = fields
            .map(|field| {
                field
                    .parse::<f32>()
                    .map_err(|e| Error::Other(format!("dump value `{field}`: {e}")))
            })
            .collect::<Result<Vec<f32>>>()?;
        if parsed.len() != columns {
            return Err(Error::Other(format!(
                "{path:?} has {} columns, expected {columns}",
                parsed.len()
            )));
        }
        values.extend_from_slice(&parsed);
    }
    if values.len() != rows * columns {
        return Err(Error::Other(format!(
            "{path:?} holds {} values, expected {rows} rows of {columns}",
            values.len()
        )));
    }
    Ok(values)
}

/// The reference's `-mel-f16.bin`: the mel at the exact `F16` bytes its encoder
/// read, as row-major `f32` of the known shape.
///
/// The text mel dump rounds to six decimals, which is coarser than an `F16`
/// ulp, so a reader of it lands on a different tensor for a few hundred cells.
/// This one cannot: it is the tensor itself.
pub(crate) fn read_mel_f16(path: &Path, rows: usize, columns: usize) -> Result<Vec<f32>> {
    let bytes = fs::read(path).map_err(|e| Error::Other(format!("read {path:?}: {e}")))?;
    if bytes.len() != rows * columns * 2 {
        return Err(Error::Other(format!(
            "{path:?} holds {} bytes, expected {} for {rows} rows of {columns}",
            bytes.len(),
            rows * columns * 2
        )));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|pair| f16::from_le_bytes([pair[0], pair[1]]).to_f32())
        .collect())
}

/// sha256 over the little-endian bytes of an `f32` value slice.
pub(crate) fn sha256_f32(values: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_le_bytes());
    }
    hex(hasher.finalize())
}

/// sha256 over an `F16` array's values, read back as `f32` and rounded once to
/// `f16`, little-endian, matching the reference's own float16 hash.
pub(crate) fn sha256_f16(array: &Array) -> Result<String> {
    let values = array.to_f32_vec()?;
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(f16::from_f32(value).to_le_bytes());
    }
    Ok(hex(hasher.finalize()))
}

fn hex(bytes: impl AsRef<[u8]>) -> String {
    bytes
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
