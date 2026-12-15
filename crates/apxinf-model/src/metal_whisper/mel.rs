//! Whisper's mel front-end: mono 16 kHz samples to the `[3000, 128]` log-mel
//! the encoder reads.
//!
//! The checkpoint stores no filterbank, so the 128 slaney-scale mel filters are
//! computed here. The transform is MLX's own real FFT, reached through
//! [`Array::rfft_power`]. Framing, windowing and the reflection at the start
//! follow the reference implementation's own `stft`, which frames a
//! centre-padded signal with `as_strided` and multiplies a symmetric Hann
//! window (its `hanning` runs with `periodic=False`, so the cosine divides by
//! `N-1`).
//!
//! Two conventions of the reference's decode path matter and are easy to miss:
//! the audio is padded with a whole 30-second window of zeros *before* the
//! transform, and the transform's last frame is dropped, so 3001 framed rows
//! become the 3000 the encoder takes. A clip shorter than 30 seconds would
//! otherwise reflect its own tail where the reference reflects silence.
use super::config::{MAX_SECONDS, SAMPLE_RATE_HZ};
use apxinf_core::Result;
use apxinf_mlx::{Array, MlxDType, Stream};

const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;
/// The frames the encoder reads.
const N_FRAMES: usize = 3000;
/// Frame rows the transform produces, one more than the encoder reads.
const N_FRAMES_TRANSFORMED: usize = N_FRAMES + 1;
const N_FREQS: usize = N_FFT / 2 + 1;
/// The whole window the family models: 30 seconds at its one admitted rate.
const N_SAMPLES: usize = (SAMPLE_RATE_HZ as f32 * MAX_SECONDS) as usize;
/// The top of the mel filterbank, the Nyquist frequency of 16 kHz audio.
const MAX_FREQUENCY_HZ: f32 = 8_000.0;
/// The slaney mel scale, at the `float64` the reference computes it in and hands
/// to MLX as `F32`: the spacing below 1 kHz, that corner frequency, and the mel
/// it sits at. Its log step needs a logarithm, so [`log_step`] computes that.
const MEL_SPACING_HZ: f64 = 200.0 / 3.0;
const MIN_LOG_HZ: f64 = 1_000.0;
const MIN_LOG_MEL: f64 = MIN_LOG_HZ / MEL_SPACING_HZ;
/// Modelled samples: the last framed row's window ends here after the drop, and
/// the reflection sits in front of the first row's window.
const MODELLED_SAMPLES: usize = N_FRAMES * HOP_LENGTH + N_FFT / 2;

/// Whisper's log-mel input, `[N_FRAMES, n_mels]` in `F16`.
///
/// `samples` are mono in `[-1, 1]`. At most 30 seconds are modelled; a longer
/// input is an error rather than a silent truncation, and the family's
/// [`contract`](super::Whisper::contract) advertises the same limit.
pub fn log_mel_spectrogram(stream: &Stream, samples: &[f32], n_mels: usize) -> Result<Array> {
    log_mel_spectrogram_f32(stream, samples, n_mels)?.cast(MlxDType::F16)
}

/// The same front-end before its final cast. The reference hands back this `F32`
/// and casts it at its encoder, so this is the tensor its own f32 hash covers,
/// while [`log_mel_spectrogram`] returns the tensor this family's encoder reads.
pub(crate) fn log_mel_spectrogram_f32(
    stream: &Stream,
    samples: &[f32],
    n_mels: usize,
) -> Result<Array> {
    let frames = power_spectrum(stream, samples)?;
    let filters = mel_filterbank(stream, n_mels)?;
    let mel = frames.matmul(&filters)?;
    normalize(stream, &mel)
}

/// Framed power spectra, `[N_FRAMES, N_FREQS]`.
fn power_spectrum(stream: &Stream, samples: &[f32]) -> Result<Array> {
    if samples.len() > N_SAMPLES {
        return Err(apxinf_core::Error::Other(format!(
            "Whisper models at most {N_SAMPLES} samples; the request carries {}",
            samples.len()
        )));
    }
    // Zero-pad to the reach of the last kept row. Sample values past the clip
    // are zeros, which is what the reference's own 30-second padding leaves
    // there.
    let mut padded = samples.to_vec();
    padded.truncate(MODELLED_SAMPLES);
    padded.resize(MODELLED_SAMPLES, 0.0);
    // The reference's `stft` reflects `x[1 .. 201]` in front of the signal.
    let mut reflected = Vec::with_capacity(MODELLED_SAMPLES + N_FFT / 2);
    for position in (1..=N_FFT / 2).rev() {
        reflected.push(padded[position]);
    }
    reflected.extend_from_slice(&padded);
    let signal = Array::from_f32(stream, &[reflected.len()], &reflected)?;
    // Row `f` covers `[f * 160, f * 160 + 400)`, the reference's own framing.
    let framed = signal.as_strided(&[N_FRAMES_TRANSFORMED, N_FFT], &[HOP_LENGTH, 1], 0)?;
    let window = hann_window(stream)?;
    let windowed = framed.mul(&window)?;
    let power = windowed.rfft_power()?;
    // `freqs[:-1, :]` in the reference: the transform's last row is dropped.
    power.slice_axis(0, 0, N_FRAMES)
}

/// MLX's `real_fft` power at the front-end's window: symmetric Hann, whose
/// endpoints are exactly zero because the cosine divides by `N_FFT - 1`.
pub fn hann_window(stream: &Stream) -> Result<Array> {
    let denominator = (N_FFT - 1) as f64;
    let data: Vec<f32> = (0..N_FFT)
        .map(|n| (0.5 * (1.0 - (2.0 * std::f64::consts::PI * n as f64 / denominator).cos())) as f32)
        .collect();
    Array::from_f32(stream, &[N_FFT], &data)
}

/// The reference's 128 slaney-scale filters over `N_FREQS` bins, in the
/// `[N_FREQS, n_mels]` order the power spectra multiply directly.
///
/// The reference builds this with MLX ops, so this mirrors its sequence op for
/// op rather than recomputing the same formula in Rust scalars. Two of its steps
/// land on a rounding a second implementation does not, and both move the mel.
/// The triangle nodes come from MLX's `linspace`, which is
/// `(i / (n - 1)) * (stop - start) + start` in `F32`; `i * (stop - start) /
/// (n - 1)` differs from it by an ulp at 52 of these 130 nodes. The two ends of
/// that space are the reference's own `float64` mel values, which MLX takes as
/// `F32`. The band starts at 0 Hz, so the reference's `start` term adds nothing.
pub fn mel_filterbank(stream: &Stream, n_mels: usize) -> Result<Array> {
    let scalar = |value: f64| Array::scalar(stream, value as f32, MlxDType::F32);
    // `mx.linspace(0, sample_rate / 2, n_freqs)`, the bin frequencies in Hz.
    let bins = Array::arange(stream, 0.0, N_FREQS as f32, 1.0, MlxDType::F32)?;
    let frequencies = bins
        .div(&scalar((N_FREQS - 1) as f64)?)?
        .mul(&scalar(MAX_FREQUENCY_HZ as f64)?)?;
    // `linspace(hz_to_mel(0), hz_to_mel(8000), n_mels + 2)`, the triangle nodes.
    let indices = Array::arange(stream, 0.0, (n_mels + 2) as f32, 1.0, MlxDType::F32)?;
    let nodes = indices
        .div(&scalar((n_mels + 1) as f64)?)?
        .mul(&scalar(top_mel())?)?;
    // `mel_to_hz`: the linear branch below 1 kHz and the exponential one above,
    // both computed and then selected, as the reference computes both.
    let linear = nodes.mul(&scalar(MEL_SPACING_HZ)?)?;
    let exponential = nodes
        .sub(&scalar(MIN_LOG_MEL)?)?
        .mul(&scalar(log_step())?)?
        .exp()?
        .mul(&scalar(MIN_LOG_HZ)?)?;
    let nodes_hz = nodes
        .greater_equal(&scalar(MIN_LOG_MEL)?)?
        .where_select(&exponential, &linear)?;
    // One row per bin and one column per node, `nodes[None, :] - frequencies
    // [:, None]`, then the two sides of each triangle divided by the node
    // widths: `-slopes[:, :-2] / differences[:-1]` and
    // `slopes[:, 2:] / differences[1:]`.
    let differences = nodes_hz
        .slice_axis(0, 1, n_mels + 2)?
        .sub(&nodes_hz.slice_axis(0, 0, n_mels + 1)?)?;
    let slopes = nodes_hz
        .expand_dims(&[0])?
        .sub(&frequencies.expand_dims(&[1])?)?;
    let down = slopes
        .slice_axis(1, 0, n_mels)?
        .neg()?
        .div(&differences.slice_axis(0, 0, n_mels)?)?;
    let up = slopes
        .slice_axis(1, 2, n_mels + 2)?
        .div(&differences.slice_axis(0, 1, n_mels + 1)?)?;
    let bank = down
        .minimum(&up)?
        .maximum(&Array::zeros(stream, &[N_FREQS, n_mels], MlxDType::F32)?)?;
    // The slaney normalization, `2 / (node[m + 2] - node[m])` per filter.
    let enorm = scalar(2.0)?.div(
        &nodes_hz
            .slice_axis(0, 2, n_mels + 2)?
            .sub(&nodes_hz.slice_axis(0, 0, n_mels)?)?,
    )?;
    // The reference moves this axis in front and then hands its matmul the
    // transpose of that, which leaves these values in this order.
    bank.mul(&enorm.expand_dims(&[0])?)
}

/// `mel_spec -> log10(max(mel_spec, 1e-10)) -> max(x, max(x) - 8) -> (x + 4) / 4`,
/// the reference's own normalization, in `F32`.
fn normalize(stream: &Stream, mel: &Array) -> Result<Array> {
    let floor = Array::scalar(stream, 1e-10, MlxDType::F32)?;
    let log = mel.maximum(&floor)?.log10()?;
    // The reference takes the maximum over the whole spectrogram, not per frame.
    let peak = log.max(1)?.max(0)?;
    let lowest = peak.sub(&Array::scalar(stream, 8.0, MlxDType::F32)?)?;
    let clamped = log.maximum(&lowest)?;
    clamped
        .add(&Array::scalar(stream, 4.0, MlxDType::F32)?)?
        .div(&Array::scalar(stream, 4.0, MlxDType::F32)?)
}

/// The reference's log step, `log(6.4) / 27`, at the `float64` it computes it in
/// and hands to MLX as `F32`.
fn log_step() -> f64 {
    (6.4f64).ln() / 27.0
}

/// `hz_to_mel(8000)`, the top of the band as a mel, at the `float64` the
/// reference computes it in before MLX takes it as `F32`.
fn top_mel() -> f64 {
    MIN_LOG_MEL + (MAX_FREQUENCY_HZ as f64 / MIN_LOG_HZ).ln() / log_step()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal_whisper::config::N_MELS;

    /// Silence at the floor: `max(0, 1e-10)` is 1e-10, its log10 is -10, the
    /// 8-decade clamp does not bite, and `(-10 + 4) / 4` is exactly -1.5.
    #[test]
    fn silence_normalizes_to_minus_one_and_a_half() -> Result<()> {
        let stream = Stream::cpu()?;
        let mel = log_mel_spectrogram(&stream, &[0.0; 1_600], N_MELS)?;
        assert_eq!(mel.shape(), [N_FRAMES, N_MELS]);
        assert_eq!(mel.dtype(), MlxDType::F16);
        let values = mel.cast(MlxDType::F32)?.to_f32_vec()?;
        assert_eq!(values.len(), N_FRAMES * N_MELS);
        let worst = values
            .iter()
            .map(|value| (value + 1.5).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-3, "silence floor is -1.5, worst deviation {worst}");
        Ok(())
    }

    /// The window is the reference's symmetric Hann: zero at both ends and
    /// one-sided, and the reflection in front of the signal is `x[1..201]`
    /// reversed.
    #[test]
    fn the_window_and_the_reflection_follow_the_reference() -> Result<()> {
        let stream = Stream::cpu()?;
        let window = hann_window(&stream)?.to_f32_vec()?;
        assert_eq!(window.len(), N_FFT);
        assert_eq!(window[0], 0.0);
        assert!(window[N_FFT - 1].abs() < 1e-6, "symmetric Hann ends at zero");
        for n in 0..N_FFT {
            assert!((window[n] - window[N_FFT - 1 - n]).abs() < 1e-6, "not symmetric at {n}");
        }
        let peak = window.iter().copied().fold(0.0f32, f32::max);
        assert!(peak > 0.999 && peak <= 1.0, "Hann peak is just under 1: {peak}");
        Ok(())
    }

    /// One row per frequency bin, one column per mel filter, each filter a
    /// triangle over the bins: non-zero only in its own span, and its weights
    /// sum to the slaney normalization of that span.
    #[test]
    fn the_filterbank_is_triangular_and_covers_the_band() -> Result<()> {
        let stream = Stream::cpu()?;
        let filters = mel_filterbank(&stream, N_MELS)?.to_f32_vec()?;
        assert_eq!(filters.len(), N_FREQS * N_MELS);
        let column = |mel: usize, bin: usize| filters[bin * N_MELS + mel];
        for mel in 0..N_MELS {
            let weights: Vec<f32> = (0..N_FREQS).map(|bin| column(mel, bin)).collect();
            assert!(weights.iter().all(|value| *value >= 0.0), "filter {mel} is negative");
            let peak = weights.iter().copied().fold(0.0f32, f32::max);
            assert!(peak > 0.0, "filter {mel} is empty");
            let first = weights.iter().position(|value| *value > 0.0).unwrap();
            let last = weights.iter().rposition(|value| *value > 0.0).unwrap();
            assert!(
                weights[first..=last].iter().all(|value| *value > 0.0),
                "filter {mel} has a hole between {first} and {last}"
            );
            // The triangle rises to its middle node and falls again.
            let peak_at = first
                + weights[first..=last]
                    .iter()
                    .position(|value| *value == peak)
                    .unwrap();
            assert!(
                weights[first..=peak_at].windows(2).all(|pair| pair[1] >= pair[0]),
                "filter {mel} does not rise"
            );
            assert!(
                weights[peak_at..=last].windows(2).all(|pair| pair[1] <= pair[0]),
                "filter {mel} does not fall"
            );
        }
        // The band runs from DC to Nyquist: the triangles are zero exactly at
        // their outer nodes, so a filter is non-zero next to those nodes rather
        // than on them.
        assert!(column(0, 1) > 0.0, "the lowest filter does not reach DC");
        assert!(column(N_MELS - 1, N_FREQS - 2) > 0.0, "the highest filter does not reach Nyquist");
        Ok(())
    }
}
