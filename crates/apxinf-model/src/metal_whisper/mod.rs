//! Native Whisper-large-v3-turbo on Apple Metal: the on-device Metal/MLX home
//! for the `mlx-community/whisper-large-v3-turbo-4bit` speech-to-text family.
//!
//! One request crosses four units in order: [`mel`] frames the audio and builds
//! the filterbank the checkpoint does not store, [`encoder`] turns those frames
//! into the audio features, [`tokenizer`] holds the vocabulary and the tables
//! the decode is written against, and [`decoder`] picks the language and samples
//! the transcript. The admitted geometry ([`config`]) and the strict affine
//! loader ([`weights`]) sit under all four.
mod config;
mod decoder;
mod encoder;
mod math;
mod mel;
#[cfg(test)]
mod parity;
mod tokenizer;
mod weights;

use crate::asr_trait::{AsrContract, AsrRequest, AsrTrait, Transcript};
use crate::{LoadOptions, LoadedModel, ModelPrecision};
use apxinf_core::{Backend, Device, Error, Result};
use apxinf_mlx::{MlxBackend, Stream};
use config::Config;
use std::path::Path;
use std::sync::Arc;
use tokenizer::Tokenizer;
use weights::Weights;

/// A loaded Whisper runtime: the admitted geometry, every stored weight, the
/// vocabulary the decode is written against and the stream a request runs on.
pub struct Whisper {
    config: Config,
    weights: Weights,
    stream: Stream,
    tokenizer: Tokenizer,
}

/// Device-independent option admission, checked before the checkpoint is read.
fn admit(options: &LoadOptions) -> Result<()> {
    if options.precision != ModelPrecision::Auto
        || options.model_variant.is_some()
        || options.text_weight_dtype.is_some()
        || options.config.is_some()
        || options.synthetic.is_some()
        || options.calibration_path.is_some()
        || options.tuning_path.is_some()
        || options.autotune
        || options.uniform_fp8_scale.is_some()
        || !options.assets.is_empty()
    {
        return Err(Error::Contract(
            "Whisper MLX loads the F16 4-bit checkpoint as stored; other \
             precisions, variants, CUDA tuning, calibration, synthetic weights \
             and auxiliary assets are unsupported",
        ));
    }
    Ok(())
}

pub fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if !matches!(device, Device::Metal(_)) {
        return Err(Error::UnsupportedDevice(device));
    }
    admit(options)?;
    let native = backend
        .as_any()
        .downcast_ref::<MlxBackend>()
        .ok_or(Error::Contract("Whisper requires the native MLX backend"))?
        .clone();
    if native.device() != device {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: native.device(),
        });
    }
    if !path.is_dir() {
        return Err(Error::Contract("Whisper loads a checkpoint directory"));
    }
    let raw = std::fs::read_to_string(path.join("config.json"))
        .map_err(|e| Error::Other(format!("cannot read Whisper config.json: {e}")))?;
    let config = Config::from_json(&raw)?;
    let stream = native.stream().clone();
    let weights = Weights::load(&stream, path, &config)?;
    let tokenizer = Tokenizer::load(path)?;
    Ok(LoadedModel::Asr(Box::new(Whisper {
        config,
        weights,
        stream,
        tokenizer,
    })))
}

impl AsrTrait for Whisper {
    fn contract(&self) -> Result<AsrContract> {
        Ok(AsrContract {
            sample_rate_hz: config::SAMPLE_RATE_HZ,
            max_seconds: config::MAX_SECONDS,
            // Every language the vocabulary carries a token for; an empty hint
            // asks the model to detect the one it hears.
            languages: self
                .tokenizer
                .languages()
                .iter()
                .map(|(code, _)| code.clone())
                .collect(),
        })
    }

    fn transcribe(&mut self, request: &AsrRequest<'_>) -> Result<Transcript> {
        self.admit_audio(request)?;
        let hinted = match request.language {
            Some(code) => Some(self.language_token(code)?),
            None => None,
        };
        let mel = mel::log_mel_spectrogram(&self.stream, request.samples, self.config.n_mels)?;
        let features = encoder::encode(&self.stream, &self.config, &self.weights, &mel)?;
        let decode = decoder::transcribe(
            &self.stream,
            &self.config,
            &self.weights,
            &self.tokenizer,
            &features,
            hinted,
        )?;
        // The reference strips the decoded text, and keeps the ids as sampled,
        // so an id level comparison stays possible.
        Ok(Transcript {
            text: self.tokenizer.decode(&decode.token_ids).trim().to_string(),
            token_ids: decode.token_ids,
            complete: decode.complete,
        })
    }
}

impl Whisper {
    /// The audio the family takes: one rate, one channel, no longer than the
    /// positions cover. A family that resampled here would be transcribing audio
    /// it silently rewrote, so a request the contract does not cover fails.
    fn admit_audio(&self, request: &AsrRequest<'_>) -> Result<()> {
        if request.sample_rate != config::SAMPLE_RATE_HZ {
            return Err(Error::Other(format!(
                "Whisper accepts only {} Hz audio; the request carries {} Hz",
                config::SAMPLE_RATE_HZ, request.sample_rate
            )));
        }
        if request.samples.is_empty() {
            return Err(Error::Other("the request carries no audio".into()));
        }
        let seconds = request.samples.len() as f32 / config::SAMPLE_RATE_HZ as f32;
        if seconds > config::MAX_SECONDS {
            return Err(Error::Other(format!(
                "Whisper models at most {} s of audio; the request carries {seconds:.3} s",
                config::MAX_SECONDS
            )));
        }
        Ok(())
    }

    /// The language token for a code the contract advertises, or a failure
    /// naming the code: a hint the model cannot read is the caller's mistake to
    /// see, not silently a different language.
    fn language_token(&self, code: &str) -> Result<u32> {
        self.tokenizer
            .languages()
            .iter()
            .find(|(name, _)| name == code)
            .map(|(_, id)| *id)
            .ok_or_else(|| Error::Other(format!("Whisper has no language `{code}`")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_needs_no_device_or_checkpoint() {
        assert!(admit(&LoadOptions::default()).is_ok());
        for options in [
            LoadOptions {
                precision: ModelPrecision::W8A8,
                ..LoadOptions::default()
            },
            LoadOptions {
                model_variant: Some("reference".into()),
                ..LoadOptions::default()
            },
            LoadOptions {
                autotune: true,
                ..LoadOptions::default()
            },
        ] {
            assert!(admit(&options).is_err());
        }
    }

    /// The eight highest logits the reference printed at each prompt position,
    /// as `(id, value)`. The reference's own file prints them at six decimals,
    /// which is finer than the `F16` the logits are, so the comparison below
    /// rounds both sides to `F16`, the resolution these numbers have.
    const REFERENCE_LOGITS: [[(u32, f32); 8]; 4] = [
        [
            (50_260, 17.593750),
            (50_360, 17.578125),
            (50_259, 10.351562),
            (50_266, 9.492188),
            (50_264, 8.632812),
            (50_261, 7.621094),
            (50_263, 7.296875),
            (50_262, 7.257812),
        ],
        [
            (50_360, 16.500000),
            (50_259, 5.445312),
            (50_257, 3.810547),
            (50_260, 3.099609),
            (50_264, 2.593750),
            (50_261, 2.333984),
            (50_271, 2.308594),
            (50_263, 2.052734),
        ],
        [
            (50_364, 3.363281),
            (50_365, 2.044922),
            (50_455, -0.462158),
            (50_456, -0.504883),
            (50_451, -0.666992),
            (50_452, -0.680664),
            (50_459, -0.687012),
            (50_457, -0.704590),
        ],
        [
            (2_425, 5.593750),
            (220, 5.437500),
            (509, 5.027344),
            (10_930, 4.867188),
            (2_421, 4.703125),
            (503, 4.382812),
            (26_410, 3.802734),
            (1_853, 3.392578),
        ],
    ];

    /// The prompt whose logits the reference dumped: its own initial tokens,
    /// before the detection pass rewrote the language slot.
    fn initial_tokens(tokenizer: &Tokenizer) -> Vec<u32> {
        let special = tokenizer.special();
        vec![
            special.sot,
            tokenizer.languages()[0].1,
            special.transcribe,
            special.no_timestamps,
        ]
    }

    /// The whole leg in one test: the reference implementation's own 16 kHz
    /// resample of the app's clip through the front-end, the encoder, the
    /// detection pass and the greedy loop, against the numbers the reference
    /// itself printed.
    ///
    /// The hashes and the ids are literals from the reference's run, never read
    /// back out of a file this test also writes, so a mismatch cannot agree with
    /// itself.
    #[test]
    fn the_pipeline_reproduces_the_reference_transcript() -> Result<()> {
        let (Some(dir), Some(wav)) = (env_path("APXINF_WHISPER_CHECKPOINT"), env_path("APXINF_WHISPER_PARITY_WAV")) else {
            println!(
                "whisper pipeline parity skipped: set APXINF_WHISPER_CHECKPOINT and \
                 APXINF_WHISPER_PARITY_WAV"
            );
            return Ok(());
        };
        // The reference evaluates on the GPU, and its own f16 kernels are what
        // the port reproduces, so the check runs on the same device.
        let backend = MlxBackend::new(0)?;
        let stream = backend.stream().clone();
        let config = Config::from_json(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let weights = Weights::load(&stream, &dir, &config)?;
        let tokenizer = Tokenizer::load(&dir)?;
        let samples = parity::read_wav(&wav)?;
        let mut whisper = Whisper {
            config,
            weights,
            stream,
            tokenizer,
        };

        // The same prompt the reference dumped logits for: its initial tokens
        // before detection rewrote the language slot.
        // The reference hands back an `F32` mel and its encoder casts it; this
        // front-end hands back the `F16` its encoder reads. Both are checked, in
        // the reference's own order, so the first hash that diverges is the
        // stage to look at rather than the last one. The test prints the
        // minimum, the maximum and the mean, because a front-end that is off
        // everywhere and one that is off only where the f16 rounding falls say
        // different things about where to look.
        let mel_f32 = mel::log_mel_spectrogram_f32(&whisper.stream, &samples, config::N_MELS)?;
        assert_eq!(mel_f32.shape(), [3000, config::N_MELS]);
        let values = mel_f32.to_f32_vec()?;
        let min = values.iter().copied().fold(f32::INFINITY, f32::min);
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mean = values.iter().map(|value| *value as f64).sum::<f64>() / values.len() as f64;
        // The sum runs in `f64`: 384000 `f32` terms near -0.63 accumulate to about
        // -240000, where an `f32` sum is already coarser than the mean's own
        // last digits, so an `f32` sum reports a mean the tensor does not have.
        println!("mel f32 min {min} max {max} mean {mean}");
        let hash_f32 = parity::sha256_f32(&values);
        println!("mel f32 sha256 {hash_f32}");
        assert_eq!(
            hash_f32, "65b55ec1c0bd49aa7d64a1798758c6e0ff4a71f8c6a54401d6baddd0868e4d65",
            "the mel differs from the reference's f32 hash"
        );
        let mel = mel::log_mel_spectrogram(&whisper.stream, &samples, config::N_MELS)?;
        let mel_f16 = parity::sha256_f16(&mel)?;
        println!("mel f16 sha256 {mel_f16}");
        assert_eq!(
            mel_f16, "912da4a92ecc520316673234a546660fe015b251363515025e3d7a728f1f8069",
            "the mel differs from the reference's f16 hash"
        );
        let features = encoder::encode(&whisper.stream, &whisper.config, &whisper.weights, &mel)?;
        let features_f16 = parity::sha256_f16(&features)?;
        println!("encoder out f16 sha256 {features_f16}");
        assert_eq!(
            features_f16, "cefb3b9062ced6e7314c34ec28c298622c38c375fd7cb0649eefcb7489571715",
            "the encoder output differs from the reference's f16 hash"
        );
        let cross = decoder::Cross::new(&whisper.config, &whisper.weights, &features)?;
        let prompt = initial_tokens(&whisper.tokenizer);
        let logits = decoder::logits(
            &whisper.stream,
            &whisper.config,
            &whisper.weights,
            &prompt,
            &cross,
        )?;
        assert_eq!(logits.shape(), [1, 4, whisper.config.n_vocab]);
        let hash = parity::sha256_f16(&logits)?;
        println!("prompt logits f16 sha256 {hash}");
        // The per-position argmaxes name where a mismatch starts, which a hash
        // alone cannot.
        let argmax = |position: usize| -> Result<u32> {
            logits
                .slice_axis(1, position, position + 1)?
                .argmax(-1)?
                .to_u32_scalar()
        };
        for (position, want) in [(0usize, 50_260u32), (1, 50_360), (2, 50_364), (3, 2_425)] {
            let got = argmax(position)?;
            println!("logits at {position}: argmax {got} (reference {want})");
            assert_eq!(got, want, "argmax at logits position {position}");
        }
        // The reference printed the top eight ids and their values at each
        // prompt position, so a small difference shows as a value that is
        // close rather than as two long hashes that disagree.
        let row = |position: usize| -> Result<Vec<f32>> {
            logits
                .slice_axis(1, position, position + 1)?
                .cast(apxinf_mlx::MlxDType::F32)?
                .to_f32_vec()
        };
        for (position, pairs) in REFERENCE_LOGITS.into_iter().enumerate() {
            let values = row(position)?;
            for (id, want) in pairs {
                let got = values[id as usize];
                let same = half::f16::from_f32(got) == half::f16::from_f32(want);
                println!(
                    "  logits at {position}: id {id} port {got:.6} reference {want:.6} same {same}"
                );
            }
        }
        assert_eq!(
            hash, "ac6a48a76d9ebf747a2257fc9081bf5748b50543da1949874f5fc960cc579714",
            "the prompt logits differ from the reference's f16 hash"
        );

        // The language the model hears, from the same detection pass the loop
        // runs.
        let language = decoder::detect_language(
            &whisper.stream,
            &whisper.config,
            &whisper.weights,
            &whisper.tokenizer,
            &cross,
        )?;
        println!("detected language token {language}");
        assert_eq!(language, 50_260, "the reference detects zh on this clip");

        // The real entry point: the contract's admission, then a transcript.
        let contract = whisper.contract()?;
        assert_eq!(contract.sample_rate_hz, 16_000);
        assert_eq!(contract.languages.len(), 100);
        let transcript = whisper.transcribe(&AsrRequest {
            samples: &samples,
            sample_rate: 16_000,
            language: None,
        })?;
        println!(
            "transcript {:?}, {} ids, complete {}",
            transcript.text,
            transcript.token_ids.len(),
            transcript.complete
        );
        assert_eq!(
            transcript.token_ids,
            vec![26410, 5562, 34592, 21596, 23786, 11389, 37960, 5708, 1546, 41908, 39823, 8090, 44561],
            "sampled ids differ from the reference's run"
        );
        assert_eq!(transcript.text, "你好这句话由手机上的模型说出来");
        assert!(transcript.complete, "the run should stop at eot, not at the cap");
        Ok(())
    }

    /// The rest of the chain on the reference's own mel, so a front-end that is
    /// still off cannot hide whether the encoder or the decode is right.
    ///
    /// The reference writes that mel as the exact f16 bytes the encoder read,
    /// rather than as text: the text dump rounds to six decimals, which is
    /// coarser than an f16 ulp, so a reader of it lands on a different tensor for
    /// a few hundred cells. The read mel's own sha256 is asserted first, which
    /// proves the bytes were understood before anything downstream is judged.
    ///
    /// Both further hashes are the reference's own literals. The encoder's
    /// answers first, and the logits hash answers only if that one held.
    #[test]
    fn the_encoder_and_the_decode_match_the_reference_on_the_references_own_mel() -> Result<()> {
        let (Some(dir), Some(mel_bytes)) = (
            env_path("APXINF_WHISPER_CHECKPOINT"),
            env_path("APXINF_WHISPER_REFERENCE_MEL16"),
        ) else {
            println!(
                "whisper front-end isolation skipped: set APXINF_WHISPER_CHECKPOINT and \
                 APXINF_WHISPER_REFERENCE_MEL16"
            );
            return Ok(());
        };
        // The reference's own `frames 3000`, the padded 30 second window its
        // dump covers at the front-end's hop.
        const N_FRAMES: usize = 3000;
        let backend = MlxBackend::new(0)?;
        let stream = backend.stream().clone();
        let config = Config::from_json(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let weights = Weights::load(&stream, &dir, &config)?;
        let tokenizer = tokenizer::Tokenizer::load(&dir)?;
        let values = parity::read_mel_f16(&mel_bytes, N_FRAMES, config.n_mels)?;
        let mel = apxinf_mlx::Array::from_f32(&stream, &[N_FRAMES, config.n_mels], &values)?
            .cast(apxinf_mlx::MlxDType::F16)?;
        let mel_hash = parity::sha256_f16(&mel)?;
        println!("reference mel as read back, f16 sha256 {mel_hash}");
        assert_eq!(
            mel_hash, "912da4a92ecc520316673234a546660fe015b251363515025e3d7a728f1f8069",
            "the reference mel was not read back as the reference's own tensor"
        );

        let features = encoder::encode(&stream, &config, &weights, &mel)?;
        let features_hash = parity::sha256_f16(&features)?;
        println!("encoder out on the reference mel, f16 sha256 {features_hash}");
        assert_eq!(
            features_hash,
            "cefb3b9062ced6e7314c34ec28c298622c38c375fd7cb0649eefcb7489571715",
            "the encoder differs from the reference on the reference's own mel"
        );

        let cross = decoder::Cross::new(&config, &weights, &features)?;
        let logits = decoder::logits(
            &stream,
            &config,
            &weights,
            &initial_tokens(&tokenizer),
            &cross,
        )?;
        let logits_hash = parity::sha256_f16(&logits)?;
        println!("prompt logits on the reference mel, f16 sha256 {logits_hash}");
        assert_eq!(
            logits_hash,
            "ac6a48a76d9ebf747a2257fc9081bf5748b50543da1949874f5fc960cc579714",
            "the decode differs from the reference on the reference's own mel"
        );
        Ok(())
    }

    /// A path from one of the four environment variables this check reads.
    fn env_path(name: &str) -> Option<std::path::PathBuf> {
        std::env::var_os(name).map(std::path::PathBuf::from)
    }
}
