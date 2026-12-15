//! Model-neutral ASR API: speech in, text out.
//!
//! One contract covers every speech-recognition family; each loads as
//! [`crate::LoadedModel::Asr`] and returns a [`Transcript`]. The families
//! differ in who owns the audio front-end, so [`AsrRequest`] carries raw
//! mono samples with their sample rate and an optional language hint, and the
//! family admits or rejects the request before any device work. Capabilities
//! beyond `transcribe` are optional and fail explicitly by default instead of
//! implying they are active: the fixed input geometry a runtime accepts is
//! reported by [`AsrTrait::contract`].

use apxinf_core::{Error, Result};

/// One speech-recognition request: mono samples in `[-1, 1]`, the rate they
/// were captured at, and an optional language hint.
///
/// A family resamples nothing on its own; it accepts the rates its
/// [`AsrContract`] advertises and rejects others before any device work.
#[derive(Clone, Copy, Debug)]
pub struct AsrRequest<'a> {
    /// Mono samples in `[-1, 1]`.
    pub samples: &'a [f32],
    /// Sample rate of `samples`, in Hz.
    pub sample_rate: u32,
    /// Language hint for families that use one; `None` means auto-detect.
    pub language: Option<&'a str>,
}

/// Recognized text owned by the caller. Later requests never overwrite it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transcript {
    pub text: String,
    /// Token ids the family decoded, in output order.
    pub token_ids: Vec<u32>,
    /// False when decoding stopped at the family's length limit instead of its
    /// end-of-text token.
    pub complete: bool,
}

/// Fixed input capabilities of a loaded ASR runtime.
#[derive(Clone, Debug, PartialEq)]
pub struct AsrContract {
    /// The one sample rate this runtime accepts, in Hz.
    pub sample_rate_hz: u32,
    /// Longest input the runtime accepts, in seconds; it does not window a
    /// longer request on its own.
    pub max_seconds: f32,
    /// Requestable languages; empty means the family accepts any hint.
    pub languages: Vec<String>,
}

/// One ASR contract for every ASR family, owned by [`crate::LoadedModel::Asr`].
///
/// The implementation owns its weights, request state and device resources.
/// Capabilities a family does not have fail explicitly by default rather than
/// implying they are active.
pub trait AsrTrait {
    /// Fixed input capabilities of this runtime.
    fn contract(&self) -> Result<AsrContract> {
        Err(contract_unsupported())
    }

    fn transcribe(&mut self, request: &AsrRequest<'_>) -> Result<Transcript>;
}

fn contract_unsupported() -> Error {
    Error::Other("input capabilities are not reported by this ASR runtime".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Bare;

    impl AsrTrait for Bare {
        fn transcribe(&mut self, _request: &AsrRequest<'_>) -> Result<Transcript> {
            Err(Error::Other("unused".into()))
        }
    }

    #[test]
    fn optional_capabilities_fail_explicitly_by_default() {
        let mut runtime = Bare;
        assert!(runtime.contract().is_err());
        let request = AsrRequest {
            samples: &[],
            sample_rate: 16_000,
            language: None,
        };
        assert!(runtime.transcribe(&request).is_err());
    }
}
