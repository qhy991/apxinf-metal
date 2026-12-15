//! The one GELU this family's units share.
//!
//! MLX's `nn.gelu` is `x * (1 + erf(x / sqrt(2))) / 2`, decorated with
//! `@partial(mx.compile, shapeless=True)`, and MLX's compiler rewrites the
//! division by the constant `sqrt(2)` into a multiplication by `1 / sqrt(2)`,
//! with the reciprocal rounded to the operand's `F16` (`0.70703125`). That is
//! not the same as an `F16` division by the `F16` rounding of `sqrt(2)`
//! (`1.4140625`): the two disagree by a bit across much of the range, and `erf`
//! moves by more than a bit once its input does. The encoder and the decoder
//! both read this GELU, and the two copies it replaces were one multiply and one
//! divide, so the family keeps this one.
use apxinf_core::Result;
use apxinf_mlx::{Array, MlxDType, Stream};
use std::f32::consts::SQRT_2;

/// The reference's exact GELU, `x * (1 + erf(x * (1 / sqrt(2)))) / 2`, with the
/// `1` and the `2` also weak scalars rounded to `F16`. Every step runs in `F16`.
pub(super) fn gelu(stream: &Stream, x: &Array) -> Result<Array> {
    let reciprocal = Array::scalar(stream, 1.0 / SQRT_2, MlxDType::F16)?;
    let erf = x.mul(&reciprocal)?.erf()?;
    let one = Array::scalar(stream, 1.0, MlxDType::F16)?;
    let two = Array::scalar(stream, 2.0, MlxDType::F16)?;
    x.mul(&erf.add(&one)?)?.div(&two)
}
