//! Opt-in MiniCPM5 prefill selection and the bounded Rolling K=2 schedule.
//!
//! The default (`Legacy`) deliberately preserves the historical production
//! behavior, including `APXINF_MINICPM5_ANE_MLP`. Explicit modes reject
//! unsupported model geometry and chunk sizes.

use super::{GenerationBoundary, MiniCpm5, PrefillChunk, PrefillPlan, Variant};
use apxinf_core::{Error, Result};
use apxinf_mlx::Array;
use std::collections::VecDeque;

const MODE_ENV: &str = "APXINF_MINICPM5_PREFILL_MODE";
const LAYERS: usize = 42;
const ROLLING_K: usize = 2;
const MAX_PENDING_HANDOFFS: usize = 2;

fn admitted_end(retired: usize, count: usize) -> usize {
    (retired + ROLLING_K).min(count)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrefillMode {
    Legacy,
    Gpu,
    AneSerial,
    RollingK2,
}

impl PrefillMode {
    pub(super) fn from_env() -> Result<Self> {
        match std::env::var(MODE_ENV) {
            Err(std::env::VarError::NotPresent) => Ok(Self::Legacy),
            Err(std::env::VarError::NotUnicode(_)) => Err(Error::Contract(
                "APXINF_MINICPM5_PREFILL_MODE must be UTF-8",
            )),
            Ok(value) => match value.trim() {
                "gpu" => Ok(Self::Gpu),
                "ane_serial" => Ok(Self::AneSerial),
                "rolling_k2" => Ok(Self::RollingK2),
                _ => Err(Error::Contract(
                    "APXINF_MINICPM5_PREFILL_MODE must be gpu, ane_serial, or rolling_k2",
                )),
            },
        }
    }

    pub(super) fn validate_static(
        self,
        variant: Variant,
        configured_chunk: Option<PrefillChunk>,
    ) -> Result<()> {
        if self == Self::Legacy {
            return Ok(());
        }
        if variant != Variant::Compiled {
            return Err(Error::Contract(
                "explicit MiniCPM5 prefill modes require Variant::Compiled",
            ));
        }
        if configured_chunk.unwrap_or(PrefillChunk::Tokens1024) as usize
            != PrefillChunk::Tokens1024 as usize
        {
            return Err(Error::Contract(
                "explicit MiniCPM5 prefill modes require 1024-token chunks",
            ));
        }
        Ok(())
    }

    pub(super) fn validate_plan(self, plan: PrefillPlan) -> Result<()> {
        if self != Self::Legacy
            && !plan
                .chunks()
                .next()
                .is_some_and(|range| range.len() == PrefillChunk::Tokens1024 as usize)
        {
            return Err(Error::Contract(
                "explicit MiniCPM5 prefill modes require an effective 1024-token chunk plan",
            ));
        }
        Ok(())
    }

    #[cfg(feature = "coreml")]
    pub(super) fn validate_ane_programs(
        self,
        programs: &[Option<super::super::ane::AneMlp>],
    ) -> Result<()> {
        match self {
            Self::Legacy => Ok(()),
            Self::Gpu if programs.iter().all(Option::is_none) => Ok(()),
            Self::Gpu => Err(Error::Contract(
                "gpu prefill mode must not install ANE MLP programs",
            )),
            Self::AneSerial | Self::RollingK2
                if programs.len() == LAYERS && programs.iter().all(Option::is_some) =>
            {
                Ok(())
            }
            Self::AneSerial | Self::RollingK2 => Err(Error::Contract(
                "ane_serial and rolling_k2 require APXINF_MINICPM5_ANE_MLP=0-41",
            )),
        }
    }

    #[cfg(not(feature = "coreml"))]
    pub(super) fn validate_without_coreml(self) -> Result<()> {
        match self {
            Self::Legacy | Self::Gpu => Ok(()),
            Self::AneSerial | Self::RollingK2 => Err(Error::Contract(
                "ane_serial and rolling_k2 require the coreml feature",
            )),
        }
    }

    pub(super) fn allows_ane_serial(self) -> bool {
        matches!(self, Self::Legacy | Self::AneSerial | Self::RollingK2)
    }
}

#[cfg(feature = "coreml")]
struct Pending {
    layer: usize,
    chunk: usize,
    rows: usize,
    residual: Array,
    packed: Array,
}

#[cfg(feature = "coreml")]
fn attention(
    model: &MiniCpm5,
    layer: usize,
    x: &Array,
    position: usize,
    previous: &[Array; 2],
) -> Result<(Array, Array, [Array; 2])> {
    let weights = &model.weights.layers[layer];
    let rows = x.shape()[1];
    let end = position + rows;
    let index = Array::from_i32(model.backend.stream(), &[1], &[position as i32])?;
    let cos = model.cos.slice_axis(2, position, end)?;
    let sin = model.sin.slice_axis(2, position, end)?;
    let normalized = model.norm(x, &weights.input_norm)?;
    let q = normalized
        .matmul(&weights.q)?
        .reshape(&[1, rows, 16, 128])?
        .transpose(&[0, 2, 1, 3])?;
    let k = normalized
        .matmul(&weights.k)?
        .reshape(&[1, rows, 2, 128])?
        .transpose(&[0, 2, 1, 3])?;
    let v = normalized
        .matmul(&weights.v)?
        .reshape(&[1, rows, 2, 128])?
        .transpose(&[0, 2, 1, 3])?;
    let q = model.rotate(&q, &cos, &sin)?;
    let k = model.rotate(&k, &cos, &sin)?;
    let keys = previous[0].slice_update(&k, &index, &[2])?;
    let values = previous[1].slice_update(&v, &index, &[2])?;
    let attention = q
        .sdpa(
            &keys.slice_axis(2, 0, end)?,
            &values.slice_axis(2, 0, end)?,
            128f32.powf(-0.5),
            rows > 1,
            None,
        )?
        .transpose(&[0, 2, 1, 3])?
        .reshape(&[1, rows, 2048])?;
    let residual = x.add(&attention.matmul(&weights.o)?)?;
    let post_norm = model.norm(&residual, &weights.post_norm)?;
    Ok((residual, post_norm, [keys, values]))
}

/// Run prefill with at most two logically admitted chunks.
///
/// Work for the look-ahead chunk may be evaluated, but `model.states` and
/// `model.offset` are replaced only when a chunk reaches the final layer and
/// retires in order. A cancellation callback therefore never commits any
/// later, unaccepted chunk.
#[cfg(feature = "coreml")]
pub(super) fn run(
    model: &mut MiniCpm5,
    ids: &[u32],
    plan: PrefillPlan,
    boundary: &mut dyn FnMut(GenerationBoundary) -> Result<bool>,
) -> Result<Option<Array>> {
    if model.prefill_mode != PrefillMode::RollingK2
        || model.variant != Variant::Compiled
        || model.weights.layers.len() != LAYERS
        || model.ane.len() != LAYERS
        || model.ane.iter().any(Option::is_none)
        || model.states.len() != 2 * LAYERS
    {
        return Err(Error::Contract(
            "rolling_k2 requires compiled MiniCPM5-2B, 42 ANE MLP layers, and prepared KV",
        ));
    }
    let ranges: Vec<_> = plan.chunks().collect();
    if ranges.is_empty() || ranges.iter().any(|range| range.len() != 1024) {
        return Err(Error::Contract(
            "rolling_k2 currently requires complete 1024-token chunks",
        ));
    }

    let stream = model.backend.stream();
    let previous = std::mem::take(&mut model.states);
    if previous.len() != 2 * LAYERS {
        return Err(Error::Contract("rolling_k2 received malformed KV state"));
    }
    // Move the prepared KV handles into the scheduler. Keeping `previous`
    // alive after cloning these handles retained the complete initial KV set
    // until the whole rolling prefill returned, even after every layer had
    // advanced to a newer functional array.
    let mut previous = previous.into_iter();
    let mut kv = Vec::with_capacity(LAYERS);
    for _ in 0..LAYERS {
        let keys = previous
            .next()
            .ok_or(Error::Contract("rolling_k2 received malformed KV state"))?;
        let values = previous
            .next()
            .ok_or(Error::Contract("rolling_k2 received malformed KV state"))?;
        kv.push([keys, values]);
    }
    debug_assert!(previous.next().is_none());

    let count = ranges.len();
    let mut ready: Vec<Vec<Option<Array>>> = (0..LAYERS)
        .map(|_| (0..count).map(|_| None).collect())
        .collect();
    let mut snapshots: Vec<Vec<Option<[Array; 2]>>> = (0..LAYERS)
        .map(|_| (0..count).map(|_| None).collect())
        .collect();
    let mut next = [0usize; LAYERS];
    let mut pending = VecDeque::<Pending>::new();
    let mut retired = 0usize;
    let mut turn = 0usize;
    let mut final_logits = None;

    while retired < count {
        let limit = admitted_end(retired, count);
        while pending.len() < MAX_PENDING_HANDOFFS {
            let selected = (0..LAYERS)
                .map(|index| (turn + index) % LAYERS)
                .find(|&layer| {
                    let chunk = next[layer];
                    chunk < limit && (layer == 0 || ready[layer][chunk].is_some())
                });
            let Some(layer) = selected else { break };
            let chunk = next[layer];
            let range = ranges[chunk].clone();
            let x = if layer == 0 {
                let tokens: Vec<i32> = ids[range.clone()]
                    .iter()
                    .map(|&token| token as i32)
                    .collect();
                let tokens = Array::from_i32(stream, &[1, range.len()], &tokens)?;
                model.weights.embedding.take(&tokens, 0)?
            } else {
                ready[layer][chunk]
                    .take()
                    .ok_or(Error::Contract("rolling_k2 selected an unready task"))?
            };
            let (residual, normalized, updated) =
                attention(model, layer, &x, range.start, &kv[layer])?;
            let packed = super::super::ane::AneMlp::tiles(&normalized)?;
            stream.async_eval(&[packed.clone(), updated[0].clone(), updated[1].clone()])?;
            snapshots[layer][chunk] = Some(updated.clone());
            kv[layer] = updated;
            next[layer] += 1;
            turn = (layer + 1) % LAYERS;
            pending.push_back(Pending {
                layer,
                chunk,
                rows: range.len(),
                residual,
                packed,
            });
        }

        let task = pending
            .pop_front()
            .ok_or(Error::Contract("rolling_k2 scheduler deadlock"))?;
        let mlp = model.ane[task.layer]
            .as_ref()
            .ok_or(Error::Contract("rolling_k2 ANE layer disappeared"))?
            .predict(stream, &task.packed, task.rows)?;
        let output = task.residual.add(&mlp)?;
        stream.async_eval(std::slice::from_ref(&output))?;

        if task.layer + 1 < LAYERS {
            if ready[task.layer + 1][task.chunk].is_some() {
                return Err(Error::Contract("rolling_k2 produced a chunk twice"));
            }
            ready[task.layer + 1][task.chunk] = Some(output);
            continue;
        }

        if task.chunk != retired {
            return Err(Error::Contract(
                "rolling_k2 attempted out-of-order chunk retirement",
            ));
        }
        let mut committed = Vec::with_capacity(2 * LAYERS);
        for layer in 0..LAYERS {
            let pair = snapshots[layer][task.chunk]
                .take()
                .ok_or(Error::Contract("rolling_k2 retirement lacks a KV snapshot"))?;
            committed.extend(pair);
        }
        let end = ranges[task.chunk].end;
        let logits = if task.chunk + 1 == count {
            let normalized = model.norm(&output, &model.weights.norm)?;
            Some(
                normalized
                    .slice_axis(1, task.rows - 1, task.rows)?
                    .matmul(&model.weights.head)?,
            )
        } else {
            None
        };
        let mut materialize =
            Vec::with_capacity(1 + committed.len() + usize::from(logits.is_some()));
        materialize.push(output);
        materialize.extend(committed.iter().cloned());
        if let Some(logits) = &logits {
            materialize.push(logits.clone());
        }
        stream.eval(&materialize)?;
        model.states = committed;
        model.offset = end;
        model.last_taps = None;
        retired += 1;
        if !boundary(GenerationBoundary::PrefillProgress {
            consumed_tokens: end,
        })? {
            stream.synchronize()?;
            return Ok(None);
        }
        if logits.is_some() {
            final_logits = logits;
        }
    }

    if !pending.is_empty() || next != [count; LAYERS] {
        return Err(Error::Contract("rolling_k2 did not drain in order"));
    }
    final_logits.map(Some).ok_or(Error::Contract(
        "rolling_k2 final chunk did not produce logits",
    ))
}

#[cfg(not(feature = "coreml"))]
pub(super) fn run(
    _model: &mut MiniCpm5,
    _ids: &[u32],
    _plan: PrefillPlan,
    _boundary: &mut dyn FnMut(GenerationBoundary) -> Result<bool>,
) -> Result<Option<Array>> {
    Err(Error::Contract("rolling_k2 requires the coreml feature"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_window_never_admits_more_than_two_chunks() {
        for count in [1, 2, 8, 16, 32] {
            for retired in 0..count {
                let end = admitted_end(retired, count);
                assert!(retired < end && end <= count);
                assert!(end - retired <= ROLLING_K);
            }
        }
    }

    #[test]
    fn explicit_modes_require_compiled_1024_chunk_plan() {
        for mode in [
            PrefillMode::Gpu,
            PrefillMode::AneSerial,
            PrefillMode::RollingK2,
        ] {
            assert!(mode
                .validate_static(Variant::Compiled, Some(PrefillChunk::Tokens1024))
                .is_ok());
            assert!(mode
                .validate_static(Variant::Public, Some(PrefillChunk::Tokens1024))
                .is_err());
            assert!(mode
                .validate_static(Variant::Compiled, Some(PrefillChunk::Tokens512))
                .is_err());
            assert!(mode
                .validate_plan(PrefillPlan::new(8192, PrefillChunk::Tokens1024).unwrap())
                .is_ok());
            assert!(mode
                .validate_plan(PrefillPlan::new(8192, PrefillChunk::Tokens512).unwrap())
                .is_err());
        }
    }
}
