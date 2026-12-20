use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};
use metalinfer::{specs, DType, KernelSpec};

/// Frozen gate/up pairs sharing one decode kernel. Packing preserves BF16
/// weights exactly. Accumulation order can differ from MLX matmul.
pub struct LosslessSwiGlu {
    gemv: Launch<1>,
    pairs: Vec<[Array; 5]>,
    k: usize,
    n: usize,
}

/// Frozen BF16 matrices of one geometry. Each layer shares the launch and
/// supplies its own planes and original rows for the raw fallback.
pub struct LosslessLinear {
    gemv: Launch<1>,
    matrices: Vec<[Array; 4]>,
}

struct Launch<const OUTPUTS: usize> {
    kernel: MetalKernel,
    outputs: [(Vec<usize>, MlxDType); OUTPUTS],
    templates: Vec<(&'static str, TemplateArg)>,
    grid: [usize; 3],
    group: [usize; 3],
}

const BAD_SPEC: Error = Error::Contract("unsupported MetalInfer shared BF16 descriptor");

impl<const OUTPUTS: usize> Launch<OUTPUTS> {
    fn new(
        stream: &Stream,
        (spec, grid, group): (KernelSpec, [usize; 3], [usize; 3]),
    ) -> Result<Self> {
        let d = spec.to_mlx_descriptor(grid, group);
        if !d.row_contiguous || d.atomic_outputs || d.init_value.is_some() {
            return Err(BAD_SPEC);
        }
        let outputs = d
            .output_shapes
            .into_iter()
            .zip(d.output_dtypes)
            .map(|(shape, dtype)| {
                let dtype = match dtype {
                    DType::U32 => MlxDType::U32,
                    DType::U8 => MlxDType::U8,
                    DType::BF16 => MlxDType::BF16,
                    _ => return Err(BAD_SPEC),
                };
                Ok((shape, dtype))
            })
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| BAD_SPEC)?;
        let templates = d
            .templates
            .into_iter()
            .map(|(name, arg)| match arg {
                metalinfer::TemplateArg::Int(v) => Ok((name, TemplateArg::Int(v))),
                _ => Err(BAD_SPEC),
            })
            .collect::<Result<_>>()?;
        let kernel = MetalKernel::new(
            stream,
            &d.name,
            &d.input_names.iter().map(String::as_str).collect::<Vec<_>>(),
            &d.output_names
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            &d.source,
            &d.header,
        )?;
        Ok(Self {
            kernel,
            outputs,
            templates,
            grid: d.grid,
            group: d.threadgroup,
        })
    }

    // The caller must bind the exact input geometry and order of this spec.
    unsafe fn run(&self, inputs: &[Array]) -> Result<[Array; OUTPUTS]> {
        let outputs = self.outputs.each_ref().map(|(s, t)| (s.as_slice(), *t));
        unsafe {
            self.kernel
                .call(inputs, &outputs, self.grid, self.group, &self.templates)?
        }
        .try_into()
        .map_err(|_| BAD_SPEC)
    }
}

impl LosslessSwiGlu {
    /// Pack uniform BF16 `[N, K]` pairs in layer order. Retain both original
    /// arrays for groups where MetalInfer emits the raw descriptor 255.
    pub fn prepare(stream: &Stream, weights: &[(Array, Array)]) -> Result<Self> {
        let Some((first, _)) = weights.first() else {
            return Err(Error::Contract(
                "lossless SwiGLU requires at least one pair",
            ));
        };
        let [n, k] = *first.shape() else {
            return Err(Error::Contract("lossless SwiGLU requires [N, K] weights"));
        };
        if k == 0 || k % 128 != 0 || n == 0 || n > i32::MAX as usize / 2 / k {
            return Err(Error::Contract(
                "lossless SwiGLU requires K divisible by 128 and 2NK within i32",
            ));
        }
        let valid = |w: &Array| w.dtype() == MlxDType::BF16 && w.shape() == [n, k];
        if weights.iter().any(|(gate, up)| !valid(gate) || !valid(up)) {
            return Err(Error::Contract(
                "lossless SwiGLU requires matching BF16 [N, K] pairs",
            ));
        }
        let pack = Launch::<3>::new(stream, specs::lossless_bf16_shared_pack(k, n, true))?;
        let gemv = Launch::new(stream, specs::lossless_bf16_shared_gemv(1, k, n, true))?;
        let mut pairs = Vec::with_capacity(weights.len());
        let mut pending = Vec::with_capacity(3 * weights.len());
        for (gate, up) in weights {
            // SAFETY: Stream::inputs checks identity. MLX supplies contiguous rows. Each of
            // G = 2NK/128 SIMD groups reads 128 values from one gate or up row
            // and exclusively writes 32 U32, 16 U32 and one U8 in its planes.
            let planes = unsafe { pack.run(&[gate.clone(), up.clone()])? };
            pending.extend_from_slice(&planes);
            let [payload, exponent, descriptors] = planes;
            pairs.push([payload, exponent, descriptors, gate.clone(), up.clone()]);
        }
        stream.eval(&pending)?;
        Ok(Self { gemv, pairs, k, n })
    }

    /// Compute silu(gate(x)) * up(x) for one BF16 [1, 1, K] activation.
    pub fn call(&self, index: usize, x: &Array) -> Result<Array> {
        self.project(x, self.operands(index)?)
    }

    /// Explicit layer inputs for a compiled graph. Keep the launch fixed and
    /// pass these arrays to each invocation, including trace preparation.
    pub fn operands(&self, index: usize) -> Result<&[Array; 5]> {
        self.pairs
            .get(index)
            .ok_or(Error::Contract("lossless SwiGLU pair index out of bounds"))
    }

    /// Project with graph arguments in the order returned by [Self::operands].
    pub fn call_traced(&self, x: &Array, operands: &[Array]) -> Result<Array> {
        let operands: &[Array; 5] = operands.try_into().map_err(|_| BAD_SPEC)?;
        if operands
            .iter()
            .zip(&self.pairs[0])
            .any(|(a, expected)| a.dtype() != expected.dtype() || a.shape() != expected.shape())
        {
            return Err(Error::Contract("invalid lossless SwiGLU graph operands"));
        }
        self.project(x, operands)
    }

    fn project(&self, x: &Array, operands: &[Array; 5]) -> Result<Array> {
        if x.dtype() != MlxDType::BF16 || x.shape() != [1, 1, self.k] {
            return Err(Error::Contract(
                "lossless SwiGLU requires BF16 [1, 1, K] input",
            ));
        }
        let [payload, exponent, descriptors, gate, up] = operands;
        // SAFETY: prepared or trace-checked geometry. Each U8 descriptor
        // addresses only the current group, including the raw fallback.
        let [y] = unsafe {
            self.gemv.run(&[
                payload.clone(),
                exponent.clone(),
                descriptors.clone(),
                gate.clone(),
                up.clone(),
                x.reshape(&[1, self.k])?,
            ])?
        };
        y.reshape(&[1, 1, self.n])
    }
}

impl LosslessLinear {
    pub fn prepare(stream: &Stream, weight: &Array) -> Result<Self> {
        Self::prepare_many(stream, std::slice::from_ref(weight))
    }

    /// Pack all layers with one launch configuration and one evaluation.
    pub fn prepare_many(stream: &Stream, weights: &[Array]) -> Result<Self> {
        let first = weights.first().ok_or(BAD_SPEC)?;
        let [n, k] = *first.shape() else {
            return Err(Error::Contract(
                "lossless projection requires [N, K] weights",
            ));
        };
        if k == 0
            || k % 128 != 0
            || n == 0
            || n > i32::MAX as usize / k
            || weights
                .iter()
                .any(|w| w.dtype() != MlxDType::BF16 || w.shape() != [n, k])
        {
            return Err(Error::Contract("invalid lossless BF16 projection geometry"));
        }
        let pack = Launch::<3>::new(stream, specs::lossless_bf16_shared_pack(k, n, false))?;
        let mut matrices = Vec::with_capacity(weights.len());
        let mut pending = Vec::with_capacity(3 * weights.len());
        for weight in weights {
            // SAFETY: NK/128 disjoint groups, each with 128 contiguous BF16 values.
            let planes = unsafe { pack.run(std::slice::from_ref(weight))? };
            pending.extend_from_slice(&planes);
            let [payload, exponent, descriptors] = planes;
            matrices.push([payload, exponent, descriptors, weight.clone()]);
        }
        stream.eval(&pending)?;
        Ok(Self {
            gemv: Launch::new(stream, specs::lossless_bf16_shared_gemv(1, k, n, false))?,
            matrices,
        })
    }

    pub fn operands(&self, index: usize) -> Result<&[Array; 4]> {
        self.matrices
            .get(index)
            .ok_or(Error::Contract("lossless linear layer index out of bounds"))
    }

    /// Single-matrix projection, including a tied output head.
    pub fn call(&self, x: &Array) -> Result<Array> {
        let [only] = self.matrices.as_slice() else {
            return Err(Error::Contract(
                "multi-layer projection needs explicit operands",
            ));
        };
        self.project(x, only)
    }

    /// Project with explicit layer operands in the order returned by [Self::operands].
    pub fn call_traced(&self, x: &Array, operands: &[Array]) -> Result<Array> {
        let operands: &[Array; 4] = operands.try_into().map_err(|_| BAD_SPEC)?;
        if operands
            .iter()
            .zip(&self.matrices[0])
            .any(|(a, b)| a.dtype() != b.dtype() || a.shape() != b.shape())
        {
            return Err(Error::Contract("invalid lossless linear graph operands"));
        }
        self.project(x, operands)
    }

    fn project(&self, x: &Array, operands: &[Array; 4]) -> Result<Array> {
        let [payload, exponent, descriptors, weight] = operands;
        let [n, k] = *weight.shape() else {
            return Err(BAD_SPEC);
        };
        if x.dtype() != MlxDType::BF16 || x.shape() != [1, 1, k] {
            return Err(Error::Contract(
                "lossless projection requires BF16 [1, 1, K] input",
            ));
        }
        // SAFETY: matched planes and original [N,K] source. Both fallback
        // bindings alias the same immutable weight in the single-matrix ABI.
        let [out] = unsafe {
            self.gemv.run(&[
                payload.clone(),
                exponent.clone(),
                descriptors.clone(),
                weight.clone(),
                weight.clone(),
                x.reshape(&[1, k])?,
            ])?
        };
        out.reshape(&[1, 1, n])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_descriptors_round_trip_and_invalid_pairs_fail_before_launch() -> Result<()> {
        let stream = Stream::cpu()?;
        let bytes = [0, 1, 127, 255];
        let array = Array::from_bytes(&stream, &[4], MlxDType::U8, &bytes)?;
        assert_eq!(array.dtype(), MlxDType::U8);
        assert_eq!(array.to_bytes()?, bytes);

        let w = Array::zeros(&stream, &[1, 128], MlxDType::BF16)?;
        let bad_k = Array::zeros(&stream, &[1, 129], MlxDType::BF16)?;
        let huge = w.broadcast_to(&[1 << 23, 128])?;
        for invalid in [
            bad_k.clone(),
            w.cast(MlxDType::F32)?,
            w.reshape(&[128])?,
            w.broadcast_to(&[1 << 24, 128])?,
        ] {
            assert!(matches!(
                LosslessLinear::prepare(&stream, &invalid),
                Err(Error::Contract(_))
            ));
        }
        assert!(LosslessLinear::prepare_many(&stream, &[]).is_err());
        assert!(LosslessLinear::prepare_many(&stream, &[w.clone(), bad_k.clone()]).is_err());
        for weights in [
            vec![],
            vec![(bad_k.clone(), bad_k)],
            vec![(huge.clone(), huge)],
            vec![(w.clone(), w.cast(MlxDType::F32)?)],
            vec![(w.clone(), w.reshape(&[128])?)],
            vec![
                (w.clone(), w.clone()),
                (w.clone(), w.broadcast_to(&[2, 128])?),
            ],
        ] {
            assert!(matches!(
                LosslessSwiGlu::prepare(&stream, &weights),
                Err(Error::Contract(_))
            ));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires shared Metal qualification lock"]
    fn shared_swiglu_matches_mlx_with_mixed_raw_and_packed_groups() -> Result<()> {
        let stream = Stream::metal(0)?;
        // Odd N exercises the partial final tile. Exact binary fractions keep
        // the projection sums independent of the two kernels' reduction order.
        const N: usize = 5;
        const K: usize = 2048;
        let weight = |side: usize| {
            let values = (0..N * K)
                .map(|i| {
                    let row = i / K;
                    let wide = (i / 128) % 2 == side;
                    if wide && i % 2 == 0 {
                        0.0
                    } else {
                        let sign = if side == 0 { 1.0 } else { -1.0 };
                        sign * (4 + row + side + i % 3) as f32 / 8.0
                    }
                })
                .collect::<Vec<_>>();
            Array::from_f32(&stream, &[N, K], &values)?.cast(MlxDType::BF16)
        };
        let (gate, up) = (weight(0)?, weight(1)?);
        let inf =
            Array::from_f32(&stream, &[N, K], &vec![f32::INFINITY; N * K])?.cast(MlxDType::BF16)?;
        let pairs = [(gate.clone(), up.clone()), (up, gate), (inf.clone(), inf)];
        let before = stream.counters();
        let op = LosslessSwiGlu::prepare(&stream, &pairs)?;
        assert_eq!(stream.counters().eval_calls, before.eval_calls + 1);
        assert_eq!(stream.counters().downloads_bytes, before.downloads_bytes);
        let descriptors = op.operands(0)?[2].to_bytes()?;
        assert_eq!(descriptors.len(), 2 * N * K / 128);
        for (i, &base) in descriptors.iter().enumerate() {
            assert_eq!(base == 255, i % 2 == (i / (K / 128)) % 2);
        }
        assert!(op.operands(2)?[2].to_bytes()?.iter().all(|&v| v == 255));

        let x = Array::from_f32(&stream, &[1, 1, K], &[1.0 / K as f32; K])?.cast(MlxDType::BF16)?;
        // Replay a compiled linear projection with a different layer's
        // planes and raw fallback rows. Neither may be captured at trace time.
        let matrices = [pairs[0].0.clone(), pairs[1].0.clone()];
        let linear = std::rc::Rc::new(LosslessLinear::prepare_many(&stream, &matrices)?);
        assert!(linear.call(&x).is_err());
        assert!(linear.operands(matrices.len()).is_err());
        let trace = linear.clone();
        let compiled = crate::Compiled::new(&stream, 1, move |args| {
            Ok(vec![trace.call_traced(&args[0], &args[1..])?])
        })?;
        let mut args = vec![x.clone()];
        args.extend_from_slice(linear.operands(0)?);
        let first = compiled.prepare(&args)?;
        args[1..].clone_from_slice(linear.operands(1)?);
        let second = compiled.call(&args)?;
        for (y, matrix) in [first, second].iter().zip(&matrices) {
            assert_eq!(
                y[0].to_bytes()?,
                x.matmul(&matrix.transpose(&[1, 0])?)?.to_bytes()?
            );
        }
        args.swap(1, 2);
        assert!(linear.call_traced(&x, &args[1..]).is_err());
        assert!(linear.call_traced(&x, &args[1..4]).is_err());
        for (index, (gate, up)) in pairs[..2].iter().enumerate() {
            let before = stream.counters();
            let y = op.call(index, &x)?;
            assert_eq!(stream.counters(), before);
            assert_eq!(y.shape(), [1, 1, N]);
            assert_eq!(y.dtype(), MlxDType::BF16);
            let g = x.matmul(&gate.transpose(&[1, 0])?)?;
            let head = LosslessLinear::prepare(&stream, gate)?;
            assert_eq!(head.call(&x)?.to_bytes()?, g.to_bytes()?);
            assert!(head.call(&x.reshape(&[1, K])?).is_err());
            let u = x.matmul(&up.transpose(&[1, 0])?)?;
            let eager = g.mul(&g.sigmoid()?)?.mul(&u)?;
            assert_eq!(y.to_f32_vec()?, eager.to_f32_vec()?);
        }

        let mut invalid = op.operands(0)?.clone();
        invalid.swap(0, 1);
        assert!(op.call_traced(&x, &invalid).is_err());
        assert!(op.call_traced(&x, &invalid[..4]).is_err());
        let op = std::rc::Rc::new(op);
        let trace_op = op.clone();
        let block = crate::Compiled::new(&stream, 1, move |args| {
            Ok(vec![trace_op.call_traced(&args[0], &args[1..])?])
        })?;
        let mut args = vec![x.clone()];
        args.extend_from_slice(op.operands(0)?);
        let first = block.prepare(&args)?;
        args[1..].clone_from_slice(op.operands(1)?);
        let second = block.call(&args)?;
        assert_ne!(first[0].to_bytes()?, second[0].to_bytes()?);
        assert_eq!(second[0].to_bytes()?, op.call(1, &x)?.to_bytes()?);

        assert!(op.call(pairs.len(), &x).is_err());
        assert!(op.call(0, &x.reshape(&[1, K])?).is_err());
        assert!(op.call(0, &x.cast(MlxDType::F32)?).is_err());
        let other = Stream::metal(0)?;
        assert!(LosslessSwiGlu::prepare(&other, &pairs).is_err());
        assert!(op
            .call(0, &Array::zeros(&other, &[1, 1, K], MlxDType::BF16)?)
            .is_err());
        Ok(())
    }
}
