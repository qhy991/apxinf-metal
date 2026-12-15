//! Single-kernel forms of two ordered elementwise chains, with the chains'
//! own rounding points. Each replaces several small dispatches with one; the
//! results are bit-identical to the composed operators on every dtype the
//! wrappers accept, which is what the kernels are written against.
use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};

/// The composed chains round after every product, so the compiler must not
/// contract a product and a sum into one fused multiply-add.
const NO_CONTRACTION: &str = "#pragma clang fp contract(off)\n";

/// `x * cos + rotate_half(x) * sin` over the whole head, where `rotate_half`
/// is `cat(-x[d/2:], x[:d/2])`. `x` is `[B, H, T, D]` with `D` even; `cos` and
/// `sin` are `[1, 1, T, D]` of the same dtype.
pub struct OrderedRope {
    kernel: MetalKernel,
}

impl OrderedRope {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            kernel: MetalKernel::new(
                stream,
                "apxinf_ordered_rope",
                &["x", "cos", "sin"],
                &["x_out"],
                include_str!("../native/ordered_rope.metal"),
                NO_CONTRACTION,
            )?,
        })
    }

    pub fn call(&self, x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
        let [batch, heads, length, width] = *x.shape() else {
            return Err(Error::Contract("rotary input must be [B, H, T, D]"));
        };
        if width == 0
            || width % 2 != 0
            || cos.shape() != [1, 1, length, width]
            || sin.shape() != cos.shape()
            || [x, cos, sin].iter().any(|a| a.dtype() != x.dtype())
            || !matches!(x.dtype(), MlxDType::BF16 | MlxDType::F16 | MlxDType::F32)
            || [batch, heads, length, width]
                .iter()
                .any(|&d| d == 0 || d > i32::MAX as usize / 2)
        {
            return Err(Error::Contract(
                "ordered rotary embedding requires float [B, H, T, D] with D even \
                 and [1, 1, T, D] cos/sin of the same dtype",
            ));
        }
        let work = batch * heads * length * (width / 2);
        // SAFETY: one thread per (b, h, t, column) with column < D/2. A thread
        // reads and writes only its own row's columns `column` and
        // `column + D/2`, and reads cos/sin at `t * D + column` and
        // `+ D/2`, all inside the guarded shapes. No two threads write the
        // same element.
        let out = unsafe {
            self.kernel.call(
                &[x.clone(), cos.clone(), sin.clone()],
                &[(x.shape(), x.dtype())],
                [work, 1, 1],
                [256, 1, 1],
                &[("T", TemplateArg::DType(x.dtype()))],
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }
}

/// `gate * sigmoid(gate) * up`, with the composed form's two rounding points
/// and MLX's own sigmoid formula. All three operands and the result share one
/// shape and dtype.
pub struct OrderedSwiglu {
    kernel: MetalKernel,
}

impl OrderedSwiglu {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            kernel: MetalKernel::new(
                stream,
                "apxinf_ordered_swiglu",
                &["gate", "up"],
                &["out"],
                include_str!("../native/ordered_swiglu.metal"),
                NO_CONTRACTION,
            )?,
        })
    }

    pub fn call(&self, gate: &Array, up: &Array) -> Result<Array> {
        let shape = gate.shape();
        if shape.is_empty()
            || up.shape() != shape
            || up.dtype() != gate.dtype()
            || !matches!(gate.dtype(), MlxDType::BF16 | MlxDType::F16 | MlxDType::F32)
            || gate.numel() == 0
            || gate.numel() > i32::MAX as usize
        {
            return Err(Error::Contract(
                "ordered SwiGLU requires non-empty float operands of one shape and dtype",
            ));
        }
        let count = gate.numel();
        // SAFETY: the kernel's bound is ELEMENT_COUNT = `count`, the product of
        // every dimension of the guarded shape. Thread `i` reads gate[i], up[i]
        // and writes out[i] only, and the guards bound all three to that count.
        let out = unsafe {
            self.kernel.call(
                &[gate.clone(), up.clone()],
                &[(shape, gate.dtype())],
                [count, 1, 1],
                [256, 1, 1],
                &[
                    ("T", TemplateArg::DType(gate.dtype())),
                    ("ELEMENT_COUNT", TemplateArg::Int(count as i32)),
                ],
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }
}

/// The router tail: from the scores and the partition order, the selected
/// experts and their normalized, scaled weights. `scores` and `order` are
/// `[rows, width]` F32 and U32; the results are `[rows, top_k]` I32 indices,
/// F32 weights, and the same weights rounded to the dtype of the expert
/// outputs, which is the cast the composed path does next.
pub struct OrderedRouteTail {
    kernel: MetalKernel,
}

impl OrderedRouteTail {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            kernel: MetalKernel::new(
                stream,
                "apxinf_ordered_route_tail",
                &["scores", "order", "epsilon", "scale"],
                &["route_out", "weight_out", "weight_t"],
                include_str!("../native/ordered_route_tail.metal"),
                NO_CONTRACTION,
            )?,
        })
    }

    pub fn call(
        &self,
        scores: &Array,
        order: &Array,
        epsilon: &Array,
        scale: &Array,
        top_k: usize,
        weight_dtype: MlxDType,
    ) -> Result<(Array, Array, Array)> {
        let [rows, width] = *scores.shape() else {
            return Err(Error::Contract("router scores must be [rows, width]"));
        };
        if rows == 0
            || top_k == 0
            || top_k > width
            || order.shape() != scores.shape()
            || scores.dtype() != MlxDType::F32
            || order.dtype() != MlxDType::U32
            || [epsilon, scale].iter().any(|a| a.dtype() != MlxDType::F32 || a.numel() != 1)
            || !matches!(weight_dtype, MlxDType::BF16 | MlxDType::F16 | MlxDType::F32)
            || [rows, width, top_k].iter().any(|&d| d > i32::MAX as usize / 2)
        {
            return Err(Error::Contract(
                "router tail requires F32 [rows, width] scores, U32 [rows, width] order, \
                 F32 scalar epsilon and scale, a float weight dtype, and 0 < top_k <= width",
            ));
        }
        let work = rows * top_k;
        // SAFETY: one thread per (row, slot), slot < top_k. It reads
        // order[row, width - top_k + k] for k <= slot and scores[row, ...] at
        // those experts, all inside the guarded [rows, width] shapes, and
        // writes exactly element [row, slot] of each of the three outputs.
        let mut out = unsafe {
            self.kernel.call(
                &[scores.clone(), order.clone(), epsilon.clone(), scale.clone()],
                &[
                    (&[rows, top_k], MlxDType::I32),
                    (&[rows, top_k], MlxDType::F32),
                    (&[rows, top_k], weight_dtype),
                ],
                [work, 1, 1],
                [256, 1, 1],
                &[
                    ("T", TemplateArg::DType(weight_dtype)),
                    ("TOP_K", TemplateArg::Int(top_k as i32)),
                    ("ROW_COUNT", TemplateArg::Int(rows as i32)),
                ],
            )?
        };
        let weights_t = out.pop().unwrap();
        let weights = out.pop().unwrap();
        Ok((out.pop().unwrap(), weights, weights_t))
    }
}

/// The router head: `scores = sigmoid(logits)` and `shifted = scores + bias`,
/// both `[rows, width]` F32.
pub struct OrderedRouterHead {
    kernel: MetalKernel,
}

impl OrderedRouterHead {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            kernel: MetalKernel::new(
                stream,
                "apxinf_ordered_router_head",
                &["logits", "bias"],
                &["scores", "shifted"],
                include_str!("../native/ordered_router_head.metal"),
                NO_CONTRACTION,
            )?,
        })
    }

    pub fn call(&self, logits: &Array, bias: &Array) -> Result<(Array, Array)> {
        let [rows, width] = *logits.shape() else {
            return Err(Error::Contract("router logits must be [rows, width]"));
        };
        if rows == 0
            || width == 0
            || bias.shape() != [width]
            || logits.dtype() != MlxDType::F32
            || bias.dtype() != MlxDType::F32
            || [rows, width].iter().any(|&d| d > i32::MAX as usize / 2)
        {
            return Err(Error::Contract(
                "router head requires F32 [rows, width] logits and F32 [width] bias",
            ));
        }
        // SAFETY: `rows * width` threads; thread `i` reads logits[i] and
        // bias[i % width] and writes scores[i] and shifted[i], all inside the
        // guarded shapes.
        let mut out = unsafe {
            self.kernel.call(
                &[logits.clone(), bias.clone()],
                &[(&[rows, width], MlxDType::F32), (&[rows, width], MlxDType::F32)],
                [rows * width, 1, 1],
                [256, 1, 1],
                &[
                    ("WIDTH", TemplateArg::Int(width as i32)),
                    ("ROW_COUNT", TemplateArg::Int(rows as i32)),
                ],
            )?
        };
        let shifted = out.pop().unwrap();
        Ok((out.pop().unwrap(), shifted))
    }
}

/// Two sums in one kernel: `x + (a + b)`, each rounded to the operand dtype.
/// All three operands and the result are `[rows, width]` of one float dtype.
pub struct OrderedPairSum {
    kernel: MetalKernel,
}

impl OrderedPairSum {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            kernel: MetalKernel::new(
                stream,
                "apxinf_ordered_pair_sum",
                &["x", "a", "b"],
                &["out"],
                include_str!("../native/ordered_pair_sum.metal"),
                NO_CONTRACTION,
            )?,
        })
    }

    pub fn call(&self, x: &Array, a: &Array, b: &Array) -> Result<Array> {
        let [rows, width] = *x.shape() else {
            return Err(Error::Contract("pair sum operands must be [rows, width]"));
        };
        if rows == 0
            || width == 0
            || a.shape() != x.shape()
            || b.shape() != x.shape()
            || [a, b].iter().any(|v| v.dtype() != x.dtype())
            || !matches!(x.dtype(), MlxDType::BF16 | MlxDType::F16 | MlxDType::F32)
            || [rows, width].iter().any(|&d| d > i32::MAX as usize / 2)
        {
            return Err(Error::Contract(
                "pair sum requires three float [rows, width] operands of one dtype",
            ));
        }
        // SAFETY: `rows * width` threads; thread `i` reads x[i], a[i], b[i] and
        // writes out[i], all inside the guarded shapes.
        let out = unsafe {
            self.kernel.call(
                &[x.clone(), a.clone(), b.clone()],
                &[(x.shape(), x.dtype())],
                [rows * width, 1, 1],
                [256, 1, 1],
                &[
                    ("T", TemplateArg::DType(x.dtype())),
                    ("WIDTH", TemplateArg::Int(width as i32)),
                    ("ROW_COUNT", TemplateArg::Int(rows as i32)),
                ],
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }
}

/// `attended * sigmoid(gate)` in one kernel, with MLX's own sigmoid rounding.
pub struct OrderedGate {
    kernel: MetalKernel,
}

impl OrderedGate {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            kernel: MetalKernel::new(
                stream,
                "apxinf_ordered_gate",
                &["attended", "gate"],
                &["out"],
                include_str!("../native/ordered_gate.metal"),
                NO_CONTRACTION,
            )?,
        })
    }

    pub fn call(&self, attended: &Array, gate: &Array) -> Result<Array> {
        let shape = attended.shape();
        if shape.is_empty()
            || gate.shape() != shape
            || gate.dtype() != attended.dtype()
            || !matches!(attended.dtype(), MlxDType::BF16 | MlxDType::F16 | MlxDType::F32)
            || attended.numel() == 0
            || attended.numel() > i32::MAX as usize
        {
            return Err(Error::Contract(
                "ordered gate requires non-empty float operands of one shape and dtype",
            ));
        }
        let count = attended.numel();
        // SAFETY: the kernel's bound is ELEMENT_COUNT = `count`; thread `i`
        // reads attended[i], gate[i] and writes out[i] only.
        let out = unsafe {
            self.kernel.call(
                &[attended.clone(), gate.clone()],
                &[(shape, attended.dtype())],
                [count, 1, 1],
                [256, 1, 1],
                &[
                    ("T", TemplateArg::DType(attended.dtype())),
                    ("ELEMENT_COUNT", TemplateArg::Int(count as i32)),
                ],
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(a: &Array) -> Vec<f32> {
        a.to_f32_vec().unwrap()
    }

    fn same_bits(a: &Array, b: &Array) -> bool {
        a.to_bytes().unwrap() == b.to_bytes().unwrap()
    }

    /// Every kernel against the chain it replaces, on several rows so a
    /// per-row indexing mistake cannot hide.
    #[test]
    fn ordered_route_tail_matches_the_composed_chain_bit_for_bit() {
        let stream = Stream::metal(0).unwrap();
        let kernel = OrderedRouteTail::new(&stream).unwrap();
        let (rows, width, top_k) = (3, 160, 16);
        let scores_data: Vec<f32> = (0..rows * width).map(|i| ((i as f32) * 0.37).sin() * 4.0).collect();
        let scores = Array::from_f32(&stream, &[rows, width], &scores_data).unwrap();
        // A permutation per row: the tail of it is the selection.
        let mut order_data = Vec::new();
        for row in 0..rows {
            let mut order: Vec<u32> = (0..width as u32).collect();
            order.sort_by_key(|&e| {
                let v = scores_data[row * width + e as usize];
                (v * 1000.0) as i64 + (e as i64) * 7
            });
            order_data.extend(order);
        }
        let order_bytes: Vec<u8> = order_data.iter().flat_map(|x| x.to_ne_bytes()).collect();
        let order = Array::from_bytes(&stream, &[rows, width], MlxDType::U32, &order_bytes).unwrap();
        let epsilon = Array::scalar(&stream, 1e-20, MlxDType::F32).unwrap();
        let scale = Array::scalar(&stream, 3.66, MlxDType::F32).unwrap();

        let picked = order.slice_axis(1, width - top_k, width).unwrap();
        let composed_indices = picked.reshape(&[rows, top_k]).unwrap().cast(MlxDType::I32).unwrap();
        let weights = scores.take_along_axis(&picked, 1).unwrap();
        let total = weights.sum(&[1], true).unwrap();
        let composed_weights = weights.div(&total.add(&epsilon).unwrap()).unwrap().mul(&scale).unwrap();
        let (indices, fused_weights, fused_weights_t) =
            kernel.call(&scores, &order, &epsilon, &scale, top_k, MlxDType::BF16).unwrap();
        assert!(same_bits(&indices, &composed_indices), "route indices differ");
        assert!(same_bits(&fused_weights, &composed_weights), "route weights differ");
        assert!(
            same_bits(&fused_weights_t, &composed_weights.cast(MlxDType::BF16).unwrap()),
            "route weight cast differs"
        );
    }

    #[test]
    fn ordered_router_head_matches_the_composed_chain_bit_for_bit() {
        let stream = Stream::metal(0).unwrap();
        let kernel = OrderedRouterHead::new(&stream).unwrap();
        let (rows, width) = (3, 160);
        let data: Vec<f32> = (0..rows * width).map(|i| (i as f32) * 0.37 - 28.0).collect();
        let bias_data: Vec<f32> = (0..width).map(|i| ((i as f32) * 0.11).sin()).collect();
        let logits = Array::from_f32(&stream, &[rows, width], &data).unwrap();
        let bias = Array::from_f32(&stream, &[width], &bias_data).unwrap();
        let composed_scores = logits.sigmoid().unwrap();
        let composed_shifted = composed_scores.add(&bias).unwrap();
        let (scores, shifted) = kernel.call(&logits, &bias).unwrap();
        assert!(same_bits(&scores, &composed_scores), "router scores differ");
        assert!(same_bits(&shifted, &composed_shifted), "router shifted scores differ");
    }

    #[test]
    fn ordered_pair_sum_matches_the_composed_chain_bit_for_bit() {
        let stream = Stream::metal(0).unwrap();
        let kernel = OrderedPairSum::new(&stream).unwrap();
        let (rows, width) = (2, 2048);
        let n = rows * width;
        let make = |seed: f32| {
            Array::from_f32(&stream, &[rows, width], &(0..n).map(|i| ((i as f32) * 0.013 + seed).sin() * 4.0).collect::<Vec<_>>())
                .unwrap()
                .cast(MlxDType::BF16)
                .unwrap()
        };
        let (x, a, b) = (make(0.0), make(1.7), make(3.1));
        let composed = x.add(&a.add(&b).unwrap()).unwrap();
        let fused = kernel.call(&x, &a, &b).unwrap();
        assert!(same_bits(&fused, &composed), "pair sum differs from the two composed adds");
        // The inner sum must round before the outer one, so the result differs
        // from a single float sum of all three.
        let xs = x.to_f32_vec().unwrap();
        let as_ = a.to_f32_vec().unwrap();
        let bs = b.to_f32_vec().unwrap();
        let direct: Vec<f32> = (0..n).map(|i| xs[i] + as_[i] + bs[i]).collect();
        assert_ne!(fused.to_f32_vec().unwrap(), direct, "test data cannot tell the two orders apart");
    }

    #[test]
    fn ordered_gate_matches_the_composed_chain_bit_for_bit() {
        let stream = Stream::metal(0).unwrap();
        let kernel = OrderedGate::new(&stream).unwrap();
        let n = 7 * 4096;
        let gate_data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.0011 - 4.0).collect();
        let attended_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).sin()).collect();
        let gate = Array::from_f32(&stream, &[1, 7, 4096], &gate_data).unwrap().cast(MlxDType::BF16).unwrap();
        let attended = Array::from_f32(&stream, &[1, 7, 4096], &attended_data).unwrap().cast(MlxDType::BF16).unwrap();
        let composed = attended.mul(&gate.sigmoid().unwrap()).unwrap();
        let fused = kernel.call(&attended, &gate).unwrap();
        assert!(same_bits(&fused, &composed), "gate differs from the composed chain");
    }

    /// The kernel must reproduce the composed chain bit for bit, including
    /// the sign flip, the half split and every BF16 rounding point.
    #[test]
    fn ordered_rope_matches_the_composed_chain_bit_for_bit() {
        let stream = Stream::metal(0).unwrap();
        let kernel = OrderedRope::new(&stream).unwrap();
        let (batch, heads, length, width) = (2, 3, 5, 8);
        let n = batch * heads * length * width;
        let data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
        let tables: Vec<f32> = (0..length * width).map(|i| ((i as f32) * 0.21).cos()).collect();
        let x = Array::from_f32(&stream, &[batch, heads, length, width], &data)
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap();
        let cos = Array::from_f32(&stream, &[1, 1, length, width], &tables)
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap();
        let sin = Array::from_f32(&stream, &[1, 1, length, width], &tables)
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap();
        let half = width / 2;
        let a = x.slice_axis(3, half, width).unwrap().neg().unwrap();
        let b = x.slice_axis(3, 0, half).unwrap();
        let rotated = Array::concat(&[&a, &b], 3).unwrap();
        let composed = x.mul(&cos).unwrap().add(&rotated.mul(&sin).unwrap()).unwrap();
        let fused = kernel.call(&x, &cos, &sin).unwrap();
        assert_eq!(fused.shape(), composed.shape());
        let (a, b) = (fused.to_bytes().unwrap(), composed.to_bytes().unwrap());
        let differing = a.chunks(2).zip(b.chunks(2)).filter(|(x, y)| x != y).count();
        assert_eq!(differing, 0, "rope differs from the composed chain in {differing} of {} elements", a.len() / 2);
        // The rotation must actually move values, or the check proves nothing.
        assert!(values(&fused) != values(&x));
    }

    #[test]
    fn ordered_swiglu_matches_the_composed_chain_bit_for_bit() {
        let stream = Stream::metal(0).unwrap();
        let kernel = OrderedSwiglu::new(&stream).unwrap();
        // A wide spread of magnitudes, both signs, zero and the saturation
        // tails, so every branch and rounding corner of the sigmoid is hit.
        let n = 64 * 5 * 16;
        let gate_data: Vec<f32> = (0..n)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                match i % 7 {
                    0 => 0.0,
                    1 => sign * 1e-4,
                    2 => sign * 0.37,
                    3 => sign * 2.9,
                    4 => sign * 11.3,
                    5 => sign * 40.0,
                    _ => sign * 250.0,
                }
            })
            .collect();
        let up_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).cos() * 2.0).collect();
        // Rank 5, as the routed experts' activations are in the model: an
        // element count taken from the first three dimensions alone would
        // compute a third of the tensor and leave the rest untouched.
        let shape = [1, 64, 5, 1, 16];
        let gate = Array::from_f32(&stream, &shape, &gate_data)
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap();
        let up = Array::from_f32(&stream, &shape, &up_data)
            .unwrap()
            .cast(MlxDType::BF16)
            .unwrap();
        let composed = gate
            .mul(&gate.sigmoid().unwrap())
            .unwrap()
            .mul(&up)
            .unwrap();
        let fused = kernel.call(&gate, &up).unwrap();
        let (a, b) = (fused.to_bytes().unwrap(), composed.to_bytes().unwrap());
        let differing = a.chunks(2).zip(b.chunks(2)).filter(|(x, y)| x != y).count();
        if differing > 0 {
            // Diagnosis: the first few inputs whose result differs, with both
            // results as floats.
            let f = fused.to_f32_vec().unwrap();
            let c = composed.to_f32_vec().unwrap();
            let g = gate.to_f32_vec().unwrap();
            let u = up.to_f32_vec().unwrap();
            for i in 0..n {
                if a[2 * i..2 * i + 2] != b[2 * i..2 * i + 2] {
                    println!("gate {:12.6} up {:9.5} fused {:12.7} composed {:12.7}", g[i], u[i], f[i], c[i]);
                }
            }
        }
        assert_eq!(differing, 0, "swiglu differs from the composed chain in {differing} of {} elements", a.len() / 2);
        assert!(values(&fused) != values(&gate));
        assert_eq!(values(&fused).len(), n);
    }
}
