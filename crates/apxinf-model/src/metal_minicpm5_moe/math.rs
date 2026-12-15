//! MiniCPM5-15B's own ordered BF16 arithmetic and its routing reduction.
//!
//! The reference family computes attention and normalization the same way the
//! dense MiniCPM5 does, but the router is its own: sigmoid scores, a
//! bias-shifted selection, weights taken from the bias-free scores, and one
//! renormalization before the routing scale. Keeping that here means the
//! forward pass reads as the reference's shape, not as MLX calls.
use apxinf_core::{Error, Result};
use apxinf_mlx::fusions::{
    OrderedGate, OrderedPairSum, OrderedRope, OrderedRouteTail, OrderedRouterHead, OrderedSwiglu,
};
use apxinf_mlx::{Array, MlxDType, Stream};

/// RMSNorm. `fused` selects MLX's single-kernel form, which differs from the
/// ordered form in where it rounds: MLX keeps the normalized value in FP32
/// through the weight multiply. The ordered form is the reference's contract.
/// `epsilon` is the value, `epsilon_array` the same value already held on the
/// device as a scalar. The ordered form needs the array (building a scalar per
/// call would add two dispatches per norm); the fused kernel takes the float.
pub fn norm_with(
    x: &Array,
    weight: &Array,
    epsilon: f32,
    epsilon_array: &Array,
    fused: bool,
) -> Result<Array> {
    if fused {
        return x.fast_rms_norm(weight, epsilon);
    }
    let f = x.cast(MlxDType::F32)?;
    let variance = f.mul(&f)?.mean(&[-1], true)?;
    // The reference rounds the normalized value back to the input dtype BEFORE
    // multiplying the weight, so the product is BF16-by-BF16.
    weight.mul(&f.mul(&variance.add(epsilon_array)?.rsqrt()?)?.cast(x.dtype())?)
}

pub fn norm(x: &Array, weight: &Array, epsilon: f32, epsilon_array: &Array) -> Result<Array> {
    norm_with(x, weight, epsilon, epsilon_array, false)
}

/// Half-split rotation over the whole head: `cat(-x[d/2:], x[:d/2])`.
/// `fused` runs the same chain in one kernel with the same rounding points.
pub fn rotate(x: &Array, cos: &Array, sin: &Array, fused: Option<&OrderedRope>) -> Result<Array> {
    if let Some(kernel) = fused {
        return kernel.call(x, cos, sin);
    }
    let half = x.shape()[3] / 2;
    let a = x.slice_axis(3, half, x.shape()[3])?.neg()?;
    let b = x.slice_axis(3, 0, half)?;
    x.mul(cos)?.add(&Array::concat(&[&a, &b], 3)?.mul(sin)?)
}

/// Cosine and sine tables for every position up to `capacity`, over the whole
/// `head_dim`, with the checkpoint's base period.
pub fn tables(stream: &Stream, capacity: usize, theta: f32, head_dim: usize) -> Result<(Array, Array)> {
    let positions =
        Array::arange(stream, 0., capacity as f32, 1., MlxDType::F32)?.reshape(&[capacity, 1])?;
    let indices = Array::arange(stream, 0., head_dim as f32, 2., MlxDType::F32)?;
    let base = Array::scalar(stream, theta, MlxDType::F32)?;
    let divisor = Array::scalar(stream, head_dim as f32, MlxDType::F32)?;
    let one = Array::scalar(stream, 1., MlxDType::F32)?;
    let inverse = one
        .div(&base.pow(&indices.div(&divisor)?)?)?
        .reshape(&[1, head_dim / 2])?;
    let angles = Array::concat(&[&positions.mul(&inverse)?, &positions.mul(&inverse)?], 1)?;
    let cos = angles
        .cos()?
        .cast(MlxDType::BF16)?
        .reshape(&[1, 1, capacity, head_dim])?;
    let sin = angles
        .sin()?
        .cast(MlxDType::BF16)?
        .reshape(&[1, 1, capacity, head_dim])?;
    stream.eval(&[cos.clone(), sin.clone()])?;
    Ok((cos, sin))
}

pub fn causal_mask(positions: &Array, index: &Array, rows: usize) -> Result<Array> {
    let width = positions.shape()[0];
    let row_ids = Array::arange(positions.stream(), 0., rows as f32, 1., MlxDType::I32)?
        .reshape(&[rows, 1])?;
    positions
        .reshape(&[1, width])?
        .less_equal(&index.add(&row_ids)?)?
        .reshape(&[1, 1, rows, width])
}

/// `fused` runs the same chain in one kernel with the same rounding points;
/// the composed form is what the kernel was fitted against.
pub fn swiglu(gate: &Array, up: &Array, fused: Option<&OrderedSwiglu>) -> Result<Array> {
    if let Some(kernel) = fused {
        return kernel.call(gate, up);
    }
    // Same operation order as mlx_lm.models.activations.swiglu.
    gate.mul(&gate.sigmoid()?)?.mul(up)
}

/// The single-kernel elementwise chains, built once per model.
pub struct Fused {
    pub rope: OrderedRope,
    pub swiglu: OrderedSwiglu,
    pub route_tail: OrderedRouteTail,
    pub gate: OrderedGate,
    pub router_head: OrderedRouterHead,
    pub pair_sum: OrderedPairSum,
}

impl Fused {
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            rope: OrderedRope::new(stream)?,
            swiglu: OrderedSwiglu::new(stream)?,
            route_tail: OrderedRouteTail::new(stream)?,
            gate: OrderedGate::new(stream)?,
            router_head: OrderedRouterHead::new(stream)?,
            pair_sum: OrderedPairSum::new(stream)?,
        })
    }
}

/// The reference router tail: sigmoid scores, select the `top_k` experts with
/// the largest bias-shifted score, take their weights from the bias-free
/// scores, renormalize, then apply the routing scale.
///
/// Selection order is unspecified in the reference (`torch.topk` with
/// `sorted=False`), and `argpartition` is the least-work way to match that:
/// taking the tail of the partition yields the same set of experts in an
/// order the reference also leaves unconstrained.
///
/// `epsilon` and `scale` are the two constants of the tail, already held on the
/// device. Building them here instead would cost four dispatches per layer for
/// the same two values, so the caller owns them.
pub fn route(
    logits: &Array,
    bias: &Array,
    top_k: usize,
    epsilon: &Array,
    scale: &Array,
    fused: Option<&OrderedRouteTail>,
    head: Option<&OrderedRouterHead>,
    weight_dtype: MlxDType,
) -> Result<(Array, Array, Option<Array>)> {
    let (scores, shifted) = match head {
        Some(kernel) => kernel.call(logits, bias)?,
        None => {
            let scores = logits.sigmoid()?;
            let shifted = scores.add(bias)?;
            (scores, shifted)
        }
    };
    let last = scores.shape().len() - 1;
    let width = scores.shape()[last];
    let order = shifted.argpartition(width - top_k, last as i32)?;
    if let Some(kernel) = fused {
        let [rows, _] = *scores.shape() else {
            return Err(Error::Contract("router logits must be [rows, experts]"));
        };
        let (indices, weights, weights_t) =
            kernel.call(&scores, &order, epsilon, scale, top_k, weight_dtype)?;
        return Ok((indices, weights, Some(weights_t)));
    }
    let indices = order.slice_axis(last, width - top_k, width)?;
    let weights = scores.take_along_axis(&indices, last as i32)?;
    let total = weights.sum(&[last as i32], true)?;
    Ok((indices, weights.div(&total.add(epsilon)?)?.mul(scale)?, None))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_mask_excludes_future_rows_and_unused_capacity() {
        let stream = Stream::cpu().unwrap();
        for (position, rows, width) in [(0, 1, 256), (255, 8, 512), (65535, 1, 65536)] {
            let positions = Array::arange(&stream, 0., width as f32, 1., MlxDType::I32).unwrap();
            let index = Array::from_i32(&stream, &[1], &[position]).unwrap();
            let mask = causal_mask(&positions, &index, rows)
                .unwrap()
                .to_bytes()
                .unwrap();
            for row in 0..rows {
                for column in 0..width {
                    assert_eq!(
                        mask[row * width + column],
                        u8::from(column <= position as usize + row)
                    );
                }
            }
        }
    }

    /// Selection must follow the bias-shifted score while the weights must come
    /// from the bias-free score. A router that used the shifted value for both
    /// would renormalize to something else, so the weight is the observable.
    #[test]
    fn cpu_route_selects_on_the_biased_score_and_weights_the_bias_free_one() {
        let stream = Stream::cpu().unwrap();
        let logits = Array::from_f32(&stream, &[1, 4], &[0., 1., 2., 3.]).unwrap();
        // Shifts expert 0 far up and expert 2 far down, so the selected set is
        // [0, 3] even though the raw scores rank 3 highest and 0 lowest.
        let bias = Array::from_f32(&stream, &[4], &[10., 0., -10., 0.]).unwrap();
        let epsilon = Array::scalar(&stream, 1e-20, MlxDType::F32).unwrap();
        let scale = Array::scalar(&stream, 3.66, MlxDType::F32).unwrap();
        let (indices, weights, _) = route(&logits, &bias, 2, &epsilon, &scale, None, None, MlxDType::F32).unwrap();

        let selected = indices.to_f32_vec().unwrap();
        let mut ordered = selected.clone();
        ordered.sort_by(f32::total_cmp);
        assert_eq!(ordered, [0., 3.], "biased scores 10.5 and 0.953 win");

        let scores = logits.sigmoid().unwrap().to_f32_vec().unwrap();
        let total = scores[0] + scores[3];
        let got = weights.to_f32_vec().unwrap();
        assert_eq!(got.len(), 2);
        for (expert, weight) in selected.iter().zip(&got) {
            let expected = 3.66 * scores[*expert as usize] / total;
            assert!(
                (weight - expected).abs() < 1e-5,
                "expert {expert}: {weight} vs {expected}"
            );
        }
    }

    /// `route` must reproduce the Hugging Face reference
    /// (`MiniCPM5MoeTopkRouter`) on the recorded fixture: the same logits and
    /// correction bias must select the same expert set, and each selected
    /// expert must carry the reference's weight. The reference selects with
    /// `torch.topk(..., sorted=False)`, so neither side's order is meaningful
    /// and the indices are compared as sorted sets. Regenerate the fixture with
    /// `devlocal/minicpm5-15b-apxinf/scripts/generate_router_fixture.py`.
    #[test]
    fn cpu_route_matches_huggingface_reference_fixture() {
        use super::super::config::{ROUTED_EXPERTS, ROUTED_SCALING};

        let raw = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/minicpm5_moe_router.json"
        ))
        .expect("router fixture is present; regenerate it with the generator script");
        let fixture: serde_json::Value =
            serde_json::from_str(&raw).expect("router fixture is valid JSON");
        let cases = fixture["cases"].as_array().expect("fixture has a cases array");
        assert!(!cases.is_empty(), "fixture must carry at least one case");

        let stream = Stream::cpu().unwrap();
        let epsilon = Array::scalar(&stream, 1e-20, MlxDType::F32).unwrap();
        let scale = Array::scalar(&stream, ROUTED_SCALING, MlxDType::F32).unwrap();
        for case in cases {
            let name = case["name"].as_str().unwrap_or("<unnamed>");
            let rows: Vec<Vec<f64>> = case["logits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect())
                .collect();
            let width = rows[0].len();
            assert_eq!(width, 160, "{name}: fixture logit width");
            let mut logit_data = Vec::with_capacity(rows.len() * width);
            for row in &rows {
                assert_eq!(row.len(), width, "{name}: ragged logits");
                logit_data.extend(row.iter().map(|v| *v as f32));
            }
            let bias: Vec<f32> = case["bias"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            assert_eq!(bias.len(), width, "{name}: bias width");

            let logits = Array::from_f32(&stream, &[rows.len(), width], &logit_data).unwrap();
            let bias = Array::from_f32(&stream, &[width], &bias).unwrap();
            let (indices, weights, _) =
                route(&logits, &bias, ROUTED_EXPERTS, &epsilon, &scale, None, None, MlxDType::F32).unwrap();
            let got_indices: Vec<usize> =
                indices.to_f32_vec().unwrap().iter().map(|v| *v as usize).collect();
            let got_weights = weights.to_f32_vec().unwrap();
            assert_eq!(got_weights.len(), rows.len() * ROUTED_EXPERTS, "{name}: top-k width");

            let reference_indices = case["indices"].as_array().unwrap();
            let reference_weights = case["weights"].as_array().unwrap();
            assert_eq!(reference_indices.len(), rows.len(), "{name}: reference rows");

            for (row, (ref_indices, ref_weights)) in
                reference_indices.iter().zip(reference_weights).enumerate()
            {
                let mut want: Vec<(usize, f64)> = ref_indices
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .zip(
                        ref_weights
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_f64().unwrap()),
                    )
                    .collect();
                assert_eq!(want.len(), ROUTED_EXPERTS, "{name} row {row}: reference top-k");

                let mut got: Vec<(usize, f32)> = (0..ROUTED_EXPERTS)
                    .map(|k| {
                        (
                            got_indices[row * ROUTED_EXPERTS + k],
                            got_weights[row * ROUTED_EXPERTS + k],
                        )
                    })
                    .collect();

                // Order is unspecified on both sides, so compare sorted sets.
                got.sort_by_key(|(expert, _)| *expert);
                want.sort_by_key(|(expert, _)| *expert);
                let got_set: Vec<usize> = got.iter().map(|(expert, _)| *expert).collect();
                let want_set: Vec<usize> = want.iter().map(|(expert, _)| *expert).collect();
                assert_eq!(got_set, want_set, "{name} row {row}: selected expert set");

                for (expert, want_weight) in &want {
                    let got_weight = got
                        .iter()
                        .find(|(selected, _)| selected == expert)
                        .map(|(_, weight)| *weight)
                        .expect("every reference expert is selected by route");
                    assert!(
                        (got_weight as f64 - want_weight).abs() < 1e-5,
                        "{name} row {row} expert {expert}: route {got_weight} vs reference {want_weight}"
                    );
                }
            }
        }
    }
}
