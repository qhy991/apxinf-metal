//! CPU backend implementation.

use crate::{
    Backend, Device, Error, Graph, NormalGenerator, Result, SamplingBackend,
    Tensor, TokenSampler, TokenSamplingSpec,
};
use crate::kv_cache::{CpuKVCache, KvCache};
use crate::sampling::{CpuNormalGenerator, CpuTokenSampler};

/// CPU backend — all ops execute synchronously on the host.
pub struct CpuBackend;

impl CpuBackend {
    /// Non-causal GQA/MHA: Q [queries, heads, dim], K/V [keys, kv_heads, dim].
    /// All supplied keys are visible. Callers partition independent image batches.
    pub fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let qs = q.shape().dims();
        let ks = k.shape().dims();
        if qs.len() != 3
            || ks.len() != 3
            || k.shape() != v.shape()
            || qs.iter().any(|&n| n == 0)
            || ks.iter().any(|&n| n == 0)
            || qs[2] != ks[2]
            || qs[1] % ks[1] != 0
        {
            return Err(Error::Other("CPU attention: invalid Q/K/V geometry".into()));
        }
        let (nq, nh, d) = (qs[0], qs[1], qs[2]);
        let (nk, nkh) = (ks[0], ks[1]);
        let (q, k, v) = (q.as_f32()?, k.as_f32()?, v.as_f32()?);
        let mut output = vec![0.; nq * nh * d];
        let mut query = vec![0.; nq * d];
        let mut key_t = vec![0.; d * nk];
        let mut value = vec![0.; nk * d];
        let mut scores = vec![0.; nq * nk];
        let mut head_out = vec![0.; nq * d];
        for h in 0..nh {
            let kh = h / (nh / nkh);
            for t in 0..nq {
                query[t * d..(t + 1) * d]
                    .copy_from_slice(&q[(t * nh + h) * d..(t * nh + h + 1) * d]);
            }
            for t in 0..nk {
                for c in 0..d {
                    key_t[c * nk + t] = k[(t * nkh + kh) * d + c];
                }
                value[t * d..(t + 1) * d]
                    .copy_from_slice(&v[(t * nkh + kh) * d..(t * nkh + kh + 1) * d]);
            }
            crate::ops::sgemm(nq, d, nk, &query, &key_t, &mut scores);
            for row in scores.chunks_exact_mut(nk) {
                for x in row.iter_mut() {
                    *x /= (d as f32).sqrt();
                }
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.;
                for x in row.iter_mut() {
                    *x = (*x - max).exp();
                    sum += *x;
                }
                for x in row {
                    *x /= sum;
                }
            }
            crate::ops::sgemm(nq, nk, d, &scores, &value, &mut head_out);
            for t in 0..nq {
                output[(t * nh + h) * d..(t * nh + h + 1) * d]
                    .copy_from_slice(&head_out[t * d..(t + 1) * d]);
            }
        }
        Tensor::from_f32(vec![nq, nh, d], &output)
    }
}

impl SamplingBackend for CpuBackend {
    fn create_token_sampler(&self, spec: TokenSamplingSpec) -> Result<Box<dyn TokenSampler>> {
        Ok(Box::new(CpuTokenSampler::new(spec)?))
    }

    fn create_normal_generator(&self, output: Tensor) -> Result<Box<dyn NormalGenerator>> {
        Ok(Box::new(CpuNormalGenerator::new(output)?))
    }
}

impl Backend for CpuBackend {
    fn layer_norm(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor> {
        let dims = input.shape().dims();
        let cols = *dims
            .last()
            .ok_or_else(|| Error::Other("CPU LayerNorm: scalar input".into()))?;
        if cols == 0
            || weight.shape().dims() != [cols]
            || bias.shape().dims() != [cols]
            || !eps.is_finite()
            || eps <= 0.
        {
            return Err(Error::Other("CPU LayerNorm: invalid shape/epsilon".into()));
        }
        let (x, w, b) = (input.as_f32()?, weight.as_f32()?, bias.as_f32()?);
        let mut out = vec![0.; x.len()];
        for (row, dst) in x.chunks_exact(cols).zip(out.chunks_exact_mut(cols)) {
            let mean = row.iter().sum::<f32>() / cols as f32;
            let var = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / cols as f32;
            let inv = (var + eps).sqrt().recip();
            for c in 0..cols {
                dst[c] = (row[c] - mean) * inv * w[c] + b[c];
            }
        }
        Tensor::from_f32(dims.to_vec(), &out)
    }

    fn gelu_tanh(&self, input: &Tensor) -> Result<Tensor> {
        let out: Vec<_> = input
            .as_f32()?
            .iter()
            .map(|&x| {
                0.5 * x
                    * (1. + (std::f32::consts::FRAC_2_PI.sqrt() * (x + 0.044715 * x * x * x)).tanh())
            })
            .collect();
        Tensor::from_f32(input.shape().clone(), &out)
    }

    fn add_bias(&self, input: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let cols = *input.shape().dims().last().unwrap_or(&0);
        if cols == 0 || bias.shape().dims() != [cols] {
            return Err(Error::Other("CPU bias: invalid shape".into()));
        }
        let b = bias.as_f32()?;
        let out: Vec<_> = input
            .as_f32()?
            .iter()
            .enumerate()
            .map(|(i, x)| x + b[i % cols])
            .collect();
        Tensor::from_f32(input.shape().clone(), &out)
    }

    fn rms_norm(&self, input: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
        let data = input.as_f32()?;
        let w = weight.as_f32()?;
        let dims = input.shape().dims();
        let seq_len = dims[0];
        let hidden = dims[1];

        let mut out = vec![0.0f32; data.len()];
        for s in 0..seq_len {
            let row_start = s * hidden;
            let row = &data[row_start..row_start + hidden];
            let mean_sq: f32 = row.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
            let rms = (mean_sq + eps).sqrt();
            for (i, &val) in row.iter().enumerate() {
                out[row_start + i] = (val / rms) * w[i];
            }
        }
        Tensor::from_f32(dims.to_vec(), &out)
    }

    fn silu(&self, x: &Tensor) -> Result<Tensor> {
        let data = x.as_f32()?;
        let out: Vec<f32> = data.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
        Tensor::from_f32(x.shape().dims().to_vec(), &out)
    }

    fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let a_data = a.as_f32()?;
        let b_data = b.as_f32()?;
        let out: Vec<f32> = a_data.iter().zip(b_data.iter()).map(|(a, b)| a + b).collect();
        Tensor::from_f32(a.shape().dims().to_vec(), &out)
    }

    fn mul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let a_data = a.as_f32()?;
        let b_data = b.as_f32()?;
        let out: Vec<f32> = a_data.iter().zip(b_data.iter()).map(|(a, b)| a * b).collect();
        Tensor::from_f32(a.shape().dims().to_vec(), &out)
    }

    fn scale(&self, input: &Tensor, factor: f32) -> Result<Tensor> {
        let data = input.as_f32()?;
        let out: Vec<f32> = data.iter().map(|&v| v * factor).collect();
        Tensor::from_f32(input.shape().dims().to_vec(), &out)
    }

    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        a.matmul_cpu(b)
    }

    fn rope(&self, input: &Tensor, n_heads: usize, head_dim: usize,
            theta: f32, pos_offset: u32) -> Result<Tensor> {
        let data = input.as_f32()?;
        let dims = input.shape().dims();
        let seq_len = if dims.len() == 2 { 1 } else { dims[0] };
        let half_dim = head_dim / 2;

        let freqs: Vec<f32> = (0..half_dim)
            .map(|i| 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32))
            .collect();

        let mut out = vec![0.0f32; data.len()];
        for s in 0..seq_len {
            let pos = pos_offset as usize + s;
            for h in 0..n_heads {
                let base = s * n_heads * head_dim + h * head_dim;
                for i in 0..half_dim {
                    let angle = pos as f32 * freqs[i];
                    let cos_v = angle.cos();
                    let sin_v = angle.sin();
                    let x1 = data[base + i];
                    let x2 = data[base + half_dim + i];
                    out[base + i] = x1 * cos_v - x2 * sin_v;
                    out[base + half_dim + i] = x1 * sin_v + x2 * cos_v;
                }
            }
        }
        Tensor::from_f32(dims.to_vec(), &out)
    }

    fn embedding(&self, table: &Tensor, ids: &[u32]) -> Result<Tensor> {
        let table_data = table.as_f32()?;
        let embed_dim = table.shape().dims()[1];
        let seq_len = ids.len();

        let mut out = vec![0.0f32; seq_len * embed_dim];
        for (i, &tid) in ids.iter().enumerate() {
            let src_offset = tid as usize * embed_dim;
            let dst_offset = i * embed_dim;
            out[dst_offset..dst_offset + embed_dim]
                .copy_from_slice(&table_data[src_offset..src_offset + embed_dim]);
        }
        Tensor::from_f32(vec![seq_len, embed_dim], &out)
    }

    fn sdpa_decode(&self, q: &Tensor, kv: &mut dyn KvCache,
                   layer_idx: usize, n_heads: usize, n_kv_heads: usize,
                   head_dim: usize, kv_len: usize, max_seq_len: usize) -> Result<Tensor> {
        let _ = max_seq_len;
        let q_data = q.as_f32()?;
        let cache = kv.as_any_mut().downcast_mut::<CpuKVCache>()
            .ok_or_else(|| Error::Other("expected CpuKVCache".into()))?;
        let (k_cached, v_cached) = cache.get_kv(layer_idx);

        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut output = vec![0.0f32; n_heads * head_dim];

        for h in 0..n_heads {
            let kv_h = h * n_kv_heads / n_heads;
            let mut scores = vec![0.0f32; kv_len];
            for t in 0..kv_len {
                for d in 0..head_dim {
                    scores[t] += q_data[h * head_dim + d] * k_cached[kv_h][t][d];
                }
                scores[t] *= scale;
            }
            let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exp_sum: f32 = scores.iter().map(|&s| (s - max_score).exp()).sum();
            for t in 0..kv_len {
                scores[t] = (scores[t] - max_score).exp() / exp_sum;
            }
            for t in 0..kv_len {
                for d in 0..head_dim {
                    output[h * head_dim + d] += scores[t] * v_cached[kv_h][t][d];
                }
            }
        }
        Tensor::from_f32(vec![1, n_heads * head_dim], &output)
    }

    fn sdpa_prefill(&self, q: &Tensor, kv: &mut dyn KvCache,
                    layer_idx: usize, n_heads: usize, n_kv_heads: usize,
                    head_dim: usize, kv_len: usize, max_seq_len: usize) -> Result<Tensor> {
        let _ = max_seq_len;
        let q_data = q.as_f32()?;
        let seq_len = q.shape().dims()[0];
        let cache = kv.as_any_mut().downcast_mut::<CpuKVCache>()
            .ok_or_else(|| Error::Other("expected CpuKVCache".into()))?;
        let (k_cached, v_cached) = cache.get_kv(layer_idx);

        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut output = vec![0.0f32; seq_len * n_heads * head_dim];

        for s in 0..seq_len {
            for h in 0..n_heads {
                let kv_h = h * n_kv_heads / n_heads;
                let valid_len = kv_len.min(s + 1 + kv_len - seq_len);
                let mut scores = vec![0.0f32; kv_len];
                for t in 0..valid_len {
                    for d in 0..head_dim {
                        scores[t] += q_data[s * n_heads * head_dim + h * head_dim + d]
                            * k_cached[kv_h][t][d];
                    }
                    scores[t] *= scale;
                }
                let max_score = scores[..valid_len].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exp_sum: f32 = scores[..valid_len].iter().map(|&s| (s - max_score).exp()).sum();
                for t in 0..valid_len {
                    scores[t] = (scores[t] - max_score).exp() / exp_sum;
                }
                for t in 0..valid_len {
                    for d in 0..head_dim {
                        output[s * n_heads * head_dim + h * head_dim + d]
                            += scores[t] * v_cached[kv_h][t][d];
                    }
                }
            }
        }
        Tensor::from_f32(vec![seq_len, n_heads * head_dim], &output)
    }

    fn create_kv_cache(&self, n_layers: usize, n_kv_heads: usize,
                       head_dim: usize, max_seq_len: usize) -> Box<dyn KvCache> {
        Box::new(CpuKVCache::new(n_layers, n_kv_heads, head_dim, max_seq_len))
    }

    fn kv_append(&self, kv: &mut dyn KvCache, layer_idx: usize,
                 k: &Tensor, v: &Tensor, append_len: usize) -> Result<()> {
        kv.append(layer_idx, k, v, append_len)
    }

    fn synchronize(&self) -> Result<()> { Ok(()) }

    fn begin_capture(&self) -> Result<()> { Ok(()) }

    fn end_capture(&self) -> Result<Box<dyn Graph>> {
        Ok(Box::new(NoopGraph))
    }

    fn device(&self) -> Device { Device::Cpu }

    fn to_device(&self, tensor: &Tensor) -> Result<Tensor> {
        Ok(tensor.clone())
    }

    fn to_cpu(&self, tensor: &Tensor) -> Result<Tensor> {
        Ok(tensor.clone())
    }

    fn as_any(&self) -> &dyn std::any::Any { self }
}

/// No-op graph (CPU has nothing to capture).
struct NoopGraph;

impl Graph for NoopGraph {
    fn replay(&self) -> Result<()> { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_ops_validate_shapes_and_normalize_rows() {
        let x = Tensor::from_f32(vec![2, 2], &[1., 3., 5., 7.]).unwrap();
        let w = Tensor::from_f32(vec![2], &[2., 3.]).unwrap();
        let b = Tensor::from_f32(vec![2], &[1., -1.]).unwrap();
        let y = CpuBackend.layer_norm(&x, &w, &b, 1e-6).unwrap();
        for (a, b) in y.as_f32().unwrap().iter().zip([-1., 2., -1., 2.]) {
            assert!((a - b).abs() < 2e-6);
        }
        assert!(CpuBackend.layer_norm(&x, &x, &b, 1e-6).is_err());
        let biased = CpuBackend.add_bias(&x, &b).unwrap();
        assert_eq!(biased.as_f32().unwrap(), &[2., 2., 6., 6.]);
        assert!(CpuBackend.add_bias(&x, &x).is_err());
    }
}
