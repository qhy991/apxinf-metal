//! The qualified MiniCPM5-15B-A2.5B MoE geometry, independent of shared defaults.
//!
//! The checkpoint is a text-only sparse MoE: 28 layers, layer 0 a dense MLP,
//! layers 1..28 routing 16 of 160 experts plus one shared expert. Attention is
//! gated (a doubled `q_proj` that also produces a sigmoid output gate) and uses
//! full-depth RoPE over the whole head. The router projection is stored BF16 and
//! promoted to F32 for the routing logits; the correction bias is stored F32.
//! Selection is sigmoid scoring with a bias-shifted top-k over one group, with
//! renormalized weights: the checkpoint omits those routing keys, so the pins
//! below carry the reference class defaults.
use apxinf_core::{Error, Result};
use serde::Deserialize;

/// Longest request the runtime prepares. The checkpoint declares a far larger
/// positional table (`max_position_embeddings`); the runtime must not allocate
/// for it by default.
pub const CONTEXT_CAPACITY: usize = 65536;

/// Routing bias is folded into the top-k score, so the shortlist must equal the
/// routed count exactly; any other value changes the selection.
pub(super) const ROUTED_EXPERTS: usize = 16;

/// The checkpoint's declared routing scale. Applied after the renormalization.
pub(super) const ROUTED_SCALING: f32 = 3.66;

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub model_type: String,
    pub hidden_size: usize,
    /// Dense MLP width, used by the layers before `first_k_dense_replace`.
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub hidden_act: String,
    pub moe_intermediate_size: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    /// Leading layers that keep the dense MLP instead of routing.
    pub first_k_dense_replace: usize,
    pub routed_scaling_factor: f32,
    pub use_gated_attention: bool,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Expert groups considered for top-k selection. The checkpoint omits the
    /// key, so the reference class default of one group applies: every expert
    /// stays eligible and the group mask is a no-op.
    #[serde(default = "one")]
    pub n_group: usize,
    /// Groups retained before the top-k. One group means retain the only one.
    #[serde(default = "one")]
    pub topk_group: usize,
    /// Renormalize the selected weights before applying the routing scale.
    /// Reference default: true. The checkpoint omits the key.
    #[serde(default = "enabled")]
    pub norm_topk_prob: bool,
    /// Bias terms on the attention projections. Reference default: false, and
    /// the checkpoint carries no `self_attn` bias tensor.
    #[serde(default)]
    pub attention_bias: bool,
}

fn one() -> usize {
    1
}

fn enabled() -> bool {
    true
}

impl Config {
    pub fn from_json(raw: &str) -> Result<Self> {
        let config: Self =
            serde_json::from_str(raw).map_err(|e| Error::Other(format!("MiniCPM5 MoE config: {e}")))?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        if self.model_type != "minicpm5_moe"
            || (
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.vocab_size,
            ) != (2048, 8192, 28, 32, 2, 128, 130560)
            || (
                self.moe_intermediate_size,
                self.n_routed_experts,
                self.n_shared_experts,
                self.num_experts_per_tok,
                self.first_k_dense_replace,
            ) != (512, 160, 1, ROUTED_EXPERTS, 1)
            || self.routed_scaling_factor != ROUTED_SCALING
            || !self.use_gated_attention
            || self.max_position_embeddings < CONTEXT_CAPACITY
            || self.rms_norm_eps != 1e-6
            || self.rope_theta != 5_000_000.0
            || self.tie_word_embeddings
            || self.hidden_act != "silu"
            || self.rope_scaling.is_some()
            || self.n_group != 1
            || self.topk_group != 1
            || !self.norm_topk_prob
            || self.attention_bias
        {
            return Err(Error::Other(
                "MiniCPM5 MoE MLX supports the official 15B-A2.5B BF16 geometry, full NeoX RoPE and untied head".into(),
            ));
        }
        Ok(())
    }

    /// True when `layer` (zero-based) routes experts rather than running the
    /// dense MLP.
    pub fn routes_experts(&self, layer: usize) -> bool {
        layer >= self.first_k_dense_replace
    }

    /// Rows of the attention key/value projections: one head per KV head.
    pub fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// Rows of the gated query projection: query heads followed by the output
    /// gate, both `num_attention_heads * head_dim` wide.
    pub fn query_gate_width(&self) -> usize {
        2 * self.num_attention_heads * self.head_dim
    }

    /// Rotated width inside each attention head. The checkpoint scales the whole
    /// head, so this always equals `head_dim`.
    pub fn rotary_dim(&self) -> usize {
        self.head_dim
    }

    pub fn request_capacity(&self, prompt: usize, output: usize) -> Result<usize> {
        let total = prompt
            .checked_add(output)
            .ok_or(Error::Contract("MiniCPM5 MoE context overflow"))?;
        let limit = self.max_position_embeddings.min(CONTEXT_CAPACITY);
        if prompt == 0 || total > limit {
            return Err(Error::Other(format!(
                "MiniCPM5 MoE requires a nonempty prompt and prompt + output <= {limit}"
            )));
        }
        Ok((total.div_ceil(256) * 256).min(limit))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal() -> String {
        r#"{
          "model_type": "minicpm5_moe",
          "hidden_size": 2048,
          "intermediate_size": 8192,
          "num_hidden_layers": 28,
          "num_attention_heads": 32,
          "num_key_value_heads": 2,
          "head_dim": 128,
          "vocab_size": 130560,
          "max_position_embeddings": 524288,
          "rms_norm_eps": 1e-06,
          "rope_theta": 5000000,
          "rope_scaling": null,
          "tie_word_embeddings": false,
          "hidden_act": "silu",
          "moe_intermediate_size": 512,
          "n_routed_experts": 160,
          "n_shared_experts": 1,
          "num_experts_per_tok": 16,
          "first_k_dense_replace": 1,
          "routed_scaling_factor": 3.66,
          "use_gated_attention": true
        }"#
        .to_string()
    }

    fn config() -> Config {
        Config::from_json(&minimal()).unwrap()
    }

    /// Every field the port reads must be the pinned value. A rejection test
    /// that only flipped one field would still pass on a config whose other
    /// fields drifted.
    #[test]
    fn derives_geometry_and_routing_layers() {
        let c = config();
        c.validate().unwrap();
        assert!(!c.routes_experts(0));
        assert!(c.routes_experts(1));
        assert!(c.routes_experts(27));
        assert_eq!(
            (c.kv_width(), c.query_gate_width(), c.rotary_dim()),
            (256, 8192, 128)
        );
        assert_eq!(c.request_capacity(256, 1).unwrap(), 512);
        assert_eq!(c.request_capacity(65535, 1).unwrap(), 65536);
        assert!(c.request_capacity(CONTEXT_CAPACITY, 1).is_err());
        assert!(c.request_capacity(0, 1).is_err());
        assert!(c.request_capacity(usize::MAX, 1).is_err());
    }

    /// Absent routing keys must take the reference class defaults. The
    /// checkpoint's own `config.json` omits all four of them.
    #[test]
    fn admits_the_checkpoint_key_set() {
        let c = config();
        assert_eq!((c.n_group, c.topk_group), (1, 1));
        assert!(c.norm_topk_prob);
        assert!(!c.attention_bias);
    }

    #[test]
    fn rejects_every_geometry_the_port_does_not_implement() {
        let flipped: Vec<(&str, fn(&mut Config))> = vec![
            ("model type", |c| c.model_type = "llama".into()),
            ("hidden size", |c| c.hidden_size = 1024),
            ("dense width", |c| c.intermediate_size = 4096),
            ("layer count", |c| c.num_hidden_layers = 32),
            ("query heads", |c| c.num_attention_heads = 16),
            ("kv heads", |c| c.num_key_value_heads = 4),
            ("head width", |c| c.head_dim = 64),
            ("vocabulary", |c| c.vocab_size = 151936),
            ("expert width", |c| c.moe_intermediate_size = 1024),
            ("expert count", |c| c.n_routed_experts = 128),
            ("shared experts", |c| c.n_shared_experts = 2),
            ("routed experts", |c| c.num_experts_per_tok = 8),
            ("dense prefix", |c| c.first_k_dense_replace = 2),
            ("routing scale", |c| c.routed_scaling_factor = 1.0),
            ("attention gate", |c| c.use_gated_attention = false),
            ("activation", |c| c.hidden_act = "gelu".into()),
            ("norm epsilon", |c| c.rms_norm_eps = 1e-5),
            ("rope base", |c| c.rope_theta = 10000.0),
            ("tied head", |c| c.tie_word_embeddings = true),
            ("partial rope", |c| {
                c.rope_scaling = Some(serde_json::json!({"factor": 2}))
            }),
            ("expert groups", |c| {
                c.n_group = 8;
                c.topk_group = 4;
            }),
            ("weight renormalization", |c| c.norm_topk_prob = false),
            ("attention bias", |c| c.attention_bias = true),
        ];
        for (name, flip) in flipped {
            let mut c = config();
            flip(&mut c);
            assert!(c.validate().is_err(), "{name} was accepted");
        }
    }
}

