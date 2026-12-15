//! GGML K-quant (Q3_K, Q4_K, Q6_K) matrices used directly from their GGUF
//! bytes: BF16 dequantization, embedding-row lookup, matmul and routed-expert
//! matmul. Decoding mirrors `ggml-quants.c` `dequantize_row_*` in FP32, so a
//! dequantized weight equals the CPU reference value rounded once to BF16.
//!
//! Byte buffers must start 2-byte aligned (GGUF aligns tensor data to 32) and
//! activations 8-byte aligned (any MLX allocation, or a slice of whole rows).
use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};

const QK_K: usize = 256;

/// Fused dequant-matvec handles up to this many activation rows per weight
/// read; more rows dequantize to BF16 and use MLX matmul. `kquant_bench_matmul_rows`
/// on M5 Ultra puts the crossover at 14-16 rows for [512, 2048] Q3_K, 20-24
/// for [4096, 2048] Q4_K and 24-32 for [130560, 2048] Q6_K; 16 never loses
/// by more than a few percent and keeps the BF16 copy (535 MB for the output
/// head) off the decode path.
const FUSED_MAX_ROWS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KQuant {
    Q3K,
    Q4K,
    Q6K,
}

impl KQuant {
    pub fn from_ggml(ggml_type: u32) -> Option<Self> {
        match ggml_type {
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            14 => Some(Self::Q6K),
            _ => None,
        }
    }
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }
    pub fn row_bytes(self, input: usize) -> usize {
        input / QK_K * self.block_bytes()
    }
    fn ggml(self) -> i32 {
        match self {
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q6K => 14,
        }
    }
}

/// A quantized `[out, input]` matrix: `bytes` is a 1-D U8 Array holding
/// exactly `out * row_bytes(input)` bytes, row-major by 256-weight blocks.
#[derive(Clone)]
pub struct QMatrix {
    pub bytes: Array,
    pub kind: KQuant,
    pub out: usize,
    pub input: usize,
}

/// One projection family of a layer's routed experts, packed expert-major:
/// expert `e`'s `[out, input]` matrix starts at byte `e * expert_stride +
/// offset` of `blob` (1-D U8 Array).
#[derive(Clone)]
pub struct QExperts {
    pub blob: Array,
    pub kind: KQuant,
    pub experts: usize,
    pub expert_stride: usize,
    pub offset: usize,
    pub out: usize,
    pub input: usize,
}

/// Matrices `e * stride + offset`, `e < experts`, of one byte buffer, as the
/// kernels address them. Every extent is checked to fit the kernels' i32
/// template arguments and the buffer length.
#[derive(Clone, Copy)]
struct Layout {
    kind: KQuant,
    blocks: usize,
    out: usize,
    experts: usize,
    stride: usize,
    offset: usize,
}

impl Layout {
    /// Checks `w` against its buffer; `exact` also requires the buffer to end
    /// at the last matrix.
    fn new(w: &QExperts, exact: bool) -> Result<Self> {
        let fits = |v: usize| v <= i32::MAX as usize;
        let ok = w.blob.dtype() == MlxDType::U8
            && w.blob.shape().len() == 1
            && w.input > 0
            && w.input.is_multiple_of(QK_K)
            && w.out > 0
            && w.experts > 0
            && w.offset.is_multiple_of(2)
            && w.expert_stride.is_multiple_of(2);
        if !ok {
            return Err(Error::Contract(
                "K-quant weights must be a 1-D U8 buffer of [out, input] matrices with input a multiple of 256 and even byte offsets",
            ));
        }
        let end = w.out.checked_mul(w.kind.row_bytes(w.input)).and_then(|m| {
            (w.experts - 1)
                .checked_mul(w.expert_stride)?
                .checked_add(w.offset)?
                .checked_add(m)
        });
        let len = w.blob.shape()[0];
        let in_bounds = match end {
            Some(end) if exact => end == len,
            Some(end) => end <= len,
            None => false,
        };
        if !in_bounds
            || !fits(w.out.saturating_mul(w.experts))
            || !fits(w.expert_stride)
            || !fits(w.offset)
            || !fits(w.input)
        {
            return Err(Error::Contract(
                "K-quant buffer length does not match its matrix geometry, or an extent exceeds i32",
            ));
        }
        Ok(Self {
            kind: w.kind,
            blocks: w.input / QK_K,
            out: w.out,
            experts: w.experts,
            stride: w.expert_stride,
            offset: w.offset,
        })
    }
    fn matrix(w: &QMatrix) -> Result<Self> {
        let one = QExperts {
            blob: w.bytes.clone(),
            kind: w.kind,
            experts: 1,
            expert_stride: 0,
            offset: 0,
            out: w.out,
            input: w.input,
        };
        Self::new(&one, true)
    }
    fn experts(w: &QExperts) -> Result<Self> {
        Self::new(w, false)
    }
    fn input(&self) -> usize {
        self.blocks * QK_K
    }
    fn templates(&self) -> [(&'static str, TemplateArg); 5] {
        [
            ("KIND", TemplateArg::Int(self.kind.ggml())),
            ("NB", TemplateArg::Int(self.blocks as i32)),
            ("OUT", TemplateArg::Int(self.out as i32)),
            ("STRIDE", TemplateArg::Int(self.stride as i32)),
            ("OFFSET", TemplateArg::Int(self.offset as i32)),
        ]
    }
}

/// Matvec launch shape: `rows` output rows per simdgroup, `simdgroups` per
/// threadgroup, activation rows decoded against each weight read in tiles of
/// `tile`.
#[derive(Clone, Copy, Debug)]
struct Launch {
    rows: usize,
    simdgroups: usize,
    tile: usize,
}

impl Launch {
    /// Four rows per simdgroup and four simdgroups: best or tied-best for one
    /// activation row on M5 Ultra in `kquant_bench_decode` (the output head
    /// is DRAM-bound at every tried shape; the 16-expert gather prefers it by
    /// a few percent).
    fn for_rows(out: usize, m: usize) -> Self {
        let tile = match m {
            1 => 1,
            2 => 2,
            _ => 4,
        };
        let rows = [4, 2, 1]
            .into_iter()
            .find(|&r| out.is_multiple_of(r))
            .unwrap();
        Self {
            rows,
            simdgroups: 4,
            tile,
        }
    }
}

pub struct KQuantKernels {
    dequant: MetalKernel,
    matvec: MetalKernel,
    /// Placeholder `ids` operand of the plain (non-gather) matvec.
    no_ids: Array,
}

impl KQuantKernels {
    pub fn new(stream: &Stream) -> Result<Self> {
        let header = include_str!("../native/kquant.h");
        Ok(Self {
            dequant: MetalKernel::new(
                stream,
                "apxinf_kquant_dequant",
                &["w", "ids"],
                &["out"],
                include_str!("../native/kquant_dequant.metal"),
                header,
            )?,
            matvec: MetalKernel::new(
                stream,
                "apxinf_kquant_matvec",
                &["w", "x", "ids"],
                &["out"],
                include_str!("../native/kquant_matvec.metal"),
                header,
            )?,
            no_ids: Array::from_i32(stream, &[1], &[0])?,
        })
    }

    /// `x` BF16 `[..., rows, input]` (contiguous) times `w` transposed ->
    /// BF16 `[..., rows, out]`, accumulated in FP32. Up to 16 activation rows
    /// decode the weights inside a fused matvec (weights stay FP32-exact);
    /// more rows dequantize to BF16 and use MLX matmul (weights rounded to BF16).
    pub fn matmul(&self, w: &QMatrix, x: &Array) -> Result<Array> {
        let layout = Layout::matrix(w)?;
        let m = activation_rows(x, w.input)?;
        let mut shape = x.shape().to_vec();
        *shape.last_mut().unwrap() = w.out;
        let x2 = x.reshape(&[m, w.input])?;
        let y = if m <= FUSED_MAX_ROWS {
            self.matvec(&w.bytes, &layout, &x2, None, Launch::for_rows(w.out, m))?
        } else {
            x2.matmul(&self.dequantize(w)?.transpose(&[1, 0])?)?
        };
        y.reshape(&shape)
    }

    /// Full dequantization to BF16 `[out, input]`.
    pub fn dequantize(&self, w: &QMatrix) -> Result<Array> {
        let layout = Layout::matrix(w)?;
        if w.out > 1 << 24 {
            // The row ids come from an exact FP32 arange.
            return Err(Error::Contract(
                "K-quant dequantize supports at most 2^24 rows",
            ));
        }
        let ids = Array::arange(self.no_ids.stream(), 0.0, w.out as f32, 1.0, MlxDType::I32)?;
        self.dequant_rows(&w.bytes, &layout, &ids)
    }

    /// Embedding lookup: ids I32 `[n]` -> BF16 `[n, input]`, decoding only the
    /// selected rows. Ids outside `0..out` are clamped into range.
    pub fn rows(&self, w: &QMatrix, ids: &Array) -> Result<Array> {
        let layout = Layout::matrix(w)?;
        if ids.dtype() != MlxDType::I32 || ids.shape().len() != 1 || ids.shape()[0] == 0 {
            return Err(Error::Contract("K-quant row ids must be non-empty I32 [n]"));
        }
        self.dequant_rows(&w.bytes, &layout, ids)
    }

    /// Routed experts: `x` BF16 `[tokens, k_or_1, input]` (`k_or_1 == 1`
    /// feeds one input to every selected expert, `== top_k` one input per
    /// slot), `ids` I32 `[tokens, top_k]` -> BF16 `[tokens, top_k, out]`.
    /// Ids outside `0..experts` are clamped into range; they need not be
    /// sorted. Every slot runs the fused matvec on its expert's bytes:
    /// `kquant_bench_gather_slots` found that faster than dequantizing all
    /// experts for MLX `gather_mm` at every measured size up to 4096 slots.
    pub fn gather_matmul(&self, w: &QExperts, x: &Array, ids: &Array) -> Result<Array> {
        let layout = Layout::experts(w)?;
        let (tokens, top_k) = match *ids.shape() {
            [t, k] if ids.dtype() == MlxDType::I32 && t > 0 && k > 0 => (t, k),
            _ => return Err(Error::Contract("expert ids must be I32 [tokens, top_k]")),
        };
        let k_or_1 = match *x.shape() {
            [t, k, i]
                if x.dtype() == MlxDType::BF16
                    && t == tokens
                    && i == w.input
                    && (k == 1 || k == top_k) =>
            {
                k
            }
            _ => {
                return Err(Error::Contract(
                    "expert input must be BF16 [tokens, 1 or top_k, input] matching ids",
                ))
            }
        };
        let slots = tokens * top_k;
        if slots > i32::MAX as usize {
            return Err(Error::Contract("expert slot count exceeds i32"));
        }
        let x2 = x.reshape(&[tokens * k_or_1, w.input])?;
        let flat = ids.reshape(&[slots])?;
        let gather = Gather {
            ids: &flat,
            top_k,
            broadcast: k_or_1 == 1,
        };
        let y = self.matvec(
            &w.blob,
            &layout,
            &x2,
            Some(gather),
            Launch::for_rows(w.out, 1),
        )?;
        y.reshape(&[tokens, top_k, w.out])
    }

    /// Rows `ids` (clamped to `experts * out - 1`) of the layout's matrices
    /// stacked as one `[experts * out, input]` matrix, to BF16 `[n, input]`.
    fn dequant_rows(&self, bytes: &Array, layout: &Layout, ids: &Array) -> Result<Array> {
        let n = ids.shape()[0];
        let groups = layout.blocks * 16;
        let threads = n
            .checked_mul(groups)
            .filter(|&t| t <= i32::MAX as usize)
            .ok_or(Error::Contract("K-quant dequantization extent exceeds i32"))?;
        let mut templates = layout.templates().to_vec();
        templates.push((
            "ROWS",
            TemplateArg::Int((layout.experts * layout.out) as i32),
        ));
        // SAFETY: `Layout` checked that `bytes` holds matrices `e * STRIDE +
        // OFFSET` for every `e < experts`, each `OUT * NB` blocks. A thread
        // `gid < n * NB * 16` (threads with `gid / (NB * 16) >= n` return)
        // reads `ids[gid / (NB * 16)]`, clamps it into `0..experts * OUT`, and
        // decodes one group of block `b < NB` of that row: bytes `< block +
        // BB`, inside its matrix. It writes 16 BF16 values at `(i * NB + b) *
        // 256 + 16 * j`, `j < 16`, inside the `[n, NB * 256]` output; groups
        // do not overlap.
        let out = unsafe {
            self.dequant.call(
                &[bytes.clone(), ids.clone()],
                &[(&[n, layout.input()], MlxDType::BF16)],
                [threads, 1, 1],
                [256, 1, 1],
                &templates,
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }

    /// `x2` `[m, input]` times the layout's matrix (plain) or, with `gather`,
    /// slot `s` times expert `ids[s]` on x row `s / top_k` (broadcast) or `s`.
    fn matvec(
        &self,
        bytes: &Array,
        layout: &Layout,
        x2: &Array,
        gather: Option<Gather>,
        launch: Launch,
    ) -> Result<Array> {
        let m = x2.shape()[0];
        if !layout.out.is_multiple_of(launch.rows) {
            return Err(Error::Contract("matvec rows per simdgroup must divide out"));
        }
        let per_group = launch.rows * launch.simdgroups;
        let groups = layout.out.div_ceil(per_group);
        let (ids, slots, out_shape, top_k, broadcast) = match gather {
            Some(g) => {
                let slots = g.ids.shape()[0];
                (
                    g.ids.clone(),
                    slots,
                    [slots, layout.out],
                    g.top_k,
                    g.broadcast,
                )
            }
            None => (self.no_ids.clone(), 1, [m, layout.out], 1, false),
        };
        let mut templates = layout.templates().to_vec();
        templates.extend([
            ("EXPERTS", TemplateArg::Int(layout.experts as i32)),
            ("R", TemplateArg::Int(launch.rows as i32)),
            ("SG", TemplateArg::Int(launch.simdgroups as i32)),
            ("MT", TemplateArg::Int(launch.tile as i32)),
            ("GATHER", TemplateArg::Bool(gather.is_some())),
            ("TOPK", TemplateArg::Int(top_k as i32)),
            ("BCAST", TemplateArg::Bool(broadcast)),
        ]);
        // SAFETY: `Layout` checked that `bytes` holds `OUT * NB` blocks at
        // `e * STRIDE + OFFSET` for every `e < EXPERTS` (plain: one matrix at
        // 0). A simdgroup owns rows `row0 .. row0 + R`; it returns when `row0
        // >= OUT`, and `R` divides `OUT`, so every row is `< OUT`. Lanes decode
        // groups `g < NB * 16` of those rows, reading only inside their
        // blocks. Gather mode clamps `ids[s]`, `s < slots = ids_shape[0]`, into
        // `0..EXPERTS`, and reads x row `s / TOPK < tokens` (broadcast, x is
        // `[tokens, input]`) or `s < tokens * top_k` (x is `[slots, input]`).
        // Plain mode reads x rows `< x_shape[0] = m`. Each x read is 16 BF16
        // values inside one row of `NB * 256`. Lane 0 alone writes output
        // `(s * M + m) * OUT + row` with `M = 1` in gather mode: inside the
        // `[slots or m, OUT]` output, one writer per element.
        let out = unsafe {
            self.matvec.call(
                &[bytes.clone(), x2.clone(), ids],
                &[(&out_shape, MlxDType::BF16)],
                [groups * 32 * launch.simdgroups, slots, 1],
                [32 * launch.simdgroups, 1, 1],
                &templates,
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }
}

#[derive(Clone, Copy)]
struct Gather<'a> {
    ids: &'a Array,
    top_k: usize,
    broadcast: bool,
}

/// Rows of a BF16 `[..., input]` activation.
fn activation_rows(x: &Array, input: usize) -> Result<usize> {
    match x.shape().last() {
        Some(&i) if i == input && x.dtype() == MlxDType::BF16 && x.numel() > 0 => {
            let m = x.numel() / input;
            if m > i32::MAX as usize {
                return Err(Error::Contract("K-quant activation row count exceeds i32"));
            }
            Ok(m)
        }
        _ => Err(Error::Contract(
            "K-quant matmul input must be non-empty BF16 [..., input]",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apxinf_loader::kquant as cpu;
    use half::{bf16, f16};
    use std::time::Instant;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    const KINDS: [KQuant; 3] = [KQuant::Q3K, KQuant::Q4K, KQuant::Q6K];

    fn ggml(kind: KQuant) -> u32 {
        kind.ggml() as u32
    }

    /// Random blocks with every quantized bit random and finite FP16 scales
    /// of random sign in roughly [2^-10, 2^-4].
    fn random_blocks(kind: KQuant, blocks: usize, rng: &mut Rng) -> Vec<u8> {
        let bb = kind.block_bytes();
        let mut bytes: Vec<u8> = (0..blocks * bb).map(|_| rng.next() as u8).collect();
        let scale = |rng: &mut Rng| {
            let mag = 2f32.powf(-10.0 + 6.0 * rng.unit());
            let sign = if rng.next() & 1 == 0 { 1.0 } else { -1.0 };
            f16::from_f32(sign * mag).to_bits().to_le_bytes()
        };
        for b in bytes.chunks_exact_mut(bb) {
            match kind {
                KQuant::Q3K => b[108..110].copy_from_slice(&scale(rng)),
                KQuant::Q4K => {
                    b[0..2].copy_from_slice(&scale(rng));
                    b[2..4].copy_from_slice(&scale(rng));
                }
                KQuant::Q6K => b[208..210].copy_from_slice(&scale(rng)),
            }
        }
        bytes
    }

    fn cpu_matrix(kind: KQuant, bytes: &[u8], out: usize, input: usize) -> Vec<f32> {
        let mut y = vec![0f32; out * input];
        cpu::dequantize(ggml(kind), bytes, &mut y).unwrap();
        y
    }

    fn random_bf16(stream: &Stream, shape: &[usize], rng: &mut Rng) -> (Array, Vec<f32>) {
        let n: usize = shape.iter().product();
        let v: Vec<bf16> = (0..n)
            .map(|_| bf16::from_f32(2.0 * rng.unit() - 1.0))
            .collect();
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
        let a = Array::from_bytes(stream, shape, MlxDType::BF16, &bytes).unwrap();
        (a, v.iter().map(|x| x.to_f32()).collect())
    }

    fn bf16_bits(a: &Array) -> Vec<u16> {
        assert_eq!(a.dtype(), MlxDType::BF16);
        a.to_bytes()
            .unwrap()
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    fn u8_array(stream: &Stream, bytes: &[u8]) -> Array {
        Array::from_bytes(stream, &[bytes.len()], MlxDType::U8, bytes).unwrap()
    }

    /// Count of BF16 outputs whose bits differ from the CPU FP32 values
    /// rounded to BF16.
    fn bf16_mismatches(got: &Array, want: &[f32]) -> usize {
        let got = bf16_bits(got);
        assert_eq!(got.len(), want.len());
        got.iter()
            .zip(want)
            .filter(|(g, w)| **g != bf16::from_f32(**w).to_bits())
            .count()
    }

    /// Worst `|got - ref| / tol` over `y[r, o] = sum_k w[o, k] x[r, k]` in
    /// f64, with `tol = 2^-8 |ref| + slack * sum_k |w x|`. The 2^-8 term is
    /// the worst case of the single BF16 rounding of the output (half an ulp
    /// is 2^-9 to 2^-8 of the value, depending on its place in the binade), so
    /// ratios near 1 are expected. `slack` covers the FP32 accumulation
    /// (fused path, 2^-14: summing at most 4096 terms in a different order
    /// stays far inside it) or BF16-rounded weights (MLX matmul path, 2^-9
    /// relative per weight, plus that matmul's own FP32 accumulation).
    fn matmul_error(
        got: &[f32],
        w: &[f32],
        x: &[f32],
        out: usize,
        input: usize,
        slack: f64,
    ) -> f64 {
        let rows = x.len() / input;
        let mut worst = 0f64;
        for r in 0..rows {
            for o in 0..out {
                let (mut dot, mut mag) = (0f64, 0f64);
                for k in 0..input {
                    let p = w[o * input + k] as f64 * x[r * input + k] as f64;
                    dot += p;
                    mag += p.abs();
                }
                let tol = dot.abs() / 256.0 + slack * mag + 1e-30;
                worst = worst.max((got[r * out + o] as f64 - dot).abs() / tol);
            }
        }
        worst
    }

    const FUSED_SLACK: f64 = 1.0 / 16384.0;
    const BF16_WEIGHT_SLACK: f64 = 1.0 / 256.0;

    fn setup() -> (Stream, KQuantKernels) {
        let stream = Stream::metal(0).unwrap();
        let k = KQuantKernels::new(&stream).unwrap();
        (stream, k)
    }

    #[test]
    fn kquant_dequantize_and_rows_match_cpu_bits() {
        let (stream, k) = setup();
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let (out, input) = (64, 1024);
        for kind in KINDS {
            let bytes = random_blocks(kind, out * input / QK_K, &mut rng);
            let want = cpu_matrix(kind, &bytes, out, input);
            let w = QMatrix {
                bytes: u8_array(&stream, &bytes),
                kind,
                out,
                input,
            };
            let got = k.dequantize(&w).unwrap();
            assert_eq!(got.shape(), [out, input]);
            let bad = bf16_mismatches(&got, &want);
            println!(
                "{kind:?} dequantize: {bad} / {} BF16 mismatches",
                out * input
            );
            assert_eq!(bad, 0, "{kind:?}");

            // Out-of-range ids clamp to rows 0 and out - 1.
            let picks = [5i32, 0, 63, 17, 5, -3, 9999];
            let ids = Array::from_i32(&stream, &[picks.len()], &picks).unwrap();
            let got = k.rows(&w, &ids).unwrap();
            assert_eq!(got.shape(), [picks.len(), input]);
            let want: Vec<f32> = picks
                .iter()
                .map(|&r| r.clamp(0, out as i32 - 1) as usize)
                .flat_map(|r| want[r * input..(r + 1) * input].iter().copied())
                .collect();
            assert_eq!(bf16_mismatches(&got, &want), 0, "{kind:?} rows");
        }
    }

    #[test]
    fn kquant_matmul_matches_cpu() {
        let (stream, k) = setup();
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let (out, input) = (96, 1024);
        for kind in KINDS {
            let bytes = random_blocks(kind, out * input / QK_K, &mut rng);
            let wf = cpu_matrix(kind, &bytes, out, input);
            let w = QMatrix {
                bytes: u8_array(&stream, &bytes),
                kind,
                out,
                input,
            };
            for rows in [1, 2, 7, 16, 17, 64] {
                let (x, xf) = random_bf16(&stream, &[1, rows, input], &mut rng);
                let y = k.matmul(&w, &x).unwrap();
                assert_eq!(y.shape(), [1, rows, out]);
                let slack = if rows <= FUSED_MAX_ROWS {
                    FUSED_SLACK
                } else {
                    BF16_WEIGHT_SLACK
                };
                let err = matmul_error(&y.to_f32_vec().unwrap(), &wf, &xf, out, input, slack);
                println!("{kind:?} matmul rows {rows}: worst error / tolerance {err:.3}");
                assert!(err <= 1.0, "{kind:?} rows {rows}: {err}");
            }
        }
    }

    fn check_gather(
        stream: &Stream,
        k: &KQuantKernels,
        kind: KQuant,
        rng: &mut Rng,
        tokens: usize,
        top_k: usize,
        k_or_1: usize,
    ) {
        let (experts, out, input, offset) = (6, 64, 512, 32);
        let matrix = out * kind.row_bytes(input);
        let stride = matrix + 64;
        let mut blob = vec![0xA5u8; experts * stride];
        let mut wf = Vec::new();
        for e in 0..experts {
            let m = random_blocks(kind, out * input / QK_K, rng);
            blob[e * stride + offset..e * stride + offset + matrix].copy_from_slice(&m);
            wf.push(cpu_matrix(kind, &m, out, input));
        }
        let w = QExperts {
            blob: u8_array(stream, &blob[..(experts - 1) * stride + offset + matrix]),
            kind,
            experts,
            expert_stride: stride,
            offset,
            out,
            input,
        };
        // Unsorted, with repeats inside and across tokens.
        let ids: Vec<i32> = (0..tokens * top_k)
            .map(|_| (rng.next() % experts as u64) as i32)
            .collect();
        let ids_a = Array::from_i32(stream, &[tokens, top_k], &ids).unwrap();
        let (x, xf) = random_bf16(stream, &[tokens, k_or_1, input], rng);
        let y = k.gather_matmul(&w, &x, &ids_a).unwrap();
        assert_eq!(y.shape(), [tokens, top_k, out]);
        let got = y.to_f32_vec().unwrap();
        let slack = FUSED_SLACK;
        let mut worst = 0f64;
        for t in 0..tokens {
            for s in 0..top_k {
                let row = t * k_or_1 + if k_or_1 == 1 { 0 } else { s };
                let slot = t * top_k + s;
                let err = matmul_error(
                    &got[slot * out..(slot + 1) * out],
                    &wf[ids[slot] as usize],
                    &xf[row * input..(row + 1) * input],
                    out,
                    input,
                    slack,
                );
                worst = worst.max(err);
            }
        }
        println!("{kind:?} gather tokens {tokens} top_k {top_k} k_or_1 {k_or_1}: worst error / tolerance {worst:.3}");
        assert!(worst <= 1.0, "{kind:?}: {worst}");
    }

    #[test]
    fn kquant_gather_matmul_matches_cpu() {
        let (stream, k) = setup();
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for kind in KINDS {
            check_gather(&stream, &k, kind, &mut rng, 3, 4, 1);
            check_gather(&stream, &k, kind, &mut rng, 3, 4, 4);
            check_gather(&stream, &k, kind, &mut rng, 1, 5, 5);
        }
        // Many slots (a prefill chunk), past one threadgroup row of the grid.
        check_gather(&stream, &k, KQuant::Q3K, &mut rng, 260, 4, 1);
        check_gather(&stream, &k, KQuant::Q6K, &mut rng, 260, 4, 4);
    }

    #[test]
    fn kquant_rejects_bad_contracts() {
        let (stream, k) = setup();
        let bytes = vec![0u8; 2 * KQuant::Q4K.row_bytes(512)];
        let w = QMatrix {
            bytes: u8_array(&stream, &bytes),
            kind: KQuant::Q4K,
            out: 3,
            input: 512,
        };
        let x = Array::zeros(&stream, &[1, 512], MlxDType::BF16).unwrap();
        assert!(matches!(k.matmul(&w, &x), Err(Error::Contract(_))));
        let w = QMatrix { out: 2, ..w };
        let xf = Array::zeros(&stream, &[1, 512], MlxDType::F32).unwrap();
        assert!(matches!(k.matmul(&w, &xf), Err(Error::Contract(_))));
        let ids = Array::zeros(&stream, &[2], MlxDType::U32).unwrap();
        assert!(matches!(k.rows(&w, &ids), Err(Error::Contract(_))));
        assert!(k.matmul(&w, &x).is_ok());
    }

    /// Real MiniCPM5-15B GGUF: blk.1 routed experts, output.weight and
    /// token_embd, against the CPU reference on the same bytes.
    #[test]
    #[ignore = "needs APXINF_MINICPM5_GGUF"]
    fn kquant_real_minicpm5_gguf() {
        let path = std::env::var("APXINF_MINICPM5_GGUF").expect("set APXINF_MINICPM5_GGUF");
        let index = apxinf_loader::gguf::index(std::path::Path::new(&path)).unwrap();
        let tensor = |name: &str| {
            index
                .tensors
                .iter()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("{name}"))
        };
        let (stream, k) = setup();
        let mut rng = Rng(0xdead_beef_cafe_f00d);

        for (name, picks) in [
            ("token_embd.weight", vec![0i32, 1, 4242, 130559]),
            ("output.weight", vec![130559i32, 7, 0]),
        ] {
            let t = tensor(name);
            let kind = KQuant::from_ggml(t.ggml_type).unwrap();
            let (input, out) = (t.ne[0], t.ne[1]);
            let len = out * kind.row_bytes(input);
            let raw = &index.mmap[t.start..t.start + len];
            let w = QMatrix {
                bytes: u8_array(&stream, raw),
                kind,
                out,
                input,
            };
            let ids = Array::from_i32(&stream, &[picks.len()], &picks).unwrap();
            let got = k.rows(&w, &ids).unwrap();
            let rb = kind.row_bytes(input);
            let mut want = vec![0f32; picks.len() * input];
            for (i, &r) in picks.iter().enumerate() {
                let r = r as usize;
                cpu::dequantize(
                    ggml(kind),
                    &raw[r * rb..(r + 1) * rb],
                    &mut want[i * input..(i + 1) * input],
                )
                .unwrap();
            }
            let bad = bf16_mismatches(&got, &want);
            println!(
                "{name} {kind:?} [{out}, {input}] rows: {bad} / {} mismatches",
                want.len()
            );
            assert_eq!(bad, 0);

            if name == "output.weight" {
                let (x, xf) = random_bf16(&stream, &[1, 1, input], &mut rng);
                let y = k.matmul(&w, &x).unwrap().to_f32_vec().unwrap();
                // Check every 97th row against the CPU (about 1350 rows).
                let mut worst = 0f64;
                let mut wrow = vec![0f32; input];
                for r in (0..out).step_by(97) {
                    cpu::dequantize(ggml(kind), &raw[r * rb..(r + 1) * rb], &mut wrow).unwrap();
                    worst = worst.max(matmul_error(
                        &y[r..r + 1],
                        &wrow,
                        &xf,
                        1,
                        input,
                        FUSED_SLACK,
                    ));
                }
                println!("{name} matvec: worst error / tolerance {worst:.3}");
                assert!(worst <= 1.0);
            }
        }

        let t = tensor("blk.1.moe_exps_packed.weight");
        println!(
            "blk.1.moe_exps_packed.weight: ne {:?} type {}",
            t.ne, t.ggml_type
        );
        let (experts, stride) = (160usize, 1_351_680usize);
        let blob = &index.mmap[t.start..t.start + experts * stride];
        let blob_a = u8_array(&stream, blob);
        let top_k = 16;
        let mut ids: Vec<i32> = (0..experts as i32).collect();
        for i in 0..top_k {
            let j = i + (rng.next() as usize) % (experts - i);
            ids.swap(i, j);
        }
        ids.truncate(top_k);
        let ids_a = Array::from_i32(&stream, &[1, top_k], &ids).unwrap();
        for (proj, offset, out, input, k_or_1) in [
            ("gate", 0, 512, 2048, 1),
            ("up", 450_560, 512, 2048, 1),
            ("down", 901_120, 2048, 512, top_k),
        ] {
            let w = QExperts {
                blob: blob_a.clone(),
                kind: KQuant::Q3K,
                experts,
                expert_stride: stride,
                offset,
                out,
                input,
            };
            let (x, xf) = random_bf16(&stream, &[1, k_or_1, input], &mut rng);
            let y = k
                .gather_matmul(&w, &x, &ids_a)
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let mut worst = 0f64;
            for (s, &e) in ids.iter().enumerate() {
                let start = e as usize * stride + offset;
                let m = &blob[start..start + out * KQuant::Q3K.row_bytes(input)];
                let wf = cpu_matrix(KQuant::Q3K, m, out, input);
                let row = if k_or_1 == 1 { 0 } else { s };
                worst = worst.max(matmul_error(
                    &y[s * out..(s + 1) * out],
                    &wf,
                    &xf[row * input..(row + 1) * input],
                    out,
                    input,
                    FUSED_SLACK,
                ));
            }
            println!("blk.1 {proj} experts {ids:?}: worst error / tolerance {worst:.3}");
            assert!(worst <= 1.0);
        }
    }

    /// Seconds per call: `iters` independent calls are queued and evaluated
    /// together (as a decode step queues its kernels), so the per-eval
    /// submit/synchronize cost (~140 us here) is amortized rather than
    /// measured. Best of 5 batches after 3 warmup batches (the GPU clock ramps).
    fn time_calls(stream: &Stream, iters: usize, mut f: impl FnMut(usize) -> Array) -> f64 {
        let mut best = f64::INFINITY;
        for rep in 0..8 {
            let start = Instant::now();
            let batch: Vec<Array> = (0..iters).map(&mut f).collect();
            stream.eval(&batch).unwrap();
            stream.synchronize().unwrap();
            if rep >= 3 {
                best = best.min(start.elapsed().as_secs_f64() / iters as f64);
            }
        }
        best
    }

    /// Seconds per call with one eval + synchronize per call (best of
    /// `iters` after 3 warmups), for calls whose outputs or intermediates are
    /// too large to queue many at once.
    fn time_each(stream: &Stream, iters: usize, mut f: impl FnMut() -> Array) -> f64 {
        let mut best = f64::INFINITY;
        for rep in 0..iters + 3 {
            let start = Instant::now();
            stream.eval(&[f()]).unwrap();
            stream.synchronize().unwrap();
            if rep >= 3 {
                best = best.min(start.elapsed().as_secs_f64());
            }
        }
        best
    }

    fn random_ids(rng: &mut Rng, experts: usize, top_k: usize) -> Vec<i32> {
        let mut ids: Vec<i32> = (0..experts as i32).collect();
        for i in 0..top_k {
            let j = i + (rng.next() as usize) % (experts - i);
            ids.swap(i, j);
        }
        ids.truncate(top_k);
        ids
    }

    /// Decode micro-benches on synthetic bytes of the real geometry: (a)
    /// output.weight Q6_K [130560, 2048] matvec, (b) 16-expert gather of
    /// gate Q3_K [512, 2048] for one token. GB/s counts weight bytes read.
    #[test]
    #[ignore = "micro-benchmark"]
    fn kquant_bench_decode() {
        let (stream, k) = setup();
        let mut rng = Rng(42);
        let big = Array::zeros(&stream, &[1 << 28], MlxDType::BF16).unwrap();
        big.eval().unwrap();
        let s = time_calls(&stream, 20, |_| big.sum(&[0], false).unwrap());
        println!(
            "reference: MLX sum of 512 MiB BF16: {:.0} GB/s",
            (1u64 << 29) as f64 / s / 1e9
        );

        let (out, input) = (130_560, 2048);
        let bytes = random_blocks(KQuant::Q6K, out * input / QK_K, &mut rng);
        let w = QMatrix {
            bytes: u8_array(&stream, &bytes),
            kind: KQuant::Q6K,
            out,
            input,
        };
        let (x, _) = random_bf16(&stream, &[1, 1, input], &mut rng);
        let layout = Layout::matrix(&w).unwrap();
        let x2 = x.reshape(&[1, input]).unwrap();
        for (rows, simdgroups) in [(1, 4), (2, 4), (4, 4), (1, 8), (2, 8), (4, 8), (4, 2)] {
            let launch = Launch {
                rows,
                simdgroups,
                tile: 1,
            };
            let s = time_calls(&stream, 50, |_| {
                k.matvec(&w.bytes, &layout, &x2, None, launch).unwrap()
            });
            println!(
                "(a) output.weight Q6_K matvec {launch:?}: {:.1} us, {:.0} GB/s",
                s * 1e6,
                bytes.len() as f64 / s / 1e9
            );
        }
        let s = time_calls(&stream, 50, |_| k.matmul(&w, &x).unwrap());
        println!(
            "(a) output.weight Q6_K matmul(): {:.1} us, {:.0} GB/s",
            s * 1e6,
            bytes.len() as f64 / s / 1e9
        );

        let (top_k, gate) = (16, 512 * KQuant::Q3K.row_bytes(2048));
        let (xg, _) = random_bf16(&stream, &[1, 1, 2048], &mut rng);
        let gate_bytes = (top_k * gate) as f64;
        // Real packed layout: 160 experts, stride 1,351,680 (216 MB per layer
        // blob), four layers rotated so the experts come from DRAM.
        let (experts, stride) = (160, 1_351_680);
        let layers: Vec<Array> = (0..4)
            .map(|_| {
                let mut blob = vec![0u8; experts * stride];
                for e in 0..experts {
                    let m = random_blocks(KQuant::Q3K, gate / 110, &mut rng);
                    blob[e * stride..e * stride + m.len()].copy_from_slice(&m);
                }
                u8_array(&stream, &blob)
            })
            .collect();
        let id_sets: Vec<Array> = (0..64)
            .map(|_| {
                Array::from_i32(&stream, &[1, top_k], &random_ids(&mut rng, experts, top_k))
                    .unwrap()
            })
            .collect();
        let s = time_calls(&stream, 200, |i| {
            let w = QExperts {
                blob: layers[i % 4].clone(),
                kind: KQuant::Q3K,
                experts,
                expert_stride: stride,
                offset: 0,
                out: 512,
                input: 2048,
            };
            k.gather_matmul(&w, &xg, &id_sets[i % 64]).unwrap()
        });
        println!(
            "(b) gate Q3_K 16 experts, 216 MB packed blobs: {:.1} us, {:.0} GB/s",
            s * 1e6,
            gate_bytes / s / 1e9
        );
        // Same work from 16 blobs of 40 gate matrices (18 MB each, 288 MB in
        // all): MLX pays ~17 us of host time per dispatch that touches a
        // buffer over ~50 MB, which the packed layout above includes.
        let small: Vec<Array> = (0..16)
            .map(|_| {
                u8_array(
                    &stream,
                    &random_blocks(KQuant::Q3K, 40 * gate / 110, &mut rng),
                )
            })
            .collect();
        let small_ids: Vec<Array> = (0..64)
            .map(|_| {
                Array::from_i32(&stream, &[1, top_k], &random_ids(&mut rng, 40, top_k)).unwrap()
            })
            .collect();
        for (rows, simdgroups) in [(1, 4), (2, 2), (2, 4), (4, 2), (4, 4), (2, 8)] {
            let launch = Launch {
                rows,
                simdgroups,
                tile: 1,
            };
            let x2 = xg.reshape(&[1, 2048]).unwrap();
            let s = time_calls(&stream, 200, |i| {
                let w = QExperts {
                    blob: small[i % 16].clone(),
                    kind: KQuant::Q3K,
                    experts: 40,
                    expert_stride: gate,
                    offset: 0,
                    out: 512,
                    input: 2048,
                };
                let layout = Layout::experts(&w).unwrap();
                let flat = small_ids[i % 64].reshape(&[top_k]).unwrap();
                k.matvec(
                    &w.blob,
                    &layout,
                    &x2,
                    Some(Gather {
                        ids: &flat,
                        top_k,
                        broadcast: true,
                    }),
                    launch,
                )
                .unwrap()
            });
            println!(
                "(b) gate Q3_K 16 experts, 18 MB blobs, {launch:?}: {:.1} us, {:.0} GB/s",
                s * 1e6,
                gate_bytes / s / 1e9
            );
        }
        for (label, blob) in [("216 MB", &layers[0]), ("18 MB", &small[0])] {
            let w = QMatrix {
                bytes: blob.slice(&[0], &[gate]).unwrap(),
                kind: KQuant::Q3K,
                out: 512,
                input: 2048,
            };
            let one = Array::from_i32(&stream, &[1], &[3]).unwrap();
            let s = time_calls(&stream, 200, |_| k.rows(&w, &one).unwrap());
            println!(
                "one-row lookup from a {label} buffer: {:.1} us per call",
                s * 1e6
            );
        }
    }

    /// Fused matvec vs dequantize + MLX matmul by activation rows, attn_q
    /// geometry Q4_K [4096, 2048] and output geometry Q6_K [130560, 2048].
    #[test]
    #[ignore = "micro-benchmark"]
    fn kquant_bench_matmul_rows() {
        let (stream, k) = setup();
        let mut rng = Rng(7);
        for (kind, out, input) in [
            (KQuant::Q4K, 4096, 2048),
            (KQuant::Q3K, 512, 2048),
            (KQuant::Q6K, 130_560, 2048),
        ] {
            let bytes = random_blocks(kind, out * input / QK_K, &mut rng);
            let w = QMatrix {
                bytes: u8_array(&stream, &bytes),
                kind,
                out,
                input,
            };
            let layout = Layout::matrix(&w).unwrap();
            let s = time_each(&stream, 10, || k.dequantize(&w).unwrap());
            println!(
                "{kind:?} [{out}, {input}] dequantize: {:.1} us, {:.0} GB/s written",
                s * 1e6,
                (out * input * 2) as f64 / s / 1e9
            );
            for m in [1, 2, 4, 8, 12, 16, 20, 24, 32, 64] {
                let (x, _) = random_bf16(&stream, &[m, input], &mut rng);
                let fused = time_calls(&stream, 20, |_| {
                    k.matvec(&w.bytes, &layout, &x, None, Launch::for_rows(out, m))
                        .unwrap()
                });
                let dense = time_each(&stream, 10, || {
                    x.matmul(&k.dequantize(&w).unwrap().transpose(&[1, 0]).unwrap())
                        .unwrap()
                });
                println!(
                    "{kind:?} [{out}, {input}] rows {m}: fused {:.1} us, dequant+matmul {:.1} us",
                    fused * 1e6,
                    dense * 1e6
                );
            }
        }
    }

    /// Routed-expert slots: fused per-slot matvec vs dequantize-all + gather_mm.
    #[test]
    #[ignore = "micro-benchmark"]
    fn kquant_bench_gather_slots() {
        let (stream, k) = setup();
        let mut rng = Rng(11);
        let (experts, stride, top_k) = (160, 1_351_680, 16);
        let mut blob = vec![0u8; experts * stride];
        for e in 0..experts {
            let m = random_blocks(KQuant::Q3K, 3 * 4096, &mut rng);
            blob[e * stride..e * stride + m.len()].copy_from_slice(&m);
        }
        let blob = u8_array(&stream, &blob);
        let w = QExperts {
            blob,
            kind: KQuant::Q3K,
            experts,
            expert_stride: stride,
            offset: 0,
            out: 512,
            input: 2048,
        };
        let layout = Layout::experts(&w).unwrap();
        for tokens in [1, 4, 16, 32, 64, 128, 256] {
            let ids: Vec<i32> = (0..tokens * top_k)
                .map(|_| (rng.next() % experts as u64) as i32)
                .collect();
            let ids_a = Array::from_i32(&stream, &[tokens, top_k], &ids).unwrap();
            let flat = ids_a.reshape(&[tokens * top_k]).unwrap();
            let (x, _) = random_bf16(&stream, &[tokens, 1, 2048], &mut rng);
            let x2 = x.reshape(&[tokens, 2048]).unwrap();
            let launch = Launch::for_rows(512, 1);
            let fused = time_calls(&stream, 50, |_| {
                k.matvec(
                    &w.blob,
                    &layout,
                    &x2,
                    Some(Gather {
                        ids: &flat,
                        top_k,
                        broadcast: true,
                    }),
                    launch,
                )
                .unwrap()
            });
            let every =
                Array::arange(&stream, 0.0, (experts * 512) as f32, 1.0, MlxDType::I32).unwrap();
            let dense = time_each(&stream, 5, || {
                let d = k
                    .dequant_rows(&w.blob, &layout, &every)
                    .unwrap()
                    .reshape(&[experts, 512, 2048])
                    .unwrap()
                    .transpose(&[0, 2, 1])
                    .unwrap();
                x.reshape(&[tokens, 1, 1, 2048])
                    .unwrap()
                    .gather_mm(&d, None, Some(&ids_a), false)
                    .unwrap()
            });
            println!(
                "gate Q3_K tokens {tokens} ({} slots): fused {:.1} us, dequant+gather_mm {:.1} us",
                tokens * top_k,
                fused * 1e6,
                dense * 1e6
            );
        }
    }
}
