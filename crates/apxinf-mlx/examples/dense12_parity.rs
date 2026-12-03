//! Packs every dense attention projection of an Inkling-2 checkpoint into the
//! 12-bit format and checks, on the GPU, that `multirow_gemv12` and
//! `wide_gemv12` are bitwise equal to `multirow_gemv` and `wide_gemv` on the
//! original BF16 weights. Exits non-zero on any mismatch.
//!
//! ```sh
//! ./dense12_parity ~/ApxInf-Model/Inkling-2-Mini
//! ```
use apxinf_mlx::dense12::Dense12Weight;
use apxinf_mlx::exact_gemv::ExactGemvKernels;
use apxinf_mlx::{load_safetensors, Array, MlxDType, Stream};
use std::collections::BTreeMap;

const PROJ: [&str; 8] = [
    "attn.wq_du.weight",
    "attn.wk_dv.weight",
    "attn.wv_dv.weight",
    "attn.wr_du.weight",
    "attn.gate_attn.weight",
    "attn.attn_sink_proj.weight",
    "attn.k_sconv.weight_proj",
    "attn.v_sconv.weight_proj",
];

fn normal(stream: &Stream, shape: &[usize], seed: u64) -> apxinf_core::Result<Array> {
    Array::random_normal(shape, MlxDType::F32, &Array::random_key(stream, seed)?)?.cast(MlxDType::BF16)
}

/// Returns (equal, max abs diff) between two BF16 arrays.
fn compare(a: &Array, b: &Array) -> apxinf_core::Result<(bool, f32)> {
    let (ab, bb) = (a.to_bytes()?, b.to_bytes()?);
    let fa = a.cast(MlxDType::F32)?.to_f32_vec()?;
    let fb = b.cast(MlxDType::F32)?.to_f32_vec()?;
    let max = fa.iter().zip(&fb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    Ok((ab == bb, max))
}

fn main() -> apxinf_core::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("usage: dense12_parity <model dir> [--bench]"));
    let bench_only = args.iter().any(|a| a == "--bench");
    let stream = Stream::metal(0)?;
    let gemv = ExactGemvKernels::new(stream.clone());
    let files = vec![dir.join("model-00001-of-00001.safetensors")];
    let keep = |k: &str| {
        k.starts_with("model.llm.layers.") && (PROJ.iter().any(|p| k.ends_with(p)) || k.ends_with("attn.wo_ud.weight"))
    };
    let tensors: BTreeMap<String, Array> = load_safetensors(&stream, &files, keep)?.into_iter().collect();

    // Group per layer and add the engine's concatenated in_proj / q_proj / k_proj / v_proj shapes.
    let mut mats: Vec<(String, Array)> = Vec::new();
    for layer in 0..64 {
        let pre = format!("model.llm.layers.{layer}.");
        let get = |n: &str| tensors.get(&format!("{pre}{n}"));
        let Some(wo) = get("attn.wo_ud.weight") else { continue };
        let (wq, wk, wv, wr, wg, ws) = (
            get(PROJ[0]).unwrap(),
            get(PROJ[1]).unwrap(),
            get(PROJ[2]).unwrap(),
            get(PROJ[3]).unwrap(),
            get(PROJ[4]).unwrap(),
            get(PROJ[5]).unwrap(),
        );
        match (get(PROJ[6]), get(PROJ[7])) {
            (Some(wkp), Some(wvp)) => {
                mats.push((format!("L{layer}.q_proj"), Array::concat(&[wq, wr, wg, ws], 0)?));
                mats.push((format!("L{layer}.k_proj"), Array::concat(&[wk, wkp], 0)?));
                mats.push((format!("L{layer}.v_proj"), Array::concat(&[wv, wvp], 0)?));
            }
            _ => mats.push((format!("L{layer}.in_proj"), Array::concat(&[wq, wk, wv, wr, wg, ws], 0)?)),
        }
        mats.push((format!("L{layer}.o_proj"), wo.clone()));
    }

    if bench_only {
        // Benchmark all 56 matrices back-to-back (1.292 GB BF16, cold L2!) at R=3, 4, 6, 8, 12.
        let mut packed_mats = Vec::with_capacity(mats.len());
        for (_, w) in &mats {
            let wc = w.contiguous()?;
            wc.eval()?;
            let wt = wc.transpose(&[1, 0])?;
            wt.eval()?;
            let p = Dense12Weight::pack(&stream, &wc)?.unwrap();
            packed_mats.push((wc, wt, p));
        }
        for &r in &[3usize, 4, 6, 8, 12] {
            let xs: Vec<Array> = packed_mats
                .iter()
                .enumerate()
                .map(|(i, (w, _, _))| {
                    let x = normal(&stream, &[r, w.shape()[1]], 9000 + i as u64).unwrap();
                    x.eval().unwrap();
                    x
                })
                .collect();
            let time_it = |label: &str, f: &dyn Fn(&Array, &Array, &Dense12Weight, &Array) -> apxinf_core::Result<Array>| {
                // warmup
                let mut outs = Vec::with_capacity(packed_mats.len());
                for ((w, wt, p), x) in packed_mats.iter().zip(&xs) {
                    outs.push(f(w, wt, p, x).unwrap());
                }
                stream.eval(&outs).unwrap();
                let iters = 5;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let mut outs = Vec::with_capacity(packed_mats.len());
                    for ((w, wt, p), x) in packed_mats.iter().zip(&xs) {
                        outs.push(f(w, wt, p, x).unwrap());
                    }
                    stream.eval(&outs).unwrap();
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                let gbps = 1.292 / (ms / 1000.0);
                println!("R={r:2} {label:16}: {ms:6.3} ms (1.292GB equiv={gbps:5.0} GB/s)");
            };
            time_it("multirow_bf16", &|w, _, _, x| gemv.multirow_gemv(w, x, false));
            time_it("multirow_d12v2", &|_, _, p, x| gemv.multirow_gemv12(p, x));
            time_it("wide_bf16", &|w, _, _, x| gemv.wide_gemv(w, x));
            time_it("wide_d12v2", &|_, _, p, x| gemv.wide_gemv12(p, x));
            time_it("mlx_matmul", &|_, wt, _, x| x.matmul(wt));
        }
        return Ok(());
    }

    let (mut elements, mut escape_blocks, mut total_blocks, mut escape_rows, mut total_rows) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut packed_bytes, mut bf16_bytes, mut read_bytes) = (0usize, 0usize, 0usize);
    let (mut checks, mut failures) = (0usize, 0usize);
    let mut global_max = 0.0f32;
    for (seed, (name, w)) in mats.iter().enumerate() {
        let w = w.contiguous()?;
        w.eval()?;
        let (n, k) = (w.shape()[0], w.shape()[1]);
        // `Dense12Weight::pack` fails unless the host decode reproduces every source bit.
        let Some(p) = Dense12Weight::pack(&stream, &w)? else {
            println!("{name} [{n}, {k}] {:?}: not packable, BF16 fallback", w.dtype());
            continue;
        };
        let nb = n * p.header.n_blocks;
        let eb = p.header.escape_blocks;
        elements += n * k;
        total_rows += n;
        total_blocks += nb;
        escape_blocks += eb;
        escape_rows += p.header.escape_rows;
        packed_bytes += n * k + n * (k / 2) + nb * 5 + eb * 256;
        bf16_bytes += n * k * 2;
        // Bytes a gemv12 pass reads: coded blocks at 1.5 B/weight + 1 B/block, escaped blocks at 2 B/weight + 5 B/block.
        read_bytes += (nb - eb) * 192 + eb * 256 + nb + eb * 4;
        let mut line = format!("{name} [{n}, {k}] esc_blk={eb}/{nb}");
        for rows in [2usize, 3, 4, 8] {
            let x = normal(&stream, &[rows, k], 1000 + seed as u64 * 16 + rows as u64)?;
            let (eq, max) = compare(&gemv.multirow_gemv(&w, &x, false)?, &gemv.multirow_gemv12(&p, &x)?)?;
            checks += 1;
            failures += usize::from(!eq);
            global_max = global_max.max(max);
            line += &format!(" multirow{rows}={}", if eq { "eq" } else { "DIFF" });
        }
        for v in [6usize, 12] {
            let x = normal(&stream, &[v, k], 5000 + seed as u64 * 16 + v as u64)?;
            let (eq, max) = compare(&gemv.wide_gemv(&w, &x)?, &gemv.wide_gemv12(&p, &x)?)?;
            checks += 1;
            failures += usize::from(!eq);
            global_max = global_max.max(max);
            line += &format!(" wide{v}={}", if eq { "eq" } else { "DIFF" });
        }
        println!("{line}");
    }
    println!(
        "SUMMARY matrices={} elements={elements} rows={total_rows} esc_blk={escape_blocks}/{total_blocks} ({:.2}%) esc_rows={escape_rows} \
         packed_bytes={packed_bytes} bf16_bytes={bf16_bytes} ratio={:.4} read_ratio={:.4} roundtrip=exact \
         gemv_checks={checks} bitwise_mismatches={failures} max_abs_diff={global_max:e}",
        mats.len(),
        100.0 * escape_blocks as f64 / total_blocks.max(1) as f64,
        packed_bytes as f64 / bf16_bytes as f64,
        read_bytes as f64 / bf16_bytes as f64
    );
    if failures > 0 {
        std::process::exit(1);
    }
    Ok(())
}
