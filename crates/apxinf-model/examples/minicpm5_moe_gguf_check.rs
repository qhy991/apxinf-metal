//! MiniCPM5-15B-A2.5B MoE on a llama.cpp GGUF: parity and decode timing
//! against a llama.cpp capture of the same file.
//!
//! The capture (`llama_ref` in the lane's devlocal) writes `<ref>.tokens`
//! (prompt ids), `<ref>.logits` (FP32 last-position logits) and `<ref>.greedy`
//! (llama.cpp's greedy continuation). This example prefills the same ids,
//! compares logits, then decodes greedily and reports agreement and tok/s.
//!
//! ```text
//! cargo run -p apxinf-model --features mlx --release --example minicpm5_moe_gguf_check -- \
//!     <model.gguf> <ref-prefix> [--decode N] [--repeats N]
//! ```

use std::time::Instant;

use apxinf_core::{Backend, Device};
use apxinf_model::llm_trait::LlmInput;
use apxinf_model::{AutoModel, LoadOptions};

fn arg_value(args: &[String], name: &str, default: usize) -> usize {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .map(|value| value.parse().expect(name))
        .unwrap_or(default)
}

fn read_ids(path: &str) -> Vec<u32> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| l.trim().parse().expect("token id"))
        .collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (i, &x)| if x > best.1 { (i, x) } else { best })
        .0
}

fn top_k(v: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
    idx.truncate(k);
    idx
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: minicpm5_moe_gguf_check <model.gguf> <ref-prefix> [--decode N] [--repeats N]";
    let gguf = args.get(1).expect(usage);
    let reference = args.get(2).expect(usage);
    let decode = arg_value(&args, "--decode", 64);
    let repeats = arg_value(&args, "--repeats", 3);

    let prompt = read_ids(&format!("{reference}.tokens"));
    let want_greedy = read_ids(&format!("{reference}.greedy"));
    let want_logits: Vec<f32> = std::fs::read(format!("{reference}.logits"))?
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();

    let options = LoadOptions {
        model_name: Some("metal_minicpm5_moe".into()),
        ..LoadOptions::default()
    };
    let load_start = Instant::now();
    let mut model = AutoModel::load_model(Device::Metal(0), gguf, &options)?;
    println!("load {:.1} s", load_start.elapsed().as_secs_f64());

    // ── Prefill parity ──────────────────────────────────────────────
    let llm = model.text_mut()?;
    llm.reset();
    let logits = llm.prefill(LlmInput::text(&prompt))?;
    let got = llm.backend().to_cpu(&logits)?.to_f32_vec()?;
    assert_eq!(got.len(), want_logits.len(), "vocab width");
    let dot: f64 = got.iter().zip(&want_logits).map(|(a, b)| *a as f64 * *b as f64).sum();
    let na: f64 = got.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = want_logits.iter().map(|b| (*b as f64).powi(2)).sum::<f64>().sqrt();
    let max_abs = got
        .iter()
        .zip(&want_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let (ta, tb) = (top_k(&got, 10), top_k(&want_logits, 10));
    let overlap = ta.iter().filter(|i| tb.contains(i)).count();
    println!(
        "prefill parity: cosine {:.6}, max |diff| {:.4}, argmax apxinf {} llama {}, top10 overlap {}/10",
        dot / (na * nb),
        max_abs,
        argmax(&got),
        argmax(&want_logits),
        overlap
    );

    // ── Greedy decode agreement and timing ──────────────────────────
    for repeat in 0..repeats {
        let llm = model.text_mut()?;
        llm.reset();
        let logits = llm.prefill(LlmInput::text(&prompt))?;
        let mut token = argmax(&llm.backend().to_cpu(&logits)?.to_f32_vec()?) as u32;
        let mut produced = Vec::with_capacity(decode);
        let start = Instant::now();
        for step in 0..decode {
            produced.push(token);
            let logits = llm.forward(&[token], (prompt.len() + step) as u32)?;
            token = argmax(&llm.backend().to_cpu(&logits)?.to_f32_vec()?) as u32;
        }
        let seconds = start.elapsed().as_secs_f64();
        let agree = produced
            .iter()
            .zip(&want_greedy)
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "repeat {repeat}: decode {decode} tokens in {seconds:.3} s = {:.2} tok/s; \
             greedy agrees with llama.cpp for the first {agree}/{} tokens",
            decode as f64 / seconds,
            want_greedy.len().min(decode)
        );
        if repeat == 0 {
            println!("apxinf greedy: {:?}", &produced[..produced.len().min(24)]);
        }
    }
    Ok(())
}
