# Local MLX text benchmarks

Run one local text checkpoint at a time on Apple silicon.
This tool leaves the ApxInf server, routing and precision defaults unchanged.
It uses the [DeepSeek pelican prompt](../deepseek_v41/prompt.txt) for comparisons across families.

## Environment

Run the examples from the repository root.
Use Python 3.13.3 in the applicable environment.
These versions identify the tested installations.

| Component | Dense and Qwen3.5 models | LFM3 | Function |
| --- | --- | --- | --- |
| MLX | 0.32.4 | 0.32.5 | Tensor operations, quantization and memory counters |
| MLX-LM | 0.32.3.dev0+g0d4d3d04 | — | Text loading, conversion, generation and cache operations |
| MLX-VLM | — | 0.8.1 | LFM3 model loading and text logits |
| NumPy | 2.3.5 | 2.5.5 | Source row buffers for dense conversion |
| Transformers | 5.20.2 | 5.24.1 | Tokenizer loading and chat templates |
| tokenizers | 0.23.3 | 0.23.3 | Token encoding and decoding |

Keep the two Python environments separate.
Supply trusted local directories with safetensors, configuration and tokenizer files.
The runner disables network downloads through the Hugging Face Hub.
Record the checkpoint revision and file hashes with each experiment.
The profile checks shape and precision but cannot establish revision identity.

## Select a profile

Q4 and Q8 use affine weight quantization in groups of 64 values.
Use direct profiles with the specified local weights.
Use `prepare` only for profiles in the last column.

| Model | Source | Direct profile | Prepared profiles |
| --- | --- | --- | --- |
| Qwen3-0.6B | BF16, `c1899de2` | `qwen3-bf16` | `qwen3-q4`, `qwen3-q8` |
| MiniCPM5-2B | BF16, `f9740005` | `mini-bf16` | `mini-q4`, `mini-q8` |
| Qwen2-7B-Instruct | BF16 | — | `qwen2-q4` |
| S2-REASONING-2 | FP32, Qwen2 architecture | — | `s2-q4` |
| Qwen3.5-4B | BF16, `851bf6e` | — | `q35-4b-q4`, `q35-4b-q8` |
| Qwen3.5-0.8B | MLX W8 | `q35-w8` | — |
| LFM3-1.7B | BF16 or MLX 4-bit | `lfm-bf16`, `lfm-q4` | — |

Set `SOURCE` to the Qwen3.5-4B directory for these examples.
Select a new output directory outside the source for each conversion or run.

```sh
bench=benchmarks/mlx_text/bench.py
out=devlocal/mlx-text/example
for bits in 4 8
do
    python3 "$bench" prepare "q35-4b-q$bits" --model "$SOURCE" --output "$out/q$bits"
done
python3 "$bench" run q35-4b-q4 --model "$out/q4" --output "$out/full" --check
python3 "$bench" run q35-4b-q4 --model "$out/q4" --output "$out/short" --prompt "What is 8 times 7?" --tokens 32
python3 "$bench" session q35-4b-q4 --model "$out/q4" --tokens 256
```

The dense converter reads up to 16 MiB of source rows at a time for these models.
It converts FP32 rows to BF16 before quantization.
It retains the packed matrix and writes shards after about 360 MiB of accumulated tensors.
Large matrices can exceed that threshold.
The converter omits a separate output head when the configuration ties it to the embedding.

Qwen3.5 uses the MLX-LM text loader and layer evaluation.
This benchmark excludes vision and draft models.
The converter stages the checkpoint beside the destination and records source metadata in `source.json`.
Keep that file with the weights to distinguish the two Qwen2 variants.

## Run and inspect a request

Use one prompt per line in a session.
Type `/exit` to finish.
Sessions keep weights in memory and start each request with a fresh cache.
The runner accepts up to 4096 input tokens after chat formatting.
It requests greedy decoding and disables thinking where the template supports that option.
Custom requests default to 256 output tokens.
The maximum output length is 3072 tokens.

- `--check` runs a separate arithmetic prompt first. Only a bare 7 with a stop token passes after whitespace removal.
  The runner saves the answer in `arithmetic.txt` and records the result without suppressing the main request.
- `--stop-loops` tests every eighth token for exact repetition.
  It requires at least six copies, a span of 144 tokens or more and a period of at most 128.
  This option can interrupt intentional repetition.
- `--lookup N` proposes up to eight tokens from earlier text in the same response.
  The model verifies each proposal and rolls back unused cache entries.
  The default depth is zero. Use this experiment only with Qwen2, Qwen3 or MiniCPM5 and without loop detection.
  Compare token IDs against greedy output because batch evaluation can change rounding.

A full pelican run uses a limit of 3072 tokens by default.
Each run writes decoded text to `output.txt`, IDs to `tokens.json` and measurements to `metrics.json`.
The runner preserves Markdown fences, comments and partial output.
It writes `pelican.svg` only after a stop token and a successful [structural check](../serving/claude_code_tasks.py).
A failed drawing, a detected loop or a short prefix gives a nonzero exit status.
Inspect the saved text for prohibited comments.
Inspect the drawing for the beak, pouch, rider position, pedals and bicycle frame.
The structural check cannot assess these details.

Timing starts after tokenization and ends when the last token arrives.
The output count includes the stop token if present.
Decode throughput divides the count after the first token by the elapsed time after that token.
Loading and first-token latency have separate fields.
Peak memory covers MLX allocations over the process lifetime, including warmup.

## Compare Qwen3.5-4B prefixes

Use the [performance checklist](../../skills/perf-verdict-gate/SKILL.md) before measurement.
Record the acceptance criteria, source revision, software versions and host state.
Run the following commands in the same shell after preparation.
Use a fresh directory for each series.

```sh
set -e
mkdir -p "$out/logs" "$out/prefix"
i=0
for bits in 8 4 4 8 4 8 8 4 8 4 4 8
do
    i=$((i + 1))
    label=$(printf '%02d-q%s' "$i" "$bits")
    profile=q35-4b-q$bits
    vm_stat > "$out/logs/$label.before"
    python3 scripts/record_measurement.py --out "$out/logs" --label "$label" \
        --binary "$(command -v python3)" \
        --expect-log "PROFILE=$profile BITS=$bits QUANT_LINEAR=248" -- \
        python3 "$bench" run "$profile" --model "$out/q$bits" \
        --check --prefix --output "$out/prefix/$label"
done
python3 benchmarks/mlx_text/compare.py "$out"/prefix/*
```

Each process generates a 128-token prefix.
The comparison checks order, arithmetic, configuration, prompt and stable output within each precision.
It reports the two medians and the percentage change from Q8 to Q4 for each adjacent pair.
Review the measurement logs separately for background load and changes in swapouts.
Exclude contaminated pairs from performance decisions.
Use full runs for quality review.

## Tests

Run the checks from the repository root.
The two conversion tests require MLX. The other tests use the Python standard library.

```sh
python3 -m unittest discover -s benchmarks/mlx_text -p 'check_*.py'
```
