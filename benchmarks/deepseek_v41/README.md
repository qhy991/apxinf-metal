# DeepSeek V4.1 Flash expert cache benchmark

This standalone benchmark runs one text request on an Apple silicon Mac.
It uses an external oMLX checkout for model operations.
It does not register a model or change an ApxInf serving profile.
The default prompt asks for a pelican riding a bicycle.

## Scope

Use the 82-shard DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp checkpoint.
The source revision is `8108c1f477ea07125394e8be834696f6f9b13cfe`.
Preparation checks metadata digests and the tensor layout.
Subsequent runs also check file sizes and modification times.
These checks do not cover every weight byte.

Select one width explicitly with `--bits`.
The width applies to W1, W3 and W2 of all routed experts in the 40 target layers.

| Width | Internal cache format | Computation |
| --- | --- | --- |
| 4 | Original MXFP4 matrix bytes | Original weights |
| 3.5 | Seven bits per pair | MXFP4 representatives |
| 3 | Six bits per pair | MXFP4 representatives |

A pair contains adjacent weights from one projection.
Calibration fits a dictionary for each projection on ten experts.
It measures reconstruction error on ten other experts.
Each dictionary maps a pair to one representative pair.
This operation can change the generated text.

The cache retains the original scales in a separate file.
Scale bytes do not count toward the matrix width.
A cache miss reads the original matrix from the checkpoint.
The reader applies the same mapping to each miss and each cache hit.
The benchmark uses the same precision during prompt processing and verification.

Each request starts with an empty cache.
The reader can retain 64 experts in locked memory.
It predicts up to three reads from internal storage for the next layer.
The prediction uses only earlier observations from this request.
The request releases the locked memory and temporary files at exit.

The target model verifies up to five DSpark proposals per cycle.
The cumulative confidence threshold is 0.60.
Verification shares expert reads between positions and restores the accepted prefix.
The draft weights stay at checkpoint precision.

## Dependencies

The following versions describe the development environment.
Use a compatible environment with these dependencies before you start.

| Dependency | Role |
| --- | --- |
| Python 3.13.3 and NumPy 2.3.5 | File access, calibration and array views |
| Xcode clang and Arm NEON | Native scale and matrix codecs |
| macOS | Uncached reads, page locking and residency checks |
| [oMLX revision dca25f1d](https://github.com/jundot/omlx/tree/dca25f1d6b5a893ea03c25af6f0dd971508b0a38) | Model blocks, Engram lookup, projections and draft stages |
| MLX 0.32.4 | Metal execution and quantization |
| mlx-lm 0.32.3.dev0+g0d4d3d04 and mlx-vlm 0.7.10 | Model utilities and oMLX imports |
| Transformers 5.20.2 and tokenizers 0.23.3 | Local prompt and output conversion |
| greenlet 3.5.6 | Pause verification at each expert selection on the same thread |

## Procedure

Run the commands from the repository root.
Set `MODEL` to the checkpoint directory.
Set `OMLX` to the local Git checkout of the specified revision.
Keep the checkpoint and the writable cache on separate drives for storage comparisons.

1. Build the codecs and run the tests without a checkpoint.

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
bench=benchmarks/deepseek_v41/bench.py
out=devlocal/ds41-pair-cache
python3 "$bench" build
python3 -m unittest discover -s benchmarks/deepseek_v41 -p 'check_*.py'
```

2. Prepare a new cache and check all three widths.

```sh
python3 "$bench" prepare --model "$MODEL"
python3 "$bench" verify --model "$MODEL"
```

Preparation writes dense tensors, compressed scales and dictionaries under the local output directory.
Use an empty directory for each preparation.
Supply the same `--cache` path to each command if you change the cache location.
The verification command compares checkpoint reads, local reads, memory hits and prefetch results.

The cache needs approximately 14 GiB of persistent space.
The benchmark reserves 15 GiB when it calculates the disk budget.
It reduces temporary capacity when free space decreases.
The standard matrix cache can use up to 48.52 GiB.
Concurrent workloads can consume the reserve.

3. Run each profile in a new process with a new output directory.

```sh
python3 "$bench" run --model "$MODEL" --omlx "$OMLX" --bits 4 --output "$out/reference"
python3 "$bench" run --model "$MODEL" --omlx "$OMLX" --bits 3 --output "$out/pairs"
```

Use `--low-memory` for both profiles if memory pressure prevents a comparison.
This option disables locked rows and reduces the disk budget.
It streams temporary MXFP8 attention factors after a bitwise BF16 round trip.

Use `--prompt` for a different single-turn request.
The input limit is 256 tokens including the chat template.
The output limit is 3072 tokens.
The command reads local files only.

## Results

The output directory contains the prompt, generated text and routing records.
Keep these files local if the prompt contains private information.

- `steps.jsonl` records prompt processing and each verification cycle.
- `metrics.json` records the width, cache capacity, token counts and logical expert reads.
- `output.txt` contains the model output.
- `pelican.svg` contains the original SVG if the structural check succeeds.

The first-token timer starts after tokenization.
Decode throughput counts the intervals from the first token to the last.
The token count includes the stop token when present.
Logical read counts include draft reads and unused predictions.
They exclude unrelated device traffic.

The [SVG validator](../serving/claude_code_tasks.py) checks the document structure.
Inspect the riding pose separately.
Exclude incomplete drawings and repeated output from performance comparisons.
Use the [repository procedure](../../skills/perf-verdict-gate/SKILL.md) before making a performance claim.
