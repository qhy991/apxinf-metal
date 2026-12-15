# Native Whisper speech-to-text on MLX

This Metal-specific module is the on-device Metal/MLX home for Whisper
speech-to-text. It implements the model-neutral `AsrTrait` with safe
`apxinf-mlx` operations, without Python. The target checkpoint is
[`mlx-community/whisper-large-v3-turbo-4bit`](https://huggingface.co/mlx-community/whisper-large-v3-turbo-4bit),
an MLX export of `openai/whisper-large-v3-turbo` produced by mlx-audio-plus.

The request path will be: mono `f32` samples at 16 kHz and an optional
language hint in (`AsrRequest`), a `Transcript` (text, token ids, a `complete`
flag) out. The family admits one sample rate, `16_000`, and up to `30.0`
seconds of audio; anything else fails before any device work, and the family
does not window a longer request on its own. `contract()` reports these input
capabilities.

- `config.rs` admits the checkpoint's own geometry from `config.json` and
  infers nothing: `n_mels` 128, `n_audio_ctx` 1500, `n_audio_state` 1280,
  `n_audio_head` 20, `n_audio_layer` 32, `n_vocab` 51866, `n_text_ctx` 448,
  `n_text_state` 1280, `n_text_head` 20, `n_text_layer` 4, `model_type`
  `"whisper"` and affine quantization group 64, 4 bits. Any other value fails
  at load.
- `weights.rs` reads `model.safetensors` strictly: every projection is an
  affine group-64 4-bit `nn.QuantizedLinear` (packed `U32` rows with `F16`
  scales and biases, with a bias except for Whisper's key projections and the
  token table), the two stride-2 convolutions and every layer norm stay `F16`,
  and the token table is shared with the tied output projection. The encoder's
  sinusoidal positions are computed here, since the checkpoint does not store
  them. JSON `config.json` is the only metadata; `alignment_heads` is read and
  dropped. Any leftover key fails the load.

## Not written yet

This module currently ships the trait, the geometry admission, the strict
loader and the registration wiring only. The rest of the family is a later
unit, and `transcribe` fails explicitly until then:

- the mel front-end (`n_mels` 128, 16 kHz log-mel);
- the audio encoder (32 layers, two stride-2 convolutions);
- the text decoder loop (4 layers, cross-attention over the encoder);
- the tokenizer and special-token handling (vocabulary 51866).

The doc claims nothing it does not hold: today this family loads, validates
every tensor of the target checkpoint, and reports its contract. It produces no
transcript.
