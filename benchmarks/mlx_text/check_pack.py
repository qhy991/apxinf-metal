"""Exercise the converter with small local tensors on MLX hosts."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(find_spec("mlx"), "Requires MLX")
class PackTests(unittest.TestCase):
    def setUp(self):
        import mlx.core as mx

        self.mx = mx
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name)
        self.stage = self.source / "result"
        self.stage.mkdir()
        self.path = self.source / "model.safetensors"
        self.config = dict(dtype="float32", tie_word_embeddings=True)
        self.embedding = "model.embed_tokens.weight"
        self.values = mx.arange(128, dtype=mx.float32).reshape(2, 64)
        # pack_dense sets limits for a dedicated conversion process.
        previous_cache = mx.set_cache_limit(96 << 20)
        previous_memory = mx.set_memory_limit(4 << 30)
        self.addCleanup(mx.set_cache_limit, previous_cache)
        self.addCleanup(mx.set_memory_limit, previous_memory)

    def test_tied_head_and_affine_rows(self):
        from pack import pack_dense

        mx = self.mx
        mx.save_safetensors(
            str(self.path),
            {
                self.embedding: self.values,
                "lm_head.weight": self.values,
                "model.norm.weight": mx.ones((64,)),
            },
        )
        details = pack_dense(self.source, self.stage, self.config, 4)
        self.assertEqual(details["matrices"], 1)
        self.assertEqual(self.config["dtype"], "bfloat16")
        index = json.loads((self.stage / "model.safetensors.index.json").read_bytes())
        keys = index["weight_map"]
        self.assertEqual(
            set(keys),
            {
                self.embedding,
                "model.embed_tokens.scales",
                "model.embed_tokens.biases",
                "model.norm.weight",
            },
        )
        result = mx.load(str(self.stage / keys[self.embedding]))
        self.assertEqual(result["model.norm.weight"].dtype, mx.bfloat16)
        self.assertEqual(sum(t.nbytes for t in result.values()), details["bytes"])
        quantized = mx.quantize(self.values.astype(mx.bfloat16), group_size=64, bits=4)
        for field, expected in zip(
            ("weight", "scales", "biases"), quantized, strict=True
        ):
            self.assertTrue(
                mx.array_equal(result["model.embed_tokens." + field], expected).item()
            )

    def test_refuse_wrong_shape_and_index(self):
        from pack import pack_dense

        self.mx.save_safetensors(str(self.path), {self.embedding: self.values[:, :63]})
        with self.assertRaises(ValueError):
            pack_dense(self.source, self.stage, self.config, 8)
        self.mx.save_safetensors(str(self.path), {self.embedding: self.values})
        (self.source / "model.safetensors.index.json").write_text('{"weight_map":{}}')
        with self.assertRaises(ValueError):
            pack_dense(self.source, self.stage, self.config, 8)
        self.assertFalse((self.stage / "config.json").exists())
