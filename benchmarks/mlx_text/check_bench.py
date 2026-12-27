"""Run with unittest discovery from the repository root."""

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench import PROMPT, parse, save_result
from compare import read_trial, summarize
from policy import predict, repeated_tail, verify
from profiles import check_config, checkpoint, sha256


class PolicyTests(unittest.TestCase):
    def test_repetition_needs_both_span_and_six_copies(self):
        self.assertEqual(repeated_tail([9] * 143), 0)
        self.assertEqual(repeated_tail([9] * 144), 1)
        self.assertEqual(repeated_tail([9] * 145), 0)
        unit = list(range(30))
        self.assertEqual(repeated_tail([99, 98] + unit * 5), 0)
        trace = [99] * 4 + unit * 6
        self.assertEqual(repeated_tail(trace), 30)
        trace[-2] = 99
        self.assertEqual(repeated_tail(trace), 0)
        self.assertEqual(repeated_tail(list(range(129)) * 8), 0)

    def test_suffix_length_and_depth(self):
        history = [1, 2, 3, 7, 8, 1, 2, 3]
        self.assertEqual(predict(history, 8), [7, 8])
        self.assertEqual(predict(history, 1), [7])
        self.assertEqual(predict(history, 0), [])
        self.assertEqual(predict([1, 2, 7, 1, 2], 5), [])

    def test_correction_bonus_and_stop_rollback(self):
        self.assertEqual(verify([], [4], {0}), ([4], 0, 0))
        self.assertEqual(verify([3, 4], [7, 4, 5], {0}), ([7], 0, 2))
        self.assertEqual(verify([3, 4], [3, 8, 5], {0}), ([3, 8], 1, 1))
        self.assertEqual(verify([3, 4], [3, 4, 5], {0}), ([3, 4, 5], 2, 0))
        self.assertEqual(verify([3, 0, 5], [3, 0, 5, 6], {0}), ([3, 0], 2, 2))
        with self.assertRaises(ValueError):
            verify([3], [3], {0})


class ProfileTests(unittest.TestCase):
    def test_modes_and_limits(self):
        cmd = ["run", "mini-q4", "--model", "local", "--output", "result"]
        self.assertEqual(parse(cmd).tokens, 3072)
        self.assertEqual(parse(cmd + ["--prefix"]).tokens, 128)
        self.assertEqual(parse(cmd + ["--prompt", "Hello"]).tokens, 256)
        with redirect_stderr(StringIO()):
            for args in (
                ["--tokens", "0"],
                ["--tokens", "3073"],
                ["--prompt", " "],
                ["--prefix", "--tokens", "12"],
                ["--prefix", "--prompt", "Hi"],
                ["--lookup", "3", "--stop-loops"],
            ):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    parse(cmd + args)
            for name in ("q35-w8", "lfm-q4"):
                with self.assertRaises(SystemExit):
                    parse(["run", name, *cmd[2:], "--lookup", "2"])

    def test_precision_and_source_identity(self):
        base = dict(
            model_type="qwen2",
            hidden_size=3584,
            num_hidden_layers=28,
            vocab_size=152064,
            torch_dtype="bfloat16",
        )
        check_config("qwen2-q4", base, source=True)
        with self.assertRaises(ValueError):
            check_config("qwen2-q4", dict(base, hidden_size=2048), source=True)
        with self.assertRaises(ValueError):
            check_config("s2-q4", base, source=True)
        data = dict(base, quantization=dict(bits=4, group_size=64))
        with self.assertRaises(ValueError):
            check_config("qwen2-q4", data, source=True)
        for q in (dict(bits=8, group_size=64), dict(bits=4, group_size=32)):
            with self.assertRaises(ValueError):
                check_config("qwen2-q4", dict(base, quantization=q))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(data))
            (root / "tokenizer.json").touch()
            (root / "model.safetensors").touch()
            (root / "source.json").write_text('{"model":"s2"}')
            checkpoint(root, "s2-q4")
            with self.assertRaises(ValueError):
                checkpoint(root, "qwen2-q4")


class OutputTests(unittest.TestCase):
    def test_publish_only_complete_raw_svg(self):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 480">'
            '<title>Pelican Riding a Bicycle</title><circle r="2"/></svg>'
        )
        for text, stop, valid in (
            (svg, True, True),
            (svg, False, False),
            ("~~~\n" + svg + "\n~~~", True, False),
        ):
            with self.subTest(stop=stop, valid=valid), TemporaryDirectory() as tmp:
                root = Path(tmp)
                reason = save_result(
                    root, "pelican", text, [1, 2], dict(stop=stop, repeat_period=0)
                )
                self.assertEqual(reason is None, valid)
                self.assertEqual((root / "pelican.svg").exists(), valid)
                self.assertEqual((root / "output.txt").read_text(), text)
                self.assertEqual(
                    json.loads((root / "metrics.json").read_text())["failure"], reason
                )

    def test_short_or_changed_prefix(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertTrue(
                save_result(root, "prefix", "short", [1], dict(repeat_period=0))
            )
            tokens = list(range(128))
            stats = dict(
                token_sha=sha256(json.dumps(tokens).encode()),
                text_sha=sha256(b"test"),
                repeat_period=0,
            )
            self.assertIsNone(save_result(root, "prefix", "test", tokens, stats))
            self.assertEqual(read_trial(root)["task"], "prefix")
            (root / "output.txt").write_text("changed")
            with self.assertRaises(ValueError):
                read_trial(root)
            (root / "output.txt").write_text("test")
            (root / "tokens.json").write_text(json.dumps(tokens[::-1]))
            with self.assertRaises(ValueError):
                read_trial(root)

    def test_ordered_pairs_reject_mixed_workloads(self):
        def row(bits):
            rate = 40 if bits == 4 else 20
            return dict(
                profile=f"q35-4b-q{bits}",
                bits=bits,
                quantized_projections=248,
                task="prefix",
                failure=None,
                output_tokens=128,
                prompt_tokens=179,
                prompt_sha=sha256(PROMPT.read_text().strip().encode()),
                arithmetic_ok=True,
                draft_depth=0,
                decode_s=127 / rate,
                tok_s=rate,
                config_sha=str(bits),
                token_sha="ids",
                text_sha="text",
            )

        trials = [row(b) for b in (8, 4, 4, 8, 4, 8, 8, 4, 8, 4, 4, 8)]
        self.assertEqual(summarize(trials)["paired_change_pct"], [100] * 6)
        with self.assertRaises(ValueError):
            summarize(trials[1:])
        for change in (
            dict(bits=4),
            dict(token_sha="changed"),
            dict(prompt_tokens=180),
            dict(tok_s=99),
            dict(arithmetic_ok=False),
            dict(task="pelican"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize([dict(trials[0], **change), *trials[1:]])
