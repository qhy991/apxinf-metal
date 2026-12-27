"""Check committed-token accounting and reject inconsistent traces."""

import json
from pathlib import Path
import tempfile
import unittest

from measurements import summarize


class TraceChecks(unittest.TestCase):
    def setUp(self):
        self.prefill = dict(
            out=[30],
            elapsed=10,
            prompt_tokens=5,
            routes=[[9]],
            target=dict(pair_layers=1, pair_bits_sum=6, t7_expert_bytes=50),
        )
        self.cycle = dict(
            out=[2, 1],
            elapsed=14,
            candidates=[2],
            winners=[2, 1],
            accepted=1,
            routes=[[3, 8]],
            target=dict(
                pair_layers=1, pair_bits_sum=6, pair_recode=1, t7_expert_bytes=9
            ),
            draft=dict(t7_expert_bytes=4),
        )

    def read(self, records, tokens):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.jsonl"
            path.write_text("\n".join(map(json.dumps, records)))
            return summarize(path, tokens, 3, 6)

    def test_decode_excludes_prompt_cost_and_includes_draft(self):
        stats = self.read([self.prefill, self.cycle], [30, 2, 1])
        self.assertEqual(stats["tok_s"], 0.5)
        self.assertEqual(stats["checkpoint_expert_bytes"], 13)
        self.assertEqual(stats["converted_rows"], 1)
        self.assertEqual(stats["accepted"], 1)
        self.assertTrue(stats["eos"])

    def test_single_token_has_no_decode_rate(self):
        self.assertIsNone(self.read([self.prefill], [30])["tok_s"])

    def test_reject_inconsistent_cycle(self):
        for invalid in (
            dict(accepted=0),
            dict(winners=[9, 1]),
            dict(candidates=[9]),
            dict(elapsed=10),
            dict(target=dict(pair_layers=1, pair_bits_sum=8)),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.read([self.prefill, self.cycle | invalid], [30, 2, 1])

    def test_reject_missing_output(self):
        with self.assertRaises(ValueError):
            self.read([], [])
        with self.assertRaises(ValueError):
            self.read([self.prefill, self.cycle], [30, 2])
