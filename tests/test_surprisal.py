"""Synthetic logits and token IDs only. No weights or external calls."""

import math
import tempfile
import unittest
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from experiments.surprisal import (
        checkpoint,
        prepare_parts,
        score_tokens,
        vision_inputs,
    )


@unittest.skipIf(torch is None, "Install torch to test token scores")
class SurprisalTests(unittest.TestCase):
    def test_resume_rejects_mixed_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(
                archive=root / "archive.zip",
                labels=root / "labels.csv",
                output=root / "tokens.csv",
                device="cpu",
                head_chunk=64,
            )
            args.archive.write_bytes(b"synthetic archive")
            args.labels.write_text("original")
            first = prepare_parts(args)
            self.assertEqual(prepare_parts(args), first)
            args.head_chunk = 32
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                prepare_parts(args)
            args.head_chunk = 64
            args.labels.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                prepare_parts(args)

    def score(self, logits, targets, chunk=2, **controls):
        cfg = {"temperature": 1.0, "top_k": -1, "top_p": 1.0, **controls}
        # Identity projection, e.g. two prompt tokens and N-1 observed tokens.
        return list(
            score_tokens(torch.tensor(logits), torch.tensor(targets), lambda h: h, cfg, chunk)
        )

    def test_alignment_and_units(self):
        rows = self.score([[100, 0], [0, 0], [0, math.log(3)]], [0, 1])
        self.assertEqual(rows[0], (0, 1.0, 1.0, 1.0, 0, 1.0))
        self.assertAlmostEqual(rows[1][1], -math.log2(0.75), places=6)
        self.assertAlmostEqual(rows[1][2], 0.811278, places=6)

    def test_penalty_applies_once_and_across_chunk_boundary(self):
        kwargs = {"presence_penalty": math.log(3)}
        seq = [[0, 0]] * 4
        rows = self.score(seq, [0, 0, 0, 1], **kwargs)
        self.assertEqual(rows, self.score(seq, [0, 0, 0, 1], chunk=1, **kwargs))
        for r, p in zip(rows, [0.5, 0.25, 0.25, 0.75]):
            self.assertAlmostEqual(r[1], -math.log2(p), places=6)
            self.assertEqual(r[-1], 1.0)

    def test_top_k_ties_and_zero_probability(self):
        rows = self.score([[0, 1, 1]] * 2, [1, 0], top_k=1)
        self.assertEqual(rows[0][1:3], (1.0, 1.0))
        self.assertEqual(rows[1][1], math.inf)
        self.assertEqual(rows[1][4], 1)
        self.assertTrue(math.isfinite(rows[1][-1]))

    def test_nucleus_renormalizes_after_top_k_and_temperature(self):
        logits = [[2 * math.log(p) for p in (0.25, 0.55, 0.20)]]
        # 0.55/0.8 > 0.65, so the nucleus only retains token 1.
        (row,) = self.score(logits, [1], top_k=2, top_p=0.65, temperature=2)
        self.assertEqual(row[1:3], (0.0, 0.0))
        (row,) = self.score(logits, [0], top_k=2, top_p=0.8, temperature=2)
        self.assertAlmostEqual(row[1], -math.log2(0.25 / 0.8), places=6)

    @unittest.skipIf(find_spec("PIL") is None, "Install Pillow for the image case")
    def test_image_tokens_use_original_input_coordinates(self):
        from PIL import Image

        config = SimpleNamespace(
            image_token_id=7, vision_config=SimpleNamespace(spatial_merge_size=2)
        )
        buf = BytesIO()
        Image.new("RGB", (4, 4)).save(buf, "PNG")

        def process(images, return_tensors):
            return {
                "pixel_values": torch.zeros((8, 3)),
                "image_grid_thw": torch.tensor([[1, 2, 4]]),
            }

        tokens = torch.tensor([[2, 7, 7, 6, 3]])
        x = vision_inputs(tokens, [buf.getvalue()], process, config)
        self.assertEqual(x["mm_token_type_ids"].tolist(), [[0, 1, 1, 0, 0]])
        with self.assertRaisesRegex(ValueError, "grid"):
            vision_inputs(tokens[:, :2], [buf.getvalue()], process, config)
        with self.assertRaisesRegex(ValueError, "Missing image"):
            vision_inputs(tokens, [], process, config)

    def test_checkpoint_does_not_send_server_fingerprint_as_revision(self):
        cfg = {"model": "Qwen/Qwen3.5-4B"}
        row = {"model": "Qwen3.5-4B", "model_revision": "server-metadata:" + "f" * 64}
        self.assertIsNone(checkpoint(row, cfg)[1])
        cfg["revision"] = "a" * 40
        self.assertEqual(checkpoint(row, cfg)[1], cfg["revision"])
        row["model"] = "Qwen3.5-9B"
        with self.assertRaisesRegex(ValueError, "Model mismatch"):
            checkpoint(row, cfg)
