"""Tiny archive, synthetic labels and a mock judge. No network or Qwen weights."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq

from experiments import dataset, prepare_judge, ranking


def parquet(rows):
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows), sink)
    return sink.getvalue().to_pybytes()


def fake_archive(path):
    trunks, windows = [], []
    for t in ("selected", "control"):
        trunks.append(
            {
                "trunk_id": t,
                "dataset": "aime90",
                "model": "Qwen3.5-9B",
                "model_revision": None,
                "sampling_id": "test",
                "prompt": "<|im_start|>user\nTest<|im_end|>\n<|im_start|>assistant\n",
                "response": "A√BCD tail",
                "prompt_token_ids": [1],
                "response_token_ids": [2] * 150,
                "seq_len": 150,
                "grid_complete": True,
                "n_positions": 5,
                "ground_truth": "hidden answer",
            }
        )
        for i, block in enumerate(["A�", "�B", "C", "D"]):
            windows.append(
                {
                    "trunk_id": t,
                    "start": i * 30,
                    "end": (i + 1) * 30,
                    "text": block,
                    "is_fork": i == 0,
                }
            )
    config = {"sampling": {"test": {"stride": 30, "n_rollouts": 100}}}
    with ZipFile(path, "w") as archive:
        archive.writestr(dataset.ROOT + "config.json", json.dumps(config))
        archive.writestr(dataset.ROOT + "trunks.parquet", parquet(trunks))
        archive.writestr(dataset.ROOT + "windows.parquet", parquet(windows[::-1]))


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "data.zip"
        fake_archive(self.archive)
        self.labels = self.root / "labels.csv"
        self.labels.write_text("trunk_id,start,end,fork,origin,tv\nselected,90,120,1,manual,0.0\n")
        self.data = dataset.load_dataset(self.archive, self.labels)
        self.prompts = self.root / "prompts"
        self.out = self.root / "answers"

    def test_grid_and_text(self):
        self.assertEqual(list(self.data.trunks), ["selected"])
        self.assertEqual(self.data.gold, {("selected", 90, 120)})
        self.assertNotIn("is_fork", self.data.windows["selected"][0])
        grid = self.root / "grid.csv"
        dataset.write_grid(self.data, grid)
        self.assertEqual(
            grid.read_text().splitlines(),
            [
                "trunk_id,start,end",
                "selected,0,30",
                "selected,30,60",
                "selected,60,90",
                "selected,90,120",
            ],
        )
        text = prepare_judge.make_prompt(self.data, "selected")
        self.assertIn("[0, 30)\nA\n\n[30, 60)\n√B", text)
        self.assertNotIn("[120, 150)", text)
        self.assertTrue(text.endswith(" tail\n"))
        self.assertNotIn("hidden answer", text)
        for label in (
            "selected,120,150,1",
            "unknown,0,30,1",
            "selected,0,30,0",
            "selected,0,30,1\nselected,0,30,1",
        ):
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.labels.write_text("trunk_id,start,end,fork\n" + label + "\n")
                dataset.load_dataset(self.archive, self.labels)

    def test_code_and_figure(self):
        row = self.data.trunks["selected"]
        row["dataset"] = "livecodebench"
        row["model"] = "Qwen3.5-4B"
        self.data.sampling["test"]["n_rollouts"] = 20
        row["prompt"] = "<|im_start|>system\nPython<|im_end|>\n" + row["prompt"].replace(
            "Test", "<|vision_start|><|image_pad|><|vision_end|>Test"
        )
        with self.assertRaises(ValueError):
            prepare_judge.make_prompt(self.data, "selected")
        self.data.images["selected"] = [b"figure"]
        prepare_judge.prepare(self.data, self.prompts)
        text = (self.prompts / "selected.txt").read_text()
        for value in ("20 раз", "Qwen3.5-4B", "тесты", "Python", "Рисунок"):
            self.assertIn(value, text)
        self.assertEqual((self.prompts / "selected-fig1.png").read_bytes(), b"figure")

    def test_judge_to_exact_hits(self):
        prepare_judge.prepare(self.data, self.prompts)
        self.out.mkdir()
        choices = [{"start": s, "end": s + 30, "reason": "test"} for s in (90, 0, 60)]
        (self.out / "selected.json").write_text(json.dumps(choices))
        result = self.root / "result"
        ranking.evaluate(self.data, result, judge=self.out)
        with (result / "top3.csv").open() as f:
            self.assertEqual([r["hit"] for r in csv.DictReader(f)], ["1", "0", "0"])
