"""Synthetic windows and scores only."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from experiments import ranking
from experiments.dataset import Dataset


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def predictions(*starts):
    return [{"start": s, "end": s + 30, "reason": "test"} for s in starts]


class RankingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "output"
        ids = ["task_s1", "task_s2"]
        self.data = Dataset(
            trunks={t: {"seq_len": 150} for t in ids},
            windows={t: [{"start": s, "end": s + 30} for s in range(0, 120, 30)] for t in ids},
            gold={("task_s1", 0, 30), ("task_s2", 90, 120)},
            sampling={},
            images={},
        )
        self.external = [("other", t, s, s + 30, 0) for t in ids for s in [90, 60, 30, 0]]
        self.token_rows = [
            (t, p, p // 30, 4 if p == 29 else p // 30, 150 - p, 0, 150 - p)
            for t in ids
            for p in range(150)
        ]

    def tokens(self, rows, name="tokens.csv"):
        path = self.root / name
        ranking.write_csv(
            path,
            [
                "trunk_id",
                "position",
                "surprise_bits",
                "sampler_entropy_bits",
                "model_entropy_bits",
                "zero_pi",
                "model_surprise_bits",
            ],
            rows,
        )
        return path

    def test_strict_hits_tie_order_judge_order_and_summary(self):
        for t in self.data.windows:
            (self.root / f"{t}.json").write_text(json.dumps(predictions(90, 60, 30)))
        path = self.root / "external.csv"
        ranking.write_csv(path, ranking.SCORE_COLUMNS, self.external)
        ranking.evaluate(self.data, self.output, judge=self.root, scores=[path])
        top = read(self.output / "top3.csv")
        # Same task, different seeds. A window next to the true one scores zero.
        self.assertEqual([int(x["start"]) for x in top], [0, 30, 60] * 2 + [90, 60, 30] * 2)
        self.assertEqual([int(x["hit"]) for x in top], [1] + [0] * 8 + [1, 0, 0])
        self.assertTrue(all(x["score"] == "" for x in top if x["method"] == "judge"))
        for row in read(self.output / "summary.csv"):
            self.assertEqual((row["hits"], row["selections"]), ("1", "6"))
            self.assertAlmostEqual(float(row["precision_at_3"]), 1 / 6)
        with self.assertRaises(FileExistsError):
            ranking.evaluate(self.data, self.output, judge=self.root)

    def test_aggregate_half_open_measured_windows_and_distribution(self):
        path = self.tokens(self.token_rows)
        ranking.evaluate(self.data, self.output, tokens=path)
        rows = read(self.output / "scores.csv")
        self.assertEqual(len(rows), 2 * 4 * 3)
        self.assertEqual(set(rows[0]), set(ranking.SCORE_COLUMNS))
        scores = {(r["method"], int(r["start"])): float(r["score"]) for r in rows}
        self.assertEqual(scores["surprisal_sampler", 90], 90)
        self.assertEqual(scores["entropy_max_sampler", 0], 4)
        self.assertAlmostEqual(scores["entropy_mean_sampler", 0], 4 / 30)
        self.assertEqual(scores["entropy_max_sampler", 30], 1)
        self.assertNotIn(("surprisal_sampler", 120), scores)
        raw = ranking.token_scores(path, self.data, "model")
        self.assertEqual(raw["surprisal_model"]["task_s1", 0, 30], sum(range(121, 151)))

    def test_excluded_token_flag_and_missing_coverage(self):
        self.token_rows[0] = ("task_s1", 0, "inf", 0, 0, 1, 21)
        path = self.tokens(self.token_rows)
        warning = io.StringIO()
        with redirect_stderr(warning):
            ranking.evaluate(self.data, self.output, tokens=path)
        self.assertIn("zero_pi", warning.getvalue())
        self.assertEqual(read(self.output / "summary.csv")[0]["infinite_windows"], "1")
        self.assertEqual(read(self.output / "top3.csv")[0]["score"], "inf")
        for i, rows in enumerate(
            [
                self.token_rows[1:],
                self.token_rows * 2,
                [("task_s1", 0, "inf", 0, 0, 0, 21)],
                [("task_s1", 0, "nan", 0, 0, 1, 21)],
            ]
        ):
            with self.assertRaises(ValueError):
                ranking.token_scores(self.tokens(rows, f"bad{i}.csv"), self.data, "sampler")

    def test_invalid_predictions_and_scores_fail_closed(self):
        for starts in [(0, 30), (0, 0, 60), (0, 30, 120), (0, 31, 60), (False, 30, 60)]:
            with self.assertRaises(ValueError):
                ranking.parse_judge(json.dumps(predictions(*starts)), self.data.windows["task_s1"])
        for i, rows in enumerate(
            [
                self.external[:-1],
                self.external * 2,
                self.external + [("other", "task_s2", 120, 150, 99)],
                self.external[:-1] + [("other", "task_s2", 0, 30, float("nan"))],
            ]
        ):
            path = self.root / f"bad{i}.csv"
            ranking.write_csv(path, ranking.SCORE_COLUMNS, rows)
            with self.assertRaises(ValueError):
                ranking.evaluate(self.data, self.output, scores=[path])
            self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
