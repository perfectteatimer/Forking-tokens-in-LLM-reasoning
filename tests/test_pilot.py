"""Small, in-memory checks of the path from continuations to both evaluations."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments import window_starts
from experiments.dataset import pilot_grid
from experiments.detectors import aggregate, logit_features, scores
from experiments.labels import label_windows
from experiments.pilot import export, review_cost
from experiments.ranking import evaluate
from experiments.resample import N, outcome, sample_task


class FakeTokenizer:
    def apply_chat_template(self, messages, **options):
        return [77]

    def decode(self, ids, **options):
        return "".join(map(chr, ids))


class FakeEngine:
    """A deterministic shift after the first window. No inference."""

    def __init__(self):
        self.batches = []

    def generate(self, inputs, params, use_tqdm):
        if isinstance(params, dict):
            tokens = [ord("x")] * 121
        else:
            pos = len(inputs[0]["prompt_token_ids"]) - 1
            self.batches.append((pos, params))
            tokens = list(map(ord, r"\boxed{1}" if pos == 0 else r"\boxed{2}"))
        result = SimpleNamespace(token_ids=tokens, finish_reason="stop")
        return [SimpleNamespace(outputs=[result]) for _ in inputs]


def simulated_trunk(seed=1):
    return sample_task(
        {"task_id": 1, "seed": seed, "problem": "synthetic"},
        FakeEngine(),
        FakeTokenizer(),
        dict,
        200,
    )


def signal_rows():
    pi = np.ones(121)
    pi[0] = 0.2
    return list(
        aggregate(
            {
                "pi": pi,
                "rank": np.ones(121),
                "entropy": np.zeros(121),
                "gap": np.ones(121),
                "rose": np.zeros(121),
                "varentropy": np.zeros(121),
            }
        )
    )


class PilotTests(unittest.TestCase):
    def test_outcome_including_early_box_and_length_limit(self):
        self.assertEqual(outcome(r"\boxed{4} \boxed{\text{001,023}} \boxed{", "length"), "1023")
        self.assertEqual(outcome(r"\boxed{", "length"), "TRUNCATED")
        self.assertEqual(outcome("no answer", "stop"), "NO_BOXED")

    def test_budget_and_two_measured_boundaries(self):
        engine = FakeEngine()
        trunk = sample_task(
            {"task_id": 2, "seed": 1, "problem": "synthetic"}, engine, FakeTokenizer(), dict, 200
        )
        self.assertEqual([p["position"] for p in trunk["points"]], [0, 30, 60, 90, 120])
        for pos, params in engine.batches:
            self.assertEqual(len({p["seed"] for p in params}), N)
            self.assertEqual({p["max_tokens"] for p in params}, {200 - pos})
        self.assertEqual(list(window_starts(120)), [0, 30, 60])
        self.assertEqual(list(window_starts(121)), [0, 30, 60, 90])
        self.assertEqual(trunk["points"][0]["counts"], {"1": N})

    def test_reject_incomplete_counts_or_grid(self):
        trunk = simulated_trunk()
        trunk["points"][0]["counts"]["1"] -= 1
        with self.assertRaisesRegex(ValueError, "counts"):
            label_windows([trunk])
        trunk["points"].pop(2)
        with self.assertRaisesRegex(ValueError, "grid"):
            label_windows([trunk])

    def test_labels_detectors_and_top_three_on_same_grid(self):
        trunks = [simulated_trunk(1), simulated_trunk(2)]
        for p in trunks[1]["points"]:
            p["counts"] = {"2": N}
        windows = label_windows(trunks, permutations=999)
        self.assertEqual(windows.strong.tolist(), [True] + [False] * 7)
        features = pd.DataFrame(signal_rows() * 2)
        windows = windows.join(features.drop(columns="position"))
        windows[["entropy", "surprise", "dispersion"]] = 0.0
        values = scores(windows)
        self.assertAlmostEqual(values.A1.iloc[0], -np.log(0.2))
        # Training on the no-fork trunk must give a constant probability on the held trunk.
        self.assertEqual(list(values.A2.iloc[:4]), [0.0] * 4)
        summary = review_cost(windows, values).set_index("method")
        self.assertEqual(summary.loc["A1", "fraction_for_full_recall"], 0.25)
        self.assertEqual(summary.loc["A2", "fraction_for_full_recall"], 1.0)
        self.assertEqual(summary.loc["random", "fraction_for_full_recall"], 0.625)
        with tempfile.TemporaryDirectory() as tmp:
            pilot = Path(tmp) / "pilot"
            with redirect_stdout(io.StringIO()):
                export(windows, pilot)
            saved = pd.read_csv(pilot / "a1_filter.csv").iloc[0]
            self.assertEqual(saved.continuations_saved, 2 * 3 * N)
            self.assertEqual(saved.forks_kept, 1)
            data = pilot_grid(pilot / "grid.csv")
            self.assertEqual(len(data.trunks), 2)
            result = Path(tmp) / "top3"
            evaluate(data, result, scores=[pilot / "scores.csv"])
            table = pd.read_csv(result / "summary.csv").set_index("method")
            self.assertEqual(table.loc["A1", "hits"], 1)
            self.assertEqual(table.loc["A1", "selections"], 6)
            self.assertEqual(table.loc["A1", "random_expected_hits"], 0.75)
            self.assertEqual(table.loc["A1", "ceiling"], 1)

    @unittest.skipUnless(find_spec("torch"), "Install torch to test logit features")
    def test_filtered_token_and_embedding_direction(self):
        import torch

        embedding = torch.nn.Embedding.from_pretrained(torch.eye(2))
        features = logit_features(
            torch.tensor([[0.0, 0.0], [20.0, 0.0]]), torch.tensor([1, 1]), embedding
        )
        self.assertEqual(features["pi"].tolist(), [0.5, 0.0])
        self.assertAlmostEqual(float(features["rose"][0]), np.log(2) / 2)
        self.assertEqual(features["rank"].tolist(), [1, 2])
        self.assertEqual(features["gap"].tolist(), [0.0, 1.0])
