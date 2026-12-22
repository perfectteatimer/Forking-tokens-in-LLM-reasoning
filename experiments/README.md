# Experiment code

[Project plan](../README.md) · [Русский](README.ru.md)

Checkpoint 2 measures how the distribution of final answers changes. Checkpoint 3 asks whether we can locate those changes in advance. Both use the window key `(trunk_id, start, end)`. Positions count response tokens from zero, excluding the prompt. Each half-open interval `[start, end)` spans 30 tokens and has continuations at both boundaries.

The repository contains code, four plots and aggregate results. Problem statements, generated solutions, labels, judge responses and model weights stay local. The tests use synthetic examples. Recomputing the historical numbers requires the corresponding local inputs.

## Tests without models

Run all commands from the repository root in a Python 3.12 environment.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The [pilot test](../tests/test_pilot.py) goes from simulated continuations to exact hits. The [benchmark test](../tests/test_pipeline.py) builds a temporary archive and checks that the judge prompt excludes labels. Tests of logits require PyTorch and the image test also needs Pillow. Those checks are skipped when the packages are missing.

## Resampling

[resample.py](resample.py) reads local JSONL. Each line contains nonnegative integer fields `task_id` and `seed` and the problem text in `problem`. An optional `answer` is used only for the plot legend. The original (problem, seed) pairs were 4/2, 7/2, 7/3 and 11/2.

Generation requires vLLM 0.22, a compatible GPU environment and a cached copy of `Qwen/Qwen3.5-9B` in the Hugging Face cache. Thinking mode is off. We use temperature 0.6, top-k 20 and top-p 0.95. Each continuation gets the remainder of the 10,000-token response budget after subtracting the retained prefix length.

```sh
python -m experiments.resample data/tasks.jsonl --output runs/trunks.jsonl
python -m experiments.pilot --trunks runs/trunks.jsonl --labels-only --output runs/shifts
```

The first command saves prompt and trunk token IDs, answer counts and the first 30 tokens of each continuation. The second runs on CPU and writes distribution plots and `labels.parquet`. This implementation batches continuations one prefix at a time. Fresh generations can differ from the original traces even with the same seeds.

[labels.py](labels.py) compares the answer distribution before the window with the one after it. If there is no complete `\boxed{…}`, we distinguish a length limit (`TRUNCATED`) from an ordinary stop (`NO_BOXED`). For KL divergence we add one count to each class in the union of the two samples. Each permutation splits the 200 observations into two equal groups. The one-sided p-value is (1 + number of values at least as large as observed) / 20,001. We correct for multiple testing across all windows together.

## Finding every fork

Feature extraction requires PyTorch, Transformers 5.6.1 and cached copies of Qwen and `sentence-transformers/all-MiniLM-L6-v2`. [pilot.py](pilot.py) builds the labels from the same counts and joins features by problem, seed and position. Replaying a saved feature table only requires [the CPU dependencies](../requirements.txt).

```sh
python -m experiments.pilot --trunks runs/trunks.jsonl --output runs/pilot
python -m experiments.pilot --features runs/pilot/windows.parquet --output runs/replay
```

- **A1** sums surprisal in nats. A probability of 1 contributes zero. If any observed token falls outside the sampling cutoff during replay, we assign its window a score of 1000, following the pilot.
- **A2** uses 18 features, including entropy, token rank, the gap between the two highest probabilities and window position. Imputation, scaling and fitting use only the training trunks. Each window's weight is inversely proportional to the number of windows in its trunk.
- **B1** compares the trunk fragment with 100 short continuations. [detectors.py](detectors.py) clusters MiniLM embeddings using cosine distance, average linkage and a cutoff of 0.33. We add the rarity of the trunk cluster, the entropy of cluster frequencies and the mean pairwise distance between continuations to A2.

In `summary.csv`, the fraction inspected includes all windows tied with the last fork. Trunks with no marked forks are excluded from this average. The separate `a1_filter.csv` counts savings when keeping windows with A1 > 0. Each retained boundary costs 100 continuations even if two neighboring windows need it.

The fraction inspected is known only after checking the labels. Transferring an A1 threshold from other trunks in the original pilot kept 251 of 571 windows and only 3 of 6 forks. A separate noise sensitivity experiment (C5) used eight perturbations per window and needed 15.3% of windows for full recall. We report that result for context. The implementation here covers A1, A2, B1 and entropy.

## Three windows per trunk

To change only the review budget, keep the pilot labels. [ranking.py](ranking.py) reads two outputs from `runs/pilot` and includes the trunk without forks. Each trunk needs at least three eligible windows.

```sh
python -m experiments.ranking --pilot-grid runs/pilot/grid.csv \
  --scores runs/pilot/scores.csv --output runs/pilot-top3
```

For the December benchmark, [dataset.py](dataset.py) selects all trunks with at least one label in an external CSV. The archive contains `reasoning_forks_64/config.json`, `trunks.parquet` and `windows.parquet` in the same directory, and any images referenced by the configuration. The CSV supplies unique positive labels with columns `trunk_id,start,end`. The archive's `is_fork` flag is excluded from evaluation.

```sh
mkdir -p runs
python -m experiments.dataset --archive data/all_forks.zip --labels data/forks.csv \
  --output runs/grid.csv
python -m experiments.surprisal --archive data/all_forks.zip --labels data/forks.csv \
  --output runs/tokens.csv
python -m experiments.prepare_judge --archive data/all_forks.zip --labels data/forks.csv \
  --output runs/prompts
```

[surprisal.py](surprisal.py) uses the original token IDs and one Qwen pass per trunk. It requires cached 9B and 4B snapshots, plus torchvision and Pillow for the problem with an image. The original run used PyTorch 2.11, Transformers 5.6.1 and BF16. For 12 trunks the original revision was unknown, so replay used the pinned snapshot of the same model size.

We compute surprisal and entropy in bits from both raw logits and the distribution after applying the archived sampling settings. In six windows, a chosen token had zero probability during replay. These windows have infinite surprisal. When scores tie, the window with the earlier start comes first.

[prepare_judge.py](prepare_judge.py) builds local requests from the [template](judge_rare.txt). In the original experiment GPT-6.3 Astra (high) received one independent request per trunk. To evaluate saved predictions, supply `runs/judge/<trunk_id>.json` for each trunk. Each file holds an array of three objects with integer `start`, integer `end` and a nonempty `reason` string, in descending confidence order. Omit either `--judge` or `--tokens` to evaluate the methods separately.

```sh
python -m experiments.ranking --archive data/all_forks.zip --labels data/forks.csv \
  --tokens runs/tokens.csv --judge runs/judge --output runs/top3
```

The output includes the picks and exact matches in `top3.csv`, hits by trunk in `per_trunk.csv`, and Precision@3, random expectations and the ceiling in `summary.csv`. When evaluated together, `overlap.csv` compares the judge's selections and hits with those of each numerical method.

Use fresh output directories. The scripts read models from the local cache and make no calls to a judge. Generated requests contain problem statements and solutions, so keep them and other run outputs in the ignored `runs/` directory.
