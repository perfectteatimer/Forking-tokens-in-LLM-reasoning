"""From prefix counts to marked windows, held-trunk scores and review cost."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import STEP
from .detectors import KEY, extract, scores
from .labels import label_windows, plot_distributions
from .resample import N


def review_cost(windows, values):
    """Include the whole tie group at the last fork. Give each positive trunk one vote."""
    rows = []
    for _, trunk in windows.groupby(KEY[:2]):
        y = trunk.strong
        n, g = len(y), int(y.sum())
        if not g:
            continue
        # The expected last rank of g positives in a random permutation of n items.
        rows.append(("random", g * (n + 1) / ((g + 1) * n), np.nan))
        for method in values:
            s = values.loc[trunk.index, method]
            cost = (s >= s[y].min()).mean()
            rows.append((method, cost, average_precision_score(y, s)))
    frame = pd.DataFrame(rows, columns=["method", "fraction_for_full_recall", "ap"])
    return frame.groupby("method", sort=False).mean().reset_index()


def zero_surprisal_filter(windows, a1):
    """Count each prefix once even when both neighboring windows need it."""
    saved = 0
    for _, trunk in windows.groupby(KEY[:2]):
        all_starts = set(trunk.position)
        kept = set(trunk.position[a1.loc[trunk.index] > 0])
        boundaries = all_starts | {p + STEP for p in all_starts}
        needed = kept | {p + STEP for p in kept}
        saved += N * len(boundaries - needed)
    return {
        "skipped_windows": int((a1 == 0).sum()),
        "forks_kept": int(windows.strong[a1 > 0].sum()),
        "continuations_saved": saved,
    }


def export(windows, output):
    windows = windows.reset_index(drop=True)
    if (
        windows.empty
        or windows.duplicated(KEY).any()
        or windows[KEY + ["strong"]].isna().any().any()
    ):
        raise ValueError("Expected unique labeled windows")
    if not windows.strong.isin([True, False]).all():
        raise ValueError("Expected binary fork labels")
    windows["strong"] = windows.strong.astype(bool)
    values = scores(windows)
    summary = review_cost(windows, values)
    grid = pd.DataFrame(
        {
            "trunk_id": windows.task_id.astype(str) + "_s" + windows.trunk_seed.astype(str),
            "start": windows.position,
            "end": windows.position + STEP,
        }
    )
    long = pd.concat([grid.assign(method=m, score=values[m]) for m in values])
    output.mkdir(parents=True, exist_ok=False)
    windows.to_parquet(output / "windows.parquet", index=False)
    grid.assign(strong=windows.strong.astype(int)).to_csv(output / "grid.csv", index=False)
    long[["method", "trunk_id", "start", "end", "score"]].to_csv(output / "scores.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame([zero_surprisal_filter(windows, values.A1)]).to_csv(
        output / "a1_filter.csv", index=False
    )
    print(f"{len(windows)} windows, {windows.strong.sum()} forks")
    print(
        summary.to_string(index=False) if len(summary) else "No marked forks. Recall is undefined."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trunks", type=Path, help="Local JSONL from experiments.resample")
    source.add_argument(
        "--features", type=Path, help="Previously computed window features and labels (Parquet)"
    )
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="Compute shifts and plots without model inference",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", required=True, type=Path, help="New directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    if args.features:
        if args.labels_only:
            parser.error("--labels-only requires --trunks")
        windows = pd.read_parquet(args.features)
    else:
        with args.trunks.open(encoding="utf-8") as file:
            trunks = [json.loads(line) for line in file if line.strip()]
        labels = label_windows(trunks)
        if args.labels_only:
            args.output.mkdir(parents=True, exist_ok=False)
            labels.to_parquet(args.output / "labels.parquet", index=False)
            plot_distributions(trunks, args.output)
            print(f"{len(labels)} windows, {labels.strong.sum()} forks")
            return
        features = extract(trunks, args.device)
        windows = labels.merge(features, on=KEY, how="outer", validate="one_to_one", indicator=True)
        if not windows.pop("_merge").eq("both").all():
            raise ValueError("Label and feature grids differ")
    export(windows, args.output)
    if args.trunks:
        plot_distributions(trunks, args.output)


if __name__ == "__main__":
    main()
