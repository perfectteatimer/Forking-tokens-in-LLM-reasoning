"""Read the expanded benchmark. Only the external positive CSV defines its gold set."""

import argparse
import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from . import STEP, TOP_K

ROOT = "reasoning_forks_64/"


@dataclass
class Dataset:
    trunks: dict[str, dict]
    windows: dict[str, list[dict]]
    gold: set[tuple[str, int, int]]
    sampling: dict[str, dict]
    images: dict[str, list[bytes]]


def read_labels(path):
    gold = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"trunk_id", "start", "end"} <= set(reader.fieldnames or ()):
            raise ValueError("labels need trunk_id,start,end")
        for r in reader:
            key = (r["trunk_id"], int(r["start"]), int(r["end"]))
            if not key[0] or key in gold or r.get("fork", "1") != "1":
                raise ValueError(f"Expected unique positive labels, got {key}")
            gold.add(key)
    if not gold:
        raise ValueError("Empty labels CSV")
    return gold


def load_dataset(archive, labels):
    import pyarrow as pa
    import pyarrow.parquet as pq

    gold = read_labels(labels)
    selected = {t for t, _, _ in gold}
    if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", t) for t in selected):
        raise ValueError("Unexpected trunk_id in labels")
    trunks, images = {}, {}
    windows = defaultdict(list)
    with ZipFile(archive) as z:

        def read(name):
            return z.read(ROOT + name)

        def rows(name, columns):
            return (
                pq.ParquetFile(pa.BufferReader(read(name)))
                .read(columns=columns, use_threads=False)
                .to_pylist()
            )

        config = json.loads(read("config.json"))
        sampling = config["sampling"]
        # Explicit allowlist keeps outcomes, is_fork, TV and gold answers out of prompts.
        for r in rows(
            "trunks.parquet",
            [
                "trunk_id",
                "dataset",
                "model",
                "model_revision",
                "sampling_id",
                "prompt",
                "prompt_token_ids",
                "response",
                "response_token_ids",
                "seq_len",
                "grid_complete",
                "n_positions",
            ],
        ):
            t = r["trunk_id"]
            if t not in selected:
                continue
            if t in trunks or not r["grid_complete"]:
                raise ValueError(f"Duplicate trunk or incomplete measurement grid: {t}")
            if len(r["response_token_ids"]) != r["seq_len"] or not r["prompt_token_ids"]:
                raise ValueError(f"Missing or misaligned token IDs: {t}")
            if sampling[r["sampling_id"]]["stride"] != STEP:
                raise ValueError(f"Unexpected sampling stride: {t}")
            trunks[t] = r
            if names := config.get("images", {}).get(t):
                images[t] = [read(name) for name in names]
        if selected != trunks.keys():
            raise ValueError(f"Unknown trunks: {sorted(selected - trunks.keys())}")
        for w in rows("windows.parquet", ["trunk_id", "start", "end", "text"]):
            if w["trunk_id"] in selected:
                windows[w["trunk_id"]].append(w)

    keys = set()
    for t, r in trunks.items():
        grid = windows[t]
        grid.sort(key=lambda w: w["start"])
        if len(grid) != r["n_positions"] - 1 or len(grid) < TOP_K:
            raise ValueError(f"Missing windows or fewer than {TOP_K} candidates: {t}")
        for i, w in enumerate(grid):
            if (w["start"], w["end"]) != (i * STEP, (i + 1) * STEP) or w["end"] > r["seq_len"]:
                raise ValueError(f"Broken grid: {t}, index {i}")
            keys.add((t, w["start"], w["end"]))
    if gold - keys:
        raise ValueError(f"Labels outside measured grid: {sorted(gold - keys)[:5]}")
    return Dataset(
        dict(sorted(trunks.items())),
        dict(sorted(windows.items())),
        gold,
        sampling,
        images,
    )


def pilot_grid(path):
    """Use the pilot's full grid, including trunks without positives, for a budget check."""
    windows, gold = defaultdict(list), set()
    with Path(path).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            tid, start, end = row["trunk_id"], int(row["start"]), int(row["end"])
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", tid) or row["strong"] not in {"0", "1"}:
                raise ValueError("Invalid pilot trunk or label")
            windows[tid].append({"start": start, "end": end})
            if row["strong"] == "1":
                gold.add((tid, start, end))
    if not windows:
        raise ValueError("Empty pilot grid")
    trunks = {}
    for tid, grid in windows.items():
        grid.sort(key=lambda w: w["start"])
        if len(grid) < TOP_K or any(
            (w["start"], w["end"]) != (i * STEP, (i + 1) * STEP) for i, w in enumerate(grid)
        ):
            raise ValueError(f"Invalid or too short pilot grid: {tid}")
        trunks[tid] = {"seq_len": grid[-1]["end"]}
    return Dataset(trunks, dict(windows), gold, {}, {})


def write_grid(data, path):
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["trunk_id", "start", "end"])
        for t, windows in data.windows.items():
            writer.writerows((t, w["start"], w["end"]) for w in windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export all eligible windows, without labels")
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = load_dataset(args.archive, args.labels)
    write_grid(data, args.output)
    print(
        f"{len(data.trunks)} trunks, {sum(map(len, data.windows.values()))} windows, {len(data.gold)} labels"
    )
