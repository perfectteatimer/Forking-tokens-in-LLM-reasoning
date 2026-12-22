"""Rank windows within each trunk, then count exact matches against the CSV."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from . import TOP_K
from .dataset import load_dataset, pilot_grid


def parse_judge(text: str, windows: list[dict]) -> list[dict]:
    """Keep the judge's order. Never round coordinates or silently fill a slot."""
    answers = json.loads(text)
    if not isinstance(answers, list) or len(answers) != TOP_K:
        raise ValueError("expected an array with exactly three predictions")
    available = {(w["start"], w["end"]) for w in windows}
    for item in answers:
        if not isinstance(item, dict) or set(item) != {"start", "end", "reason"}:
            raise ValueError("each prediction must have start, end and reason")
        if not isinstance(item["reason"], str) or not item["reason"].strip():
            raise ValueError("expected a non-empty reason")
        pair = item["start"], item["end"]
        if any(type(x) is not int for x in pair) or pair not in available:
            raise ValueError(f"unknown or duplicate window: {pair}")
        available.remove(pair)
    return answers


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        fields = rows.fieldnames or []
        if len(set(fields)) != len(fields) or not set(required) <= set(fields):
            raise ValueError(f"{path}: expected unique columns including {required}")
        for row in rows:
            if None in row or any(not row[k] for k in required):
                raise ValueError(f"{path}:{rows.line_num}: malformed row")
            yield row


def token_scores(path, data, distribution):
    """Aggregate only measured intervals; a terminal suffix is context only."""
    sampler = distribution == "sampler"
    s_col = "surprise_bits" if sampler else "model_surprise_bits"
    e_col = f"{distribution}_entropy_bits"
    tokens = {}
    for row in read_csv(path, ["trunk_id", "position", s_col, e_col, "zero_pi"]):
        t, p = row["trunk_id"], int(row["position"])
        if t not in data.windows or not 0 <= p < data.trunks[t]["seq_len"]:
            raise ValueError(f"unknown token: {(t, p)}")
        if (t, p) in tokens:
            raise ValueError(f"duplicate token: {(t, p)}")
        s, e = float(row[s_col]), float(row[e_col])
        if row["zero_pi"] not in {"0", "1"} or not math.isfinite(e) or e < 0:
            raise ValueError(f"invalid zero_pi or entropy at {(t, p)}")
        excluded = sampler and row["zero_pi"] == "1"
        if math.isnan(s) or s < 0 or (s == math.inf) != excluded:
            raise ValueError(f"invalid surprisal or zero_pi at {(t, p)}")
        tokens[t, p] = s, e

    total, mean, peak = {}, {}, {}
    for t, windows in data.windows.items():
        for w in windows:
            start, end = w["start"], w["end"]
            key = t, start, end
            try:
                block = [tokens[t, p] for p in range(start, end)]
            except KeyError as exc:
                raise ValueError(f"missing token: {exc}") from exc
            surprise, entropy = zip(*block)
            total[key] = math.fsum(surprise)
            mean[key] = math.fsum(entropy) / len(block)
            peak[key] = max(entropy)
    return {
        f"surprisal_{distribution}": total,
        f"entropy_mean_{distribution}": mean,
        f"entropy_max_{distribution}": peak,
    }


SCORE_COLUMNS = ["method", "trunk_id", "start", "end", "score"]


def external_scores(path):
    scores = {}
    for row in read_csv(path, SCORE_COLUMNS):
        method = row["method"].strip()
        key = row["trunk_id"], int(row["start"]), int(row["end"])
        value = float(row["score"])
        if not method or not math.isfinite(value):
            raise ValueError(f"{path}: invalid method or score at {key}")
        values = scores.setdefault(method, {})
        if key in values:
            raise ValueError(f"{path}: duplicate {method} score at {key}")
        values[key] = value
    if not scores:
        raise ValueError(f"{path}: no scores")
    return scores


def rank(windows, scores, judge):
    grid = {t: [(t, w["start"], w["end"]) for w in ws] for t, ws in windows.items()}
    expected = {key for keys in grid.values() for key in keys}
    rankings = {}
    for method, values in scores.items():
        if values.keys() != expected:
            missing = len(expected - values.keys())
            extra = len(values.keys() - expected)
            raise ValueError(f"{method}: {missing} missing and {extra} unknown windows")
        rankings[method] = {
            t: sorted(keys, key=lambda k: (-values[k], k[1]))[:TOP_K] for t, keys in grid.items()
        }
    if judge is not None:
        if "judge" in scores:
            raise ValueError("duplicate method: judge")
        rankings["judge"] = {}
        for t, ws in windows.items():
            path = judge / f"{t}.json"
            try:
                items = parse_judge(path.read_text(encoding="utf-8"), ws)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            rankings["judge"][t] = [(t, a["start"], a["end"]) for a in items]
    return rankings


def write_csv(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def evaluate(data, output, *, tokens=None, distribution="sampler", judge=None, scores=()):
    values = {}
    if tokens:
        distributions = ("sampler", "model") if distribution == "both" else (distribution,)
        for name in distributions:
            values.update(token_scores(tokens, data, name))
    for path in scores:
        new = external_scores(path)
        if duplicates := new.keys() & values.keys():
            raise ValueError(f"duplicate methods: {sorted(duplicates)}")
        values.update(new)
    rankings = rank(data.windows, values, judge)
    if not rankings:
        raise ValueError("supply --tokens, --judge or --scores")

    predictions, per_trunk, summary = [], [], []
    counts = {
        t: sum((t, w["start"], w["end"]) in data.gold for w in grid)
        for t, grid in data.windows.items()
    }
    ceiling = sum(min(TOP_K, g) for g in counts.values())
    expected = sum(TOP_K * g / len(data.windows[t]) for t, g in counts.items())
    expected_coverage = sum(
        1 - math.comb(len(data.windows[t]) - g, TOP_K) / math.comb(len(data.windows[t]), TOP_K)
        for t, g in counts.items()
    )
    for method, trunks in rankings.items():
        method_scores = values.get(method, {})
        hits = covered = 0
        excluded = sum(math.isinf(v) for v in method_scores.values())
        if excluded:
            print(f"{method}: {excluded} windows at +inf (zero_pi)", file=sys.stderr)
        for t, keys in sorted(trunks.items()):
            found = sum(key in data.gold for key in keys)
            hits += found
            covered += int(found > 0)
            per_trunk.append((method, t, found))
            for i, key in enumerate(keys, 1):
                score = method_scores.get(key)
                predictions.append((method, t, i, *key[1:], score, int(key in data.gold)))
        n = TOP_K * len(trunks)
        summary.append(
            (
                method,
                len(trunks),
                n,
                hits,
                hits / n,
                excluded,
                covered,
                expected,
                expected_coverage,
                ceiling,
            )
        )

    output.mkdir(parents=True, exist_ok=False)
    if judge and values:
        judged = {key for keys in rankings["judge"].values() for key in keys}
        overlaps = []
        for method in values:
            picked = {key for keys in rankings[method].values() for key in keys}
            overlaps.append(
                (
                    method,
                    len(judged & picked),
                    len(judged & picked & data.gold),
                    len(judged | picked),
                    len((judged | picked) & data.gold),
                )
            )
        write_csv(
            output / "overlap.csv",
            ["method", "common_picks", "common_hits", "union_picks", "union_hits"],
            overlaps,
        )
    if values:
        write_csv(
            output / "scores.csv",
            SCORE_COLUMNS,
            ((m, *k, score) for m, by_key in values.items() for k, score in sorted(by_key.items())),
        )
    write_csv(
        output / "top3.csv",
        ["method", "trunk_id", "rank", "start", "end", "score", "hit"],
        predictions,
    )
    write_csv(output / "per_trunk.csv", ["method", "trunk_id", "hits"], per_trunk)
    write_csv(
        output / "summary.csv",
        [
            "method",
            "trunks",
            "selections",
            "hits",
            "precision_at_3",
            "infinite_windows",
            "trunks_hit",
            "random_expected_hits",
            "random_expected_trunks_hit",
            "ceiling",
        ],
        summary,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--pilot-grid", type=Path, help="grid.csv from experiments.pilot")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new directory")
    parser.add_argument("--tokens", type=Path, help="CSV from surprisal.py")
    parser.add_argument("--distribution", choices=["sampler", "model", "both"], default="both")
    parser.add_argument("--judge", type=Path, help="directory with <trunk_id>.json files")
    parser.add_argument(
        "--scores",
        type=Path,
        action="append",
        default=[],
        help="window score CSV (repeatable)",
    )
    args = parser.parse_args()
    if not (args.tokens or args.judge or args.scores):
        parser.error("supply --tokens, --judge or --scores")
    if bool(args.archive) != bool(args.labels):
        parser.error("Use --archive with --labels, or --pilot-grid on its own")
    data = (
        pilot_grid(args.pilot_grid) if args.pilot_grid else load_dataset(args.archive, args.labels)
    )
    evaluate(
        data,
        args.output,
        tokens=args.tokens,
        distribution=args.distribution,
        judge=args.judge,
        scores=args.scores,
    )


if __name__ == "__main__":
    main()
