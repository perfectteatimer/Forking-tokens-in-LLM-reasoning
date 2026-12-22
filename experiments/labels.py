"""Label shifts between consecutive distributions of final answers in the pilot."""

import itertools

import numpy as np
import pandas as pd

from . import QWEN, SAMPLING, STEP
from .resample import N


def contrast(left, right, seed, permutations=20_000):
    """Smoothed KL(left || right), with the two sets of draws exchangeable under H0."""
    classes = sorted(left.keys() | right.keys())
    a, b = [np.array([counts.get(c, 0) for c in classes]) for counts in (left, right)]
    n = int(a.sum())
    if n <= 0 or n != b.sum() or permutations < 1:
        raise ValueError("Expected two nonempty samples of equal size and a positive draw count")
    pooled = a + b
    # Tabulate each class's KL contributions once, then look them up for every draw.
    x = np.arange(n + 1)
    terms = (x + 1) * np.log((x + 1) / (np.maximum(pooled[:, None] - x, 0) + 1))
    cols = np.arange(len(classes))
    kl = terms[cols, a].sum() / (n + len(classes))
    draws = np.random.default_rng(seed).multivariate_hypergeometric(pooled, n, size=permutations)
    null = terms[cols, draws].sum(axis=1) / (n + len(classes))
    p = (1 + np.count_nonzero(null >= kl - 1e-12)) / (1 + permutations)
    return kl, p


def label_windows(trunks, permutations=20_000):
    from scipy.stats import false_discovery_control

    rows, seen = [], set()
    for trunk in trunks:
        task, seed = trunk["task_id"], trunk["trunk_seed"]
        if (task, seed) in seen:
            raise ValueError("Duplicate trunk")
        seen.add((task, seed))
        if trunk["model"] != QWEN or trunk["sampling"] != SAMPLING:
            raise ValueError("Unexpected pilot model or sampler")
        points = trunk["points"]
        grid = range(0, len(trunk["response_token_ids"]), STEP)
        if [p["position"] for p in points] != list(grid):
            raise ValueError("Incomplete prefix grid")
        for point in points:
            counts = point["counts"]
            if (
                any(type(x) is not int or x < 1 for x in counts.values())
                or sum(counts.values()) != N
            ):
                raise ValueError("Incomplete outcome counts")
        for left, right in itertools.pairwise(points):
            pos = left["position"]
            kl, p = contrast(
                left["counts"],
                right["counts"],
                [20261117, int(task), int(seed), pos, 2],
                permutations,
            )
            rows.append(
                {"task_id": str(task), "trunk_seed": seed, "position": pos, "kl": kl, "p": p}
            )
    if not rows:
        raise ValueError("No windows with two measured boundaries")
    frame = pd.DataFrame(rows)
    # One family of tests over all trunks, including those without a marked window.
    frame["adjusted_p"] = false_discovery_control(frame.p, method="bh")
    frame["strong"] = frame.adjusted_p <= 0.05
    return frame


def plot_distributions(trunks, output):
    """Show the most frequent answers and the share without a complete box."""
    from collections import Counter

    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    missing = {"TRUNCATED", "NO_BOXED"}
    for trunk in trunks:
        points = trunk["points"]
        if len(points) < 2:
            continue
        totals = Counter()
        for point in points:
            totals.update({k: n for k, n in point["counts"].items() if k not in missing})
        correct, answer = trunk.get("correct"), trunk.get("trunk_answer")
        names = [key for key, _ in totals.most_common()]
        for key in (answer, correct):
            if key in names:
                names.remove(key)
                names.insert(0, key)
        names = names[:8]
        labels = []
        for name in names:
            tags = [tag for key, tag in [(correct, "correct"), (answer, "trunk")] if key == name]
            labels.append(f"{name} ({', '.join(tags)})" if tags else name)
        counts = [point["counts"] for point in points]
        series = [[row.get(name, 0) for row in counts] for name in names]
        no_box = np.array([sum(row.get(k, 0) for k in missing) for row in counts])
        other = N - no_box - np.sum(series, axis=0)
        colors = [
            "#26834a",
            "#d65335",
            "#6757ab",
            "#5064b4",
            "#df7b2c",
            "#906648",
            "#e7a222",
            "#b25394",
        ]
        fig = Figure(figsize=(10, 4), layout="constrained")
        ax = fig.subplots()
        ax.stackplot(
            [p["position"] for p in points],
            *series,
            other,
            no_box,
            labels=[*labels, "Other answers", "No complete box"],
            colors=[*colors[: len(names)], "#b4b4b4", "#e5e5e5"],
        )
        task, seed = int(trunk["task_id"]), int(trunk["trunk_seed"])
        ax.set(
            title=f"Task {task} · seed {seed} · {N} continuations per prefix",
            xlabel="Retained response tokens",
            ylabel="Answer share",
            ylim=(0, N),
        )
        ax.margins(x=0)
        ax.yaxis.set_major_formatter(PercentFormatter(N))
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
        fig.savefig(output / f"task{task}-seed{seed}-distribution.png", dpi=180)
