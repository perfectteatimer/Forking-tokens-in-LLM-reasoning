"""Calculations on counts and probabilities supplied by the caller."""

import math

from experiments import STEP, TOP_K
from experiments.metrics import contrast, token_surprisals

from .schemas import ExperimentIn, Metrics, Score, Window


def entropy(counts, n):
    return -sum((x / n) * math.log(x / n) for x in counts.values() if x)


def modes(counts):
    largest = max(counts.values())
    return {answer for answer, count in counts.items() if count == largest}


def compare(data: ExperimentIn) -> Metrics:
    before = {k: v for k, v in data.distribution_before.items() if v}
    after = {k: v for k, v in data.distribution_after.items() if v}
    n = sum(before.values())
    correct_before = before.get(data.correct_answer, 0)
    correct_after = after.get(data.correct_answer, 0)
    distance = sum(abs(before.get(k, 0) - after.get(k, 0)) for k in before.keys() | after.keys())
    kl, p = contrast(before, after, seed=42)
    return Metrics(
        total_variation=distance / (2 * n),
        accuracy_before=correct_before / n,
        accuracy_after=correct_after / n,
        accuracy_delta=(correct_after - correct_before) / n,
        dominant_answer_changed=modes(before).isdisjoint(modes(after)),
        entropy_before=entropy(before, n),
        entropy_after=entropy(after, n),
        kl_nats=kl,
        p_value=p,
    )


def score(window: Window) -> Score:
    # Preserve the pilot's finite placeholder for a token excluded by the sampler.
    zero = 0 in window.probabilities
    value = 1000.0 if zero else float(token_surprisals(window.probabilities).sum())
    return Score(
        start=window.start, end=window.start + STEP, surprisal=value, zero_probability=zero
    )


def top_three(windows: list[Window]) -> list[Score]:
    return sorted(map(score, windows), key=lambda w: (-w.surprisal, w.start))[:TOP_K]
