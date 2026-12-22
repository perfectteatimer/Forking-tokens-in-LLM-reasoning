"""Numerical functions shared by the pilot and FastAPI."""

import numpy as np


def token_surprisals(probabilities):
    """Negative log probability in nats. A filtered token has infinite surprisal."""
    with np.errstate(divide="ignore"):
        return -np.log(np.asarray(probabilities, dtype=float))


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
