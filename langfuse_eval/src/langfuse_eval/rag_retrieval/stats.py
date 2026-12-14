"""Confidence intervals and paired comparisons for per-question retrieval scores (pure, seeded).

Bootstrap: percentile intervals from 1000 resamples with replacement. Comparison of two runs on
the same questions: the paired bootstrap gives an interval for the mean difference, and a
two-sided sign-flip permutation test gives a p-value. The test enumerates all sign patterns when
there are at most 16 pairs (exact) and samples ``permutations`` patterns otherwise.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from langfuse_eval.rag_retrieval.metrics import percentile

BOOTSTRAP_RESAMPLES = 1000
PERMUTATIONS = 10_000
EXACT_PERMUTATION_LIMIT = 16
SEED = 20261205


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float
    n: int


@dataclass(frozen=True)
class Comparison:
    """Second run minus first run, paired by question."""

    mean_diff: float
    low: float
    high: float
    p_value: float
    n: int
    p_method: str


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def bootstrap_interval(
    values: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
    alpha: float = 0.05,
) -> Interval:
    """Mean and percentile bootstrap interval. A single value gives a zero-width interval."""
    if not values:
        raise ValueError("bootstrap of an empty sequence")
    n = len(values)
    if n == 1:
        return Interval(float(values[0]), float(values[0]), float(values[0]), 1)
    rng = random.Random(seed)  # noqa: S311 - seeded resampling, not a security use
    means = sorted(_mean([values[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    return Interval(
        mean=_mean(values),
        low=percentile(means, alpha / 2),
        high=percentile(means, 1 - alpha / 2),
        n=n,
    )


def paired_bootstrap_interval(
    diffs: Sequence[float], *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED
) -> tuple[float, float]:
    """Percentile 95% interval of the mean paired difference."""
    interval = bootstrap_interval(diffs, resamples=resamples, seed=seed)
    return interval.low, interval.high


def sign_flip_p_value(
    diffs: Sequence[float], *, permutations: int = PERMUTATIONS, seed: int = SEED
) -> tuple[float, str]:
    """Two-sided p-value for "the mean paired difference is zero" by random sign flips.

    Returns the p-value and the method name ("exact" or "monte_carlo"). An all-zero difference
    gives p = 1.
    """
    n = len(diffs)
    if n == 0:
        raise ValueError("permutation test of an empty sequence")
    observed = abs(_mean(diffs))
    if observed == 0.0:
        return 1.0, "exact"
    tolerance = 1e-12
    if n <= EXACT_PERMUTATION_LIMIT:
        hits = 0
        for mask in range(1 << n):
            total = sum(
                -value if (mask >> index) & 1 else value for index, value in enumerate(diffs)
            )
            if abs(total) / n >= observed - tolerance:
                hits += 1
        return hits / (1 << n), "exact"
    rng = random.Random(seed)  # noqa: S311 - seeded resampling, not a security use
    hits = 0
    for _ in range(permutations):
        total = sum(value if rng.random() < 0.5 else -value for value in diffs)
        if abs(total) / n >= observed - tolerance:
            hits += 1
    return (hits + 1) / (permutations + 1), "monte_carlo"


def compare_paired(
    first: Sequence[float],
    second: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    permutations: int = PERMUTATIONS,
    seed: int = SEED,
) -> Comparison:
    """Compare two runs answered on the same questions, in the same order."""
    if len(first) != len(second):
        raise ValueError("paired comparison needs equal-length score lists")
    if not first:
        raise ValueError("paired comparison of no questions")
    diffs = [b - a for a, b in zip(first, second, strict=True)]
    low, high = paired_bootstrap_interval(diffs, resamples=resamples, seed=seed)
    p_value, method = sign_flip_p_value(diffs, permutations=permutations, seed=seed)
    return Comparison(
        mean_diff=_mean(diffs),
        low=low,
        high=high,
        p_value=p_value,
        n=len(diffs),
        p_method=method,
    )
