"""Bootstrap confidence intervals for per-example scores.

Two flavours, both with a 95% percentile interval by default:

* :func:`bootstrap_ci`: CI of the mean of one system (e.g. F1).
* :func:`paired_bootstrap_diff`: CI of the mean **difference** between two systems evaluated on
  the *same* examples (paired resampling, as required by the course outline).

Passing ``groups`` (one label per example, e.g. the article title) resamples whole groups
instead of single examples. This is the safer choice when several questions share a
document, because those questions are not independent.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)

# Resampling fewer groups than this gives a CI that is too narrow or too jumpy to trust.
MIN_RELIABLE_GROUPS = 10


@dataclass
class BootstrapResult:
    """Point estimate with percentile confidence interval (all in the input's units)."""

    mean: float
    low: float
    high: float
    n_resamples: int
    # Fraction of resamples where the mean (difference) is <= 0; useful for paired tests.
    prob_not_positive: float = float("nan")

    def as_dict(self) -> dict[str, float]:
        return {
            "mean": self.mean,
            "ci_low": self.low,
            "ci_high": self.high,
            "n_resamples": float(self.n_resamples),
            "prob_not_positive": self.prob_not_positive,
        }


def _resampled_means(
    values: np.ndarray,
    n_resamples: int,
    rng: np.random.Generator,
    groups: Sequence | None,
    chunk: int = 200,
) -> np.ndarray:
    """Means of ``n_resamples`` bootstrap resamples of ``values``."""
    n = values.shape[0]

    if groups is None:
        sums, counts = values, np.ones(n)
    else:
        labels, inverse = np.unique(np.asarray(groups), return_inverse=True)
        sums = np.bincount(inverse, weights=values, minlength=len(labels))
        counts = np.bincount(inverse, minlength=len(labels)).astype(np.float64)
        if len(labels) < MIN_RELIABLE_GROUPS:
            logger.warning(
                "Group bootstrap over only %d group(s) (< %d): the CI is not reliable. "
                "Check that the evaluation set covers enough titles.",
                len(labels),
                MIN_RELIABLE_GROUPS,
            )

    n_units = sums.shape[0]
    means = np.empty(n_resamples)
    for begin in range(0, n_resamples, chunk):
        size = min(chunk, n_resamples - begin)
        picks = rng.integers(0, n_units, size=(size, n_units))
        means[begin : begin + size] = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return means


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    groups: Sequence | None = None,
) -> BootstrapResult:
    """Percentile bootstrap CI of the mean of ``values``."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return BootstrapResult(float("nan"), float("nan"), float("nan"), n_resamples)

    rng = np.random.default_rng(seed)
    means = _resampled_means(array, n_resamples, rng, groups)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return BootstrapResult(float(array.mean()), float(low), float(high), n_resamples)


def paired_bootstrap_diff(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    groups: Sequence | None = None,
) -> BootstrapResult:
    """CI of ``mean(scores_a) - mean(scores_b)`` on the same examples (paired resampling).

    ``prob_not_positive`` is the share of resamples in which A is not better than B.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired scores must have the same shape, got {a.shape} and {b.shape}")
    if a.size == 0:
        return BootstrapResult(float("nan"), float("nan"), float("nan"), n_resamples)

    rng = np.random.default_rng(seed)
    means = _resampled_means(a - b, n_resamples, rng, groups)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return BootstrapResult(
        mean=float((a - b).mean()),
        low=float(low),
        high=float(high),
        n_resamples=n_resamples,
        prob_not_positive=float((means <= 0).mean()),
    )
