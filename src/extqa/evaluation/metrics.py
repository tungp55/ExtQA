"""SQuAD-style Exact Match / token F1 with Vietnamese-aware normalisation.

Scoring rules (same as the SQuAD v1.1 / v2.0 scripts, adapted to Vietnamese):

* The prediction is compared with **every** gold answer and the best score is kept.
* ``normalize_answer``: Unicode NFC, lower-case, drop punctuation and symbols, collapse
  whitespace. Diacritics are **kept** (``"ma"`` and ``"mà"`` are different Vietnamese words).
  Dashes are turned into spaces so that ``"Hà-Nội"`` equals ``"Hà Nội"``.
  English articles are *not* removed (they are meaningless for Vietnamese).
* F1 is computed on whitespace-separated syllables, as in the ViQuAD evaluation script, with
  multiset intersection for the common tokens.
* Unanswerable questions (SQuAD 2.0 rule): score 1 if the prediction is empty, else 0.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from extqa.data.datasets import QAExample


# --------------------------------------------------------------------------- #
# Normalisation and per-pair scores
# --------------------------------------------------------------------------- #


def normalize_answer(text: str) -> str:
    """Normalise an answer string before comparison (see module docstring)."""
    text = unicodedata.normalize("NFC", text).lower()
    kept: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if category == "Pd" or char == "_":
            kept.append(" ")  # dashes and underscores separate syllables
        elif category.startswith("P") or category.startswith("S"):
            continue  # punctuation and symbols are deleted
        else:
            kept.append(char)
    return " ".join("".join(kept).split())


def exact_match_score(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction: str, gold: str) -> float:
    """Token-level F1 between two answers (syllables, multiset intersection)."""
    predicted_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()

    if not predicted_tokens or not gold_tokens:
        return float(predicted_tokens == gold_tokens)

    common = Counter(predicted_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(predicted_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def score_prediction(
    prediction: str, gold_answers: Sequence[str], is_impossible: bool
) -> tuple[float, float]:
    """``(exact_match, f1)`` of one prediction, best over the gold answers."""
    if is_impossible or not gold_answers:
        no_answer_correct = float(normalize_answer(prediction) == "")
        return no_answer_correct, no_answer_correct

    exact = max(exact_match_score(prediction, gold) for gold in gold_answers)
    f1 = max(f1_score(prediction, gold) for gold in gold_answers)
    return exact, f1


# --------------------------------------------------------------------------- #
# Aggregation over a dataset
# --------------------------------------------------------------------------- #


@dataclass
class ExampleScores:
    """Per-example scores (kept so that bootstrap / breakdowns can reuse them)."""

    ids: list[str]
    exact: np.ndarray
    f1: np.ndarray
    is_impossible: np.ndarray  # bool
    predicted_empty: np.ndarray  # bool

    def __len__(self) -> int:
        return len(self.ids)

    def subset(self, mask: np.ndarray) -> "ExampleScores":
        indices = np.flatnonzero(mask)
        return ExampleScores(
            ids=[self.ids[i] for i in indices],
            exact=self.exact[mask],
            f1=self.f1[mask],
            is_impossible=self.is_impossible[mask],
            predicted_empty=self.predicted_empty[mask],
        )

    def summary(self) -> dict[str, float]:
        return summarize_scores(self)


def compute_scores(examples: Sequence[QAExample], predictions: Mapping[str, str]) -> ExampleScores:
    """Score ``predictions`` (``example id -> answer text``) against the gold answers."""
    missing = [example.id for example in examples if example.id not in predictions]
    if missing:
        raise KeyError(f"{len(missing)} examples have no prediction, e.g. {missing[:3]}")

    exact, f1, impossible, empty = [], [], [], []
    for example in examples:
        prediction = predictions[example.id]
        em, f = score_prediction(prediction, example.answer_texts, example.is_impossible)
        exact.append(em)
        f1.append(f)
        impossible.append(example.is_impossible)
        empty.append(normalize_answer(prediction) == "")

    return ExampleScores(
        ids=[example.id for example in examples],
        exact=np.asarray(exact, dtype=np.float64),
        f1=np.asarray(f1, dtype=np.float64),
        is_impossible=np.asarray(impossible, dtype=bool),
        predicted_empty=np.asarray(empty, dtype=bool),
    )


def summarize_scores(scores: ExampleScores) -> dict[str, float]:
    """Overall, HasAns and NoAns metrics in percent, plus no-answer classification P/R/F1."""
    count = len(scores)
    result: dict[str, float] = {"count": float(count)}
    if count == 0:
        return result

    has_answer = ~scores.is_impossible
    no_answer = scores.is_impossible

    result["exact_match"] = 100.0 * float(scores.exact.mean())
    result["f1"] = 100.0 * float(scores.f1.mean())

    if has_answer.any():
        result["has_ans_count"] = float(has_answer.sum())
        result["has_ans_exact_match"] = 100.0 * float(scores.exact[has_answer].mean())
        result["has_ans_f1"] = 100.0 * float(scores.f1[has_answer].mean())

    if no_answer.any():
        result["no_ans_count"] = float(no_answer.sum())
        result["no_ans_exact_match"] = 100.0 * float(scores.exact[no_answer].mean())
        result["no_ans_f1"] = 100.0 * float(scores.f1[no_answer].mean())

        # Binary classification "is this question unanswerable?" (positive = unanswerable).
        true_positive = float((scores.predicted_empty & no_answer).sum())
        predicted_positive = float(scores.predicted_empty.sum())
        actual_positive = float(no_answer.sum())
        precision = true_positive / predicted_positive if predicted_positive else 0.0
        recall = true_positive / actual_positive if actual_positive else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result["no_ans_precision"] = 100.0 * precision
        result["no_ans_recall"] = 100.0 * recall
        result["no_ans_cls_f1"] = 100.0 * f1

    return result


def evaluate_predictions(
    examples: Sequence[QAExample], predictions: Mapping[str, str]
) -> dict[str, float]:
    """Convenience: score and summarise in one call."""
    return summarize_scores(compute_scores(examples, predictions))


# --------------------------------------------------------------------------- #
# No-answer threshold tuning (ViQuAD 2.0)
# --------------------------------------------------------------------------- #


@dataclass
class ThresholdResult:
    """Best null-score threshold found on a development set."""

    threshold: float
    f1: float
    exact_match: float
    curve: list[tuple[float, float]] = field(default_factory=list)  # (threshold, f1)


def tune_null_threshold(
    examples: Sequence[QAExample],
    best_texts: Sequence[str],
    null_diffs: Sequence[float],
) -> ThresholdResult:
    """Choose ``tau`` maximising F1, where we answer only if ``null_diff <= tau``.

    ``null_diff = S_null - S_best`` (course outline, Lab 7): the larger it is, the more the
    model prefers "no answer". For each example we know the score if we answer (F1 of the best
    span) and if we abstain (1 for unanswerable questions, 0 otherwise); sorting examples by
    ``null_diff`` gives the total F1 for every possible threshold with one pass.
    """
    n = len(examples)
    if n == 0:
        return ThresholdResult(threshold=0.0, f1=0.0, exact_match=0.0)

    # An example without any candidate span has null_diff = +inf; keep numbers finite.
    diffs = np.nan_to_num(np.asarray(null_diffs, dtype=np.float64), posinf=1e9, neginf=-1e9)
    answer_f1 = np.zeros(n)
    answer_em = np.zeros(n)
    abstain_score = np.zeros(n)
    for index, example in enumerate(examples):
        answer_em[index], answer_f1[index] = score_prediction(
            best_texts[index], example.answer_texts, example.is_impossible
        )
        abstain_score[index] = 1.0 if example.is_impossible else 0.0

    order = np.argsort(diffs, kind="stable")
    sorted_diffs = diffs[order]
    # After answering the first k examples (in null_diff order) and abstaining on the rest:
    answered_f1 = np.concatenate([[0.0], np.cumsum(answer_f1[order])])
    answered_em = np.concatenate([[0.0], np.cumsum(answer_em[order])])
    abstained = np.concatenate([[0.0], np.cumsum(abstain_score[order])])
    total_abstain = abstained[-1]
    totals_f1 = answered_f1 + (total_abstain - abstained)
    totals_em = answered_em + (total_abstain - abstained)

    best_k = int(np.argmax(totals_f1))  # first maximum = most conservative threshold
    if best_k == 0:
        threshold = float(sorted_diffs[0]) - 1.0  # abstain on everything
    elif best_k == n:
        threshold = float(sorted_diffs[-1]) + 1.0  # answer everything
    else:
        threshold = float((sorted_diffs[best_k - 1] + sorted_diffs[best_k]) / 2.0)

    step = max(1, n // 200)
    curve = [
        (
            float(sorted_diffs[k - 1]) if k > 0 else float(sorted_diffs[0]) - 1.0,
            100.0 * float(totals_f1[k] / n),
        )
        for k in range(0, n + 1, step)
    ]
    return ThresholdResult(
        threshold=threshold,
        f1=100.0 * float(totals_f1[best_k] / n),
        exact_match=100.0 * float(totals_em[best_k] / n),
        curve=curve,
    )
