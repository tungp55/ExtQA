"""Error analysis: *why* is a prediction wrong?

Each prediction is assigned exactly one category, in this order:

========================  ======================================================================
``correct``               Exact match (or a correct "no answer").
``false_answer``          The question is unanswerable but the system answered.
``answer_not_read``       The gold span is not fully inside any window the reader saw
                          (truncation cut it, retrieval missed it, or a window boundary split
                          it). This is a *coverage* failure, not a reading failure.
``false_no_answer``       The gold span was readable, but the system abstained.
``boundary_too_long``     Prediction contains the gold span plus extra words.
``boundary_too_short``    Prediction is a strict part of the gold span.
``partial_overlap``       Prediction and gold overlap but neither contains the other.
``wrong_span``            The gold span was readable, but the prediction is elsewhere
                          (wrong entity / distractor).
========================  ======================================================================

Separating ``answer_not_read`` from the reading errors answers the outline's request to
"split lost-answer errors from wrong-span-selection errors".
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

from extqa.data.datasets import QAExample
from extqa.evaluation.metrics import normalize_answer, score_prediction
from extqa.inference.pipeline import Prediction

CATEGORIES = (
    "correct",
    "false_answer",
    "answer_not_read",
    "false_no_answer",
    "boundary_too_long",
    "boundary_too_short",
    "partial_overlap",
    "wrong_span",
)


def categorize(example: QAExample, prediction: Prediction, final_text: str) -> str:
    """Assign one error category to a prediction."""
    exact, f1 = score_prediction(final_text, example.answer_texts, example.is_impossible)
    if exact == 1.0:
        return "correct"
    if example.is_impossible:
        return "false_answer"
    if prediction.gold_in_read is False:
        return "answer_not_read"
    if normalize_answer(final_text) == "":
        return "false_no_answer"
    if f1 == 0.0:
        return "wrong_span"

    # F1 > 0 but not exact: look at the character spans to name the boundary error.
    predicted = (prediction.char_start, prediction.char_end)
    for answer in example.answers:
        gold = (answer.start, answer.end)
        if predicted[0] <= gold[0] and gold[1] <= predicted[1]:
            return "boundary_too_long"
        if gold[0] <= predicted[0] and predicted[1] <= gold[1]:
            return "boundary_too_short"
    return "partial_overlap"


def analyze_errors(
    examples: Sequence[QAExample],
    predictions: Sequence[Prediction],
    null_threshold: float | None,
    max_cases: int = 300,
) -> tuple[dict[str, int], list[dict]]:
    """Category counts plus a list of wrong cases (for manual inspection).

    Returns:
        ``(counts, cases)`` where ``counts`` has one entry per category and ``cases`` lists the
        first ``max_cases`` incorrect predictions with question, gold and predicted text.
    """
    by_id = {prediction.example_id: prediction for prediction in predictions}
    counts: Counter[str] = Counter({name: 0 for name in CATEGORIES})
    cases: list[dict] = []

    for example in examples:
        prediction = by_id[example.id]
        final_text = prediction.final_text(null_threshold)
        category = categorize(example, prediction, final_text)
        counts[category] += 1

        if category != "correct" and len(cases) < max_cases:
            cases.append(
                {
                    "id": example.id,
                    "category": category,
                    "question": example.question,
                    "gold": example.answer_texts,
                    "prediction": final_text,
                    "n_windows_total": prediction.n_windows_total,
                    "n_windows_read": prediction.n_windows_read,
                    "extra": example.extra,
                }
            )
    return dict(counts), cases
