"""EM / F1 normalisation, aggregation, threshold tuning and bootstrap."""

import numpy as np
import pytest

from extqa.data.datasets import Answer, QAExample
from extqa.evaluation.bootstrap import bootstrap_ci, paired_bootstrap_diff
from extqa.evaluation.metrics import (
    compute_scores,
    evaluate_predictions,
    exact_match_score,
    f1_score,
    normalize_answer,
    score_prediction,
    tune_null_threshold,
)


def example(example_id, answers, impossible=False, title="t"):
    return QAExample(
        example_id,
        title,
        "ngữ cảnh",
        "câu hỏi",
        [Answer(a, 0) for a in answers],
        is_impossible=impossible,
    )


def test_normalisation_is_vietnamese_aware():
    assert normalize_answer("  Hà   Nội. ") == "hà nội"
    assert normalize_answer("HÀ NỘI") == normalize_answer("hà nội")
    assert normalize_answer("Hà-Nội") == "hà nội"  # dashes separate syllables
    assert normalize_answer("“Hà Nội”, (Việt Nam)!") == "hà nội việt nam"
    assert normalize_answer("ma") != normalize_answer("mà")  # diacritics are kept
    # composed vs decomposed Unicode must compare equal
    assert normalize_answer("Việt") == normalize_answer("Việt")
    assert normalize_answer("a b") == "a b"  # non-breaking space


def test_exact_match_and_f1_basics():
    assert exact_match_score("Hà Nội", "hà nội.") == 1.0
    assert exact_match_score("Hà Nội", "Hà") == 0.0
    assert f1_score("Hà Nội", "Hà Nội") == 1.0
    assert f1_score("thành phố Hà Nội", "Hà Nội") == pytest.approx(2 * (0.5 * 1.0) / (0.5 + 1.0))
    assert f1_score("Sài Gòn", "Hà Nội") == 0.0


def test_f1_uses_multiset_intersection():
    # gold has "a" twice, prediction once: common = 1, P = 1/1, R = 1/2
    assert f1_score("a", "a a") == pytest.approx(2 * 1.0 * 0.5 / 1.5)
    # prediction repeats a token the gold has once: common = 1
    assert f1_score("a a", "a") == pytest.approx(2 * 0.5 * 1.0 / 1.5)


def test_score_takes_best_over_gold_answers():
    em, f1 = score_prediction("Hà Nội", ["Thủ đô Hà Nội", "Hà Nội"], is_impossible=False)
    assert (em, f1) == (1.0, 1.0)


def test_no_answer_rules():
    assert score_prediction("", [], True) == (1.0, 1.0)
    assert score_prediction("Hà Nội", [], True) == (0.0, 0.0)
    assert score_prediction("", ["Hà Nội"], False) == (0.0, 0.0)
    assert score_prediction("...", [], True) == (1.0, 1.0)  # punctuation-only counts as empty


def test_summary_has_hasans_noans_and_classification_metrics():
    examples = [
        example("1", ["Hà Nội"]),
        example("2", ["Huế"]),
        example("3", [], impossible=True),
        example("4", [], impossible=True),
    ]
    predictions = {"1": "Hà Nội", "2": "Đà Nẵng", "3": "", "4": "Hà Nội"}
    summary = evaluate_predictions(examples, predictions)

    assert summary["exact_match"] == pytest.approx(50.0)
    assert summary["has_ans_exact_match"] == pytest.approx(50.0)
    assert summary["no_ans_exact_match"] == pytest.approx(50.0)
    assert summary["no_ans_count"] == 2
    # abstained on 1 of 4 questions, and that one was truly unanswerable
    assert summary["no_ans_precision"] == pytest.approx(100.0)
    assert summary["no_ans_recall"] == pytest.approx(50.0)
    assert summary["no_ans_cls_f1"] == pytest.approx(2 * 100 * 50 / 150)


def test_missing_prediction_raises():
    with pytest.raises(KeyError):
        compute_scores([example("1", ["a"])], {})


def test_tune_null_threshold_finds_separating_threshold():
    examples = [example(str(i), ["Hà Nội"]) for i in range(5)] + [
        example(f"n{i}", [], impossible=True) for i in range(5)
    ]
    best_texts = ["Hà Nội"] * 5 + ["Hà Nội"] * 5  # the model always proposes a span
    null_diffs = [-3, -2, -1, -2.5, -1.5] + [4, 5, 3, 6, 2]  # but its null score separates well

    result = tune_null_threshold(examples, best_texts, null_diffs)
    assert result.f1 == pytest.approx(100.0)
    assert -1 < result.threshold < 2

    # applying that threshold reproduces the F1
    answers = {
        e.id: (t if d <= result.threshold else "")
        for e, t, d in zip(examples, best_texts, null_diffs)
    }
    assert evaluate_predictions(examples, answers)["f1"] == pytest.approx(100.0)


def test_tune_null_threshold_answers_everything_when_no_impossible():
    examples = [example(str(i), ["Hà Nội"]) for i in range(4)]
    result = tune_null_threshold(examples, ["Hà Nội"] * 4, [1.0, 2.0, 3.0, float("inf")])
    answers = {e.id: "Hà Nội" for e in examples}
    assert result.f1 == pytest.approx(evaluate_predictions(examples, answers)["f1"])


def test_bootstrap_ci_contains_the_mean_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    small = rng.binomial(1, 0.6, size=50).astype(float)
    large = rng.binomial(1, 0.6, size=2000).astype(float)

    ci_small = bootstrap_ci(small, n_resamples=500, seed=1)
    ci_large = bootstrap_ci(large, n_resamples=500, seed=1)
    assert ci_small.low <= ci_small.mean <= ci_small.high
    assert (ci_large.high - ci_large.low) < (ci_small.high - ci_small.low)
    assert bootstrap_ci(small, n_resamples=500, seed=1).low == ci_small.low  # deterministic


def test_paired_bootstrap_detects_a_real_difference():
    rng = np.random.default_rng(3)
    b = rng.binomial(1, 0.5, size=400).astype(float)
    a = np.clip(b + (rng.random(400) < 0.15), 0, 1)  # a is b plus extra correct answers
    result = paired_bootstrap_diff(a, b, n_resamples=500, seed=2)
    assert result.mean > 0 and result.low > 0
    assert result.prob_not_positive == 0.0

    same = paired_bootstrap_diff(b, b, n_resamples=200, seed=2)
    assert same.mean == 0 and same.low == 0 and same.high == 0
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1.0], [1.0, 0.0])


def test_group_bootstrap_is_wider_when_groups_are_correlated():
    # 20 articles of 10 questions; all questions in an article share the same score
    groups = np.repeat(np.arange(20), 10)
    values = np.repeat(np.array([1.0, 0.0] * 10), 10)
    per_example = bootstrap_ci(values, n_resamples=400, seed=0)
    per_group = bootstrap_ci(values, n_resamples=400, seed=0, groups=groups)
    assert (per_group.high - per_group.low) >= (per_example.high - per_example.low) * 0.9
