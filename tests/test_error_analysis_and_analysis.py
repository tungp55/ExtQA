import pytest

from extqa.data.analysis import (
    basic_stats,
    bucket_labels,
    describe_lengths,
    length_histogram,
    question_type,
    split_overlap,
    token_stats,
)
from extqa.data.datasets import Answer, QAExample
from extqa.evaluation.error_analysis import analyze_errors, categorize
from extqa.inference.pipeline import Prediction


def test_bucket_labels_follow_the_outline():
    assert bucket_labels([256, 512, 1024, 2048, 4096]) == [
        "0-256",
        "257-512",
        "513-1024",
        "1025-2048",
        "2049-4096",
        ">4096",
    ]


def test_length_histogram_boundaries_are_inclusive():
    edges = [256, 512, 1024]
    histogram = length_histogram([10, 256, 257, 512, 513, 1024, 1025, 99999], edges)
    assert histogram == {"0-256": 2, "257-512": 2, "513-1024": 2, ">1024": 2}


def test_describe_lengths():
    stats = describe_lengths(list(range(1, 101)))
    assert stats["count"] == 100 and stats["median"] == 50.5 and stats["max"] == 100
    assert describe_lengths([]) == {"count": 0}


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Có bao nhiêu người sống ở Hà Nội?", "quantity"),
        ("Ông sinh vào năm nào?", "time"),
        ("Hà Nội nằm ở đâu?", "location"),
        ("Ai là tác giả của truyện Kiều?", "person"),
        ("Tại sao trời mưa?", "reason"),
        ("Phở được nấu như thế nào?", "manner"),
        ("Thủ đô của Việt Nam là gì?", "what"),
        ("Hãy kể về phở.", "other"),
    ],
)
def test_question_types(question, expected):
    assert question_type(question) == expected


def test_basic_stats_and_overlap(short_examples):
    stats = basic_stats(short_examples)
    assert stats["examples"] == 6 and stats["impossible"] == 0
    assert stats["offset_check"]["exact"] == 6 and stats["offset_check"]["text_not_found"] == 0
    assert stats["answer_position"]["count"] == 6
    assert sum(stats["answer_position"]["histogram"]) == 6

    overlap = split_overlap(short_examples[:3], short_examples[2:])
    assert overlap["shared_ids"] == 1 and overlap["shared_contexts"] == 1


def test_offset_check_flags_a_wrong_start():
    bad = QAExample("b", "t", "Hà Nội là thủ đô", "q", [Answer("thủ đô", 0)])
    assert basic_stats([bad])["offset_check"]["start_mismatch_but_text_found"] == 1


def test_token_stats_with_tiny_tokenizer(bert_encoder, short_examples, long_context):
    from tests.conftest import make_example

    long_example = make_example("L", long_context, "Cà phê trồng ở đâu?", "Tây Nguyên")
    stats = token_stats(
        short_examples + [long_example],
        bert_encoder,
        length_buckets=[16, 64, 256],
        window_sizes=[48, 96],
        stride=8,
    )
    assert stats["context_tokens"]["max"] > 256
    assert (
        sum(stats["context_length_histogram"].values())
        == len({e.context for e in short_examples}) + 1
    )
    assert stats["tokens_per_word"] > 1.0
    small, large = stats["window_sizes"]["48"], stats["window_sizes"]["96"]
    assert small["truncation_answer_coverage_pct"] <= large["truncation_answer_coverage_pct"]
    assert small["mean_windows_with_stride"] >= large["mean_windows_with_stride"] >= 1.0


# --------------------------------------------------------------------------- #
# Error categories
# --------------------------------------------------------------------------- #


def prediction(text, start, end, gold_in_read=True, null_diff=-1.0):
    return Prediction(
        example_id="e",
        strategy_kind="sliding_window",
        best_text=text,
        score=1.0,
        null_score=0.0,
        null_diff=null_diff,
        char_start=start,
        char_end=end,
        window_char_span=(0, 100),
        n_windows_total=1,
        n_windows_read=1,
        gold_in_read=gold_in_read,
        gold_in_any=gold_in_read,
        gold_rank=None,
    )


CONTEXT = "Chủ tịch Hồ Chí Minh đọc Tuyên ngôn độc lập năm 1945 tại Ba Đình"
GOLD_START = CONTEXT.index("Hồ Chí Minh")
EXAMPLE = QAExample("e", "t", CONTEXT, "Ai đọc?", [Answer("Hồ Chí Minh", GOLD_START)])
GOLD_END = GOLD_START + len("Hồ Chí Minh")


@pytest.mark.parametrize(
    "text, start, end, expected",
    [
        ("Hồ Chí Minh", GOLD_START, GOLD_END, "correct"),
        ("chủ tịch Hồ Chí Minh", 0, GOLD_END, "boundary_too_long"),
        ("Hồ Chí", GOLD_START, GOLD_START + 6, "boundary_too_short"),
        ("Minh đọc", GOLD_START + 7, GOLD_END + 4, "partial_overlap"),
        ("Ba Đình", CONTEXT.index("Ba Đình"), len(CONTEXT), "wrong_span"),
    ],
)
def test_categories_for_answerable_examples(text, start, end, expected):
    assert categorize(EXAMPLE, prediction(text, start, end), text) == expected


def test_not_read_beats_wrong_span_and_abstention():
    assert (
        categorize(EXAMPLE, prediction("Ba Đình", 0, 5, gold_in_read=False), "Ba Đình")
        == "answer_not_read"
    )
    assert (
        categorize(EXAMPLE, prediction("Ba Đình", 0, 5, gold_in_read=True), "") == "false_no_answer"
    )


def test_unanswerable_categories():
    impossible = QAExample("i", "t", CONTEXT, "q", [], is_impossible=True)
    assert categorize(impossible, prediction("", 0, 0, gold_in_read=None), "") == "correct"
    assert (
        categorize(impossible, prediction("Ba Đình", 0, 5, gold_in_read=None), "Ba Đình")
        == "false_answer"
    )


def test_analyze_errors_counts_and_cases():
    wrong = Prediction(**{**prediction("Ba Đình", 0, 5).__dict__, "example_id": "w"})
    right = Prediction(
        **{**prediction("Hồ Chí Minh", GOLD_START, GOLD_END).__dict__, "example_id": "r"}
    )
    examples = [
        QAExample("w", "t", CONTEXT, "q1", [Answer("Hồ Chí Minh", GOLD_START)]),
        QAExample("r", "t", CONTEXT, "q2", [Answer("Hồ Chí Minh", GOLD_START)]),
    ]
    counts, cases = analyze_errors(examples, [wrong, right], null_threshold=None)
    assert counts["correct"] == 1 and counts["wrong_span"] == 1 and sum(counts.values()) == 2
    assert [case["id"] for case in cases] == ["w"]
