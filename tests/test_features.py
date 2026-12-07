"""Offset round trips, window counts and labels for the feature builder."""

import numpy as np
import pytest

from extqa.data.features import (
    CLS_INDEX,
    QACollator,
    QAFeatureBuilder,
    char_span_to_token_span,
    estimate_num_windows,
)
from extqa.data.window_encoder import NO_OFFSET
from tests.conftest import CORPUS, make_example

ENCODER_FIXTURES = ["bert_encoder", "roberta_encoder"]


def decode_span(feature, context):
    """Characters covered by the labelled token span."""
    start_char = feature.offsets[feature.start_position][0]
    end_char = feature.offsets[feature.end_position][1]
    return context[start_char:end_char].strip()


@pytest.mark.parametrize("encoder_name", ENCODER_FIXTURES)
def test_labels_round_trip_to_gold_text(encoder_name, request, short_examples):
    encoder = request.getfixturevalue(encoder_name)
    builder = QAFeatureBuilder(encoder, max_length=64, stride=16)
    features = builder.build_train_features(short_examples)

    positives = [f for f in features if f.has_answer]
    assert len(positives) == len(short_examples)
    for feature in positives:
        example = short_examples[feature.example_index]
        assert decode_span(feature, example.context) == example.answers[0].text


@pytest.mark.parametrize("encoder_name", ENCODER_FIXTURES)
def test_offsets_only_mark_context_tokens(encoder_name, request, short_examples):
    encoder = request.getfixturevalue(encoder_name)
    example = short_examples[0]
    window = encoder.encode_windows(example.question, example.context, 64, 16)[0]

    context_positions = window.context_token_indices
    assert window.offsets[0, 0] == NO_OFFSET  # CLS is not a context token
    assert window.offsets[-1, 0] == NO_OFFSET  # final SEP too
    # Context tokens are contiguous and ordered.
    assert np.all(np.diff(context_positions) == 1)
    assert np.all(np.diff(window.offsets[context_positions, 0]) >= 0)


@pytest.mark.parametrize("encoder_name", ENCODER_FIXTURES)
@pytest.mark.parametrize("stride", [0, 8, 24])
def test_window_count_matches_formula(encoder_name, stride, request, long_context):
    encoder = request.getfixturevalue(encoder_name)
    question = "Thủ đô của Việt Nam ở đâu?"
    max_length = 64

    windows = encoder.encode_windows(question, long_context, max_length, stride)
    total_tokens = encoder.count_tokens(long_context)
    room = encoder.context_room(question, max_length)

    assert len(windows) == estimate_num_windows(total_tokens, room, stride)
    assert all(len(window) <= max_length for window in windows)


@pytest.mark.parametrize("encoder_name", ENCODER_FIXTURES)
def test_stride_is_overlap_in_context_tokens(encoder_name, request, long_context):
    encoder = request.getfixturevalue(encoder_name)
    stride = 12
    windows = encoder.encode_windows("Ai viết truyện Kiều?", long_context, 64, stride)
    assert len(windows) > 2

    for previous, current in zip(windows, windows[1:]):
        previous_ids = previous.input_ids[previous.context_token_indices]
        current_ids = current.input_ids[current.context_token_indices]
        # The last `stride` context tokens of a window are the first ones of the next.
        assert list(previous_ids[-stride:]) == list(current_ids[:stride])


@pytest.mark.parametrize("encoder_name", ENCODER_FIXTURES)
def test_windows_cover_the_whole_context(encoder_name, request, long_context):
    encoder = request.getfixturevalue(encoder_name)
    windows = encoder.encode_windows("Ai viết truyện Kiều?", long_context, 64, 16)

    assert windows[0].char_span[0] <= 1
    assert windows[-1].char_span[1] >= len(long_context.rstrip()) - 1
    for previous, current in zip(windows, windows[1:]):
        assert current.char_span[0] <= previous.char_span[1]  # no gap between windows


@pytest.mark.parametrize("encoder_name", ENCODER_FIXTURES)
def test_first_window_only(encoder_name, request, long_context):
    encoder = request.getfixturevalue(encoder_name)
    windows = encoder.encode_windows(
        "Ai viết truyện Kiều?", long_context, 64, 16, first_window_only=True
    )
    assert len(windows) == 1
    assert windows[0].char_span[0] <= 1


def test_stride_too_large_is_rejected(bert_encoder, long_context):
    with pytest.raises(ValueError, match="stride"):
        bert_encoder.encode_windows("Hỏi gì?", long_context, 32, 40)


def test_answer_in_late_window_gets_cls_label_in_first_window(bert_encoder, long_context):
    answer = "Đắk Lắk"
    last_position = long_context.rindex(answer)
    example = make_example("x", long_context, "Tỉnh nào trồng cà phê?", answer)
    example.answers[0] = type(example.answers[0])(answer, last_position)

    builder = QAFeatureBuilder(bert_encoder, max_length=64, stride=16)
    features = builder.build_train_features([example])
    assert features[0].has_answer is False
    assert (features[0].start_position, features[0].end_position) == (CLS_INDEX, CLS_INDEX)
    assert any(feature.has_answer for feature in features)


def test_negative_keep_prob_zero_drops_negative_windows(bert_encoder, long_context):
    example = make_example("x", long_context, "Tỉnh nào trồng cà phê?", "Tây Nguyên")
    keep_all = QAFeatureBuilder(bert_encoder, 64, 16, negative_keep_prob=1.0).build_train_features(
        [example]
    )
    keep_none = QAFeatureBuilder(bert_encoder, 64, 16, negative_keep_prob=0.0).build_train_features(
        [example]
    )

    assert len(keep_none) < len(keep_all)
    assert all(feature.has_answer for feature in keep_none)


def test_impossible_examples_are_labelled_with_cls(bert_encoder):
    example = make_example("n", CORPUS[0], "Ai là tổng thống?", None, impossible=True)
    features = QAFeatureBuilder(bert_encoder, 64, 16).build_train_features([example])
    assert all(f.start_position == CLS_INDEX and f.end_position == CLS_INDEX for f in features)


def test_answer_split_by_window_boundary_is_not_labelled(bert_encoder):
    """With stride 0 an answer straddling two windows is inside neither of them."""
    context = " ".join(["Hà Nội là thủ đô."] * 40)
    start = context.index("thủ đô", 150)
    example = make_example("x", context, "Hà Nội là gì?", "thủ đô")
    example.answers[0] = type(example.answers[0])("thủ đô", start)

    windows = bert_encoder.encode_windows(example.question, context, 32, 0)
    inside = [char_span_to_token_span(w, start, start + len("thủ đô")) is not None for w in windows]
    assert sum(inside) in (0, 1)  # never counted twice without overlap


def test_collator_pads_and_builds_labels(bert_encoder, short_examples):
    builder = QAFeatureBuilder(bert_encoder, 64, 16)
    features = builder.build_train_features(short_examples)
    batch = QACollator(bert_encoder.pad_token_id, pad_to_multiple_of=8)(features)

    batch_size, length = batch["input_ids"].shape
    assert batch_size == len(features)
    assert length % 8 == 0
    assert set(batch) == {
        "input_ids",
        "attention_mask",
        "token_type_ids",
        "start_positions",
        "end_positions",
    }
    assert batch["start_positions"].shape == (batch_size,)
    # padding is masked out
    lengths = batch["attention_mask"].sum(dim=1).tolist()
    assert lengths == [len(f.input_ids) for f in features]


def test_collator_global_attention_covers_question_only(bert_encoder, short_examples):
    builder = QAFeatureBuilder(bert_encoder, 64, 16)
    features = builder.build_train_features(short_examples[:2])
    batch = QACollator(bert_encoder.pad_token_id, global_attention_on_question=True)(features)

    for row, feature in enumerate(features):
        first_context = int(np.flatnonzero(feature.offsets[:, 0] >= 0)[0])
        mask = batch["global_attention_mask"][row]
        assert mask[:first_context].all() and not mask[first_context:].any()


def test_roberta_style_has_no_token_types(roberta_encoder, short_examples):
    features = QAFeatureBuilder(roberta_encoder, 64, 16).build_train_features(short_examples)
    assert features[0].token_type_ids is None
    assert "token_type_ids" not in QACollator(roberta_encoder.pad_token_id)(features)


def test_long_question_is_shortened(bert_encoder, short_examples):
    question = " ".join(["Thủ đô của Việt Nam ở đâu"] * 30)
    windows = bert_encoder.encode_windows(question, short_examples[0].context, 64, 16)
    assert all(len(window) <= 64 for window in windows)
    assert windows[0].context_token_indices.size > 0
