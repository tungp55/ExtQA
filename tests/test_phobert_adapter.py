"""PhoBERT adapter: word alignment and offset round trips (no offset_mapping available)."""

import importlib.util

import pytest

from extqa.data.features import QAFeatureBuilder, char_span_to_token_span
from extqa.data.phobert_adapter import (
    CallableSegmenter,
    PhobertWindowEncoder,
    WhitespaceSegmenter,
    align_words_to_text,
    build_segmenter,
)
from tests.conftest import CORPUS, make_example


# --------------------------------------------------------------------------- #
# Alignment of segmented words with the original text
# --------------------------------------------------------------------------- #


def test_align_plain_words():
    text = "Hà Nội là thủ đô"
    assert align_words_to_text(text.split(), text) == [(0, 2), (3, 6), (7, 9), (10, 13), (14, 16)]


def test_align_compound_words_with_underscores():
    text = "Hà Nội là thủ đô."
    words = ["Hà_Nội", "là", "thủ_đô", "."]
    spans = align_words_to_text(words, text)
    assert [text[s:e] for s, e in spans] == ["Hà Nội", "là", "thủ đô", "."]


def test_align_handles_irregular_whitespace_and_newlines():
    text = "Hà  Nội\nlà   thủ đô"
    spans = align_words_to_text(["Hà_Nội", "là", "thủ_đô"], text)
    assert [text[s:e] for s, e in spans] == ["Hà  Nội", "là", "thủ đô"]


def test_align_literal_underscore_in_text():
    text = "tên biến a_b là gì"
    spans = align_words_to_text(["tên", "biến", "a_b", "là", "gì"], text)
    assert spans is not None
    assert text[spans[2][0] : spans[2][1]] == "a_b"


def test_align_returns_none_when_segmenter_changed_the_text():
    assert align_words_to_text(["Ha", "Noi"], "Hà Nội") is None  # characters differ
    assert align_words_to_text(["Hà"], "Hà Nội") is None  # characters dropped


def test_build_segmenter_names():
    assert build_segmenter("whitespace").name == "whitespace"
    with pytest.raises(ValueError):
        build_segmenter("nope")


def test_custom_segmenter_from_dotted_path():
    segmenter = build_segmenter("tests.test_phobert_adapter:compound_segmenter")
    assert segmenter.segment("thủ đô là Hà Nội") == ["thủ_đô", "là", "Hà_Nội"]


def compound_segmenter(text: str) -> list[str]:
    """Toy segmenter that joins a few known compounds (used as a stand-in for pyvi)."""
    compounds = {("thủ", "đô"), ("Hà", "Nội"), ("Việt", "Nam"), ("Hồ", "Chí", "Minh")}
    syllables = text.split()
    words, index = [], 0
    while index < len(syllables):
        for size in (3, 2):
            if tuple(syllables[index : index + size]) in compounds:
                words.append("_".join(syllables[index : index + size]))
                index += size
                break
        else:
            words.append(syllables[index])
            index += 1
    return words


# --------------------------------------------------------------------------- #
# Encoder behaviour
# --------------------------------------------------------------------------- #


def test_windows_have_phobert_special_token_layout(phobert_encoder):
    window = phobert_encoder.encode_windows("Thủ đô ở đâu?", CORPUS[0], 64, 16)[0]
    tokenizer = phobert_encoder.tokenizer

    assert window.input_ids[0] == tokenizer.cls_token_id
    assert window.input_ids[-1] == tokenizer.sep_token_id
    assert window.token_type_ids is None
    # <s> question </s></s> context </s>: two separators in a row before the context
    first_context = window.context_token_indices[0]
    assert (
        window.input_ids[first_context - 1]
        == window.input_ids[first_context - 2]
        == tokenizer.sep_token_id
    )


def test_answer_labels_round_trip_with_whitespace_segmenter(phobert_encoder, short_examples):
    builder = QAFeatureBuilder(phobert_encoder, max_length=64, stride=16)
    features = builder.build_train_features(short_examples)

    positives = [f for f in features if f.has_answer]
    assert len(positives) == len(short_examples)
    for feature in positives:
        example = short_examples[feature.example_index]
        start_char = feature.offsets[feature.start_position][0]
        end_char = feature.offsets[feature.end_position][1]
        # Whitespace words may carry attached punctuation ("1945,"): the span covers the word.
        covered = example.context[start_char:end_char]
        assert example.answers[0].text in covered
        assert len(covered) <= len(example.answers[0].text) + 2


def test_compound_word_snaps_answer_to_word_boundaries(phobert_tokenizer):
    """Answer 'Nội' sits inside the compound 'Hà_Nội': the label covers the whole word."""
    encoder = PhobertWindowEncoder(phobert_tokenizer, CallableSegmenter(compound_segmenter, "toy"))
    example = make_example("c", "Hà Nội là thủ đô của Việt Nam", "Gì là thủ đô?", "Nội")

    features = QAFeatureBuilder(encoder, 64, 16).build_train_features([example])
    feature = features[0]
    assert feature.has_answer
    span = (feature.offsets[feature.start_position][0], feature.offsets[feature.end_position][1])
    assert example.context[span[0] : span[1]] == "Hà Nội"


def test_subtokens_of_one_word_share_the_word_span(phobert_tokenizer):
    encoder = PhobertWindowEncoder(phobert_tokenizer, WhitespaceSegmenter())
    context = "Thành phố Hồ Chí Minh rất lớn"
    window = encoder.encode_windows("Gì?", context, 64, 8)[0]
    spans = [tuple(window.offsets[i]) for i in window.context_token_indices]

    # Spans are word spans: each is a whole whitespace word and they never overlap.
    word_spans = {(m.start(), m.end()) for m in __import__("re").finditer(r"\S+", context)}
    assert set(spans) <= word_spans
    assert [s[0] for s in spans] == sorted(s[0] for s in spans)


def test_start_label_points_to_first_and_end_label_to_last_subtoken(phobert_tokenizer):
    encoder = PhobertWindowEncoder(phobert_tokenizer, WhitespaceSegmenter())
    # "Nguyễn" etc. are split into several sub-tokens only if not in vocabulary; use a rare word.
    context = "Câu chuyện về Xyzzyxq bắt đầu từ đây"
    window = encoder.encode_windows("Ai?", context, 64, 8)[0]
    answer_start = context.index("Xyzzyxq")
    answer_end = answer_start + len("Xyzzyxq")

    start_token, end_token = char_span_to_token_span(window, answer_start, answer_end)
    word_tokens = [
        i
        for i in window.context_token_indices
        if tuple(window.offsets[i]) == (answer_start, answer_end)
    ]
    assert len(word_tokens) > 1  # the rare word really is several sub-tokens
    assert start_token == word_tokens[0]
    assert end_token == word_tokens[-1]


def test_sliding_windows_cover_context_and_respect_stride(phobert_encoder, long_context):
    windows = phobert_encoder.encode_windows("Ai viết truyện Kiều?", long_context, 64, 12)
    assert len(windows) > 3
    assert all(len(window) <= 64 for window in windows)

    for previous, current in zip(windows, windows[1:]):
        previous_ids = previous.input_ids[previous.context_token_indices]
        current_ids = current.input_ids[current.context_token_indices]
        assert list(previous_ids[-12:]) == list(current_ids[:12])
    assert windows[-1].char_span[1] >= len(long_context.rstrip())


def test_first_window_only_and_stride_validation(phobert_encoder, long_context):
    assert (
        len(phobert_encoder.encode_windows("Hỏi?", long_context, 64, 12, first_window_only=True))
        == 1
    )
    with pytest.raises(ValueError, match="stride"):
        phobert_encoder.encode_windows("Hỏi?", long_context, 32, 60)


def test_segmenter_mismatch_falls_back_to_whitespace(phobert_tokenizer):
    def broken(text):
        return ["xyz"] * 3  # does not reproduce the text

    encoder = PhobertWindowEncoder(phobert_tokenizer, CallableSegmenter(broken, "broken"))
    windows = encoder.encode_windows("Gì?", "Hà Nội là thủ đô", 64, 8)
    assert encoder.fallback_contexts == 1
    assert windows[0].context_token_indices.size > 0


def test_context_segmentation_is_cached(phobert_tokenizer):
    calls = []

    def counting(text):
        calls.append(text)
        return text.split()

    encoder = PhobertWindowEncoder(phobert_tokenizer, CallableSegmenter(counting, "count"))
    context = "Hà Nội là thủ đô của Việt Nam"
    for question in ("Gì?", "Ai?", "Ở đâu?"):
        encoder.encode_windows(question, context, 64, 8)
    assert calls.count(context) == 1  # three questions, one segmentation of the context


def test_describe_and_count_tokens(phobert_encoder):
    description = phobert_encoder.describe()
    assert description["type"] == "phobert" and description["segmenter"] == "whitespace"
    assert phobert_encoder.count_tokens("Hà Nội là thủ đô") > 0


@pytest.mark.skipif(importlib.util.find_spec("pyvi") is None, reason="pyvi not installed")
def test_pyvi_segmenter_round_trips_on_real_text(phobert_tokenizer):
    from extqa.data.phobert_adapter import PyviSegmenter

    text = " ".join(CORPUS)
    words = PyviSegmenter().segment(text)
    spans = align_words_to_text(words, text)
    assert spans is not None, "pyvi output must be alignable with the original text"
    assert any("_" in word for word in words)  # real compounds were found

    encoder = PhobertWindowEncoder(phobert_tokenizer, PyviSegmenter())
    example = make_example("p", CORPUS[0], "Thủ đô ở đâu?", "Hà Nội")
    feature = QAFeatureBuilder(encoder, 64, 16).build_train_features([example])[0]
    assert feature.has_answer
    covered = CORPUS[0][
        feature.offsets[feature.start_position][0] : feature.offsets[feature.end_position][1]
    ]
    assert covered == "Hà Nội"
