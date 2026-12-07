"""Decoding start/end logits of one or several (overlapping) windows into an answer."""

import numpy as np
import pytest

from extqa.data.window_encoder import NO_OFFSET
from extqa.inference.span_decoder import SpanDecoder, WindowLogits, trim_span

CONTEXT = "Hà Nội là thủ đô của Việt Nam và Huế là cố đô"
# word -> (start, end)
WORDS = {}
position = 0
for word in CONTEXT.split():
    start = CONTEXT.index(word, position)
    WORDS[word + str(start)] = (start, start + len(word))
    position = start + len(word)
SPANS = list(WORDS.values())


def make_window(
    index, token_spans, scores_start, scores_end, cls_start=0.0, cls_end=0.0, lead=1, tail=1
):
    """Window with `lead` non-context tokens (index 0 = CLS), context tokens, `tail` specials."""
    n = lead + len(token_spans) + tail
    offsets = np.full((n, 2), NO_OFFSET, dtype=np.int64)
    offsets[lead : lead + len(token_spans)] = np.asarray(token_spans, dtype=np.int64).reshape(-1, 2)
    start = np.full(n, -10.0)
    end = np.full(n, -10.0)
    start[0], end[0] = cls_start, cls_end
    start[lead : lead + len(token_spans)] = scores_start
    end[lead : lead + len(token_spans)] = scores_end
    return WindowLogits(window_index=index, start_logits=start, end_logits=end, offsets=offsets)


def test_best_span_is_mapped_to_original_characters():
    token_spans = SPANS[:6]  # Hà Nội là thủ đô của
    start_scores = [5, 0, 0, 0, 0, 0]
    end_scores = [0, 6, 0, 0, 0, 0]
    window = make_window(0, token_spans, start_scores, end_scores)

    answer = SpanDecoder().decode(CONTEXT, [window])
    assert answer.text == "Hà Nội"
    assert (answer.char_start, answer.char_end) == (0, 6)
    assert answer.score == pytest.approx(11.0)
    assert CONTEXT[answer.char_start : answer.char_end] == answer.text


def test_end_cannot_precede_start_and_length_is_limited():
    window = make_window(0, SPANS[:8], [0, 0, 0, 9, 0, 0, 0, 0], [8, 0, 0, 0, 0, 0, 0, 0.5])
    # best raw pair (start=3, end=0) is invalid; (3, 7) has length 5
    answer = SpanDecoder(max_answer_length=5).decode(CONTEXT, [window])
    assert answer.char_start == SPANS[3][0] and answer.char_end == SPANS[7][1]

    short_only = SpanDecoder(max_answer_length=2).decode(CONTEXT, [window])
    assert short_only.score < answer.score  # the long span was forbidden
    assert len(short_only.text.split()) <= 2


def test_non_context_tokens_are_never_answers():
    window = make_window(0, SPANS[:3], [0, 0, 0], [0, 0, 0])
    window.start_logits[0] = 100.0  # CLS
    window.end_logits[-1] = 100.0  # trailing special token
    answer = SpanDecoder().decode(CONTEXT, [window])
    assert answer.text in {"Hà", "Hà Nội", "Hà Nội là", "Nội", "Nội là", "là"}
    assert answer.score <= 0.0 + 1e-9


def test_overlapping_windows_are_merged_and_best_window_wins():
    # Window 0 sees tokens 0-5, window 1 sees tokens 3-8 (overlap = 3 tokens).
    # The span "thủ đô" (tokens 3-4) appears in both; window 1 is more confident about it.
    w0 = make_window(0, SPANS[0:6], [0, 0, 0, 2, 0, 0], [0, 0, 0, 0, 2, 0])
    w1 = make_window(1, SPANS[3:9], [4, 0, 0, 0, 0, 0], [0, 4, 0, 0, 0, 0])
    answer = SpanDecoder().decode(CONTEXT, [w0, w1])

    assert answer.text == "thủ đô"
    assert answer.score == pytest.approx(8.0)  # the better of the two duplicates
    assert answer.window_index == 1
    spans = [(c.char_start, c.char_end) for c in answer.candidates]
    assert len(spans) == len(set(spans))  # no duplicate candidates


def test_best_span_can_come_from_a_later_window():
    w0 = make_window(0, SPANS[0:4], [1, 0, 0, 0], [1, 0, 0, 0])
    w1 = make_window(1, SPANS[8:12], [0, 7, 0, 0], [0, 7, 0, 0])
    answer = SpanDecoder().decode(CONTEXT, [w0, w1])
    assert answer.window_index == 1
    assert answer.text == CONTEXT.split()[9]


def test_null_score_is_minimum_over_windows():
    w0 = make_window(
        0, SPANS[0:4], [3, 0, 0, 0], [3, 0, 0, 0], cls_start=5.0, cls_end=5.0
    )  # null 10
    w1 = make_window(
        1, SPANS[4:8], [3, 0, 0, 0], [3, 0, 0, 0], cls_start=-1.0, cls_end=-2.0
    )  # null -3
    answer = SpanDecoder().decode(CONTEXT, [w0, w1])
    assert answer.null_score == pytest.approx(-3.0)
    assert answer.null_diff == pytest.approx(-3.0 - 6.0)  # S_null - S_best


def test_leading_space_in_offsets_is_trimmed():
    # mmBERT-style offsets include the space before the word: (2, 6) instead of (3, 6)
    spans = [(0, 2), (2, 6), (6, 9)]
    window = make_window(0, spans, [0, 5, 0], [0, 5, 0])
    answer = SpanDecoder().decode(CONTEXT, [window])
    assert answer.text == CONTEXT[3:6].strip()
    assert not answer.text.startswith(" ")


def test_trim_span_helper():
    assert trim_span("  ab  ", 0, 6) == (2, 4)
    assert trim_span("   ", 0, 3) == (3, 3)


def test_no_context_tokens_gives_empty_answer():
    window = make_window(0, [], [], [])
    answer = SpanDecoder().decode(CONTEXT, [window])
    assert answer.text == "" and answer.score == float("-inf")
    assert answer.null_diff == float("inf")


def test_n_best_limits_candidates():
    rng = np.random.default_rng(0)
    window = make_window(0, SPANS, rng.normal(size=len(SPANS)), rng.normal(size=len(SPANS)))
    answer = SpanDecoder(n_best=3).decode(CONTEXT, [window])
    assert len(answer.candidates) <= 3
    scores = [c.score for c in answer.candidates]
    assert scores == sorted(scores, reverse=True)
