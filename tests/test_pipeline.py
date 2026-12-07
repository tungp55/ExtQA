"""End-to-end strategy tests with a tiny random model (quality is irrelevant, plumbing is not)."""

import pytest
import torch

from extqa.config import DecodingConfig, StrategyConfig
from extqa.data.features import estimate_num_windows
from extqa.inference.pipeline import LongDocQAPipeline
from tests.conftest import CORPUS, make_example

DEVICE = torch.device("cpu")


def build_pipeline(encoder, tokenizer, make_tiny_model, strategy, kind="bert", **kwargs):
    torch.manual_seed(0)
    model = make_tiny_model(tokenizer, kind=kind).eval()
    return LongDocQAPipeline(
        model, encoder, strategy, DecodingConfig(max_answer_length=10), DEVICE, **kwargs
    )


@pytest.fixture()
def long_example(long_context):
    answer = "Đắk Lắk"
    example = make_example("long-1", long_context, "Tỉnh nào trồng nhiều cà phê?", answer)
    # gold = the LAST occurrence, so truncation cannot see it
    last = long_context.rindex(answer)
    example.answers[0] = type(example.answers[0])(answer, last)
    return example


def test_truncation_reads_one_window(bert_encoder, bert_tokenizer, make_tiny_model, long_example):
    strategy = StrategyConfig(name="trunc", kind="truncation", max_length=64)
    pipeline = build_pipeline(bert_encoder, bert_tokenizer, make_tiny_model, strategy)
    prediction = pipeline.predict([long_example])[0]

    assert prediction.n_windows_read == 1 and prediction.n_windows_total == 1
    assert prediction.gold_in_read is False  # the gold span lies beyond the first window
    assert long_example.context[prediction.char_start : prediction.char_end] == prediction.best_text


def test_sliding_window_reads_all_windows_and_covers_gold(
    bert_encoder, bert_tokenizer, make_tiny_model, long_example
):
    strategy = StrategyConfig(name="sw", kind="sliding_window", max_length=64, stride=16)
    pipeline = build_pipeline(bert_encoder, bert_tokenizer, make_tiny_model, strategy)
    prediction = pipeline.predict([long_example])[0]

    total_tokens = bert_encoder.count_tokens(long_example.context)
    room = bert_encoder.context_room(long_example.question, 64)
    assert (
        prediction.n_windows_total
        == prediction.n_windows_read
        == estimate_num_windows(total_tokens, room, 16)
    )
    assert prediction.gold_in_read is True and prediction.gold_in_any is True
    assert long_example.context[prediction.char_start : prediction.char_end] == prediction.best_text
    assert (
        prediction.window_char_span[0]
        <= prediction.char_start
        < prediction.char_end
        <= prediction.window_char_span[1]
    )
    assert set(prediction.timings_ms) >= {"tokenize", "retrieve", "reader", "decode", "total"}


def test_more_overlap_means_more_windows(
    bert_encoder, bert_tokenizer, make_tiny_model, long_example
):
    counts = {}
    for stride in (0, 16, 32):
        strategy = StrategyConfig(
            name=f"s{stride}", kind="sliding_window", max_length=64, stride=stride
        )
        pipeline = build_pipeline(bert_encoder, bert_tokenizer, make_tiny_model, strategy)
        counts[stride] = pipeline.predict([long_example])[0].n_windows_total
    assert counts[0] < counts[16] < counts[32]


def test_retrieve_reads_top_k_and_reports_gold_rank(
    bert_encoder, bert_tokenizer, make_tiny_model, long_example
):
    strategy = StrategyConfig(name="bm25", kind="retrieve", max_length=64, stride=16, top_k=2)
    pipeline = build_pipeline(bert_encoder, bert_tokenizer, make_tiny_model, strategy)
    prediction = pipeline.predict([long_example])[0]

    assert prediction.n_windows_read == 2
    assert prediction.n_windows_total > 2
    assert prediction.strategy_kind == "retrieve"
    assert prediction.gold_rank is not None and prediction.gold_rank >= 1
    assert prediction.gold_in_read == (prediction.gold_rank <= 2)


def test_oracle_reads_the_window_with_the_gold_span(
    bert_encoder, bert_tokenizer, make_tiny_model, long_example
):
    strategy = StrategyConfig(name="oracle", kind="oracle", max_length=64, stride=16)
    pipeline = build_pipeline(bert_encoder, bert_tokenizer, make_tiny_model, strategy)
    prediction = pipeline.predict([long_example])[0]

    assert prediction.n_windows_read == 1
    assert prediction.gold_in_read is True


def test_unanswerable_examples_have_no_gold_bookkeeping(
    bert_encoder, bert_tokenizer, make_tiny_model
):
    example = make_example("n", CORPUS[0], "Ai là tổng thống?", None, impossible=True)
    strategy = StrategyConfig(name="sw", kind="sliding_window", max_length=64, stride=16)
    pipeline = build_pipeline(bert_encoder, bert_tokenizer, make_tiny_model, strategy)
    prediction = pipeline.predict([example])[0]
    assert prediction.gold_in_read is None and prediction.gold_in_any is None


def test_final_text_applies_null_threshold(
    bert_encoder, bert_tokenizer, make_tiny_model, short_examples
):
    strategy = StrategyConfig(name="sw", kind="sliding_window", max_length=64, stride=16)
    prediction = build_pipeline(bert_encoder, bert_tokenizer, make_tiny_model, strategy).predict(
        short_examples[:1]
    )[0]

    assert prediction.final_text(None) == prediction.best_text
    assert prediction.final_text(prediction.null_diff + 1.0) == prediction.best_text
    assert prediction.final_text(prediction.null_diff - 1.0) == ""
    assert isinstance(prediction.to_dict()["null_diff"], float)


def test_batching_examples_gives_the_same_answers(
    bert_encoder, bert_tokenizer, make_tiny_model, short_examples
):
    strategy = StrategyConfig(name="sw", kind="sliding_window", max_length=64, stride=16)
    pipeline = build_pipeline(
        bert_encoder, bert_tokenizer, make_tiny_model, strategy, forward_batch_size=3
    )

    one_by_one = pipeline.predict(short_examples, examples_per_batch=1)
    batched = pipeline.predict(short_examples, examples_per_batch=4)
    for single, together in zip(one_by_one, batched):
        assert single.best_text == together.best_text
        assert single.score == pytest.approx(together.score, abs=1e-4)


def test_works_with_roberta_style_model(
    roberta_encoder, roberta_tokenizer, make_tiny_model, long_example
):
    strategy = StrategyConfig(name="sw", kind="sliding_window", max_length=64, stride=16)
    pipeline = build_pipeline(
        roberta_encoder, roberta_tokenizer, make_tiny_model, strategy, kind="roberta"
    )
    prediction = pipeline.predict([long_example])[0]
    assert prediction.n_windows_read > 1
    assert long_example.context[prediction.char_start : prediction.char_end] == prediction.best_text


def test_works_with_phobert_adapter(
    phobert_encoder, phobert_tokenizer, make_tiny_model, long_example
):
    strategy = StrategyConfig(name="sw", kind="sliding_window", max_length=64, stride=16)
    pipeline = build_pipeline(
        phobert_encoder, phobert_tokenizer, make_tiny_model, strategy, kind="roberta"
    )
    prediction = pipeline.predict([long_example])[0]
    assert prediction.gold_in_read is True
    assert long_example.context[prediction.char_start : prediction.char_end] == prediction.best_text


def test_max_length_beyond_model_limit_is_rejected(bert_encoder, bert_tokenizer, make_tiny_model):
    strategy = StrategyConfig(name="too-long", kind="sliding_window", max_length=512, stride=16)
    with pytest.raises(ValueError, match="supports at most"):
        build_pipeline(bert_encoder, bert_tokenizer, make_tiny_model, strategy)


def test_unknown_strategy_kind_is_rejected(bert_encoder, bert_tokenizer, make_tiny_model):
    with pytest.raises(ValueError, match="Unknown strategy"):
        build_pipeline(bert_encoder, bert_tokenizer, make_tiny_model, StrategyConfig(kind="magic"))


def test_answer_helper_for_adhoc_questions(
    bert_encoder, bert_tokenizer, make_tiny_model, long_context
):
    strategy = StrategyConfig(name="sw", kind="sliding_window", max_length=64, stride=16)
    pipeline = build_pipeline(bert_encoder, bert_tokenizer, make_tiny_model, strategy)
    prediction = pipeline.answer("Tỉnh nào trồng cà phê?", long_context)
    assert prediction.example_id == "adhoc"
    assert prediction.gold_in_read is None
