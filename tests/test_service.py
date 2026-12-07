"""QAService / source-snippet extraction used by infer.py and demo.py."""

import pytest
import torch

from extqa.inference.bundle import Bundle, BundleMeta
from extqa.inference.service import QAService, extract_source_snippet

TEXT = "Câu một nói về Huế. Hà Nội là thủ đô của Việt Nam. Câu ba nói về Đà Nẵng.\nDòng mới có thêm chữ."


def test_snippet_is_the_sentence_containing_the_answer():
    start = TEXT.index("Hà Nội")
    end = start + len("Hà Nội")
    snippet, snippet_start, snippet_end = extract_source_snippet(TEXT, start, end)

    assert snippet == "Hà Nội là thủ đô của Việt Nam."
    assert snippet[snippet_start:snippet_end] == "Hà Nội"


def test_snippet_at_document_edges_and_newlines():
    start = TEXT.index("Dòng mới")
    snippet, a, b = extract_source_snippet(TEXT, start, start + 8)
    assert snippet == "Dòng mới có thêm chữ." and snippet[a:b] == "Dòng mới"
    snippet, a, b = extract_source_snippet(TEXT, 0, 4)
    assert snippet.startswith("Câu một") and snippet[a:b] == "Câu "[:4]


def test_very_long_sentence_is_shortened():
    text = "từ " * 1000
    snippet, a, b = extract_source_snippet(text, 1500, 1503, max_chars=200)
    assert len(snippet) <= 220
    assert snippet[a:b] == text[1500:1503]


@pytest.fixture()
def service(bert_encoder, bert_tokenizer, make_tiny_model):
    torch.manual_seed(0)
    meta = BundleMeta(encoder=bert_encoder.describe(), base_model="tiny", max_length=64, stride=16)
    return QAService(
        Bundle(make_tiny_model(bert_tokenizer).eval(), bert_encoder, meta, torch.device("cpu"))
    )


def test_service_returns_span_and_evidence(service, long_context):
    result = service.answer("Tỉnh nào trồng cà phê?", long_context, strategy="sliding_window")
    assert long_context[result.char_start : result.char_end] == result.text
    assert result.text in result.source_snippet
    assert (
        result.source_snippet[result.snippet_answer_start : result.snippet_answer_end]
        == result.text
    )
    assert result.windows_read == result.windows_total > 1


@pytest.mark.parametrize("strategy", ["truncation", "sliding_window", "bm25_top_k", "full"])
def test_all_user_strategies_run(service, long_context, strategy):
    result = service.answer("Ai viết truyện Kiều?", long_context, strategy=strategy, top_k=2)
    assert result.strategy == strategy
    if strategy == "truncation":
        assert result.windows_read == 1
    if strategy == "bm25_top_k":
        assert result.windows_read == 2
    if strategy == "full":
        # "full" uses the longest window the model supports (128 here), so it needs fewer windows
        sliding = service.answer("Ai viết truyện Kiều?", long_context, strategy="sliding_window")
        assert 0 < result.windows_total < sliding.windows_total


def test_unknown_strategy_is_rejected(service):
    with pytest.raises(ValueError, match="Unknown strategy"):
        service.answer("Gì?", "Văn bản.", strategy="magic")


def test_no_answer_threshold_is_applied_only_for_no_answer_models(
    service, bert_encoder, bert_tokenizer, make_tiny_model
):
    result = service.answer("Ai viết truyện Kiều?", "Nguyễn Du viết truyện Kiều.")
    assert result.text == result.best_text and not result.abstained

    meta = BundleMeta(
        encoder=bert_encoder.describe(),
        base_model="tiny",
        max_length=64,
        stride=16,
        use_no_answer=True,
        null_threshold=-1e9,  # always abstain
    )
    abstaining = QAService(
        Bundle(make_tiny_model(bert_tokenizer).eval(), bert_encoder, meta, torch.device("cpu"))
    )
    result = abstaining.answer("Ai viết truyện Kiều?", "Nguyễn Du viết truyện Kiều.")
    assert result.text == "" and result.abstained and result.best_text != ""
    forced = abstaining.answer(
        "Ai viết truyện Kiều?", "Nguyễn Du viết truyện Kiều.", use_null_threshold=False
    )
    assert forced.text == forced.best_text
