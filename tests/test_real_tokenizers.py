"""Sanity checks with the REAL tokenizers (downloads small tokenizer files). Run: pytest -m network"""

import importlib.util

import pytest

from extqa.config import TokenizerConfig
from extqa.data.features import QAFeatureBuilder
from extqa.data.window_encoder import build_window_encoder
from tests.conftest import CORPUS, make_example

pytestmark = pytest.mark.network

MODELS = [
    "bert-base-multilingual-cased",
    "xlm-roberta-base",
    "jhu-clsp/mmBERT-base",
    "vinai/phobert-base-v2",
    # sparse-attention long encoders (tokenizer files only; the weights are 0.6-1.1 GB and not needed here)
    "markussagen/xlm-roberta-longformer-base-4096",
    "google/bigbird-roberta-base",  # English vocabulary: many <unk> on Vietnamese, offsets must still be exact
    "bluenguyen/longformer-phobert-base-4096",
]

CONTEXT = (
    "Thủ đô Hà Nội của Việt Nam nằm bên bờ sông Hồng. Thành phố Hồ Chí Minh là thành phố đông dân nhất. "
    'Vịnh Hạ Long được UNESCO công nhận là di sản thiên nhiên thế giới vào năm 1994, "một kỳ quan" của thế giới.'
)
ANSWERS = ["Hà Nội", "Thành phố Hồ Chí Minh", "1994", "UNESCO", "sông Hồng"]


def make_encoder(name):
    if "phobert" in name and importlib.util.find_spec("pyvi") is None:
        pytest.skip("pyvi not installed")
    return build_window_encoder(TokenizerConfig(name=name))


@pytest.mark.parametrize("name", MODELS)
def test_answer_labels_round_trip(name):
    encoder = make_encoder(name)
    # 512: one window per example even for BigBird's English vocabulary (about 2.7 tokens per word)
    builder = QAFeatureBuilder(encoder, max_length=512, stride=32)
    examples = [
        make_example(f"e{i}", CONTEXT, "Hỏi gì đó?", answer) for i, answer in enumerate(ANSWERS)
    ]

    for feature, example in zip(builder.build_train_features(examples), examples):
        assert feature.has_answer, (name, example.answers[0].text)
        start = feature.offsets[feature.start_position][0]
        end = feature.offsets[feature.end_position][1]
        covered = CONTEXT[start:end].strip()
        if "phobert" in name:  # word-level granularity: whole words around the answer
            assert example.answers[0].text in covered
        else:
            assert covered == example.answers[0].text, (name, covered)


@pytest.mark.parametrize("name", MODELS)
def test_long_document_windows(name):
    encoder = make_encoder(name)
    document = " ".join(CORPUS * 8)
    windows = encoder.encode_windows("Thủ đô là gì?", document, 128, 32)
    assert len(windows) > 3 and all(len(w) <= 128 for w in windows)
    assert windows[-1].char_span[1] >= len(document.rstrip()) - 2


def test_hub_loading_path_with_a_tiny_random_model():
    """`from_pretrained_encoder` + `build_window_encoder` + pipeline, using a tiny model from the Hub."""
    import torch

    from extqa.config import DecodingConfig, StrategyConfig
    from extqa.inference.pipeline import LongDocQAPipeline
    from extqa.models.span_qa import SpanQAModel

    name = "hf-internal-testing/tiny-random-BertModel"
    encoder = build_window_encoder(TokenizerConfig(name=name))
    model = SpanQAModel.from_pretrained_encoder(name).eval()
    assert not hasattr(model.encoder, "pooler") or model.encoder.pooler is None  # pooler dropped

    strategy = StrategyConfig(kind="sliding_window", max_length=64, stride=16)
    pipeline = LongDocQAPipeline(model, encoder, strategy, DecodingConfig(), torch.device("cpu"))
    prediction = pipeline.answer("Thủ đô là gì?", " ".join(CORPUS * 2))
    assert prediction.n_windows_read >= 1


def test_bigbird_tokenizer_unk_rate_and_xlmr_longformer_has_none():
    """The English BigBird vocabulary loses Vietnamese diacritics; XLM-R's covers them (documented in the README)."""
    text = " ".join(CORPUS * 3)
    words = len(text.split())
    rates = {}
    for name in ("google/bigbird-roberta-base", "markussagen/xlm-roberta-longformer-base-4096"):
        encoder = build_window_encoder(TokenizerConfig(name=name))
        ids = encoder.tokenizer(text, add_special_tokens=False)["input_ids"]
        unk = sum(1 for token in ids if token == encoder.tokenizer.unk_token_id)
        rates[name] = (unk / len(ids), len(ids) / words)
    assert rates["markussagen/xlm-roberta-longformer-base-4096"][0] == 0.0
    assert rates["google/bigbird-roberta-base"][0] > 0.05  # measured: ~15% on VlogQA transcripts
    assert (
        rates["google/bigbird-roberta-base"][1]
        > 1.5 * rates["markussagen/xlm-roberta-longformer-base-4096"][1]
    )
