"""Shared test fixtures.

All fixtures are built locally (a tiny tokenizer trained on a few Vietnamese sentences and a
tiny randomly-initialised encoder), so the test suite needs no network access and runs on CPU
in a few seconds. Tests that use real Hugging Face tokenizers are marked ``network``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from tokenizers import (
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)
from transformers import (
    BertConfig,
    BigBirdConfig,
    LongformerConfig,
    PreTrainedTokenizerFast,
    RobertaConfig,
)

from extqa.data.datasets import Answer, QAExample
from extqa.data.phobert_adapter import PhobertWindowEncoder, WhitespaceSegmenter
from extqa.data.window_encoder import FastTokenizerEncoder
from extqa.models.span_qa import SpanQAModel

CORPUS = [
    "Hà Nội là thủ đô của nước Cộng hòa xã hội chủ nghĩa Việt Nam, nằm bên sông Hồng.",
    "Thành phố Hồ Chí Minh là thành phố lớn nhất Việt Nam với dân số hơn tám triệu người.",
    "Sông Mê Kông chảy qua nhiều quốc gia và đổ ra biển Đông tại đồng bằng sông Cửu Long.",
    "Năm 1945, chủ tịch Hồ Chí Minh đọc bản Tuyên ngôn độc lập tại quảng trường Ba Đình.",
    "Phở là món ăn truyền thống của người Việt, thường được ăn vào bữa sáng.",
    "Vịnh Hạ Long được UNESCO công nhận là di sản thiên nhiên thế giới vào năm 1994.",
    "Đà Nẵng nổi tiếng với cầu Rồng, bãi biển Mỹ Khê và bán đảo Sơn Trà.",
    "Mùa hè ở miền Bắc nóng ẩm, trong khi miền Nam chỉ có hai mùa mưa và khô.",
    "Nguyễn Du là tác giả của truyện Kiều, một kiệt tác của văn học Việt Nam.",
    "Cà phê Việt Nam được trồng chủ yếu ở Tây Nguyên, đặc biệt là tỉnh Đắk Lắk.",
    "Huế từng là kinh đô của triều Nguyễn, nơi có Đại Nội và nhiều lăng tẩm cổ kính.",
    "Tết Nguyên Đán là dịp lễ quan trọng nhất trong năm của người Việt Nam.",
    "Ai là người đã viết truyện Kiều? Thủ đô của Việt Nam ở đâu? Bao nhiêu người sống ở đây?",
    "Khi nào ông đọc bản tuyên ngôn? Tại sao vịnh được công nhận? Như thế nào là món ăn ngon?",
    "Đây là đoạn văn dài hơn để kiểm tra cửa sổ trượt với nhiều từ khác nhau trong ngữ cảnh.",
]

# Syllable alphabet used by the tiny tokenizers.
ALPHABET = sorted({char for line in CORPUS for char in line if not char.isspace()})


def _special_template(tokenizer: Tokenizer, single: str, pair: str, cls: str, sep: str) -> None:
    tokenizer.post_processor = processors.TemplateProcessing(
        single=single,
        pair=pair,
        special_tokens=[(cls, tokenizer.token_to_id(cls)), (sep, tokenizer.token_to_id(sep))],
    )


@pytest.fixture(scope="session")
def bert_tokenizer() -> PreTrainedTokenizerFast:
    """WordPiece tokenizer with ``[CLS] a [SEP] b [SEP]`` and token_type_ids (like mBERT)."""
    tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=False)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    trainer = trainers.WordPieceTrainer(
        vocab_size=500,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
        initial_alphabet=ALPHABET,
    )
    tokenizer.train_from_iterator(CORPUS, trainer)
    _special_template(tokenizer, "[CLS] $A [SEP]", "[CLS] $A [SEP] $B:1 [SEP]:1", "[CLS]", "[SEP]")
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_input_names=["input_ids", "token_type_ids", "attention_mask"],
    )


@pytest.fixture(scope="session")
def roberta_tokenizer() -> PreTrainedTokenizerFast:
    """BPE + metaspace tokenizer with ``<s> a </s></s> b </s>`` and no token types (like XLM-R)."""
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Metaspace(), pre_tokenizers.Punctuation()]
    )
    tokenizer.decoder = decoders.Metaspace()
    trainer = trainers.BpeTrainer(
        vocab_size=500,
        special_tokens=["<s>", "<pad>", "</s>", "<unk>"],
        initial_alphabet=ALPHABET + ["▁"],
    )
    tokenizer.train_from_iterator(CORPUS, trainer)
    _special_template(tokenizer, "<s> $A </s>", "<s> $A </s> </s> $B </s>", "<s>", "</s>")
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<s>",
        eos_token="</s>",
        sep_token="</s>",
        cls_token="<s>",
        unk_token="<unk>",
        pad_token="<pad>",
        model_input_names=["input_ids", "attention_mask"],
    )


@pytest.fixture(scope="session")
def bert_encoder(bert_tokenizer) -> FastTokenizerEncoder:
    return FastTokenizerEncoder(bert_tokenizer, name="tiny-bert", max_question_tokens=24)


@pytest.fixture(scope="session")
def roberta_encoder(roberta_tokenizer) -> FastTokenizerEncoder:
    return FastTokenizerEncoder(roberta_tokenizer, name="tiny-roberta", max_question_tokens=24)


def _build_phobert_files(directory: Path) -> tuple[Path, Path]:
    """Write a tiny ``vocab.txt`` / ``bpe.codes`` pair in PhoBERT's format.

    Every character is in the vocabulary (as ``c@@`` and ``c``), and merges are learnt for the
    words of the corpus so that frequent words become single tokens.
    """
    words = sorted({word for line in CORPUS for word in re.findall(r"\w+", line)})
    merges: list[tuple[str, str]] = []
    vocabulary: set[str] = set()
    for char in ALPHABET:
        vocabulary.update({char, f"{char}@@"})

    for word in words:
        symbols = list(word[:-1]) + [word[-1] + "</w>"]
        while len(symbols) > 1:
            merges.append((symbols[0], symbols[1]))
            symbols = [symbols[0] + symbols[1]] + symbols[2:]
        vocabulary.add(word)
        vocabulary.add(word + "@@")
    unique_merges = list(dict.fromkeys(merges))

    vocab_path = directory / "vocab.txt"
    merges_path = directory / "bpe.codes"
    vocab_path.write_text("".join(f"{token} 1\n" for token in sorted(vocabulary)), encoding="utf-8")
    merges_path.write_text("".join(f"{a} {b} 1\n" for a, b in unique_merges), encoding="utf-8")
    return vocab_path, merges_path


@pytest.fixture(scope="session")
def phobert_tokenizer(tmp_path_factory):
    from transformers import PhobertTokenizer

    directory = tmp_path_factory.mktemp("phobert")
    vocab_path, merges_path = _build_phobert_files(directory)
    return PhobertTokenizer(str(vocab_path), str(merges_path))


@pytest.fixture()
def phobert_encoder(phobert_tokenizer) -> PhobertWindowEncoder:
    return PhobertWindowEncoder(
        phobert_tokenizer, WhitespaceSegmenter(), name="tiny-phobert", max_question_tokens=24
    )


@pytest.fixture(scope="session")
def make_tiny_model():
    """Factory for small random encoders so tests never download weights."""

    def factory(tokenizer, kind: str = "bert", max_positions: int = 128) -> SpanQAModel:
        if kind == "bert":
            config = BertConfig(
                vocab_size=len(tokenizer),
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                intermediate_size=64,
                max_position_embeddings=max_positions,
                type_vocab_size=2,
                pad_token_id=tokenizer.pad_token_id,
                hidden_dropout_prob=0.0,  # deterministic runs make resume tests exact
                attention_probs_dropout_prob=0.0,
            )
        elif kind == "longformer":
            # sliding window of 16 tokens: inputs must be a multiple of 16
            config = LongformerConfig(
                vocab_size=len(tokenizer),
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                intermediate_size=64,
                max_position_embeddings=max_positions + 2,
                attention_window=[16, 16],
                type_vocab_size=1,
                pad_token_id=tokenizer.pad_token_id,
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
            )
        elif kind == "bigbird":
            # blocks of 8 tokens, 1 random block: block-sparse attention needs inputs longer than
            # (5 + 2 * 1) * 8 = 56 tokens and a multiple of 8 (shorter ones use dense attention)
            config = BigBirdConfig(
                vocab_size=len(tokenizer),
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                intermediate_size=64,
                max_position_embeddings=max_positions,
                attention_type="block_sparse",
                block_size=8,
                num_random_blocks=1,
                type_vocab_size=2,
                pad_token_id=tokenizer.pad_token_id,
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
            )
        else:
            config = RobertaConfig(
                vocab_size=len(tokenizer),
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                intermediate_size=64,
                max_position_embeddings=max_positions + 2,
                type_vocab_size=1,
                pad_token_id=tokenizer.pad_token_id,
                bos_token_id=tokenizer.cls_token_id,
                eos_token_id=tokenizer.sep_token_id,
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
            )
        return SpanQAModel.from_encoder_config(config, head_dropout=0.0)

    return factory


# --------------------------------------------------------------------------- #
# Synthetic examples
# --------------------------------------------------------------------------- #


def make_example(
    example_id: str,
    context: str,
    question: str,
    answer: str | None,
    title: str = "bài-1",
    impossible: bool = False,
) -> QAExample:
    """Build an example whose answer offset is computed from the context."""
    answers = []
    if answer is not None and not impossible:
        start = context.index(answer)
        answers = [Answer(answer, start)]
    return QAExample(
        id=example_id,
        title=title,
        context=context,
        question=question,
        answers=answers,
        is_impossible=impossible,
    )


@pytest.fixture()
def short_examples() -> list[QAExample]:
    """A handful of short answerable examples built from the corpus."""
    return [
        make_example("a1", CORPUS[0], "Thủ đô của Việt Nam ở đâu?", "Hà Nội", title="hanoi"),
        make_example(
            "a2",
            CORPUS[1],
            "Thành phố nào lớn nhất Việt Nam?",
            "Thành phố Hồ Chí Minh",
            title="hcm",
        ),
        make_example("a3", CORPUS[3], "Khi nào ông đọc bản tuyên ngôn?", "1945", title="hcm"),
        make_example(
            "a4", CORPUS[8], "Ai là người đã viết truyện Kiều?", "Nguyễn Du", title="nguyendu"
        ),
        make_example("a5", CORPUS[9], "Cà phê được trồng ở đâu?", "Tây Nguyên", title="caphe"),
        make_example(
            "a6", CORPUS[5], "Vịnh nào được UNESCO công nhận?", "Vịnh Hạ Long", title="halong"
        ),
    ]


@pytest.fixture()
def long_context() -> str:
    """A context of roughly 600 words made by repeating corpus sentences."""
    return " ".join(CORPUS[:10] * 6)
