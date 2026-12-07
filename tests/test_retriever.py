import numpy as np
import pytest

from extqa.inference.retriever import (
    BM25Index,
    BM25Retriever,
    DenseRetriever,
    build_retriever,
    tokenize_for_retrieval,
)

PASSAGES = [
    "Phở là món ăn truyền thống của người Việt, thường được ăn vào bữa sáng.",
    "Vịnh Hạ Long được UNESCO công nhận là di sản thiên nhiên thế giới vào năm 1994.",
    "Cà phê Việt Nam được trồng chủ yếu ở Tây Nguyên, đặc biệt là tỉnh Đắk Lắk.",
    "Huế từng là kinh đô của triều Nguyễn, nơi có Đại Nội và nhiều lăng tẩm cổ kính.",
]


def test_tokenizer_lowercases_and_adds_bigrams():
    tokens = tokenize_for_retrieval("Hà Nội, Việt Nam!")
    assert tokens[:4] == ["hà", "nội", "việt", "nam"]
    assert "hà_nội" in tokens and "việt_nam" in tokens
    assert tokenize_for_retrieval("Hà Nội", use_bigrams=False) == ["hà", "nội"]


@pytest.mark.parametrize(
    "query, expected",
    [
        ("Vịnh nào được UNESCO công nhận?", 1),
        ("Cà phê trồng ở đâu?", 2),
        ("Kinh đô triều Nguyễn là gì?", 3),
        ("Món ăn sáng truyền thống?", 0),
    ],
)
def test_bm25_ranks_the_relevant_passage_first(query, expected):
    scores = BM25Retriever().score(query, PASSAGES)
    assert scores.shape == (len(PASSAGES),)
    assert int(np.argmax(scores)) == expected


def test_bm25_matches_hand_computation():
    documents = [["a", "b"], ["a", "a", "c"], ["d"]]
    index = BM25Index(documents, k1=1.5, b=0.75)
    scores = index.scores(["a"])

    import math

    n, df, avg = 3, 2, 2.0
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expected = []
    for doc in documents:
        tf = doc.count("a")
        norm = 1.5 * (1 - 0.75 + 0.75 * len(doc) / avg)
        expected.append(idf * tf * 2.5 / (tf + norm))
    assert scores == pytest.approx(expected)
    assert scores[2] == 0.0  # no query term in the third document


def test_bm25_unknown_terms_and_empty_query():
    index = BM25Index([["a"], ["b"]])
    assert index.scores(["zzz"]).tolist() == [0.0, 0.0]
    assert index.scores([]).tolist() == [0.0, 0.0]


def test_build_retriever_validation():
    assert isinstance(build_retriever("bm25"), BM25Retriever)
    with pytest.raises(ValueError):
        build_retriever("dense")  # needs a model name
    with pytest.raises(ValueError):
        build_retriever("magic")


def test_dense_retriever_interface_with_tiny_model(bert_tokenizer, make_tiny_model):
    """The dense retriever only needs a tokenizer and an encoder; no download in tests."""
    model = make_tiny_model(bert_tokenizer).encoder
    retriever = DenseRetriever(
        "tiny", device="cpu", model=model, tokenizer=bert_tokenizer, max_length=32
    )

    scores = retriever.score("Cà phê trồng ở đâu?", PASSAGES)
    assert scores.shape == (len(PASSAGES),)
    assert np.all(np.abs(scores) <= 1.0 + 1e-5)  # cosine similarity
    # an identical text is the most similar passage to itself
    identical = retriever.score(PASSAGES[2], PASSAGES)
    assert int(np.argmax(identical)) == 2
