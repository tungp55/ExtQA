"""Retrievers that rank the chunks (windows) of one document against a question.

* :class:`BM25Index` / :class:`BM25Retriever`: classic lexical ranking, no model needed.
* :class:`DenseRetriever`: cosine similarity of sentence embeddings (optional, needs a
  Hugging Face encoder such as ``intfloat/multilingual-e5-small``).

All retrievers implement ``score(query, passages) -> np.ndarray`` (higher = more relevant).
"""

from __future__ import annotations

import math
import re
import unicodedata
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from typing import Sequence

import numpy as np

_WORD_PATTERN = re.compile(r"\w+", re.UNICODE)


def tokenize_for_retrieval(text: str, use_bigrams: bool = True) -> list[str]:
    """Lower-cased syllables, plus syllable bigrams.

    Vietnamese words are often two syllables (``"thủ đô"``), so bigrams act as a cheap
    stand-in for word segmentation and make matches more specific.
    """
    syllables = _WORD_PATTERN.findall(unicodedata.normalize("NFC", text).lower())
    if not use_bigrams:
        return syllables
    bigrams = [f"{left}_{right}" for left, right in zip(syllables, syllables[1:])]
    return syllables + bigrams


class BM25Index:
    """Okapi BM25 over a fixed list of tokenised documents (inverted index)."""

    def __init__(
        self, documents: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75
    ) -> None:
        self.k1 = k1
        self.b = b
        self.num_documents = len(documents)

        lengths = np.asarray([len(document) for document in documents], dtype=np.float64)
        average_length = float(lengths.mean()) if self.num_documents else 0.0
        # Length normalisation term of the BM25 denominator, one value per document.
        self._norm = k1 * (1.0 - b + b * lengths / max(average_length, 1e-9))

        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for doc_id, document in enumerate(documents):
            for term, frequency in Counter(document).items():
                postings[term].append((doc_id, frequency))

        self._doc_ids: dict[str, np.ndarray] = {}
        self._frequencies: dict[str, np.ndarray] = {}
        self._idf: dict[str, float] = {}
        for term, entries in postings.items():
            ids, freqs = zip(*entries)
            self._doc_ids[term] = np.asarray(ids, dtype=np.int64)
            self._frequencies[term] = np.asarray(freqs, dtype=np.float64)
            document_frequency = len(entries)
            # "+1" inside the log keeps idf >= 0 even for terms present in every document.
            self._idf[term] = math.log(
                1.0 + (self.num_documents - document_frequency + 0.5) / (document_frequency + 0.5)
            )

    def scores(self, query_terms: Sequence[str]) -> np.ndarray:
        """BM25 score of every document for the given (tokenised) query."""
        result = np.zeros(self.num_documents, dtype=np.float64)
        for term in set(query_terms):
            if term not in self._idf:
                continue
            ids = self._doc_ids[term]
            frequencies = self._frequencies[term]
            gain = frequencies * (self.k1 + 1.0) / (frequencies + self._norm[ids])
            result[ids] += self._idf[term] * gain
        return result


class Retriever(ABC):
    """Ranks passages for a query."""

    @abstractmethod
    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        """Relevance score per passage (higher is better)."""


class BM25Retriever(Retriever):
    """BM25 over the chunks of a single document (index rebuilt on every call).

    Building the index per document is exactly the situation of "read this long document":
    there is no global corpus, and chunk counts are small (tens to a few hundred).
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75, use_bigrams: bool = True) -> None:
        self.k1 = k1
        self.b = b
        self.use_bigrams = use_bigrams

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        documents = [tokenize_for_retrieval(passage, self.use_bigrams) for passage in passages]
        index = BM25Index(documents, self.k1, self.b)
        return index.scores(tokenize_for_retrieval(query, self.use_bigrams))


class DenseRetriever(Retriever):
    """Cosine similarity between mean-pooled encoder embeddings of query and passages."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        query_prefix: str = "",
        passage_prefix: str = "",
        max_length: int = 512,
        batch_size: int = 16,
        model=None,
        tokenizer=None,
    ) -> None:
        """
        Args:
            model_name: Hugging Face encoder. For E5 models use ``query_prefix="query: "`` and
                ``passage_prefix="passage: "``.
            model / tokenizer: Pre-built objects (used by tests to avoid downloads).
        """
        import torch
        from transformers import AutoModel, AutoTokenizer

        from extqa.utils.runtime import select_device

        self.device = select_device(device)
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.model = (model or AutoModel.from_pretrained(model_name)).to(self.device).eval()
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.max_length = max_length
        self.batch_size = batch_size
        self._torch = torch

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        torch = self._torch
        embeddings = []
        for begin in range(0, len(texts), self.batch_size):
            batch = list(texts[begin : begin + self.batch_size])
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                hidden = self.model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)  # mean pooling
            pooled = torch.nn.functional.normalize(pooled.float(), dim=-1)
            embeddings.append(pooled.cpu().numpy())
        return np.concatenate(embeddings, axis=0)

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        query_vector = self._embed([self.query_prefix + query])[0]
        passage_vectors = self._embed([self.passage_prefix + passage for passage in passages])
        return passage_vectors @ query_vector


def build_retriever(kind: str, dense_model: str | None = None, device: str = "auto") -> Retriever:
    """Create a retriever from its config name (``bm25`` or ``dense``)."""
    if kind == "bm25":
        return BM25Retriever()
    if kind == "dense":
        if not dense_model:
            raise ValueError(
                "retriever 'dense' needs strategy.dense_model (e.g. intfloat/multilingual-e5-small)"
            )
        is_e5 = "e5" in dense_model.lower()
        return DenseRetriever(
            dense_model,
            device=device,
            query_prefix="query: " if is_e5 else "",
            passage_prefix="passage: " if is_e5 else "",
        )
    raise ValueError(f"Unknown retriever {kind!r}; use 'bm25' or 'dense'")
