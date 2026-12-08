"""PhoBERT adapter: word segmentation + our own character-offset alignment.

The problem
-----------
``vinai/phobert-base-v2`` has two peculiarities compared with XLM-R / mBERT:

1. It expects **word-segmented** Vietnamese, where the syllables of a compound word are joined
   with underscores (``"Hà_Nội là thủ_đô"``). We therefore need a word segmenter (pluggable,
   ``pyvi`` by default).
2. Its tokenizer is a *slow* Python tokenizer, so it has no ``offset_mapping``. Without
   offsets we cannot map an answer span back to the original context string.

The solution
------------
This module re-creates the offsets ourselves, at **word level**:

``context --segmenter--> words --align--> (char_start, char_end) per word --BPE--> sub-tokens``

Every sub-token inherits the character span of the word it came from. Training labels and
predictions are therefore snapped to word boundaries. The consequence (documented for the
report): if a gold answer starts or ends *inside* a compound word segmented by the tool
(e.g. the answer is ``"Nam"`` but the segmenter produced ``"Việt_Nam"``), the label covers the
whole word, and the predicted answer is also a whole word.

If the segmenter output cannot be aligned with the original text (it changed some
characters), we fall back to plain whitespace words for that context rather than crash.
"""

from __future__ import annotations

import importlib
import logging
import re
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from extqa.data.window_encoder import NO_OFFSET, EncodedWindow, WindowEncoder

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Word segmenters (pluggable)
# --------------------------------------------------------------------------- #


class WordSegmenter(ABC):
    """Splits Vietnamese text into words; syllables of one word are joined with ``_``."""

    name: str = "segmenter"

    @abstractmethod
    def segment(self, text: str) -> list[str]:
        """Return the words of ``text`` (whitespace-only items are not allowed)."""


class WhitespaceSegmenter(WordSegmenter):
    """No real segmentation: every whitespace-separated syllable is a word.

    Fast and dependency-free; used for tests and as the fallback when alignment fails. PhoBERT
    works noticeably worse with it than with real compound words.
    """

    name = "whitespace"

    def segment(self, text: str) -> list[str]:
        return text.split()


class PyviSegmenter(WordSegmenter):
    """Word segmentation with ``pyvi`` (CRF model, pure Python, no Java needed).

    Long texts are fed to pyvi in blocks of at most ``block_words`` syllables, which keeps
    the CRF fast on very long transcripts. Compounds are never split inside a block.
    """

    name = "pyvi"

    def __init__(self, block_words: int = 200) -> None:
        try:
            from pyvi import ViTokenizer
        except ImportError as error:
            raise ImportError("PhoBERT needs word segmentation: pip install pyvi") from error
        self._tokenize = ViTokenizer.tokenize
        self.block_words = block_words

    def segment(self, text: str) -> list[str]:
        syllables = text.split()
        words: list[str] = []
        for begin in range(0, len(syllables), self.block_words):
            block = " ".join(syllables[begin : begin + self.block_words])
            words.extend(self._tokenize(block).split())
        return words


class CallableSegmenter(WordSegmenter):
    """Wrap any ``function(text) -> str | list[str]`` (e.g. VnCoreNLP, underthesea)."""

    def __init__(self, function: Callable[[str], Any], name: str = "custom") -> None:
        self._function = function
        self.name = name

    def segment(self, text: str) -> list[str]:
        result = self._function(text)
        return result.split() if isinstance(result, str) else list(result)


def build_segmenter(spec: str) -> WordSegmenter:
    """Create a segmenter from a short name or a ``package.module:function`` path."""
    if spec == "pyvi":
        return PyviSegmenter()
    if spec == "whitespace":
        return WhitespaceSegmenter()
    if ":" in spec:
        module_name, function_name = spec.split(":", 1)
        function = getattr(importlib.import_module(module_name), function_name)
        return CallableSegmenter(function, name=spec)
    raise ValueError(f"Unknown segmenter {spec!r}. Use 'pyvi', 'whitespace' or 'module:function'.")


# --------------------------------------------------------------------------- #
# Word <-> character alignment
# --------------------------------------------------------------------------- #


def align_words_to_text(words: list[str], text: str) -> list[tuple[int, int]] | None:
    """Find the ``(start, end)`` character span of every segmented word in ``text``.

    Words are matched character by character. Inside a word, ``_`` stands for the whitespace
    between syllables of the original text (or for a literal underscore if the text really
    contains one). Whitespace between words is skipped.

    Returns:
        One span per word, or ``None`` if the words do not reproduce the text (so the caller
        can fall back to another segmentation).
    """
    spans: list[tuple[int, int]] = []
    position = 0
    length = len(text)

    for word in words:
        while position < length and text[position].isspace():
            position += 1
        start = position

        for char in word:
            if char == "_":
                if position < length and text[position] == "_":
                    position += 1
                elif position < length and text[position].isspace():
                    while position < length and text[position].isspace():
                        position += 1
                else:
                    return None
            elif position < length and text[position] == char:
                position += 1
            else:
                return None
        spans.append((start, position))

    if text[position:].strip():
        return None  # the segmenter dropped some characters
    return spans


# --------------------------------------------------------------------------- #
# The encoder
# --------------------------------------------------------------------------- #


@dataclass
class _SegmentedContext:
    """Sub-token ids of a whole context with the word span of every sub-token."""

    token_ids: np.ndarray  # (T,)
    token_spans: np.ndarray  # (T, 2) character span of the word each token belongs to


class PhobertWindowEncoder(WindowEncoder):
    """:class:`WindowEncoder` for PhoBERT (slow tokenizer, word-segmented input)."""

    def __init__(
        self,
        tokenizer: Any,
        segmenter: WordSegmenter,
        name: str = "vinai/phobert-base-v2",
        max_question_tokens: int = 64,
        cache_size: int = 4,
    ) -> None:
        self.tokenizer = tokenizer
        self.segmenter = segmenter
        self.name = name
        self.max_question_tokens = max_question_tokens
        self._num_special = tokenizer.num_special_tokens_to_add(pair=True)
        self._word_cache: dict[str, list[int]] = {}
        # The same long context is queried by many questions; segment it only once.
        self._context_cache: OrderedDict[str, _SegmentedContext] = OrderedDict()
        self._cache_size = cache_size
        self.fallback_contexts = 0  # how many contexts needed the whitespace fallback

    @classmethod
    def from_pretrained(
        cls, name_or_path: str, segmenter: str = "pyvi", max_question_tokens: int = 64
    ) -> "PhobertWindowEncoder":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        return cls(
            tokenizer,
            segmenter=build_segmenter(segmenter),
            name=str(name_or_path),
            max_question_tokens=max_question_tokens,
        )

    @property
    def pad_token_id(self) -> int:
        return int(self.tokenizer.pad_token_id)

    def set_context_cache_size(self, size: int) -> None:
        """Keep the segmentation of the last ``size`` documents (0 = segment every question again).

        Speed benchmarks use 0 so that every question pays for the PyVi segmentation of its document.
        """
        self._cache_size = max(0, int(size))
        self._context_cache.clear()

    # ----------------------------------------------------------------- tokenising

    def _word_to_ids(self, word: str) -> list[int]:
        """BPE sub-token ids of one segmented word (cached)."""
        cached = self._word_cache.get(word)
        if cached is None:
            pieces = self.tokenizer.tokenize(word)
            cached = list(self.tokenizer.convert_tokens_to_ids(pieces))
            self._word_cache[word] = cached
        return cached

    def _segment_context(self, context: str) -> _SegmentedContext:
        cached = self._context_cache.get(context)
        if cached is not None:
            self._context_cache.move_to_end(context)
            return cached

        words = self.segmenter.segment(context)
        spans = align_words_to_text(words, context)
        if spans is None:
            self.fallback_contexts += 1
            logger.warning(
                "Segmenter %r output does not match the text; using whitespace words for this context",
                self.segmenter.name,
            )
            matches = list(re.finditer(r"\S+", context))
            words = [match.group() for match in matches]
            spans = [match.span() for match in matches]

        token_ids: list[int] = []
        token_spans: list[tuple[int, int]] = []
        for word, span in zip(words, spans):
            piece_ids = self._word_to_ids(word)
            token_ids.extend(piece_ids)
            token_spans.extend([span] * len(piece_ids))

        segmented = _SegmentedContext(
            token_ids=np.asarray(token_ids, dtype=np.int64),
            token_spans=np.asarray(token_spans, dtype=np.int64).reshape(-1, 2),
        )
        self._context_cache[context] = segmented
        if len(self._context_cache) > self._cache_size:
            self._context_cache.popitem(last=False)
        return segmented

    def _encode_question(self, question: str, limit: int) -> list[int]:
        words = self.segmenter.segment(question)
        ids: list[int] = []
        for word in words:
            ids.extend(self._word_to_ids(word))
        return ids[:limit]

    def count_tokens(self, text: str) -> int:
        return int(self._segment_context(text).token_ids.shape[0])

    def context_room(self, question: str, max_length: int) -> int:
        limit = max(1, min(self.max_question_tokens, max_length // 2))
        return max_length - self._num_special - len(self._encode_question(question, limit))

    # ----------------------------------------------------------------- windowing

    def encode_windows(
        self,
        question: str,
        context: str,
        max_length: int,
        stride: int,
        first_window_only: bool = False,
    ) -> list[EncodedWindow]:
        limit = max(1, min(self.max_question_tokens, max_length // 2))
        question_ids = self._encode_question(question, limit)

        room = max_length - self._num_special - len(question_ids)
        if room <= 0:
            raise ValueError(f"max_length={max_length} leaves no room for the context")
        if not first_window_only and stride >= room:
            raise ValueError(
                f"stride ({stride}) must be smaller than the context room per window ({room})"
            )

        segmented = self._segment_context(context)
        total = int(segmented.token_ids.shape[0])
        step = room - stride

        windows: list[EncodedWindow] = []
        begin = 0
        while True:
            end = min(begin + room, total)
            windows.append(self._build_window(question_ids, segmented, begin, end))
            if first_window_only or end >= total:
                break
            begin += step
        return windows

    def _build_window(
        self, question_ids: list[int], segmented: _SegmentedContext, begin: int, end: int
    ) -> EncodedWindow:
        """Assemble ``<s> question </s></s> context-slice </s>`` with offsets."""
        slice_length = end - begin

        # Use a sentinel to find where the tokenizer puts the context among the special tokens.
        sentinel = -1
        layout = np.asarray(
            self.tokenizer.build_inputs_with_special_tokens(
                question_ids, [sentinel] * slice_length
            ),
            dtype=np.int64,
        )
        is_context = layout == sentinel

        input_ids = layout.copy()
        input_ids[is_context] = segmented.token_ids[begin:end]

        offsets = np.full((layout.shape[0], 2), NO_OFFSET, dtype=np.int64)
        offsets[is_context] = segmented.token_spans[begin:end]
        return EncodedWindow(input_ids=input_ids, offsets=offsets, token_type_ids=None)

    # ----------------------------------------------------------------- persistence

    def save(self, directory: Path) -> None:
        self.tokenizer.save_pretrained(str(directory))

    def describe(self) -> dict[str, Any]:
        return {
            "type": "phobert",
            "name": self.name,
            "segmenter": self.segmenter.name,
            "max_question_tokens": self.max_question_tokens,
        }
