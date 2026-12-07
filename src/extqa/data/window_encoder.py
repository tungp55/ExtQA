"""Turn a (question, context) pair into model-ready *windows* with character offsets.

Why this layer exists
---------------------
Extractive QA needs to map answer **characters** to **tokens** (for training labels) and
predicted **tokens** back to **characters** (for the final answer). Fast Hugging Face
tokenizers provide ``offset_mapping`` for that; PhoBERT's tokenizer does not, so it gets its
own implementation (:mod:`extqa.data.phobert_adapter`). Both implement the same small
interface, :class:`WindowEncoder`, so the rest of the code never needs to know which
tokenizer is in use.

A *window* is one model input: ``[CLS] question [SEP] <slice of the context> [SEP]``.
Long contexts are cut into several overlapping windows.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from extqa.config import TokenizerConfig

NO_OFFSET = -1  # offset value for tokens that are not part of the context


@dataclass
class EncodedWindow:
    """One tokenised window.

    Attributes:
        input_ids: Token ids including special tokens, shape ``(n,)``.
        offsets: ``(n, 2)`` character ``(start, end)`` of every token in the **original
            context string**. Question tokens and special tokens are ``(-1, -1)``.
        token_type_ids: Segment ids for models that use them (BERT), else ``None``.
    """

    input_ids: np.ndarray
    offsets: np.ndarray
    token_type_ids: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def context_token_indices(self) -> np.ndarray:
        """Positions (in ``input_ids``) of the tokens that belong to the context."""
        return np.flatnonzero(self.offsets[:, 0] != NO_OFFSET)

    @property
    def char_span(self) -> tuple[int, int]:
        """Slice ``(start, end)`` of the original context covered by this window."""
        indices = self.context_token_indices
        if indices.size == 0:
            return (0, 0)
        return int(self.offsets[indices[0], 0]), int(self.offsets[indices[-1], 1])


class WindowEncoder(ABC):
    """Interface shared by the fast-tokenizer encoder and the PhoBERT adapter."""

    @property
    @abstractmethod
    def pad_token_id(self) -> int:
        """Id used to pad batches."""

    @abstractmethod
    def encode_windows(
        self,
        question: str,
        context: str,
        max_length: int,
        stride: int,
        first_window_only: bool = False,
    ) -> list[EncodedWindow]:
        """Cut ``(question, context)`` into windows of at most ``max_length`` tokens.

        Args:
            question: The question text.
            context: The full context text.
            max_length: Maximum number of tokens per window, special tokens included.
            stride: Number of **context tokens** shared by two consecutive windows (the
                overlap, not the step). ``0`` means non-overlapping windows.
            first_window_only: Return only the first window (the "truncation" strategy).
        """

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Number of tokens of ``text`` without special tokens (used for length statistics)."""

    @abstractmethod
    def save(self, directory: Path) -> None:
        """Save everything needed to rebuild this encoder next to the model."""

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """JSON-serialisable description (stored in the checkpoint metadata)."""

    @abstractmethod
    def context_room(self, question: str, max_length: int) -> int:
        """Number of context tokens that fit in one window next to ``question``."""


class FastTokenizerEncoder(WindowEncoder):
    """Window encoder for any Hugging Face *fast* tokenizer (BERT, XLM-R, mmBERT, ...).

    The heavy lifting (truncation, overflow with stride, offset mapping) is done by the
    Rust tokenizer; this class only converts its output to :class:`EncodedWindow`.
    """

    def __init__(self, tokenizer: Any, name: str, max_question_tokens: int = 64) -> None:
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError(
                f"{name} has no fast tokenizer, so no offset mapping is available. "
                "Use the PhoBERT adapter (tokenizer.type: phobert) or another model."
            )
        self.tokenizer = tokenizer
        self.name = name
        self.max_question_tokens = max_question_tokens
        self._num_special = tokenizer.num_special_tokens_to_add(pair=True)

    @classmethod
    def from_pretrained(
        cls, name_or_path: str, max_question_tokens: int = 64
    ) -> "FastTokenizerEncoder":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(name_or_path, use_fast=True)
        return cls(tokenizer, name=str(name_or_path), max_question_tokens=max_question_tokens)

    @property
    def pad_token_id(self) -> int:
        return int(self.tokenizer.pad_token_id)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])

    def context_room(self, question: str, max_length: int) -> int:
        _, question_tokens = self._shorten_question(question, max_length)
        return max_length - self._num_special - question_tokens

    def encode_windows(
        self,
        question: str,
        context: str,
        max_length: int,
        stride: int,
        first_window_only: bool = False,
    ) -> list[EncodedWindow]:
        question, question_tokens = self._shorten_question(question, max_length)

        room = max_length - self._num_special - question_tokens
        if room <= 0:
            raise ValueError(f"max_length={max_length} leaves no room for the context")
        if not first_window_only and stride >= room:
            raise ValueError(
                f"stride ({stride}) must be smaller than the context room per window ({room}); "
                f"lower the stride or raise max_length"
            )

        call_kwargs: dict[str, Any] = {
            "truncation": "only_second",
            "max_length": max_length,
            "return_offsets_mapping": True,
        }
        if not first_window_only:
            call_kwargs.update(return_overflowing_tokens=True, stride=stride)

        # A batch of one keeps the output layout identical with and without overflow.
        encoding = self.tokenizer([question], [context], **call_kwargs)

        windows: list[EncodedWindow] = []
        for index in range(len(encoding["input_ids"])):
            sequence_ids = encoding.sequence_ids(index)
            offsets = np.asarray(encoding["offset_mapping"][index], dtype=np.int64).reshape(-1, 2)
            is_context = np.fromiter(
                (sid == 1 for sid in sequence_ids), dtype=bool, count=len(sequence_ids)
            )
            offsets[~is_context] = NO_OFFSET

            token_types = (
                encoding["token_type_ids"][index] if "token_type_ids" in encoding else None
            )
            windows.append(
                EncodedWindow(
                    input_ids=np.asarray(encoding["input_ids"][index], dtype=np.int64),
                    offsets=offsets,
                    token_type_ids=None
                    if token_types is None
                    else np.asarray(token_types, dtype=np.int64),
                )
            )

        # A tokenizer may emit a trailing window without any context token; drop it.
        non_empty = [window for window in windows if window.context_token_indices.size > 0]
        return non_empty or windows[:1]

    def save(self, directory: Path) -> None:
        self.tokenizer.save_pretrained(str(directory))

    def describe(self) -> dict[str, Any]:
        return {"type": "fast", "name": self.name, "max_question_tokens": self.max_question_tokens}

    def _shorten_question(self, question: str, max_length: int) -> tuple[str, int]:
        """Cut an over-long question (by words) so the context always has room.

        Returns the possibly shortened question and its token count.
        """
        limit = max(1, min(self.max_question_tokens, max_length // 2))
        token_count = self.count_tokens(question)

        while token_count > limit:
            words = question.split()
            if len(words) > 1:
                keep = max(1, int(len(words) * limit / token_count) - 1)
                question = " ".join(words[:keep])
            else:
                question = question[: max(1, len(question) // 2)]
            token_count = self.count_tokens(question)
        return question, token_count


# --------------------------------------------------------------------------- #
# Factories
# --------------------------------------------------------------------------- #


def _is_phobert(name: str) -> bool:
    return "phobert" in name.lower()


def build_window_encoder(config: TokenizerConfig) -> WindowEncoder:
    """Create the right encoder for a tokenizer config (downloads files from the Hub)."""
    kind = config.type
    if kind == "auto":
        kind = "phobert" if _is_phobert(config.name) else "fast"

    if kind == "phobert":
        from extqa.data.phobert_adapter import PhobertWindowEncoder

        return PhobertWindowEncoder.from_pretrained(
            config.name, segmenter=config.segmenter, max_question_tokens=config.max_question_tokens
        )
    if kind == "fast":
        return FastTokenizerEncoder.from_pretrained(config.name, config.max_question_tokens)
    raise ValueError(f"Unknown tokenizer type {config.type!r}")


def load_window_encoder(directory: Path, description: dict[str, Any]) -> WindowEncoder:
    """Rebuild an encoder from the files saved by :meth:`WindowEncoder.save`.

    ``description`` is the dict returned by :meth:`WindowEncoder.describe`.
    """
    kind = description.get("type", "fast")
    max_question_tokens = int(description.get("max_question_tokens", 64))

    if kind == "phobert":
        from extqa.data.phobert_adapter import PhobertWindowEncoder

        return PhobertWindowEncoder.from_pretrained(
            str(directory),
            segmenter=description.get("segmenter", "pyvi"),
            max_question_tokens=max_question_tokens,
        )
    return FastTokenizerEncoder.from_pretrained(str(directory), max_question_tokens)
