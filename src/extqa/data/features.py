"""From :class:`QAExample` to model inputs: windows, training labels and batching.

Pipeline::

    QAExample --WindowEncoder--> [EncodedWindow, ...] --QAFeatureBuilder--> [QAFeature, ...]
                                                                              |
                                                       QAFeatureDataset + QACollator --> tensors
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from extqa.data.datasets import Answer, QAExample
from extqa.data.window_encoder import EncodedWindow, WindowEncoder

logger = logging.getLogger(__name__)

CLS_INDEX = 0  # the CLS / <s> token is first in every window; it is the "no answer" target


@dataclass
class QAFeature:
    """One window of one example, ready for the model.

    Attributes:
        example_index: Position of the source example in the list given to the builder.
        window_index: Position of this window among the windows of the example.
        input_ids / token_type_ids / offsets: See :class:`EncodedWindow`.
        start_position / end_position: Token-level training labels (``CLS_INDEX`` if the
            gold answer is not fully inside this window or the question is impossible).
            ``None`` for inference features.
        has_answer: ``True`` if the gold span lies inside this window.
    """

    example_index: int
    window_index: int
    input_ids: np.ndarray
    offsets: np.ndarray
    token_type_ids: np.ndarray | None = None
    start_position: int | None = None
    end_position: int | None = None
    has_answer: bool = False


def char_span_to_token_span(
    window: EncodedWindow, char_start: int, char_end: int
) -> tuple[int, int] | None:
    """Map a character span of the context to ``(start_token, end_token)`` in a window.

    Returns ``None`` when the span is not completely inside the window. Tokens that share the
    same character span (the sub-tokens of one PhoBERT word) are handled so that the start label
    points to the *first* and the end label to the *last* of them.
    """
    context_indices = window.context_token_indices
    if context_indices.size == 0:
        return None

    first, last = int(context_indices[0]), int(context_indices[-1])
    window_start, window_end = window.char_span
    if char_start < window_start or char_end > window_end:
        return None

    starts = window.offsets[first : last + 1, 0]
    ends = window.offsets[first : last + 1, 1]

    # Last token that starts at or before the answer start, then the first token of its group.
    start_token = int(np.searchsorted(starts, char_start, side="right")) - 1
    start_token = max(start_token, 0)
    start_token = int(np.searchsorted(starts, starts[start_token], side="left"))

    # First token that ends at or after the answer end, then the last token of its group.
    end_token = min(int(np.searchsorted(ends, char_end, side="left")), ends.shape[0] - 1)
    end_token = int(np.searchsorted(ends, ends[end_token], side="right")) - 1

    if start_token > end_token:
        return None
    return first + start_token, first + end_token


class QAFeatureBuilder:
    """Builds :class:`QAFeature` lists from examples (with or without labels)."""

    def __init__(
        self,
        encoder: WindowEncoder,
        max_length: int,
        stride: int,
        negative_keep_prob: float = 1.0,
        seed: int = 42,
    ) -> None:
        """
        Args:
            encoder: Tokenizer wrapper (fast tokenizer or PhoBERT adapter).
            max_length: Tokens per window, special tokens included.
            stride: Overlap between consecutive windows, in context tokens.
            negative_keep_prob: Training only. Windows of an *answerable* question that do not
                contain the answer get the CLS label; each is kept with this probability. With
                long contexts almost all windows are negatives, so values below 1.0 rebalance.
            seed: Seed of the negative-window sampling.
        """
        self.encoder = encoder
        self.max_length = max_length
        self.stride = stride
        self.negative_keep_prob = negative_keep_prob
        self._rng = random.Random(seed)

    # ------------------------------------------------------------------ public

    def build_train_features(
        self, examples: Sequence[QAExample], log_every: int = 5000
    ) -> list[QAFeature]:
        """Windows with start/end labels. The first gold answer is the training target."""
        features: list[QAFeature] = []
        dropped_negatives = 0

        for example_index, example in enumerate(examples):
            target = example.answers[0] if example.answers and not example.is_impossible else None
            windows = self.encoder.encode_windows(
                example.question, example.context, self.max_length, self.stride
            )
            for window_index, window in enumerate(windows):
                feature = self._label_window(example_index, window_index, window, target)
                is_negative_of_answerable = target is not None and not feature.has_answer
                if is_negative_of_answerable and self._rng.random() >= self.negative_keep_prob:
                    dropped_negatives += 1
                    continue
                features.append(feature)

            if log_every and (example_index + 1) % log_every == 0:
                logger.info("  featurised %d / %d examples", example_index + 1, len(examples))

        logger.info(
            "Built %d training features from %d examples (%d negative windows dropped)",
            len(features),
            len(examples),
            dropped_negatives,
        )
        return features

    def encode_example(
        self, example_index: int, example: QAExample, first_window_only: bool = False
    ) -> list[QAFeature]:
        """Windows without labels (inference)."""
        windows = self.encoder.encode_windows(
            example.question,
            example.context,
            self.max_length,
            self.stride,
            first_window_only=first_window_only,
        )
        return [
            QAFeature(
                example_index=example_index,
                window_index=window_index,
                input_ids=window.input_ids,
                offsets=window.offsets,
                token_type_ids=window.token_type_ids,
            )
            for window_index, window in enumerate(windows)
        ]

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _label_window(
        example_index: int, window_index: int, window: EncodedWindow, target: Answer | None
    ) -> QAFeature:
        """Attach start/end labels to a window (CLS if the answer is not fully inside)."""
        feature = QAFeature(
            example_index=example_index,
            window_index=window_index,
            input_ids=window.input_ids,
            offsets=window.offsets,
            token_type_ids=window.token_type_ids,
            start_position=CLS_INDEX,
            end_position=CLS_INDEX,
            has_answer=False,
        )
        if target is None:
            return feature

        span = char_span_to_token_span(window, target.start, target.end)
        if span is not None:
            feature.start_position, feature.end_position = span
            feature.has_answer = True
        return feature


def estimate_num_windows(length: int, window: int, overlap: int) -> int:
    """Number of windows needed for ``length`` context tokens (formula of the course outline).

    ``N = max(1, ceil((L - W) / (W - O)) + 1)`` where ``W`` is the number of context tokens that
    fit in one window (max_length minus question and special tokens) and ``O`` the overlap.
    """
    if window <= overlap:
        raise ValueError("window must be larger than overlap")
    return max(1, math.ceil((length - window) / (window - overlap)) + 1)


# --------------------------------------------------------------------------- #
# Torch Dataset + collator
# --------------------------------------------------------------------------- #


class QAFeatureDataset(Dataset):
    """Thin ``torch.utils.data.Dataset`` over a list of features."""

    def __init__(self, features: list[QAFeature]) -> None:
        self.features = features

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> QAFeature:
        return self.features[index]


class QACollator:
    """Pads a list of features into batch tensors.

    Output keys: ``input_ids``, ``attention_mask``, optionally ``token_type_ids``,
    ``global_attention_mask`` (Longformer), and ``start_positions`` / ``end_positions`` when
    the features carry labels.
    """

    def __init__(
        self,
        pad_token_id: int,
        pad_to_multiple_of: int = 8,
        global_attention_on_question: bool = False,
    ) -> None:
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
        self.global_attention_on_question = global_attention_on_question

    def __call__(self, features: Sequence[QAFeature]) -> dict[str, torch.Tensor]:
        batch_size = len(features)
        longest = max(len(feature.input_ids) for feature in features)
        multiple = self.pad_to_multiple_of
        padded_length = int(math.ceil(longest / multiple) * multiple) if multiple > 1 else longest

        input_ids = torch.full((batch_size, padded_length), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, padded_length), dtype=torch.long)
        use_token_types = features[0].token_type_ids is not None
        token_type_ids = (
            torch.zeros((batch_size, padded_length), dtype=torch.long) if use_token_types else None
        )
        global_mask = (
            torch.zeros((batch_size, padded_length), dtype=torch.long)
            if self.global_attention_on_question
            else None
        )

        for row, feature in enumerate(features):
            length = len(feature.input_ids)
            input_ids[row, :length] = torch.from_numpy(feature.input_ids)
            attention_mask[row, :length] = 1
            if token_type_ids is not None:
                token_type_ids[row, :length] = torch.from_numpy(feature.token_type_ids)
            if global_mask is not None:
                # Everything before the first context token: CLS, question and separators.
                first_context = int(np.flatnonzero(feature.offsets[:, 0] >= 0)[0])
                global_mask[row, :first_context] = 1

        batch: dict[str, torch.Tensor] = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            batch["token_type_ids"] = token_type_ids
        if global_mask is not None:
            batch["global_attention_mask"] = global_mask

        if features[0].start_position is not None:
            batch["start_positions"] = torch.tensor(
                [f.start_position for f in features], dtype=torch.long
            )
            batch["end_positions"] = torch.tensor(
                [f.end_position for f in features], dtype=torch.long
            )
        return batch
