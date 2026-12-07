"""Post-processing: from start/end logits of one or many windows to an answer string.

For one window the score of a span ``(i, j)`` is ``S(i, j) = z_start[i] + z_end[j]`` with

* ``i`` and ``j`` both context tokens (never question / special / padding tokens),
* ``i <= j`` and ``j - i + 1 <= max_answer_length``.

For a long document the windows overlap, so the same character span can be produced by several
windows. Candidates are merged by character span (keeping the best score), then the best span
over **all** windows wins. The span is mapped back to the original text with the offsets.

The "no answer" score of a window is ``z_start[CLS] + z_end[CLS]``. For several windows we use
the **minimum** over windows: the document is judged unanswerable only if *every* window
prefers the null answer (the same rule as the Hugging Face SQuAD 2.0 example).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from extqa.data.features import CLS_INDEX
from extqa.data.window_encoder import NO_OFFSET


@dataclass
class WindowLogits:
    """Model output for one window, trimmed to the real (unpadded) length."""

    window_index: int
    start_logits: np.ndarray  # (n,)
    end_logits: np.ndarray  # (n,)
    offsets: np.ndarray  # (n, 2)


@dataclass
class SpanCandidate:
    """A scored answer span in original-context character coordinates."""

    score: float
    char_start: int
    char_end: int
    window_index: int
    text: str


@dataclass
class DecodedAnswer:
    """Best answer of a document plus the evidence used to decide about "no answer"."""

    text: str = ""
    score: float = float("-inf")
    char_start: int = 0
    char_end: int = 0
    window_index: int = -1  # window the best span came from (-1 = no candidate)
    null_score: float = float("inf")
    candidates: list[SpanCandidate] = field(default_factory=list)

    @property
    def null_diff(self) -> float:
        """``S_null - S_best``: large values mean "better to say there is no answer"."""
        return self.null_score - self.score


def trim_span(context: str, start: int, end: int) -> tuple[int, int]:
    """Shrink ``[start, end)`` so it does not begin or end with whitespace.

    Some tokenizers (e.g. mmBERT's) include the leading space in a token's offsets.
    """
    while start < end and context[start].isspace():
        start += 1
    while end > start and context[end - 1].isspace():
        end -= 1
    return start, end


class SpanDecoder:
    """Turns window logits into the best answer span."""

    def __init__(self, max_answer_length: int = 64, n_best: int = 20) -> None:
        self.max_answer_length = max_answer_length
        self.n_best = n_best

    def decode(self, context: str, windows: list[WindowLogits]) -> DecodedAnswer:
        """Best span over all ``windows`` of one example."""
        merged: dict[tuple[int, int], SpanCandidate] = {}
        null_scores: list[float] = []

        for window in windows:
            null_scores.append(float(window.start_logits[CLS_INDEX] + window.end_logits[CLS_INDEX]))
            for score, char_start, char_end in self._window_spans(window):
                char_start, char_end = trim_span(context, char_start, char_end)
                if char_end <= char_start:
                    continue
                key = (char_start, char_end)
                known = merged.get(key)
                if known is None or score > known.score:
                    merged[key] = SpanCandidate(
                        score=score,
                        char_start=char_start,
                        char_end=char_end,
                        window_index=window.window_index,
                        text=context[char_start:char_end],
                    )

        ranked = sorted(merged.values(), key=lambda candidate: candidate.score, reverse=True)
        ranked = ranked[: self.n_best]
        null_score = min(null_scores) if null_scores else float("inf")

        if not ranked:
            return DecodedAnswer(null_score=null_score)

        best = ranked[0]
        return DecodedAnswer(
            text=best.text,
            score=best.score,
            char_start=best.char_start,
            char_end=best.char_end,
            window_index=best.window_index,
            null_score=null_score,
            candidates=ranked,
        )

    def _window_spans(self, window: WindowLogits) -> list[tuple[float, int, int]]:
        """Top spans of one window as ``(score, char_start, char_end)``."""
        context_positions = np.flatnonzero(window.offsets[:, 0] != NO_OFFSET)
        if context_positions.size == 0:
            return []

        start_scores = window.start_logits[context_positions]
        end_scores = window.end_logits[context_positions]
        top = min(self.n_best, context_positions.size)

        # Indices (into context_positions) of the best start and end candidates.
        best_starts = np.argpartition(-start_scores, top - 1)[:top]
        best_ends = np.argpartition(-end_scores, top - 1)[:top]

        starts = best_starts[:, None]  # (top, 1)
        ends = best_ends[None, :]  # (1, top)
        scores = start_scores[best_starts][:, None] + end_scores[best_ends][None, :]
        valid = (ends >= starts) & (ends - starts + 1 <= self.max_answer_length)
        scores = np.where(valid, scores, -np.inf)

        flat_order = np.argsort(-scores, axis=None)[: self.n_best]
        spans: list[tuple[float, int, int]] = []
        for flat_index in flat_order:
            row, column = np.unravel_index(flat_index, scores.shape)
            score = float(scores[row, column])
            if not np.isfinite(score):
                break
            first_token = context_positions[best_starts[row]]
            last_token = context_positions[best_ends[column]]
            spans.append(
                (score, int(window.offsets[first_token, 0]), int(window.offsets[last_token, 1]))
            )
        return spans
